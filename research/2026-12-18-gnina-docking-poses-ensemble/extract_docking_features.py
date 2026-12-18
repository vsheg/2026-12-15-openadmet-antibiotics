"""Extract physics-based docking, pose-ensemble (40 modes), and 3D protein-ligand interaction features."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from scipy.spatial.distance import cdist

from src.config import PROCESSED_DATA_DIR

RDLogger.DisableLog("rdApp.*")

DOCK_ROOT = PROCESSED_DATA_DIR / "gnina"
RECEPTOR_MANIFEST = DOCK_ROOT / "receptors" / "receptors_manifest.json"
POSES_DIR = DOCK_ROOT / "poses"
FEATURES_OUT = DOCK_ROOT / "gnina_docking_features.npz"
TOP1_COORDS_OUT = DOCK_ROOT / "gnina_top1_poses.npz"

N_TOTAL_MOLS = 9298
RT_KCAL = 0.592  # k_B * T at 298 K (kcal/mol)

PER_PROTEIN_FEAT_NAMES = [
    "vina_top1",
    "vina_mean_top5",
    "vina_std_top5",
    "vina_boltz40",
    "vina_gap_1_5",
    "vina_gap_1_med",
    "cnn_score_top1",
    "cnn_score_mean_top5",
    "cnn_score_std_top5",
    "cnn_score_gt05_frac",
    "cnn_score_gt07_frac",
    "cnn_aff_top1",
    "cnn_aff_max40",
    "cnn_aff_mean_top5",
    "cnn_aff_std_top5",
    "cnn_aff_boltz40",
    "cnn_aff_var_top1",
    "cnn_vs_top1",
    "cnn_vs_mean_top5",
    "cnn_vs_gap_1_5",
    "n_poses",
    "top5_centroid_spread",
    "top5_mean_rmsd",
    "contacts_4A",
    "hydrophobic_45A",
    "polar_35A",
    "clash_25A",
    "min_rec_dist",
    "heme_fe_dist",
    "buried_atom_frac",
]


def _load_receptor_atoms(pdb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return heavy-atom coords [M, 3], element array [M], and optional HEME Fe coord [1, 3]."""
    coords, elems, fe_coords = [], [], []
    for line in pdb_path.read_text(errors="ignore").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        elem = line[76:78].strip().upper()
        if not elem:
            aname = line[12:16].strip()
            elem = "".join(c for c in aname if c.isalpha())[:1].upper()
        if elem == "H":
            continue
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        coords.append(xyz)
        elems.append(elem)
        if elem == "FE" or (line[17:20].strip() in ("HEM", "HEC", "HEA") and "FE" in line[12:16].upper()):
            fe_coords.append(xyz)
    arr_c = np.asarray(coords, dtype=np.float32)
    arr_e = np.asarray(elems)
    fe = np.asarray(fe_coords, dtype=np.float32) if fe_coords else None
    return arr_c, arr_e, fe


def _get_float_prop(mol: Chem.Mol, name: str, default: float = np.nan) -> float:
    if mol.HasProp(name):
        try:
            return float(mol.GetProp(name))
        except ValueError:
            return default
    return default


def _to_heavy_skeleton(mol: Chem.Mol) -> tuple[Chem.Mol, list[int]]:
    """Build single-bond heavy-atom skeleton and return (skeleton_mol, heavy_atom_orig_indices)."""
    rw = Chem.RWMol()
    idx_map: dict[int, int] = {}
    heavy_orig: list[int] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        idx_map[atom.GetIdx()] = rw.AddAtom(Chem.Atom(atom.GetAtomicNum()))
        heavy_orig.append(atom.GetIdx())
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u in idx_map and v in idx_map:
            rw.AddBond(idx_map[u], idx_map[v], Chem.BondType.SINGLE)
    return rw.GetMol(), heavy_orig


def _reorder_to_rdkit_heavy(dock_mol: Chem.Mol, smi: str) -> np.ndarray | None:
    """Reorder GNINA-docked heavy-atom coordinates to exact canonical RDKit SMILES heavy-atom order."""
    ref = Chem.MolFromSmiles(smi)
    if ref is None:
        return None
    sk_ref, _ = _to_heavy_skeleton(ref)
    sk_dock, dock_heavy = _to_heavy_skeleton(dock_mol)
    if sk_dock.GetNumAtoms() != sk_ref.GetNumAtoms() or sk_ref.GetNumAtoms() == 0:
        return None
    match = sk_dock.GetSubstructMatch(sk_ref)
    if len(match) != sk_ref.GetNumAtoms():
        return None
    all_pos = dock_mol.GetConformer().GetPositions()
    reordered = all_pos[dock_heavy][list(match)].astype(np.float32)
    # Verify geometry: no impossibly stretched covalent bonds after isomorphism mapping
    for bond in sk_ref.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if float(np.linalg.norm(reordered[u] - reordered[v])) > 2.6:
            return None
    # Center at origin to preserve fp16/bf16 precision in DrugCLIP & Uni-Mol2 1.1B
    reordered -= reordered.mean(axis=0, keepdims=True)
    return reordered


def _parse_shard(args: tuple[str, np.ndarray, np.ndarray, np.ndarray | None]) -> tuple[dict, dict]:
    shard_gz_str, rec_coords, rec_elems, fe_coord = args
    RDLogger.DisableLog("rdApp.*")
    shard_gz = Path(shard_gz_str)

    # Group all poses by mol_idx
    by_mol: dict[int, list[dict]] = {}
    with gzip.open(shard_gz, "rb") as gz:
        suppl = Chem.ForwardSDMolSupplier(gz, removeHs=False, sanitize=False)
        for mol in suppl:
            if mol is None or not mol.HasProp("mol_idx"):
                continue
            midx = int(mol.GetProp("mol_idx"))
            smi = mol.GetProp("SMILES") if mol.HasProp("SMILES") else ""
            heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
            if not heavy_idx:
                continue
            conf = mol.GetConformer()
            pos = conf.GetPositions()[heavy_idx].astype(np.float32)
            elems = np.array([mol.GetAtomWithIdx(i).GetSymbol().upper() for i in heavy_idx])
            vina = _get_float_prop(mol, "minimizedAffinity")
            c_score = _get_float_prop(mol, "CNNscore")
            c_aff = _get_float_prop(mol, "CNNaffinity")
            c_vs = _get_float_prop(
                mol,
                "CNN_VS",
                c_score * c_aff if np.isfinite(c_score) and np.isfinite(c_aff) else np.nan,
            )
            c_var = _get_float_prop(mol, "CNNaffinity_variance", 0.0)
            by_mol.setdefault(midx, []).append(
                {
                    "mol": mol,
                    "smi": smi,
                    "pos": pos,
                    "elems": elems,
                    "vina": vina,
                    "c_score": c_score,
                    "c_aff": c_aff,
                    "c_vs": c_vs,
                    "c_var": c_var,
                }
            )

    rec_is_c = rec_elems == "C"
    rec_is_pol = np.isin(rec_elems, ["N", "O"])

    feats_out: dict[int, np.ndarray] = {}
    top1_out: dict[int, np.ndarray] = {}

    for midx, poses in by_mol.items():
        # Rank poses by CNN_VS descending (fallback to CNNscore, then -vina)
        poses.sort(
            key=lambda p: (
                p["c_vs"] if np.isfinite(p["c_vs"]) else -1e9,
                p["c_score"] if np.isfinite(p["c_score"]) else -1e9,
                -p["vina"] if np.isfinite(p["vina"]) else -1e9,
            ),
            reverse=True,
        )
        n_p = len(poses)
        vinas = np.array([p["vina"] for p in poses], dtype=np.float64)
        cscores = np.array([p["c_score"] for p in poses], dtype=np.float64)
        caffs = np.array([p["c_aff"] for p in poses], dtype=np.float64)
        cvss = np.array([p["c_vs"] for p in poses], dtype=np.float64)
        cvars = np.array([p["c_var"] for p in poses], dtype=np.float64)

        k5 = min(5, n_p)
        # Boltzmann weights using Vina energy (shift by min for numerical stability)
        v_fin = np.where(np.isfinite(vinas), vinas, 0.0)
        bw_v = np.exp(-np.clip((v_fin - v_fin.min()) / RT_KCAL, 0.0, 50.0))
        bw_v /= max(bw_v.sum(), 1e-12)
        vina_boltz = float(np.sum(bw_v * v_fin))

        # Boltzmann/softmax weights using CNNaffinity (pK units -> 1.36 kcal/mol per pK)
        a_fin = np.where(np.isfinite(caffs), caffs, 0.0)
        bw_a = np.exp(np.clip((a_fin - a_fin.max()) * 2.303, -50.0, 0.0))
        bw_a /= max(bw_a.sum(), 1e-12)
        caff_boltz = float(np.sum(bw_a * a_fin))

        # Top-5 pose convergence: centroid spread and pairwise heavy-atom RMSD
        top5_pos = [p["pos"] for p in poses[:k5]]
        centroids = np.array([p.mean(axis=0) for p in top5_pos], dtype=np.float32)
        c_spread = float(np.linalg.norm(centroids - centroids[0], axis=1).mean()) if k5 > 1 else 0.0
        if k5 > 1 and all(p.shape == top5_pos[0].shape for p in top5_pos):
            rmsds = [
                float(np.sqrt(np.mean(np.sum((top5_pos[i] - top5_pos[0]) ** 2, axis=1))))
                for i in range(1, k5)
            ]
            mean_rmsd = float(np.mean(rmsds))
        else:
            mean_rmsd = 0.0

        # 3D protein-ligand interaction features for Top-1 docked pose
        p0 = poses[0]["pos"]
        e0 = poses[0]["elems"]
        # Pre-filter receptor atoms within 10A of ligand bounding box for speed
        lo = p0.min(axis=0) - 8.0
        hi = p0.max(axis=0) + 8.0
        rmask = np.all((rec_coords >= lo) & (rec_coords <= hi), axis=1)
        if rmask.any():
            dmat = cdist(p0, rec_coords[rmask])
            sub_c = rec_is_c[rmask]
            sub_p = rec_is_pol[rmask]
            lig_c = e0 == "C"
            lig_p = np.isin(e0, ["N", "O"])
            n_contacts = float((dmat < 4.0).sum())
            n_hydro = float((dmat[np.ix_(lig_c, sub_c)] < 4.5).sum()) if lig_c.any() and sub_c.any() else 0.0
            n_polar = float((dmat[np.ix_(lig_p, sub_p)] < 3.5).sum()) if lig_p.any() and sub_p.any() else 0.0
            n_clash = float((dmat < 2.5).sum())
            min_dist = float(dmat.min())
            buried_frac = float((dmat.min(axis=1) < 4.5).mean())
        else:
            n_contacts = n_hydro = n_polar = n_clash = buried_frac = 0.0
            min_dist = 10.0

        fe_dist = float(cdist(p0, fe_coord).min()) if fe_coord is not None and len(fe_coord) > 0 else 15.0

        vec = np.array(
            [
                float(v_fin[0]),
                float(v_fin[:k5].mean()),
                float(v_fin[:k5].std()),
                vina_boltz,
                float(v_fin[0] - v_fin[:k5].mean()),
                float(v_fin[0] - np.median(v_fin)),
                float(cscores[0]),
                float(np.nanmean(cscores[:k5])),
                float(np.nanstd(cscores[:k5])),
                float(np.mean(cscores > 0.5)),
                float(np.mean(cscores > 0.7)),
                float(a_fin[0]),
                float(a_fin.max()),
                float(a_fin[:k5].mean()),
                float(a_fin[:k5].std()),
                caff_boltz,
                float(cvars[0]),
                float(cvss[0]),
                float(np.nanmean(cvss[:k5])),
                float(cvss[0] - np.nanmean(cvss[:k5])),
                float(n_p),
                c_spread,
                mean_rmsd,
                n_contacts,
                n_hydro,
                n_polar,
                n_clash,
                min_dist,
                fe_dist,
                buried_frac,
            ],
            dtype=np.float32,
        )
        feats_out[midx] = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        reordered = _reorder_to_rdkit_heavy(poses[0]["mol"], poses[0]["smi"])
        if reordered is not None:
            top1_out[midx] = reordered

    return feats_out, top1_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proteins", type=str, required=True)
    parser.add_argument("--n-workers", type=int, default=16)
    args = parser.parse_args()

    manifest = {r["key"]: r for r in json.loads(RECEPTOR_MANIFEST.read_text())}
    proteins = [k.strip() for k in args.proteins.split(",") if k.strip()]

    t0 = time.monotonic()
    all_feat_blocks: list[np.ndarray] = []
    all_feat_names: list[str] = []
    top1_coords_by_prot: dict[str, np.ndarray] = {}

    n_f = len(PER_PROTEIN_FEAT_NAMES)
    for key in proteins:
        rec = manifest[key]
        rec_c, rec_e, fe_c = _load_receptor_atoms(Path(rec["receptor_pdb"]))
        shards = sorted((POSES_DIR / key).glob("*.sdf.gz"))
        assert shards, f"No docked shards found in {POSES_DIR / key}"

        mat = np.full((N_TOTAL_MOLS, n_f), np.nan, dtype=np.float32)
        coords_list: list[np.ndarray | None] = [None] * N_TOTAL_MOLS

        tasks = [(str(sp), rec_c, rec_e, fe_c) for sp in shards]
        with ProcessPoolExecutor(max_workers=min(args.n_workers, os.cpu_count() or 1)) as ex:
            for f_dict, c_dict in ex.map(_parse_shard, tasks):
                for midx, vec in f_dict.items():
                    if 0 <= midx < N_TOTAL_MOLS:
                        mat[midx] = vec
                for midx, pos in c_dict.items():
                    if 0 <= midx < N_TOTAL_MOLS:
                        coords_list[midx] = pos

        n_ok = int(np.isfinite(mat[:, 0]).sum())
        # Impute rare failed molecules with column median
        col_med = np.nanmedian(mat, axis=0)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
        mat = np.where(np.isfinite(mat), mat, col_med).astype(np.float32)

        all_feat_blocks.append(mat)
        all_feat_names.extend([f"gnina_{key}_{fn}" for fn in PER_PROTEIN_FEAT_NAMES])
        # Store variable-length top-1 coordinates cleanly as object array
        top1_coords_by_prot[key] = np.array(coords_list, dtype=object)
        print(
            f"  [{key:15s}] parsed {n_ok}/{N_TOTAL_MOLS} mols | "
            f"med CNN_VS={np.median(mat[:, 17]):.3f}, med CNNscore={np.median(mat[:, 6]):.3f}, "
            f"med Vina={np.median(mat[:, 0]):.2f} kcal/mol",
            flush=True,
        )

    # Add cross-protein selectivity & aggregate features
    cnn_vs_mat = np.column_stack([b[:, 17] for b in all_feat_blocks])
    cnn_aff_mat = np.column_stack([b[:, 11] for b in all_feat_blocks])
    vina_mat = np.column_stack([b[:, 0] for b in all_feat_blocks])
    cscore_mat = np.column_stack([b[:, 6] for b in all_feat_blocks])

    cross = np.column_stack(
        [
            cnn_vs_mat.max(axis=1),
            cnn_vs_mat.mean(axis=1),
            cnn_vs_mat.std(axis=1),
            cnn_vs_mat.max(axis=1) - cnn_vs_mat.mean(axis=1),
            cnn_aff_mat.max(axis=1),
            cnn_aff_mat.mean(axis=1),
            cnn_aff_mat.std(axis=1),
            vina_mat.min(axis=1),
            vina_mat.mean(axis=1),
            vina_mat.std(axis=1),
            cscore_mat.max(axis=1),
            cscore_mat.mean(axis=1),
        ]
    ).astype(np.float32)
    cross_names = [
        "gnina_cross_cnn_vs_max",
        "gnina_cross_cnn_vs_mean",
        "gnina_cross_cnn_vs_std",
        "gnina_cross_cnn_vs_selectivity",
        "gnina_cross_cnn_aff_max",
        "gnina_cross_cnn_aff_mean",
        "gnina_cross_cnn_aff_std",
        "gnina_cross_vina_min",
        "gnina_cross_vina_mean",
        "gnina_cross_vina_std",
        "gnina_cross_cnn_score_max",
        "gnina_cross_cnn_score_mean",
    ]
    # Add per-protein relative selectivity vs panel mean (CNN_VS_i - mean)
    rel_vs = (cnn_vs_mat - cnn_vs_mat.mean(axis=1, keepdims=True)).astype(np.float32)
    rel_names = [f"gnina_rel_cnn_vs_{k}" for k in proteins]

    full_mat = np.hstack([*all_feat_blocks, cross, rel_vs]).astype(np.float32)
    full_names = all_feat_names + cross_names + rel_names

    n_train = 6509
    np.savez_compressed(
        FEATURES_OUT,
        train_features=full_mat[:n_train],
        test_features=full_mat[n_train:],
        feature_names=np.array(full_names),
        proteins=np.array(proteins),
    )
    np.savez_compressed(TOP1_COORDS_OUT, **top1_coords_by_prot)
    print(
        f"\nSaved {full_mat.shape[1]} docking features -> {FEATURES_OUT} "
        f"({FEATURES_OUT.stat().st_size / 1e6:.1f} MB) & top-1 poses -> {TOP1_COORDS_OUT} "
        f"({TOP1_COORDS_OUT.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
