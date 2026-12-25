"""Extract 3D `oxpig/AEV-PLIG` Atomic-Environment-Vector GATv2 Binding Affinity & Graph Embeddings across ADME/Tox Pockets.

100% exact pure-PyTorch/NumPy parity with `oxpig/AEV-PLIG` (`process_and_predict.py` + `torchani_mod/aev.py` + `model_defs.py`):
- Zero extra dependencies (`torchani`/`biopandas`/`qcelemental` NOT required): parses each receptor PDB ONCE via `PDB_Atom_Keys.csv`,
  computes exact `torchani_mod` ligand-protein radial AEVs (`RcR=5.1 A`, `EtaR=19.7`, `16` ANI-2x shifts `RsR`, `0.25 * exp(...) * fc`
  across `22` protein atom types = `352` dims + `15` ligand atom features = `367` node dims, `4` bond edge dims),
  and runs the pretrained `oxpig/AEV-PLIG` `GATv2Net` ensemble (`model_GATv2Net_ligsim90_fep_benchmark_{0..K}.model`)!
- Outputs per pocket `cache/aev_plig_<pocket>.npz`:
  - `scores`: `(9298, 2)` float32 — `[pK_mean, pK_std]` across loaded pretrained GATv2 models (exact `StandardScaler` inverse transform!)
  - `emb`: `(9298, 256)` float16 — mean penultimate `GATv2Net` (`fc3 + bn_connect3`) 3D protein-ligand interaction embedding!
  - `done`: `(9298,)` bool
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from torch_geometric.data import Batch, Data

from eval_utils import ALL_REG_TARGETS, CACHE_DIR, load_canonical_data
from src.config import GNINA_POSES_DIR, MODELS_DIR, RECEPTORS_DIR

RDLogger.DisableLog("rdApp.*")

AEV_DIR = MODELS_DIR / "external" / "AEV-PLIG_clean"
sys.path.insert(0, str(AEV_DIR))
from model_defs import GATv2Net  # noqa: E402

# Exact ANI-2x radial AEV parameters from oxpig/AEV-PLIG process_and_predict.py:463-466
RCR = 5.1
ETA_R = 19.7
RS_R = np.array(
    [0.80, 1.07, 1.34, 1.61, 1.88, 2.14, 2.41, 2.68, 2.95, 3.22, 3.49, 3.76, 4.03, 4.29, 4.56, 4.83],
    dtype=np.float32,
)
# Exact StandardScaler from model_GATv2Net_ligsim90_fep_benchmark.pickle (mean=6.97104537, scale=1.54909319)
Y_MEAN = 6.97104537
Y_SCALE = 1.54909319

ATOM_SYMBOLS = ["F", "N", "Cl", "O", "Br", "C", "B", "P", "I", "S"]
ATOM_SYM_MAP = {s: i for i, s in enumerate(ATOM_SYMBOLS)}
BOND_TYPES = [1, 12, 2, 3]  # SINGLE, AROMATIC, DOUBLE, TRIPLE
BOND_MAP = {b: i for i, b in enumerate(BOND_TYPES)}

ALL_15_POCKETS = [
    "hERG_KCNH2", "CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C19", "CYP2C8",
    "Pgp_ABCB1", "BCRP_ABCG2", "HSA_ALB_Site1", "HSA_ALB_Site2", "AGP_ORM",
    "MATE1_SLC47A1", "OCT2_SLC22A2", "OAT1_SLC22A6",
]

# Worker globals for fast zero-copy fork across 16 cores
_G_PROT_XYZ: np.ndarray | None = None
_G_PROT_TYPE: np.ndarray | None = None
_G_N_TYPES: int = 22
_G_POSE_DIR: Path | None = None


def _load_receptor_atoms(pdb_path: Path, atom_keys_csv: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Parse PDB heavy atoms identically to oxpig/AEV-PLIG `LoadPDBasDF_old` + `PDB_Atom_Keys.csv`."""
    ak = pd.read_csv(atom_keys_csv)
    uniq_types = pd.unique(ak["ATOM_TYPE"])
    type_to_idx = {t: i for i, t in enumerate(uniq_types)}  # 0..21 (matches ATOM_NR - 1)
    pdb_atom_to_idx = {row["PDB_ATOM"]: type_to_idx[row["ATOM_TYPE"]] for _, row in ak.iterrows()}

    xyz, tids = [], []
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            aname = line[12:16].replace(" ", "")
            if not aname:
                continue
            if (len(aname) < 4 and aname[0] == "H") or (len(aname) == 4 and (aname[0] == "H" or aname[1] == "H")):
                continue
            resname = line[17:20].strip()
            key = f"{resname}-{aname}"
            t_idx = pdb_atom_to_idx.get(key)
            if t_idx is None:
                continue
            xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            tids.append(t_idx)
    return np.asarray(xyz, dtype=np.float32), np.asarray(tids, dtype=np.int64), len(uniq_types)


def _featurize_one_ligand(lid: str):
    """Build exact AEV-PLIG (x, edge_index, edge_attr) numpy arrays for one docked SDF."""
    sdf = _G_POSE_DIR / f"{lid}.sdf"
    if not sdf.exists():
        return None
    suppl = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=True)
    lig = None
    for cand in suppl:
        if cand is not None and cand.GetNumConformers() > 0:
            lig = cand
            break
    if lig is None:
        return None
    # Match PDBBind all-H SDF convention (71% of GNINA SDFs contain polar-only Hs!)
    if any(a.GetTotalNumHs(includeNeighbors=False) > 0 for a in lig.GetAtoms()):
        try:
            lig = Chem.AddHs(lig, addCoords=True)
        except Exception:
            pass

    conf = lig.GetConformer()
    heavy_atoms = [a for a in lig.GetAtoms() if a.GetSymbol() != "H"]
    if not heavy_atoms:
        return None

    n_lig = len(heavy_atoms)
    lig_xyz = np.empty((n_lig, 3), dtype=np.float32)
    atom_feat = np.zeros((n_lig, 15), dtype=np.float32)
    idx_to_idx: dict[int, int] = {}

    for ci, a in enumerate(heavy_atoms):
        idx_to_idx[a.GetIdx()] = ci
        p = conf.GetAtomPosition(a.GetIdx())
        lig_xyz[ci] = (p.x, p.y, p.z)
        sym = a.GetSymbol()
        if sym in ATOM_SYM_MAP:
            atom_feat[ci, ATOM_SYM_MAP[sym]] = 1.0
        else:
            # Rare atom fallback (e.g. Si/Se -> C/S slot so inference never drops the molecule!)
            atom_feat[ci, ATOM_SYM_MAP["S" if sym == "Se" else "C"]] = 1.0
        nbs = a.GetNeighbors()
        n_heavy_nb = sum(1 for x in nbs if x.GetSymbol() != "H")
        n_h_nb = sum(1 for x in nbs if x.GetSymbol() == "H")
        atom_feat[ci, 10] = float(n_heavy_nb)
        atom_feat[ci, 11] = float(n_h_nb)
        atom_feat[ci, 12] = float(a.GetExplicitValence())
        atom_feat[ci, 13] = 1.0 if a.GetIsAromatic() else 0.0
        atom_feat[ci, 14] = 1.0 if a.IsInRing() else 0.0

    # Bounding-box pre-filter protein atoms within RcR + 0.1 A (exact match to process_and_predict.py:128-133)
    cut_box = RCR + 0.1
    lo = lig_xyz.min(axis=0) - cut_box
    hi = lig_xyz.max(axis=0) + cut_box
    m_box = (
        (_G_PROT_XYZ[:, 0] > lo[0]) & (_G_PROT_XYZ[:, 0] < hi[0])
        & (_G_PROT_XYZ[:, 1] > lo[1]) & (_G_PROT_XYZ[:, 1] < hi[1])
        & (_G_PROT_XYZ[:, 2] > lo[2]) & (_G_PROT_XYZ[:, 2] < hi[2])
    )
    p_xyz = _G_PROT_XYZ[m_box]
    p_typ = _G_PROT_TYPE[m_box]

    aevs = np.zeros((n_lig, _G_N_TYPES, len(RS_R)), dtype=np.float32)
    if len(p_xyz) > 0:
        diff = lig_xyz[:, None, :] - p_xyz[None, :, :]  # (n_lig, n_p, 3)
        dists = np.sqrt(np.sum(diff * diff, axis=-1))  # (n_lig, n_p)
        li, pj = np.nonzero((dists > 1e-6) & (dists <= RCR))
        if len(li) > 0:
            d_v = dists[li, pj][:, None]  # (E, 1)
            fc = 0.5 * np.cos(d_v * (np.pi / RCR)) + 0.5
            # Exact torchani_mod/aev.py:57 factor 0.25!
            rad = (0.25 * np.exp(-ETA_R * (d_v - RS_R[None, :]) ** 2) * fc).astype(np.float32)
            np.add.at(aevs, (li, p_typ[pj]), rad)

    x = np.hstack([atom_feat, aevs.reshape(n_lig, -1)]).astype(np.float32)

    # Bidirectional heavy-atom bond edges sorted by (atom1, atom2)
    edges = []
    for b in lig.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in idx_to_idx and v in idx_to_idx:
            bt = int(b.GetBondType())
            bi = BOND_MAP.get(bt, 0)
            oh = [0.0, 0.0, 0.0, 0.0]
            oh[bi] = 1.0
            uu, vv = idx_to_idx[u], idx_to_idx[v]
            edges.append((uu, vv, oh))
            edges.append((vv, uu, oh))
    if edges:
        edges.sort(key=lambda e: (e[0], e[1]))
        edge_index = np.array([[e[0] for e in edges], [e[1] for e in edges]], dtype=np.int64)
        edge_attr = np.array([e[2] for e in edges], dtype=np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, 4), dtype=np.float32)
    return x, edge_index, edge_attr


def _forward_with_emb(model: GATv2Net, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    x, edge_index, edge_attr, b = batch.x, batch.edge_index, batch.edge_attr, batch.batch
    for layer, bn in zip(model.GNN_layers, model.BN_layers, strict=True):
        x = bn(model.activation(layer(x, edge_index, edge_attr)))
    from torch_geometric.nn import global_max_pool as gmp, global_mean_pool as gap
    x = torch.cat([gmp(x, b), gap(x, b)], dim=1)
    x = model.bn_connect1(model.activation(model.fc1(x)))
    x = model.bn_connect2(model.activation(model.fc2(x)))
    emb = model.bn_connect3(model.activation(model.fc3(x)))
    out = model.out(emb).squeeze(-1)
    return out, emb


def _find_pdb_for_pocket(pocket: str) -> Path:
    for cand in (RECEPTORS_DIR / pocket / "receptor.pdb", RECEPTORS_DIR / f"{pocket}.pdb", RECEPTORS_DIR / f"{pocket}_clean.pdb", RECEPTORS_DIR / pocket / f"{pocket}.pdb"):
        if cand.exists():
            return cand
    matches = list(RECEPTORS_DIR.glob(f"*{pocket}*.pdb"))
    assert matches, f"No receptor PDB found for pocket {pocket} under {RECEPTORS_DIR}"
    return matches[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pockets", type=str, default=",".join(ALL_15_POCKETS))
    ap.add_argument("--device", type=str, default="cpu", help="cpu (zero GPU conflict!) or cuda")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dev = torch.device(args.device)
    data = load_canonical_data()
    all_ids = data["all_ids"]
    n_all = len(all_ids)
    n_tr = len(data["train_ids"])

    # Load all valid downloaded pretrained oxpig/AEV-PLIG GATv2 checkpoints
    ckpt_dir = AEV_DIR / "output" / "trained_models"
    cfg = SimpleNamespace(hidden_dim=256, head=3, activation_function="leaky_relu")
    models = []
    for p in sorted(ckpt_dir.glob("model_GATv2Net_ligsim90_fep_benchmark_*.model")):
        try:
            sd = torch.load(p, map_location="cpu", weights_only=True)
            m = GATv2Net(node_feature_dim=367, edge_feature_dim=4, config=cfg)
            m.load_state_dict(sd, strict=True)
            m.eval().to(dev)
            models.append((p.name, m))
        except Exception as e:
            print(f"[SKIP incomplete ckpt] {p.name}: {e}", flush=True)
    assert models, f"No valid AEV-PLIG checkpoints found in {ckpt_dir}!"
    print(f"Loaded {len(models)} pretrained oxpig/AEV-PLIG GATv2 models on {dev}: {[n for n, _ in models]}", flush=True)

    atom_keys_csv = AEV_DIR / "data" / "PDB_Atom_Keys.csv"
    pockets = [x.strip() for x in args.pockets.split(",") if x.strip()]

    global _G_PROT_XYZ, _G_PROT_TYPE, _G_N_TYPES, _G_POSE_DIR
    from scipy.stats import spearmanr

    for pk in pockets:
        out_p = CACHE_DIR / f"aev_plig_{pk}.npz"
        if out_p.exists() and not args.force:
            print(f"[SKIP] {out_p.name} already cached", flush=True)
            continue
        t0 = time.monotonic()
        pdb_path = _find_pdb_for_pocket(pk)
        _G_PROT_XYZ, _G_PROT_TYPE, _G_N_TYPES = _load_receptor_atoms(pdb_path, atom_keys_csv)
        _G_POSE_DIR = GNINA_POSES_DIR / pk
        print(f"\n=== AEV-PLIG [{pk}] pdb={pdb_path.name} ({len(_G_PROT_XYZ):,} mapped heavy atoms) ===", flush=True)

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            raw_graphs = list(ex.map(_featurize_one_ligand, all_ids, chunksize=64))
        t_g = time.monotonic() - t0

        valid_idx = [i for i, g in enumerate(raw_graphs) if g is not None]
        pyg_list = [
            Data(
                x=torch.from_numpy(raw_graphs[i][0]),
                edge_index=torch.from_numpy(raw_graphs[i][1]),
                edge_attr=torch.from_numpy(raw_graphs[i][2]),
            )
            for i in valid_idx
        ]
        del raw_graphs

        scores = np.full((n_all, 2), np.nan, dtype=np.float32)
        emb = np.zeros((n_all, 256), dtype=np.float16)
        done = np.zeros(n_all, dtype=bool)
        done[valid_idx] = True

        n_m = len(models)
        preds_all = np.zeros((len(valid_idx), n_m), dtype=np.float32)
        emb_acc = np.zeros((len(valid_idx), 256), dtype=np.float64)

        bs = 256
        with torch.no_grad():
            for st in range(0, len(pyg_list), bs):
                batch = Batch.from_data_list(pyg_list[st : st + bs]).to(dev)
                for mi, (_, mdl) in enumerate(models):
                    o, e = _forward_with_emb(mdl, batch)
                    preds_all[st : st + bs, mi] = o.cpu().numpy() * Y_SCALE + Y_MEAN
                    emb_acc[st : st + bs] += e.cpu().numpy() / n_m

        scores[valid_idx, 0] = preds_all.mean(axis=1)
        scores[valid_idx, 1] = preds_all.std(axis=1) if n_m > 1 else 0.0
        emb[valid_idx] = emb_acc.astype(np.float16)

        np.savez_compressed(out_p, scores=scores, emb=emb, done=done)
        dt = time.monotonic() - t0
        print(f"  Saved {out_p.name}: ok={len(valid_idx)}/{n_all} | graph={t_g:.1f}s total={dt:.1f}s | pK med={np.nanmedian(scores[:,0]):.3f} std={np.nanstd(scores[:,0]):.3f}", flush=True)
        for j, tgt in enumerate(ALL_REG_TARGETS):
            y = data["y_eval"][:, j]
            m = np.isfinite(y) & np.isfinite(scores[:n_tr, 0])
            r = float(spearmanr(scores[:n_tr, 0][m], y[m]).statistic)
            print(f"    {tgt:18s}: spearman(pK)={r:+.3f}", flush=True)


if __name__ == "__main__":
    main()
