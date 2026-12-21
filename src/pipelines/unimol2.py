"""Uni-Mol2 1.1B (bf16, cls + atom_mean) embeddings -> features/unimol2/{etkdgv3,gnina}.parquet.

Usage:
    redun run src/pipelines/unimol2.py build_unimol2_features
    redun run src/pipelines/unimol2.py save_unimol2_etkdgv3
    redun run src/pipelines/unimol2.py save_unimol2_gnina
"""

import json
import multiprocessing
import os
import shutil
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from redun import File, task
from unimol_tools.data.conformer import mol2unimolv2
from unimol_tools.models.unimolv2 import UniMolV2Model

from src.config import CONFORMERS_DIR, FEATURES_DIR, GNINA_POSES_DIR, MODELS_DIR, RECEPTORS_DIR
from src.pipelines.conformers import load_all_ligands
from src.pipelines.drugclip import release_drugclip_model
from src.pipelines.receptors import PRIORITY_PROTEINS

redun_namespace = "openadmet"
RDLogger.DisableLog("rdApp.*")

DEFAULT_CKPT_PATH = (
    MODELS_DIR / "foundation" / "unimol2-1.1B" / "modelzoo" / "1.1B" / "checkpoint.pt"
)
MAX_ATOMS = 128

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, UniMolV2Model] = {}
_TEMPLATES_CACHE: dict[str, dict[str, Any]] | None = None


def get_unimol2_model(
    ckpt_path: Path = DEFAULT_CKPT_PATH, device: str = "cuda"
) -> UniMolV2Model:
    key = f"{ckpt_path}:{device}"
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            release_drugclip_model()
            model = UniMolV2Model(
                output_dim=1,
                model_size="1.1B",
                pretrained_model_path=str(ckpt_path),
                remove_hs=True,
            )
            model.dtype = torch.bfloat16
            model.to(device=device, dtype=torch.bfloat16)
            model.eval()
            _MODEL_CACHE[key] = model
        return _MODEL_CACHE[key]


def release_unimol2_model() -> None:
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _to_heavy_skeleton(mol: Chem.Mol) -> tuple[Chem.Mol, list[int]]:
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


def _build_2d_template_one(args: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    """Build 2D topological Uni-Mol2 graph template ONCE per ligand (dummy 0 coords)."""
    lig_id, smi = args
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"Invalid SMILES for {lig_id}: {smi}")
    if mol.GetNumHeavyAtoms() > MAX_ATOMS:
        raise ValueError(
            f"Ligand {lig_id} has {mol.GetNumHeavyAtoms()} heavy atoms > MAX_ATOMS={MAX_ATOMS}"
        )
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (0.0, 0.0, 0.0))
    mol.AddConformer(conf, assignId=True)
    feat = mol2unimolv2(mol, max_atoms=MAX_ATOMS, remove_hs=True)
    return (
        lig_id,
        {
            "smi": smi,
            "atom_feat": np.asarray(feat["atom_feat"], dtype=np.int16),
            "atom_mask": np.asarray(feat["atom_mask"], dtype=np.int8),
            "edge_feat": np.asarray(feat["edge_feat"], dtype=np.int16),
            "shortest_path": np.asarray(feat["shortest_path"], dtype=np.int16),
            "degree": np.asarray(feat["degree"], dtype=np.int16),
            "pair_type": np.asarray(feat["pair_type"], dtype=np.int16),
            "attn_bias": np.asarray(feat["attn_bias"], dtype=np.float32),
            "src_tokens": np.asarray(feat["src_tokens"], dtype=np.int16),
        },
    )


def get_2d_templates(n_workers: int = 8) -> dict[str, dict[str, Any]]:
    global _TEMPLATES_CACHE
    if _TEMPLATES_CACHE is None:
        t0 = time.monotonic()
        ligands = load_all_ligands()
        tasks = [(lid, smi) for _, lid, smi in ligands]
        with ProcessPoolExecutor(
            max_workers=min(n_workers, os.cpu_count() or 1),
            mp_context=multiprocessing.get_context("spawn"),
        ) as ex:
            _TEMPLATES_CACHE = dict(ex.map(_build_2d_template_one, tasks, chunksize=64))
        print(
            f"[Uni-Mol2] Built {len(_TEMPLATES_CACHE)} 2D graph templates in "
            f"{time.monotonic() - t0:.1f}s",
            flush=True,
        )
    return _TEMPLATES_CACHE


def _parse_v2000_heavy_coords(sdf_path: Path) -> np.ndarray:
    """Hardened V2000 SDF parser (with RDKit fallback) -> heavy-atom coords [N_p, N_h, 3]."""
    txt = sdf_path.read_text(errors="ignore")
    blocks = [b for b in txt.split("$$$$") if b.strip()]
    if not blocks:
        return np.zeros((0, 0, 3), dtype=np.float32)

    lines0 = blocks[0].removeprefix("\r\n").removeprefix("\n").splitlines()
    if len(lines0) < 4 or "V2000" not in lines0[3]:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if not mols:
            return np.zeros((0, 0, 3), dtype=np.float32)
        h_idx = [a.GetIdx() for a in mols[0].GetAtoms() if a.GetAtomicNum() != 1]
        return np.stack(
            [m.GetConformer().GetPositions()[h_idx].astype(np.float32) for m in mols], axis=0
        )

    n_atoms = int(lines0[3][:3])
    heavy_idx = [j for j in range(n_atoms) if lines0[4 + j][31:34].strip() != "H"]
    coords = np.empty((len(blocks), len(heavy_idx), 3), dtype=np.float32)
    for b_idx, blk in enumerate(blocks):
        lines = blk.removeprefix("\r\n").removeprefix("\n").splitlines()
        if int(lines[3][:3]) != n_atoms:
            raise ValueError(f"Atom count changed across records in {sdf_path}")
        for k, a_idx in enumerate(heavy_idx):
            ln = lines[4 + a_idx]
            coords[b_idx, k, 0] = float(ln[0:10])
            coords[b_idx, k, 1] = float(ln[10:20])
            coords[b_idx, k, 2] = float(ln[20:30])
    return coords


def _max_sdf_heavy_bond(mol: Chem.Mol) -> float:
    pos = mol.GetConformer().GetPositions()
    max_len = 2.6
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if mol.GetAtomWithIdx(u).GetAtomicNum() != 1 and mol.GetAtomWithIdx(v).GetAtomicNum() != 1:
            max_len = max(max_len, float(np.linalg.norm(pos[u] - pos[v])))
    return max_len + 0.05


def _bonds_valid(p0: np.ndarray, ref: Chem.Mol, max_len: float = 3.2) -> bool:
    for bond in ref.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if float(np.linalg.norm(p0[u] - p0[v])) > max_len:
            return False
    return True


def _parse_and_align_gnina_ligand(args: tuple[str, str, int]) -> tuple[str, np.ndarray, str]:
    """Parse all GNINA poses for one ligand and align heavy atoms to canonical RDKit order.

    3-tier exact-chemistry match (preserving bond orders, charges, H-counts, stereochemistry):
      1. Sanitized mol0_noh.GetSubstructMatch(ref, useChirality=True)
      2. Sanitized mol0_noh.GetSubstructMatch(ref, useChirality=False)
      3. Single-bond heavy-atom skeleton fallback (only if sanitization/exact match fails)
    """
    sdf_str, smi, expected_n_h = args
    RDLogger.DisableLog("rdApp.*")
    sdf_path = Path(sdf_str)
    lig_id = sdf_path.stem
    raw_coords = _parse_v2000_heavy_coords(sdf_path)
    if raw_coords.shape[0] == 0:
        return (lig_id, np.zeros((0, expected_n_h, 3), dtype=np.float32), "empty")

    ref = Chem.MolFromSmiles(smi)
    if ref is None or raw_coords.shape[1] != expected_n_h:
        return (lig_id, np.zeros((0, expected_n_h, 3), dtype=np.float32), "failed")

    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    mol0 = suppl[0] if len(suppl) > 0 else None
    if mol0 is None:
        return (lig_id, np.zeros((0, expected_n_h, 3), dtype=np.float32), "failed")

    bond_cap = _max_sdf_heavy_bond(mol0)
    perm: list[int] | None = None
    tier = "failed"

    # Tier 1 & 2: full chemistry-preserving substructure isomorphism (bond orders, charges, Hs)
    with suppress(RuntimeError, ValueError):
        m_clean = Chem.Mol(mol0)
        Chem.SanitizeMol(m_clean)
        # RemoveHs preserves relative heavy-atom order matching raw_coords's non-H indices
        m_noh = Chem.RemoveHs(m_clean)
        if m_noh.GetNumAtoms() == expected_n_h:
            for use_chiral, tag in ((True, "exact_chiral"), (False, "exact_achiral")):
                match = m_noh.GetSubstructMatch(ref, useChirality=use_chiral)
                if len(match) == expected_n_h and _bonds_valid(
                    raw_coords[0, list(match)], ref, max_len=bond_cap
                ):
                    perm = list(match)
                    tier = tag
                    break

    # Tier 3: heavy-atom skeleton fallback only if sanitization or exact match failed
    if perm is None:
        sk_ref, _ = _to_heavy_skeleton(ref)
        sk_dock, _ = _to_heavy_skeleton(mol0)
        if sk_dock.GetNumAtoms() == sk_ref.GetNumAtoms():
            match = sk_dock.GetSubstructMatch(sk_ref)
            if len(match) == sk_ref.GetNumAtoms() and _bonds_valid(
                raw_coords[0, list(match)], ref, max_len=bond_cap
            ):
                perm = list(match)
                tier = "skeleton"

    if perm is None:
        return (lig_id, np.zeros((0, expected_n_h, 3), dtype=np.float32), "failed")

    aligned = raw_coords[:, perm, :]
    aligned = aligned - aligned.mean(axis=1, keepdims=True)
    return (lig_id, aligned.astype(np.float32), tier)


def _forward_cls_and_mean(
    model: UniMolV2Model,
    src_tokens: torch.Tensor,
    atom_feat: torch.Tensor,
    atom_mask: torch.Tensor,
    edge_feat: torch.Tensor,
    shortest_path: torch.Tensor,
    degree: torch.Tensor,
    pair_type: torch.Tensor,
    attn_bias: torch.Tensor,
    src_coord: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-padding Uni-Mol2 1.1B forward returning (cls, atom_mean) each [B, 1536] in model.dtype."""
    n_mol = atom_feat.shape[0]
    dtype = model.dtype
    token_feat = model.embed_tokens(src_tokens)
    x = model.atom_feature({"atom_feat": atom_feat, "degree": degree}, token_feat).to(dtype)

    pair = torch.zeros_like(attn_bias).unsqueeze(-1).repeat(1, 1, 1, model.args.pair_embed_dim)
    pair = model.edge_feature({"shortest_path": shortest_path, "edge_feat": edge_feat}, pair)

    atom_mask_cls = torch.cat(
        [torch.ones(n_mol, 1, device=atom_mask.device, dtype=atom_mask.dtype), atom_mask], dim=1
    ).to(dtype)
    pair_mask = atom_mask_cls.unsqueeze(-1) * atom_mask_cls.unsqueeze(-2)
    attn_mask = torch.zeros(
        (n_mol, model.args.encoder_attention_heads, atom_mask_cls.shape[1], atom_mask_cls.shape[1]),
        device=atom_mask.device,
        dtype=dtype,
    )

    delta_pos = src_coord.unsqueeze(1) - src_coord.unsqueeze(2)
    dist = delta_pos.norm(dim=-1)
    attn_bias_3d = model.se3_invariant_kernel(dist.detach(), pair_type)
    pair[:, 1:, 1:, :] = pair[:, 1:, 1:, :] + attn_bias_3d
    pair = pair.to(dtype)

    x, _ = model.encoder(
        x, pair, atom_mask=atom_mask_cls, pair_mask=pair_mask, attn_mask=attn_mask
    )
    cls_r = x[:, 0, :]
    valid = atom_mask.to(x.dtype).unsqueeze(-1)
    mean_r = (x[:, 1:, :] * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
    return cls_r, mean_r


@torch.inference_mode()
def _encode_templates_with_coords(
    model: UniMolV2Model,
    templates: dict[str, dict[str, Any]],
    lig_ids_ordered: list[str],
    coords_by_lig: dict[str, np.ndarray],
    label: str = "",
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Encode all poses across lig_ids_ordered in exact-length dynamic GPU batches (bf16)."""
    flat_lig_ids: list[str] = []
    flat_pose_idxs: list[int] = []
    by_len: dict[int, list[tuple[int, str, int]]] = {}

    row = 0
    for lid in lig_ids_ordered:
        crds = coords_by_lig[lid]
        n_p = crds.shape[0]
        if n_p == 0:
            continue
        tmpl_len = len(templates[lid]["src_tokens"])
        bucket = by_len.setdefault(tmpl_len, [])
        for p_i in range(n_p):
            bucket.append((row, lid, p_i))
            flat_lig_ids.append(lid)
            flat_pose_idxs.append(p_i)
            row += 1

    n_total = row
    emb_dim = model.args.encoder_embed_dim
    out_cls = np.empty((n_total, emb_dim), dtype=np.float16)
    out_mean = np.empty((n_total, emb_dim), dtype=np.float16)
    dev = next(model.parameters()).device

    t0 = time.monotonic()
    done = 0
    next_log = max(25_000, n_total // 8)

    for length in sorted(by_len):
        items = by_len[length]
        bs = max(8, min(256, 131072 // max(length * length, 1)))
        for start in range(0, len(items), bs):
            chunk = items[start : start + bs]
            b = len(chunk)
            rows = [it[0] for it in chunk]
            t0_sample = templates[chunk[0][1]]

            src_tokens = np.empty((b, length), dtype=np.int64)
            atom_feat = np.empty((b, length, t0_sample["atom_feat"].shape[1]), dtype=np.int64)
            atom_mask = np.empty((b, length), dtype=np.int64)
            edge_feat = np.empty(
                (b, length, length, t0_sample["edge_feat"].shape[2]), dtype=np.int64
            )
            shortest_path = np.empty((b, length, length), dtype=np.int64)
            degree = np.empty((b, length), dtype=np.int64)
            pair_type = np.empty((b, length, length, 2), dtype=np.int64)
            attn_bias = np.empty((b, length + 1, length + 1), dtype=np.float32)
            src_coord = np.empty((b, length, 3), dtype=np.float32)

            for k, (_r, lid, p_i) in enumerate(chunk):
                t = templates[lid]
                src_tokens[k] = t["src_tokens"]
                atom_feat[k] = t["atom_feat"]
                atom_mask[k] = t["atom_mask"]
                edge_feat[k] = t["edge_feat"]
                shortest_path[k] = t["shortest_path"]
                degree[k] = t["degree"]
                pair_type[k] = t["pair_type"]
                attn_bias[k] = t["attn_bias"]
                src_coord[k] = coords_by_lig[lid][p_i]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                cls_r, mean_r = _forward_cls_and_mean(
                    model,
                    torch.from_numpy(src_tokens).to(dev, non_blocking=True),
                    torch.from_numpy(atom_feat).to(dev, non_blocking=True),
                    torch.from_numpy(atom_mask).to(dev, non_blocking=True),
                    torch.from_numpy(edge_feat).to(dev, non_blocking=True),
                    torch.from_numpy(shortest_path).to(dev, non_blocking=True),
                    torch.from_numpy(degree).to(dev, non_blocking=True),
                    torch.from_numpy(pair_type).to(dev, non_blocking=True),
                    torch.from_numpy(attn_bias).to(dev, non_blocking=True),
                    torch.from_numpy(src_coord).to(dev, non_blocking=True),
                )
            out_cls[rows] = cls_r.to(torch.float16).cpu().numpy()
            out_mean[rows] = mean_r.to(torch.float16).cpu().numpy()
            done += b
            if done >= next_log or done == n_total:
                el = time.monotonic() - t0
                rate = done / max(el, 1e-6)
                eta_m = (n_total - done) / max(rate, 1e-6) / 60.0
                print(
                    f"  [Uni-Mol2 {label:15s}] {done:7,d}/{n_total:,d} "
                    f"({rate:5.1f} poses/s, {el / 60:.1f}m elapsed, ETA {eta_m:.1f}m)",
                    flush=True,
                )
                next_log += max(25_000, n_total // 8)

    if not (np.isfinite(out_cls).all() and np.isfinite(out_mean).all()):
        raise RuntimeError(f"Non-finite Uni-Mol2 embeddings detected for {label}")
    return flat_lig_ids, np.asarray(flat_pose_idxs, dtype=np.uint8), out_cls, out_mean


def _fixed_f16_array(mat: np.ndarray) -> pa.FixedSizeListArray:
    mat_c = np.ascontiguousarray(mat, dtype=np.float16)
    return pa.FixedSizeListArray.from_arrays(
        pa.array(mat_c.reshape(-1), type=pa.float16()), mat_c.shape[1]
    )


def _has_cls_and_mean(path: Path) -> bool:
    names = set(pq.read_schema(path).names)
    return {"cls", "atom_mean"}.issubset(names)


def extract_unimol2_etkdgv3(out_path: Path | None = None, force: bool = False) -> Path:
    """Encode all 96,668 ETKDGv3 conformers -> features/unimol2/etkdgv3.parquet (cls + atom_mean)."""
    dst = out_path or (FEATURES_DIR / "unimol2" / "etkdgv3.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not force and dst.exists() and dst.stat().st_size > 1_000_000:
        expected_rows = json.loads((CONFORMERS_DIR / "_manifest.json").read_text())[
            "total_conformers"
        ]
        pf = pq.ParquetFile(dst)
        if pf.metadata.num_rows == expected_rows and _has_cls_and_mean(dst):
            print(f"Reusing verified unimol2/etkdgv3 ({expected_rows:,d} rows) -> {dst}", flush=True)
            return dst
    t0 = time.monotonic()

    templates = get_2d_templates()
    lig_ids_ordered = sorted(lid for _, lid, _ in load_all_ligands())

    coords_by_lig: dict[str, np.ndarray] = {}
    for lid in lig_ids_ordered:
        crds = _parse_v2000_heavy_coords(CONFORMERS_DIR / f"{lid}.sdf")
        if crds.shape[1] != len(templates[lid]["src_tokens"]):
            raise ValueError(
                f"ETKDGv3 heavy-atom count mismatch for {lid}: "
                f"{crds.shape[1]} vs {len(templates[lid]['src_tokens'])}"
            )
        crds -= crds.mean(axis=1, keepdims=True)
        coords_by_lig[lid] = crds.astype(np.float32)

    model = get_unimol2_model()
    flat_lids, flat_cidxs, cls_emb, mean_emb = _encode_templates_with_coords(
        model, templates, lig_ids_ordered, coords_by_lig, label="etkdgv3"
    )
    table = pa.table(
        {
            "ligand_id": pa.array(flat_lids, type=pa.string()),
            "conf_idx": pa.array(flat_cidxs, type=pa.uint8()),
            "cls": _fixed_f16_array(cls_emb),
            "atom_mean": _fixed_f16_array(mean_emb),
        }
    )
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=["ligand_id"])
    os.replace(tmp, dst)
    el = time.monotonic() - t0
    print(
        f"[DONE unimol2/etkdgv3] {table.num_rows:,d} rows ({dst.stat().st_size / 1e6:.1f} MB) "
        f"in {el / 60:.1f}m -> {dst}",
        flush=True,
    )
    return dst


def extract_unimol2_gnina_pocket(
    pocket_id: str,
    parse_workers: int = 8,
    force: bool = False,
) -> Path:
    """Encode all GNINA poses of one pocket -> features/unimol2/_pockets/{pocket_id}.parquet."""
    out_dir = FEATURES_DIR / "unimol2" / "_pockets"
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{pocket_id}.parquet"
    if not force and dst.exists() and dst.stat().st_size > 1000 and _has_cls_and_mean(dst):
        print(f"Reusing cached Uni-Mol2 pocket -> {dst}", flush=True)
        return dst

    t0 = time.monotonic()
    pdb_id = json.loads((RECEPTORS_DIR / pocket_id / "box.json").read_text())["pdb_id"]
    templates = get_2d_templates()
    lig_ids_ordered = sorted(lid for _, lid, _ in load_all_ligands())

    tasks = [
        (
            str(GNINA_POSES_DIR / pocket_id / f"{lid}.sdf"),
            templates[lid]["smi"],
            len(templates[lid]["src_tokens"]),
        )
        for lid in lig_ids_ordered
    ]
    coords_by_lig: dict[str, np.ndarray] = {}
    tier_counts: dict[str, int] = {}
    with ProcessPoolExecutor(
        max_workers=min(parse_workers, os.cpu_count() or 1),
        mp_context=multiprocessing.get_context("spawn"),
    ) as ex:
        for lid, crds, tier in ex.map(_parse_and_align_gnina_ligand, tasks, chunksize=32):
            coords_by_lig[lid] = crds
            tier_counts[tier] = tier_counts.get(tier, 0) + 1

    print(
        f"[Uni-Mol2 {pocket_id:15s}] Aligned {len(coords_by_lig)} ligands in "
        f"{time.monotonic() - t0:.1f}s | tiers={tier_counts}",
        flush=True,
    )
    if tier_counts.get("failed", 0) > 0:
        raise RuntimeError(
            f"Uni-Mol2 alignment failed for {tier_counts['failed']} ligands in {pocket_id}"
        )

    model = get_unimol2_model()
    flat_lids, flat_pidxs, cls_emb, mean_emb = _encode_templates_with_coords(
        model, templates, lig_ids_ordered, coords_by_lig, label=pocket_id
    )
    n_tot = len(flat_lids)
    tmp = dst.with_name(f".{dst.name}.tmp")
    schema = pa.schema(
        [
            ("pdb_id", pa.string()),
            ("pocket_id", pa.string()),
            ("ligand_id", pa.string()),
            ("pose_idx", pa.uint8()),
            ("cls", pa.list_(pa.float16(), cls_emb.shape[1])),
            ("atom_mean", pa.list_(pa.float16(), mean_emb.shape[1])),
        ]
    )
    chunk_sz = 65536
    with pq.ParquetWriter(
        tmp,
        schema,
        compression="zstd",
        use_dictionary=["pdb_id", "pocket_id", "ligand_id"],
    ) as writer:
        for s in range(0, n_tot, chunk_sz):
            e = min(s + chunk_sz, n_tot)
            m = e - s
            writer.write_table(
                pa.table(
                    {
                        "pdb_id": pa.array([pdb_id] * m, type=pa.string()),
                        "pocket_id": pa.array([pocket_id] * m, type=pa.string()),
                        "ligand_id": pa.array(flat_lids[s:e], type=pa.string()),
                        "pose_idx": pa.array(flat_pidxs[s:e], type=pa.uint8()),
                        "cls": _fixed_f16_array(cls_emb[s:e]),
                        "atom_mean": _fixed_f16_array(mean_emb[s:e]),
                    },
                    schema=schema,
                )
            )
    os.replace(tmp, dst)
    el = time.monotonic() - t0
    print(
        f"[DONE Uni-Mol2 {pocket_id:15s}] {n_tot:,d} poses ({dst.stat().st_size / 1e6:.1f} MB) "
        f"in {el / 60:.1f}m -> {dst}",
        flush=True,
    )
    return dst


def extract_unimol2_gnina_all(
    pocket_ids: list[str] | None = None,
    out_path: Path | None = None,
    parse_workers: int = 8,
    force: bool = False,
) -> Path:
    """Encode all 15 GNINA pockets with Uni-Mol2 1.1B (resumable per pocket) -> unimol2/gnina.parquet."""
    targets = pocket_ids or PRIORITY_PROTEINS
    try:
        pocket_paths = [
            extract_unimol2_gnina_pocket(pid, parse_workers=parse_workers, force=force)
            for pid in targets
        ]
    finally:
        release_unimol2_model()

    dst = out_path or (FEATURES_DIR / "unimol2" / "gnina.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tmp = dst.with_name(f".{dst.name}.tmp")

    total_rows = 0
    schema = pq.read_schema(pocket_paths[0])
    with pq.ParquetWriter(
        tmp,
        schema,
        compression="zstd",
        use_dictionary=["pdb_id", "pocket_id", "ligand_id"],
    ) as writer:
        for p in pocket_paths:
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg)
                writer.write_table(tbl)
                total_rows += tbl.num_rows

    os.replace(tmp, dst)
    shutil.rmtree(FEATURES_DIR / "unimol2" / "_pockets", ignore_errors=True)
    print(
        f"[DONE unimol2/gnina] {total_rows:,d} rows ({dst.stat().st_size / 1e9:.2f} GB) "
        f"in {time.monotonic() - t0:.1f}s -> {dst}",
        flush=True,
    )
    return dst


@task(executor="gpu")
def _write_unimol2_etkdgv3(conformers_manifest: File, force: bool = False) -> File:
    _ = conformers_manifest
    return File(str(extract_unimol2_etkdgv3(force=force)))


@task(executor="gpu")
def _write_unimol2_gnina(
    pose_manifests: list[File],
    after_etkdgv3: File | None = None,
    parse_workers: int = 8,
    force: bool = False,
) -> File:
    _ = (pose_manifests, after_etkdgv3)
    return File(str(extract_unimol2_gnina_all(parse_workers=parse_workers, force=force)))


@task()
def save_unimol2_etkdgv3(force: bool = False) -> File:
    """Encode all 96,668 ETKDGv3 conformers (cls + atom_mean) -> features/unimol2/etkdgv3.parquet."""
    return _write_unimol2_etkdgv3(
        conformers_manifest=File(str(CONFORMERS_DIR / "_manifest.json")),
        force=force,
    )


@task()
def save_unimol2_gnina(parse_workers: int = 8, force: bool = False) -> File:
    """Encode all 3.88M GNINA poses (cls + atom_mean) -> features/unimol2/gnina.parquet."""
    pose_mfs = [File(str(GNINA_POSES_DIR / pid / "_manifest.json")) for pid in PRIORITY_PROTEINS]
    return _write_unimol2_gnina(pose_manifests=pose_mfs, parse_workers=parse_workers, force=force)


@task()
def build_unimol2_features(parse_workers: int = 8, force: bool = False) -> dict[str, File]:
    """Build both Uni-Mol2 1.1B (cls + atom_mean) tables sequentially on GPU."""
    etkdg = save_unimol2_etkdgv3(force=force)
    pose_mfs = [File(str(GNINA_POSES_DIR / pid / "_manifest.json")) for pid in PRIORITY_PROTEINS]
    gnina = _write_unimol2_gnina(
        pose_manifests=pose_mfs, after_etkdgv3=etkdg, parse_workers=parse_workers, force=force
    )
    return {"unimol2/etkdgv3": etkdg, "unimol2/gnina": gnina}
