"""Encode GNINA-docked 3D ligand poses with DrugCLIP 3D and Uni-Mol2 1.1B (bf16, zero-padding)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

_EXP_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("2026-12-16-protein-similarity-sand-drugclip", "2026-12-17-unimol2-1b"):
    _p = str(_EXP_ROOT / _sub)
    if _p not in sys.path:
        sys.path.append(_p)

from drugclip_encoder import (
    MOL_DICT,
    MOL_VOCAB,
    UNK_IDX,
    _build_graph_inputs,
    _collate_graphs,
    load_drugclip_model,
)
from unimol2_encoder import (
    EMBEDDING_CACHE_PATH,
    encode_features_unimol2,
    load_or_build_conformers,
    load_unimol2_1b,
)

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SMILES_COL

RDLogger.DisableLog("rdApp.*")

DOCK_ROOT = PROCESSED_DATA_DIR / "gnina"
TOP1_COORDS_IN = DOCK_ROOT / "gnina_top1_poses.npz"
DRUGCLIP_VAC_CACHE = PROCESSED_DATA_DIR / "drugclip_similarity_fp.npz"
DRUGCLIP_DOCKED_OUT = DOCK_ROOT / "drugclip_docked_fp.npz"
UNIMOL2_DOCKED_OUT = DOCK_ROOT / "unimol2_docked_emb.npz"


@torch.no_grad()
def _encode_drugclip_from_coords(
    model,
    token_ids_list: list[np.ndarray],
    coords_list: list[np.ndarray | None],
    fallback_emb: np.ndarray,
    batch_size: int = 128,
) -> np.ndarray:
    """Encode explicit docked 3D coordinates via DrugCLIP mol encoder."""
    n = len(token_ids_list)
    graphs = []
    valid_idxs = []
    for i in range(n):
        pos = coords_list[i]
        tids = token_ids_list[i]
        if pos is None or len(pos) != len(tids) or len(tids) == 0:
            continue
        graphs.append(_build_graph_inputs(tids[:510], pos[:510].astype(np.float32), len(MOL_VOCAB)))
        valid_idxs.append(i)

    out = fallback_emb.copy().astype(np.float32)
    if not graphs:
        return out

    order = sorted(range(len(graphs)), key=lambda i: len(graphs[i][0]))
    device = next(model.parameters()).device
    for start in range(0, len(order), batch_size):
        loc = order[start : start + batch_size]
        tokens, dist, edge_type = _collate_graphs([graphs[j] for j in loc])
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            emb = model.encode_mol(
                tokens.to(device, non_blocking=True),
                dist.to(device, non_blocking=True),
                edge_type.to(device, non_blocking=True),
            )
        emb_np = emb.float().cpu().numpy()
        for off, g_idx in enumerate(loc):
            out[valid_idxs[g_idx]] = emb_np[off]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proteins", type=str, required=True)
    parser.add_argument("--unimol-batch-size", type=int, default=32)
    args = parser.parse_args()

    t0 = time.monotonic()
    proteins = [k.strip() for k in args.proteins.split(",") if k.strip()]

    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")[SMILES_COL].tolist()
    te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[SMILES_COL].tolist()
    all_smiles = tr + te
    n_train = len(tr)
    n_total = len(all_smiles)

    top1_npz = np.load(TOP1_COORDS_IN, allow_pickle=True)

    # ── 1. DrugCLIP 3D on docked poses ────────────────────────────────────────
    print("=== Stage 3A: DrugCLIP 3D encoding on GNINA-docked poses ===", flush=True)
    z_dc = np.load(DRUGCLIP_VAC_CACHE, allow_pickle=True)
    vac_dc_emb = np.vstack([z_dc["train_emb"], z_dc["test_emb"]]).astype(np.float32)
    prim_names = [str(x) for x in z_dc["primary_names"].tolist()]
    prim_pkt_emb = z_dc["primary_pkt_emb"].astype(np.float32)

    # Map protein key -> pocket embedding row in primary_names (e.g. "hERG_KCNH2__8ZYP_A1L2J")
    pkt_map: dict[str, np.ndarray] = {}
    for pname, pemb in zip(prim_names, prim_pkt_emb, strict=True):
        key = pname.split("__")[0]
        pkt_map[key] = pemb

    token_ids_list: list[np.ndarray] = []
    for smi in all_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            token_ids_list.append(np.zeros(0, dtype=np.int64))
        else:
            atoms = [a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != "H"]
            token_ids_list.append(
                np.array([MOL_DICT.get(a, UNK_IDX) for a in atoms], dtype=np.int64)
            )

    dc_model = load_drugclip_model(device="cuda")
    dc_sim_cols: list[np.ndarray] = []
    dc_delta_cols: list[np.ndarray] = []
    dc_shift_cols: list[np.ndarray] = []
    dc_emb_accum = np.zeros_like(vac_dc_emb)

    for key in proteins:
        coords_arr = top1_npz[key]
        t1 = time.monotonic()
        emb_dock = _encode_drugclip_from_coords(dc_model, token_ids_list, coords_arr, vac_dc_emb)
        dc_emb_accum += emb_dock / len(proteins)
        pkt = pkt_map[key]
        sim_dock = (emb_dock @ pkt).astype(np.float32)
        sim_vac = (vac_dc_emb @ pkt).astype(np.float32)
        cos_shift = np.sum(emb_dock * vac_dc_emb, axis=1).astype(np.float32)
        dc_sim_cols.append(sim_dock)
        dc_delta_cols.append(sim_dock - sim_vac)
        dc_shift_cols.append(1.0 - cos_shift)
        print(
            f"  [DrugCLIP {key:15s}] {time.monotonic() - t1:.1f}s | "
            f"docked sim med={np.median(sim_dock):.4f} (vac={np.median(sim_vac):.4f}) | "
            f"mean 1-cos shift={np.mean(1.0 - cos_shift):.4f}",
            flush=True,
        )

    # Normalize pose-averaged DrugCLIP embedding
    dc_norms = np.linalg.norm(dc_emb_accum, axis=1, keepdims=True)
    dc_emb_avg = (dc_emb_accum / np.clip(dc_norms, 1e-12, None)).astype(np.float32)
    # Score pose-averaged DrugCLIP embedding against ALL 15 pockets too
    dc_all15_sim = (dc_emb_avg @ prim_pkt_emb.T).astype(np.float32)
    dc_sim_mat = np.column_stack([*dc_sim_cols, *dc_delta_cols, *dc_shift_cols, dc_all15_sim]).astype(
        np.float32
    )
    dc_sim_names = (
        [f"dclip_docked_sim_{k}" for k in proteins]
        + [f"dclip_docked_delta_{k}" for k in proteins]
        + [f"dclip_docked_shift_{k}" for k in proteins]
        + [f"dclip_docked_avg15_{p.replace('-', '_')}" for p in prim_names]
    )

    np.savez_compressed(
        DRUGCLIP_DOCKED_OUT,
        train_sim=dc_sim_mat[:n_train],
        test_sim=dc_sim_mat[n_train:],
        train_emb=dc_emb_avg[:n_train],
        test_emb=dc_emb_avg[n_train:],
        sim_names=np.array(dc_sim_names),
        proteins=np.array(proteins),
    )
    del dc_model
    torch.cuda.empty_cache()
    print(f"Saved docked DrugCLIP -> {DRUGCLIP_DOCKED_OUT} ({DRUGCLIP_DOCKED_OUT.stat().st_size / 1e6:.1f} MB)", flush=True)

    # ── 2. Uni-Mol2 1.1B (bf16, zero-padding) on docked poses ────────────────
    print("\n=== Stage 3B: Uni-Mol2 1.1B encoding on GNINA-docked poses ===", flush=True)
    base_feats = load_or_build_conformers(all_smiles)
    z_u = np.load(EMBEDDING_CACHE_PATH)
    vac_cls = np.vstack([z_u["train_cls"], z_u["test_cls"]]).astype(np.float32)
    vac_mean = np.vstack([z_u["train_mean"], z_u["test_mean"]]).astype(np.float32)
    vac_cls_n = vac_cls / np.clip(np.linalg.norm(vac_cls, axis=1, keepdims=True), 1e-8, None)
    vac_mean_n = vac_mean / np.clip(np.linalg.norm(vac_mean, axis=1, keepdims=True), 1e-8, None)

    u_model = load_unimol2_1b(device="cuda", dtype=torch.bfloat16)
    cls_sum = np.zeros_like(vac_cls)
    mean_sum = np.zeros_like(vac_mean)
    mean_sq_sum = np.zeros_like(vac_mean)
    shift_cols: list[np.ndarray] = []
    shift_names: list[str] = []

    for key in proteins:
        coords_arr = top1_npz[key]
        t1 = time.monotonic()
        dock_feats = []
        n_replaced = 0
        for i, bf in enumerate(base_feats):
            pos = coords_arr[i]
            if pos is not None and len(pos) == len(bf["src_tokens"]):
                f_new = dict(bf)
                f_new["src_coord"] = pos.astype(np.float32)
                dock_feats.append(f_new)
                n_replaced += 1
            else:
                dock_feats.append(bf)

        c_dock, m_dock = encode_features_unimol2(u_model, dock_feats, batch_size=args.unimol_batch_size)
        cls_sum += c_dock / len(proteins)
        mean_sum += m_dock / len(proteins)
        mean_sq_sum += (m_dock**2) / len(proteins)

        c_n = c_dock / np.clip(np.linalg.norm(c_dock, axis=1, keepdims=True), 1e-8, None)
        m_n = m_dock / np.clip(np.linalg.norm(m_dock, axis=1, keepdims=True), 1e-8, None)
        cls_cos_shift = (1.0 - np.sum(c_n * vac_cls_n, axis=1)).astype(np.float32)
        mean_cos_shift = (1.0 - np.sum(m_n * vac_mean_n, axis=1)).astype(np.float32)
        mean_l2_shift = np.linalg.norm(m_dock - vac_mean, axis=1).astype(np.float32)

        shift_cols.extend([mean_cos_shift, cls_cos_shift, mean_l2_shift])
        shift_names.extend(
            [f"u2_dock_mean_shift_{key}", f"u2_dock_cls_shift_{key}", f"u2_dock_l2_{key}"]
        )
        print(
            f"  [Uni-Mol2 1.1B {key:15s}] {n_replaced}/{n_total} docked poses in {time.monotonic() - t1:.1f}s | "
            f"mean 1-cos shift={mean_cos_shift.mean():.5f} | L2={mean_l2_shift.mean():.1f}",
            flush=True,
        )

    # Cross-receptor conformational flexibility in Uni-Mol2 latent space
    pose_flex = np.sqrt(np.maximum(mean_sq_sum - mean_sum**2, 0.0)).mean(axis=1).astype(np.float32)
    shift_cols.append(pose_flex)
    shift_names.append("u2_dock_pose_flexibility")
    shift_mat = np.column_stack(shift_cols).astype(np.float32)

    np.savez_compressed(
        UNIMOL2_DOCKED_OUT,
        train_cls=cls_sum[:n_train].astype(np.float32),
        test_cls=cls_sum[n_train:].astype(np.float32),
        train_mean=mean_sum[:n_train].astype(np.float32),
        test_mean=mean_sum[n_train:].astype(np.float32),
        train_shifts=shift_mat[:n_train],
        test_shifts=shift_mat[n_train:],
        shift_names=np.array(shift_names),
        proteins=np.array(proteins),
    )
    del u_model
    torch.cuda.empty_cache()
    print(
        f"Saved docked Uni-Mol2 1.1B -> {UNIMOL2_DOCKED_OUT} "
        f"({UNIMOL2_DOCKED_OUT.stat().st_size / 1e6:.1f} MB) | total Stage 3: {time.monotonic() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
