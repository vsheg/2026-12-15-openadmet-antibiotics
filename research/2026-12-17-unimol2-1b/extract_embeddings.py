"""Precompute and cache Uni-Mol2 1.1B conformers and frozen 1536d representations for all 9,298 molecules."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
from unimol2_encoder import (
    CONFORMER_CACHE_PATH,
    EMBEDDING_CACHE_PATH,
    encode_features_unimol2,
    load_or_build_conformers,
    load_unimol2_1b,
)

from src.config import RAW_DATA_DIR, SMILES_COL


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conformers-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-workers", type=int, default=12)
    args = parser.parse_args()

    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")[SMILES_COL].tolist()
    te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[SMILES_COL].tolist()
    all_smiles = tr + te
    n_train = len(tr)

    t0 = time.time()
    feats = load_or_build_conformers(all_smiles, n_workers=args.n_workers)
    n_3d = sum(not np.all(f["src_coord"][:, 2] == 0.0) for f in feats)
    print(
        f"Conformers ready ({len(feats)} mols, 3D={n_3d}/{len(feats)} "
        f"[{100 * n_3d / len(feats):.2f}%]) in {time.time() - t0:.1f}s -> {CONFORMER_CACHE_PATH}",
        flush=True,
    )
    if args.conformers_only:
        return

    t1 = time.time()
    model = load_unimol2_1b(device="cuda", dtype=torch.bfloat16)
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"Loaded Uni-Mol2 1.1B (bf16) in {time.time() - t1:.1f}s | VRAM={vram_gb:.2f} GB", flush=True)

    # Smoke determinism / numerical sanity check on first 8 molecules
    c_a, m_a = encode_features_unimol2(model, feats[:8], batch_size=4)
    c_b, m_b = encode_features_unimol2(model, feats[:8], batch_size=8)
    diff_cls = float(np.max(np.abs(c_a - c_b)))
    diff_mean = float(np.max(np.abs(m_a - m_b)))
    assert np.isfinite(c_a).all() and np.isfinite(m_a).all(), "Non-finite Uni-Mol2 1.1B output!"
    print(
        f"Sanity check OK | bs=4 vs bs=8 max_abs_diff: cls={diff_cls:.4e}, atom_mean={diff_mean:.4e}",
        flush=True,
    )

    t2 = time.time()
    cls_all, mean_all = encode_features_unimol2(model, feats, batch_size=args.batch_size)
    dt = time.time() - t2
    assert np.isfinite(cls_all).all() and np.isfinite(mean_all).all()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"Encoded {len(feats)} mols in {dt:.1f}s ({len(feats) / dt:.1f} mol/s) | "
        f"peak VRAM={peak_gb:.2f} GB | cls={cls_all.shape}, mean={mean_all.shape}",
        flush=True,
    )

    EMBEDDING_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        EMBEDDING_CACHE_PATH,
        train_cls=cls_all[:n_train].astype(np.float32),
        test_cls=cls_all[n_train:].astype(np.float32),
        train_mean=mean_all[:n_train].astype(np.float32),
        test_mean=mean_all[n_train:].astype(np.float32),
    )
    print(f"Saved -> {EMBEDDING_CACHE_PATH} ({EMBEDDING_CACHE_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
