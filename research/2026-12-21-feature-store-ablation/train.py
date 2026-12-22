"""Fixed TabM (tabm-mini, k=32) 30-block feature ablation on 7-fold pure-novel Butina splits."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups
from features import (
    ALL_BLOCKS,
    ALL_REG_TARGETS,
    COUNT_BLOCKS,
    TRACK1_TARGETS,
    load_feature_blocks,
    load_targets,
)
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import QuantileTransformer

from src.splits import load_butina_splits

EXP_DIR = Path(__file__).resolve().parent


def _rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m], y_pred[m]
    denom = float(np.mean(np.abs(yt - np.median(yt))))
    return float(np.mean(np.abs(yp - yt)) / max(denom, 1e-12))


def _tier_from_cutpoints(pred: np.ndarray, t1: float, t2: float) -> np.ndarray:
    return np.digitize(pred, [t1, t2]).astype(np.int64)


def _prior_matched_cutpoints(tr_pred: np.ndarray, tr_tier: np.ndarray) -> tuple[float, float]:
    m = np.isfinite(tr_tier) & np.isfinite(tr_pred)
    p0 = float(np.mean(tr_tier[m] == 0))
    p01 = float(np.mean(tr_tier[m] <= 1))
    t1, t2 = np.quantile(tr_pred[m], [p0, p01])
    return float(t1), float(t2)


def _preprocess_fold(
    x_raw: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, name: str
) -> tuple[np.ndarray, np.ndarray]:
    x_tr = np.array(x_raw[tr_idx], dtype=np.float32, copy=True)
    x_va = np.array(x_raw[va_idx], dtype=np.float32, copy=True)
    if name == "rdkit_2d":
        med = np.nanmedian(x_tr.astype(np.float64), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        x_tr64 = np.where(np.isfinite(x_tr), x_tr.astype(np.float64), med)
        x_va64 = np.where(np.isfinite(x_va), x_va.astype(np.float64), med)
        keep = np.ptp(x_tr64, axis=0) > 1e-12
        qt = QuantileTransformer(
            n_quantiles=min(512, len(x_tr64)), output_distribution="normal", random_state=42
        )
        return (
            np.clip(qt.fit_transform(x_tr64[:, keep]), -5.0, 5.0).astype(np.float32),
            np.clip(qt.transform(x_va64[:, keep]), -5.0, 5.0).astype(np.float32),
        )
    if name in COUNT_BLOCKS:
        return np.log1p(np.maximum(x_tr, 0.0)), np.log1p(np.maximum(x_va, 0.0))
    return np.nan_to_num(x_tr, nan=0.0), np.nan_to_num(x_va, nan=0.0)


def _fit_tabm(
    x_tr_np: np.ndarray,
    x_va_np: np.ndarray,
    lo_tr: np.ndarray,
    hi_tr: np.ndarray,
    w_tr: np.ndarray,
    scale_t: np.ndarray,
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 2e-3,
    wd: float = 3e-4,
    k_heads: int = 32,
    d_block: int = 512,
    n_blocks: int = 3,
    dropout: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train fixed TabM (tabm-mini, k=32) with unified interval-censored C2 L1 loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_tr, d_in = x_tr_np.shape
    n_t = lo_tr.shape[1]

    med_np = np.zeros(n_t, dtype=np.float32)
    for j in range(n_t):
        m_eq = (w_tr[:, j] == 1.0) & np.isfinite(lo_tr[:, j])
        med_np[j] = float(np.median(lo_tr[m_eq, j])) if m_eq.any() else 0.0
    med_t = torch.from_numpy(med_np).to(dev)
    sc_t = torch.from_numpy(np.maximum(scale_t, 1e-6).astype(np.float32)).to(dev)

    x_tr = torch.from_numpy(x_tr_np).to(dev)
    x_va = torch.from_numpy(x_va_np).to(dev)
    lo = torch.from_numpy(lo_tr).to(dev)
    hi = torch.from_numpy(hi_tr).to(dev)
    wt = torch.from_numpy(w_tr).to(dev)
    has_lo = torch.isfinite(lo)
    has_hi = torch.isfinite(hi)
    lo_z = torch.where(has_lo, (lo - med_t) / sc_t, torch.zeros_like(lo))
    hi_z = torch.where(has_hi, (hi - med_t) / sc_t, torch.zeros_like(hi))

    model = TabMModel(
        n_num_features=d_in,
        cat_cardinalities=[],
        n_classes=n_t,
        backbone={"type": "MLP", "n_blocks": n_blocks, "d_block": d_block, "dropout": dropout},
        bins=None,
        num_embeddings=None,
        arch_type="tabm-mini",
        k=k_heads,
        share_training_batches=True,
    ).to(dev)

    opt = torch.optim.AdamW(make_parameter_groups(model), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=dev)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            pred_z = model(x_tr[idx], None)  # (B, K, T)
            lz = lo_z[idx].unsqueeze(1)
            hz = hi_z[idx].unsqueeze(1)
            hl = has_lo[idx].unsqueeze(1)
            hh = has_hi[idx].unsqueeze(1)
            wb = wt[idx].unsqueeze(1)
            err = torch.where(hl, F.relu(lz - pred_z), torch.zeros_like(pred_z)) + torch.where(
                hh, F.relu(pred_z - hz), torch.zeros_like(pred_z)
            )
            obs = (wb > 0).sum(dim=0).clamp(min=1).float()
            loss = ((wb * err).sum(dim=0) / obs).mean(dim=0).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        tr_chunks = [model(x_tr[i : i + 512], None).mean(dim=1) for i in range(0, n_tr, 512)]
        va_chunks = [model(x_va[i : i + 512], None).mean(dim=1) for i in range(0, len(x_va), 512)]
        tr_pred = (torch.cat(tr_chunks, dim=0) * sc_t + med_t).cpu().numpy()
        va_pred = (torch.cat(va_chunks, dim=0) * sc_t + med_t).cpu().numpy()
    del model, x_tr, x_va
    return tr_pred, va_pred


def evaluate_block(
    name: str,
    x_raw: np.ndarray,
    targets: dict,
    splits: dict,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    d_block: int,
    dropout: float,
) -> tuple[dict, np.ndarray]:
    t0 = time.monotonic()
    n = len(targets["ligand_ids"])
    n_folds = splits["meta"]["n_folds"]
    novel_idx = np.array(splits["novel_idx"], dtype=np.int64)
    oof = np.full((n, len(ALL_REG_TARGETS)), np.nan, dtype=np.float32)
    oof_tier_pm = np.full(n, -1, dtype=np.int64)
    fold_maraes = []

    for k in range(n_folds):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        x_tr, x_va = _preprocess_fold(x_raw, tr_idx, va_idx, name)

        y_ev_tr = targets["y_eval"][tr_idx]
        scale_t = np.array(
            [
                float(np.nanmean(np.abs(y_ev_tr[:, j] - np.nanmedian(y_ev_tr[:, j]))))
                for j in range(len(ALL_REG_TARGETS))
            ],
            dtype=np.float32,
        )
        tr_pred, va_pred = _fit_tabm(
            x_tr,
            x_va,
            targets["L"][tr_idx],
            targets["U"][tr_idx],
            targets["W"][tr_idx],
            scale_t,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            wd=wd,
            d_block=d_block,
            dropout=dropout,
            seed=42 + k,
        )
        oof[va_idx] = va_pred
        t1, t2 = _prior_matched_cutpoints(tr_pred[:, 4], targets["herg_tier"][tr_idx])
        oof_tier_pm[va_idx] = _tier_from_cutpoints(va_pred[:, 4], t1, t2)
        fold_maraes.append(
            float(np.mean([_rae(targets["y_eval"][va_idx, j], va_pred[:, j]) for j in range(4)]))
        )

    raes = {
        col: _rae(targets["y_eval"][novel_idx, j], oof[novel_idx, j])
        for j, col in enumerate(ALL_REG_TARGETS)
    }
    ma_rae = float(np.mean([raes[c] for c in TRACK1_TARGETS]))
    m_h = np.isfinite(targets["herg_tier"][novel_idx])
    yt_h = targets["herg_tier"][novel_idx][m_h].astype(np.int64)
    mcc_3070 = float(matthews_corrcoef(yt_h, _tier_from_cutpoints(oof[novel_idx, 4][m_h], 30.0, 70.0)))
    mcc_pm = float(matthews_corrcoef(yt_h, oof_tier_pm[novel_idx][m_h]))
    dt = time.monotonic() - t0
    row = {
        "block": name,
        "dim": int(x_raw.shape[1]),
        "MA_RAE": ma_rae,
        "fold_mean": float(np.mean(fold_maraes)),
        "fold_sd": float(np.std(fold_maraes)),
        **raes,
        "hERG_MCC_3070": mcc_3070,
        "hERG_MCC_pm": mcc_pm,
        "sec": round(dt, 1),
    }
    print(
        f"  {name:28s} (d={row['dim']:4d}) | MA-RAE={ma_rae:.4f} (±{row['fold_sd']:.4f}) | "
        f"HLM={raes['HLM_CLint']:.4f} MDCK={raes['MDCK-MDR1_Papp']:.4f} "
        f"PPB={raes['PPB_fu']:.4f} RPTEC={raes['RPTEC_Cytotoxicity']:.4f} "
        f"hERG={raes['hERG_Inhibition']:.4f} | MCC={mcc_3070:.4f}/{mcc_pm:.4f} ({dt:.1f}s)",
        flush=True,
    )
    return row, oof[novel_idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=str, default="", help="Comma-separated block subset (default: all 30)")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=3e-4)
    ap.add_argument("--d-block", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.2)
    args = ap.parse_args()

    blocks = [b.strip() for b in args.blocks.split(",") if b.strip()] if args.blocks else ALL_BLOCKS
    targets = load_targets()
    splits = load_butina_splits()
    print(
        f"TabM (tabm-mini k=32) 7-fold pure-novel Butina | epochs={args.epochs} bs={args.batch_size} "
        f"lr={args.lr} wd={args.wd} d={args.d_block} drop={args.dropout} | blocks={len(blocks)}",
        flush=True,
    )

    t_load = time.monotonic()
    feat_map = load_feature_blocks(blocks, targets["ligand_ids"], targets["id_to_row"])
    print(f"Loaded {len(feat_map)} feature blocks in {time.monotonic() - t_load:.1f}s\n", flush=True)

    rows = []
    oof_dict: dict[str, np.ndarray] = {}
    for name in blocks:
        row, oof_nov = evaluate_block(
            name,
            feat_map[name],
            targets,
            splits,
            args.epochs,
            args.batch_size,
            args.lr,
            args.wd,
            args.d_block,
            args.dropout,
        )
        rows.append(row)
        oof_dict[name] = oof_nov
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows).sort_values("MA_RAE")
    print("\n=== Ranked Feature Blocks (TabM k=32, 7-Fold Pure-Novel Butina, MA-RAE ↓) ===")
    cols = [
        "block",
        "dim",
        "MA_RAE",
        "HLM_CLint",
        "MDCK-MDR1_Papp",
        "PPB_fu",
        "RPTEC_Cytotoxicity",
        "hERG_Inhibition",
        "hERG_MCC_3070",
        "hERG_MCC_pm",
    ]
    print(df[cols].round(4).to_string(index=False))

    if not args.blocks:
        df.to_csv(EXP_DIR / "metrics.csv", index=False)
        np.savez_compressed(EXP_DIR / "oof_novel.npz", **oof_dict)
        print(f"\nSaved {EXP_DIR / 'metrics.csv'} & {EXP_DIR / 'oof_novel.npz'}")


if __name__ == "__main__":
    main()
