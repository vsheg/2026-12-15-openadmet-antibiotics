"""End-to-end 5-fold Murcko scaffold CV LoRA + bf16 fine-tuning of Uni-Mol2 1.1B."""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef
from torch import nn
from unimol2_encoder import (
    apply_lora_to_unimol2,
    collate_unimol2_batch,
    enable_gradient_checkpointing,
    forward_unimol2_repr,
    load_or_build_conformers,
    load_unimol2_1b,
)

from src.config import (
    ID_COL,
    LOG10_TARGETS,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.metrics import derive_herg_tier, evaluate_oof, print_metrics_summary
from src.splits import load_splits

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent


class UniMol2MultitaskLoRA(nn.Module):
    def __init__(self, backbone: nn.Module, hidden: int = 512, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = backbone
        d = backbone.args.encoder_embed_dim * 2  # cls + atom_mean = 3072
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(dropout),
            nn.Linear(d, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.reg_out = nn.Linear(hidden, len(REGRESSION_TARGETS))
        self.cls_out = nn.Linear(hidden, 3)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        cls_r, mean_r = forward_unimol2_repr(self.backbone, batch)
        h = self.head(torch.cat([cls_r, mean_r], dim=-1).float())
        return self.reg_out(h), self.cls_out(h)


def _rae(yt: np.ndarray, yp: np.ndarray) -> float:
    return float(np.abs(yt - yp).sum() / np.abs(yt - yt.mean()).sum())


def _ma_rae(yt: np.ndarray, yp: np.ndarray) -> float:
    vals = []
    for j, c in enumerate(REGRESSION_TARGETS):
        if c not in SUBMISSION_REGRESSION_TARGETS:
            continue
        m = ~np.isnan(yt[:, j])
        vals.append(_rae(yt[m, j], yp[m, j]))
    return float(np.mean(vals))


@torch.no_grad()
def predict_indices(
    net: UniMol2MultitaskLoRA,
    feats: list[dict],
    indices: np.ndarray,
    batch_size: int,
    med: np.ndarray,
    mad: np.ndarray,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    sub = [feats[int(i)] for i in indices]
    reg_out = np.zeros((len(sub), len(REGRESSION_TARGETS)), dtype=np.float32)
    cls_prob = np.zeros((len(sub), 3), dtype=np.float32)

    by_len: dict[int, list[int]] = {}
    for loc_i, f in enumerate(sub):
        by_len.setdefault(len(f["src_tokens"]), []).append(loc_i)

    for length in sorted(by_len):
        group = by_len[length]
        for start in range(0, len(group), batch_size):
            loc = group[start : start + batch_size]
            batch = collate_unimol2_batch(net.backbone, [sub[i] for i in loc], device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r, c = net(batch)
            reg_out[loc] = r.float().cpu().numpy() * mad + med
            cls_prob[loc] = F.softmax(c.float(), dim=-1).cpu().numpy()
    return reg_out, cls_prob


def nested_herg_thresholds(
    herg_oof: np.ndarray,
    herg_test: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    n = len(y_tier)
    oof_tier = np.zeros(n, dtype=int)
    t1s, t2s = [], []
    grid1 = np.linspace(22.0, 48.0, 27)
    grid2 = np.linspace(46.0, 74.0, 29)
    for sp in splits:
        te_idx = np.asarray(sp["test"])
        in_idx = np.setdiff1d(np.arange(n), te_idx)
        m = ~np.isnan(y_tier[in_idx])
        yv = y_tier[in_idx[m]].astype(int)
        pv = herg_oof[in_idx[m]]
        best_mcc, best_pair = -1.0, (30.0, 70.0)
        for t1 in grid1:
            for t2 in grid2:
                if t2 <= t1 + 4.0:
                    continue
                mcc = matthews_corrcoef(yv, derive_herg_tier(pv, t1, t2))
                if mcc > best_mcc:
                    best_mcc, best_pair = mcc, (float(t1), float(t2))
        t1s.append(best_pair[0])
        t2s.append(best_pair[1])
        oof_tier[te_idx] = derive_herg_tier(herg_oof[te_idx], *best_pair)
    mean_t = (float(np.mean(t1s)), float(np.mean(t2s)))
    return oof_tier, derive_herg_tier(herg_test, *mean_t), mean_t


def train_fold(
    fold: int,
    sp: dict[str, list[int]],
    feats_tr: list[dict],
    feats_te: list[dict],
    y_reg: np.ndarray,
    y_tier: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    t0 = time.time()
    device = "cuda"
    torch.manual_seed(42 + fold)
    np.random.seed(42 + fold)

    backbone = load_unimol2_1b(device=device, dtype=torch.bfloat16)
    n_wrapped = apply_lora_to_unimol2(
        backbone,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=0.05,
        start_layer=args.start_layer,
        target_ffn=args.target_ffn,
    )
    enable_gradient_checkpointing(backbone, start_layer=args.start_layer)
    net = UniMol2MultitaskLoRA(backbone, hidden=512, dropout=0.2).to(device)

    tr_idx = np.asarray(sp["train"])
    va_idx = np.asarray(sp["val"])
    te_idx = np.asarray(sp["test"])

    y_tr = y_reg[tr_idx]
    med = np.nanmedian(y_tr, axis=0).astype(np.float32)
    mad = np.array(
        [np.nanmean(np.abs(y_tr[:, j] - np.nanmean(y_tr[:, j]))) for j in range(y_reg.shape[1])],
        dtype=np.float32,
    )
    mad = np.where(mad > 1e-8, mad, 1.0)

    lora_params = [p for n, p in net.named_parameters() if p.requires_grad and "lora_" in n]
    head_params = [p for n, p in net.named_parameters() if p.requires_grad and "lora_" not in n]
    n_train_params = sum(p.numel() for p in lora_params) + sum(p.numel() for p in head_params)

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 1e-2},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 1e-2},
        ]
    )

    steps_per_epoch = math.ceil(len(tr_idx) / args.batch_size / args.grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    if fold == 0:
        print(
            f"Uni-Mol2 1.1B LoRA setup: start_layer={args.start_layer}/64, wrapped={n_wrapped}, "
            f"trainable={n_train_params / 1e6:.2f}M, bs={args.batch_size}x{args.grad_accum}",
            flush=True,
        )

    best_val = 1e9
    best_state: dict[str, torch.Tensor] | None = None
    wait = 0
    rng = np.random.default_rng(42 + fold)

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        net.train()
        # Length-bucketed random order: sort with small noise so batches have minimal padding
        lengths = np.array([len(feats_tr[int(i)]["src_tokens"]) for i in tr_idx], dtype=np.float32)
        noisy_len = lengths + rng.uniform(-6.0, 6.0, size=len(tr_idx))
        buckets = np.array_split(tr_idx[np.argsort(noisy_len)], math.ceil(len(tr_idx) / args.batch_size))
        rng.shuffle(buckets)

        opt.zero_grad(set_to_none=True)
        losses = []
        for step_i, b_idx in enumerate(buckets):
            batch = collate_unimol2_batch(backbone, [feats_tr[int(i)] for i in b_idx], device=device)
            by_raw = y_reg[b_idx]
            by_norm = torch.tensor(
                np.where(np.isnan(by_raw), 0.0, (by_raw - med) / mad),
                dtype=torch.float32,
                device=device,
            )
            bm = torch.tensor((~np.isnan(by_raw)).astype(np.float32), device=device)
            btier_raw = y_tier[b_idx]
            btier = torch.tensor(
                np.where(np.isnan(btier_raw), -100, btier_raw).astype(np.int64), device=device
            )

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_r, pred_c = net(batch)
                per_t = (torch.abs(pred_r.float() - by_norm) * bm).sum(dim=0) / bm.sum(dim=0).clamp_min(1.0)
                loss_reg = per_t.mean()
                valid_c = btier != -100
                loss_cls = F.cross_entropy(pred_c.float()[valid_c], btier[valid_c]) if valid_c.any() else 0.0
                loss = (loss_reg + 0.25 * loss_cls) / args.grad_accum

            loss.backward()
            losses.append(float(loss.item() * args.grad_accum))

            if (step_i + 1) % args.grad_accum == 0 or (step_i + 1) == len(buckets):
                nn.utils.clip_grad_norm_(lora_params + head_params, 1.5)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        va_reg, va_prob = predict_indices(net, feats_tr, va_idx, args.eval_batch_size, med, mad, device)
        va_score = _ma_rae(y_reg[va_idx], va_reg)
        m_c = ~np.isnan(y_tier[va_idx])
        va_mcc_cls = matthews_corrcoef(y_tier[va_idx[m_c]].astype(int), va_prob[m_c].argmax(axis=1))
        herg_idx = REGRESSION_TARGETS.index("hERG_Inhibition")
        va_mcc_reg = matthews_corrcoef(y_tier[va_idx[m_c]].astype(int), derive_herg_tier(va_reg[m_c, herg_idx]))
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"[Fold {fold} Ep {epoch:02d}/{args.epochs}] loss={np.mean(losses):.4f} | "
            f"val MA-RAE={va_score:.4f} | val MCC(reg/cls)={va_mcc_reg:.4f}/{va_mcc_cls:.4f} | "
            f"VRAM={peak_gb:.1f}GB | {time.time() - ep_t0:.1f}s",
            flush=True,
        )

        if va_score < best_val - 1e-4:
            best_val = va_score
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in net.state_dict().items()
                if ("lora_" in k or k.startswith(("head.", "reg_out.", "cls_out.")))
            }
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                break

        if args.smoke:
            break

    assert best_state is not None
    net.load_state_dict(best_state, strict=False)
    te_reg, te_prob = predict_indices(net, feats_tr, te_idx, args.eval_batch_size, med, mad, device)
    sub_reg, sub_prob = predict_indices(
        net, feats_te, np.arange(len(feats_te)), args.eval_batch_size, med, mad, device
    )
    te_score = _ma_rae(y_reg[te_idx], te_reg)
    print(f"[Fold {fold} DONE] best val MA-RAE={best_val:.4f} | OOF test MA-RAE={te_score:.4f} ({time.time() - t0:.1f}s)", flush=True)

    del net, backbone, opt
    torch.cuda.empty_cache()
    return te_reg, te_prob, sub_reg, sub_prob, {
        "fold": fold,
        "best_val_ma_rae": round(best_val, 4),
        "test_ma_rae": round(te_score, 4),
        "runtime_s": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1 epoch on Fold 0 only for timing/VRAM check.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--start-layer", type=int, default=32, help="First encoder layer (of 64) to attach LoRA.")
    parser.add_argument("--target-ffn", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    args = parser.parse_args()

    t0 = time.time()
    splits = load_splits()
    train_raw = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    test_raw = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
    all_smiles = train_raw[SMILES_COL].tolist() + test_raw[SMILES_COL].tolist()
    n_train = len(train_raw)

    feats_all = load_or_build_conformers(all_smiles)
    feats_tr, feats_te = feats_all[:n_train], feats_all[n_train:]

    y_df = train_raw[[*REGRESSION_TARGETS, "hERG_Tier"]].copy()
    for c in LOG10_TARGETS:
        y_df[c] = np.log10(y_df[c])
    y_reg = y_df[REGRESSION_TARGETS].to_numpy(dtype=np.float32)
    y_tier = y_df["hERG_Tier"].to_numpy(dtype=np.float32)

    if args.smoke:
        train_fold(0, splits[0], feats_tr, feats_te, y_reg, y_tier, args)
        return

    oof_reg = np.zeros((n_train, len(REGRESSION_TARGETS)), dtype=np.float32)
    oof_prob = np.zeros((n_train, 3), dtype=np.float32)
    sub_reg = np.zeros((len(test_raw), len(REGRESSION_TARGETS)), dtype=np.float32)
    sub_prob = np.zeros((len(test_raw), 3), dtype=np.float32)
    fold_logs = []

    for fold, sp in enumerate(splits):
        te_idx = np.asarray(sp["test"])
        r_te, p_te, r_sub, p_sub, info = train_fold(fold, sp, feats_tr, feats_te, y_reg, y_tier, args)
        oof_reg[te_idx] = r_te
        oof_prob[te_idx] = p_te
        sub_reg += r_sub / len(splits)
        sub_prob += p_sub / len(splits)
        fold_logs.append(info)

    herg_idx = REGRESSION_TARGETS.index("hERG_Inhibition")
    tier_reg_oof, tier_reg_te, thr = nested_herg_thresholds(oof_reg[:, herg_idx], sub_reg[:, herg_idx], y_tier, splits)
    m_c = ~np.isnan(y_tier)
    mcc_cls_raw = float(matthews_corrcoef(y_tier[m_c].astype(int), oof_prob[m_c].argmax(axis=1)))
    mcc_reg_3070 = float(matthews_corrcoef(y_tier[m_c].astype(int), derive_herg_tier(oof_reg[m_c, herg_idx])))
    mcc_reg_nest = float(matthews_corrcoef(y_tier[m_c].astype(int), tier_reg_oof[m_c]))

    best_tier_oof = tier_reg_oof if mcc_reg_nest >= mcc_cls_raw else oof_prob.argmax(axis=1)
    best_tier_te = tier_reg_te if mcc_reg_nest >= mcc_cls_raw else sub_prob.argmax(axis=1)
    best_tier_mode = "reg_nested_thresh" if mcc_reg_nest >= mcc_cls_raw else "cls_argmax"

    oof_df = pd.DataFrame(oof_reg, columns=REGRESSION_TARGETS)
    oof_df["hERG_Tier"] = best_tier_oof
    mdf, hl = evaluate_oof(y_df, oof_df, splits)
    print_metrics_summary(mdf)
    print(
        f"hERG_Tier MCC: reg(30/70)={mcc_reg_3070:.4f} | reg(nested {thr[0]:.1f}/{thr[1]:.1f})={mcc_reg_nest:.4f} "
        f"| cls(argmax)={mcc_cls_raw:.4f} -> selected={best_tier_mode}",
        flush=True,
    )

    out_oof = pd.concat(
        [
            train_raw[[ID_COL, SMILES_COL]].reset_index(drop=True),
            oof_df,
            pd.DataFrame(oof_prob, columns=["p_tier0", "p_tier1", "p_tier2"]),
        ],
        axis=1,
    )
    out_te = pd.concat(
        [
            test_raw[[ID_COL, SMILES_COL]].reset_index(drop=True),
            pd.DataFrame(sub_reg, columns=REGRESSION_TARGETS),
            pd.Series(best_tier_te, name="hERG_Tier"),
            pd.DataFrame(sub_prob, columns=["p_tier0", "p_tier1", "p_tier2"]),
        ],
        axis=1,
    )
    out_oof.to_csv(EXP_DIR / "lora_base_oof.csv", index=False)
    out_te.to_csv(EXP_DIR / "lora_base_test.csv", index=False)
    mdf.to_csv(EXP_DIR / "lora_base_metrics.csv", index=False)
    (EXP_DIR / "lora_base_metrics.json").write_text(
        json.dumps(
            {
                "config": vars(args),
                "headline": hl,
                "herg_mcc_breakdown": {
                    "reg_30_70": round(mcc_reg_3070, 4),
                    "reg_nested_thresh": round(mcc_reg_nest, 4),
                    "nested_thresholds": [round(thr[0], 2), round(thr[1], 2)],
                    "cls_argmax": round(mcc_cls_raw, 4),
                    "selected": best_tier_mode,
                },
                "per_target": {
                    r["target"]: round(float(r["rae"]), 4)
                    for _, r in mdf[(mdf["fold"] == "oof") & (mdf["target"].isin(REGRESSION_TARGETS))].iterrows()
                },
                "folds": fold_logs,
                "runtime_s": round(time.time() - t0, 1),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
