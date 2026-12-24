"""End-to-End 3D SE(3) Uni-Mol2 1.1B LoRA Fine-Tuning on 7-Fold Pure-Novel Taylor-Butina (ZERO outer val peeking).

Ports research/2026-12-17-unimol2-1b/unimol2_encoder.py (with the critical pad_2d 0.0 -> -inf attention mask fix
and cached 3D conformers) directly to our canonical 7-fold pure-novel split with:
- Pure 3D molecular geometry input (ZERO tabular features -> maximum orthogonality to TabM/SVR/GBDT!)
- C2_Bounded_MAE_w025 censored loss + log1p(RPTEC) + 3-class hERG_Tier head
- Strictly inside-fold cluster-disjoint early stopping (12% inner val strictly inside tr_idx_k)
- bf16 + gradient checkpointing + LoRA r=16, alpha=32 on top 32/64 transformer blocks (~7 min/fold on RTX 4090)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import log_loss, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "2026-12-17-unimol2-1b"))

from unimol2_encoder import (  # noqa: E402
    apply_lora_to_unimol2,
    collate_unimol2_batch,
    enable_gradient_checkpointing,
    forward_unimol2_repr,
    load_or_build_conformers,
    load_unimol2_1b,
)

from eval_utils import (  # noqa: E402
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)

warnings.filterwarnings("ignore")


def _cluster_inner_val(tr_idx: np.ndarray, cluster_ids: np.ndarray, frac: float = 0.14, seed: int = 42) -> np.ndarray:
    by_cl: dict[int, list[int]] = defaultdict(list)
    for pos, r in enumerate(tr_idx):
        by_cl[int(cluster_ids[r])].append(pos)
    rng = np.random.default_rng(seed)
    groups = list(by_cl.values())
    rng.shuffle(groups)
    target_n = int(len(tr_idx) * frac)
    val_m = np.zeros(len(tr_idx), dtype=bool)
    cnt = 0
    for g in groups:
        if cnt >= target_n:
            break
        val_m[g] = True
        cnt += len(g)
    return val_m


class UniMol2MultitaskLoRA(nn.Module):
    def __init__(self, backbone: nn.Module, hidden: int = 512, drop: float = 0.25) -> None:
        super().__init__()
        self.backbone = backbone
        d = backbone.args.encoder_embed_dim * 2  # cls + atom_mean = 3072
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(drop),
            nn.Linear(d, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.reg_out = nn.Linear(hidden, 5)
        self.cls_out = nn.Linear(hidden, 3)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        cls_r, mean_r = forward_unimol2_repr(self.backbone, batch)
        h = self.head(torch.cat([cls_r, mean_r], dim=-1).float())
        return self.reg_out(h), self.cls_out(h)


@torch.inference_mode()
def _predict(net: UniMol2MultitaskLoRA, feats: list[dict], indices: np.ndarray, bs: int, med: np.ndarray, sc: np.ndarray, device: str = "cuda"):
    net.eval()
    sub = [feats[int(i)] for i in indices]
    reg = np.zeros((len(sub), 5), dtype=np.float32)
    pr = np.zeros((len(sub), 3), dtype=np.float32)
    by_len: dict[int, list[int]] = {}
    for li, f in enumerate(sub):
        by_len.setdefault(len(f["src_tokens"]), []).append(li)
    for length in sorted(by_len):
        grp = by_len[length]
        for start in range(0, len(grp), bs):
            loc = grp[start : start + bs]
            batch = collate_unimol2_batch(net.backbone, [sub[i] for i in loc], device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r, c = net(batch)
            reg[loc] = r.float().cpu().numpy() * sc + med
            pr[loc] = F.softmax(c.float(), dim=-1).cpu().numpy()
    reg[:, 3] = np.clip(np.expm1(np.clip(reg[:, 3], -1.0, 5.0)), 0.0, 99.0)
    return reg, pr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--start-layer", type=int, default=44)
    ap.add_argument("--lora-r", type=int, default=16)
    args = ap.parse_args()

    t0 = time.monotonic()
    device = "cuda"
    data = load_canonical_data()
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    feats_all = load_or_build_conformers(all_smis)
    feats_tr, feats_te = feats_all[:n_tr], feats_all[n_tr:]

    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    for k in range(n_folds):
        tk = time.monotonic()
        torch.manual_seed(42 + k)
        np.random.seed(42 + k)
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        ival = _cluster_inner_val(tr_idx, cluster_ids, frac=0.14, seed=100 + k)
        in_tr_rows = tr_idx[~ival]
        in_va_rows = tr_idx[ival]

        # Prepare log1p(RPTEC) + C2 bounds + inverse-cluster sample weights strictly inside in_tr_rows
        lo_all = data["L"].copy()
        hi_all = data["U"].copy()
        w_all = data["W"].copy()
        cl_cnt = Counter(int(cluster_ids[i]) for i in in_tr_rows)
        cl_w = np.ones(len(w_all), dtype=np.float32)
        raw_cw = np.array([(1.0 / max(cl_cnt[int(cluster_ids[i])], 1)) ** 0.4 for i in in_tr_rows], dtype=np.float32)
        cl_w[in_tr_rows] = raw_cw / np.mean(raw_cw)
        w_all = w_all * cl_w[:, None]
        w_all[data["lt_mask"][:, 0], 0] *= 0.70
        w_all[data["lt_mask"][:, 3], 3] *= 0.35
        tgt_w_t = torch.tensor([1.30, 1.15, 1.00, 1.40, 0.55], dtype=torch.float32, device=device)
        y_ev_t = data["y_eval"].copy()
        for arr in (lo_all, hi_all, y_ev_t):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))
        tier_all = np.where(np.isfinite(data["herg_tier"]), data["herg_tier"], -1).astype(np.int64)

        med = np.array([float(np.nanmedian(y_ev_t[in_tr_rows, j])) for j in range(5)], dtype=np.float32)
        sc = np.array([max(float(np.nanmean(np.abs(y_ev_t[in_tr_rows, j] - np.nanmean(y_ev_t[in_tr_rows, j])))), 1e-4) for j in range(5)], dtype=np.float32)
        med_t, sc_t = torch.from_numpy(med).to(device), torch.from_numpy(sc).to(device)

        backbone = load_unimol2_1b(device=device, dtype=torch.bfloat16)
        apply_lora_to_unimol2(backbone, r=args.lora_r, alpha=2.0 * args.lora_r, dropout=0.05, start_layer=args.start_layer, target_ffn=False)
        enable_gradient_checkpointing(backbone, start_layer=args.start_layer)
        net = UniMol2MultitaskLoRA(backbone, hidden=512, drop=0.25).to(device)

        lora_params = [p for n, p in net.named_parameters() if p.requires_grad and "lora_" in n]
        head_params = [p for n, p in net.named_parameters() if p.requires_grad and "lora_" not in n]
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": 3e-4, "weight_decay": 1e-2}, {"params": head_params, "lr": 1e-3, "weight_decay": 1.5e-2}]
        )
        steps_ep = math.ceil(len(in_tr_rows) / args.batch_size / args.grad_accum)
        tot_steps = max(1, steps_ep * args.epochs)
        warm = max(1, int(0.1 * tot_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda st: (st + 1) / warm if st < warm else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, tot_steps - warm)))),
        )

        y_in_va_orig = data["y_eval"][in_va_rows]
        tier_in_va = tier_all[in_va_rows]
        best_score = np.inf
        best_sd = None
        rng = np.random.default_rng(42 + k)

        for ep in range(1, args.epochs + 1):
            net.train()
            lengths = np.array([len(feats_tr[int(i)]["src_tokens"]) for i in in_tr_rows], dtype=np.float32)
            noisy_len = lengths + rng.uniform(-6.0, 6.0, size=len(in_tr_rows))
            buckets = np.array_split(in_tr_rows[np.argsort(noisy_len)], math.ceil(len(in_tr_rows) / args.batch_size))
            rng.shuffle(buckets)

            opt.zero_grad(set_to_none=True)
            for step_i, b_rows in enumerate(buckets):
                batch = collate_unimol2_batch(backbone, [feats_tr[int(i)] for i in b_rows], device=device)
                lo_b = torch.from_numpy(lo_all[b_rows]).to(device)
                hi_b = torch.from_numpy(hi_all[b_rows]).to(device)
                wt_b = torch.from_numpy(w_all[b_rows]).to(device)
                hl_b, hh_b = torch.isfinite(lo_b), torch.isfinite(hi_b)
                lo_z = torch.where(hl_b, (lo_b - med_t) / sc_t, torch.zeros_like(lo_b))
                hi_z = torch.where(hh_b, (hi_b - med_t) / sc_t, torch.zeros_like(hi_b))
                ty_b = torch.from_numpy(tier_all[b_rows]).to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr, pc = net(batch)
                    pr_f = pr.float()
                    err = torch.where(hl_b, F.relu(lo_z - pr_f), torch.zeros_like(pr_f)) + torch.where(hh_b, F.relu(pr_f - hi_z), torch.zeros_like(pr_f))
                    denom = wt_b.sum(dim=0).clamp(min=1e-4)
                    loss = (tgt_w_t * ((wt_b * err).sum(dim=0) / denom)).sum()
                    mt = ty_b >= 0
                    if mt.any():
                        loss = loss + 0.15 * F.cross_entropy(pc.float()[mt], ty_b[mt])
                    loss = loss / args.grad_accum
                loss.backward()
                if (step_i + 1) % args.grad_accum == 0 or (step_i + 1) == len(buckets):
                    nn.utils.clip_grad_norm_(lora_params + head_params, 1.5)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            if ep >= 4 and (ep % 2 == 0 or ep == args.epochs):
                iv_r, iv_p = _predict(net, feats_tr, in_va_rows, args.eval_batch_size, med, sc, device)
                raes = []
                for j in range(4):
                    mj = np.isfinite(y_in_va_orig[:, j])
                    if mj.any():
                        yt = y_in_va_orig[mj, j]
                        raes.append(float(np.abs(yt - iv_r[mj, j]).sum() / max(np.abs(yt - yt.mean()).sum(), 1e-8)))
                sc_val = float(np.mean(raes))
                if sc_val < best_score:
                    best_score = sc_val
                    # Save ONLY trainable LoRA + head weights (~15MB in RAM) -> zero wasted test inference during training!
                    best_sd = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if p.requires_grad}

        if best_sd is not None:
            for n, p in net.named_parameters():
                if n in best_sd:
                    p.data.copy_(best_sd[n].to(device))
        best_va_r, best_va_p = _predict(net, feats_tr, va_idx, args.eval_batch_size, med, sc, device)
        best_te_r, best_te_p = _predict(net, feats_te, np.arange(n_te), args.eval_batch_size, med, sc, device)

        oof[va_idx] = best_va_r
        te_reg += best_te_r / n_folds
        oof_pr[va_idx] = best_va_p
        te_pr += best_te_p / n_folds
        print(f"  unimol2_1b_lora_pure fold {k}/{n_folds-1} done (inner_MARAE={best_score:.4f}, {time.monotonic()-tk:.1f}s)", flush=True)
        del net, backbone, opt
        torch.cuda.empty_cache()

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), oof_pr[nov_idx][mhn].argmax(1)))
    dt = time.monotonic() - t0
    print(format_metrics_line("unimol2_1b_lora_pure", m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
    save_model_preds(
        "unimol2_1b_lora_pure", oof[nov_idx], te_reg.astype(np.float32),
        herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32),
    )


if __name__ == "__main__":
    main()
