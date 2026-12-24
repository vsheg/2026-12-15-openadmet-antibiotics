"""End-to-End Pure 3D SE(3) Uni-Mol2 1.1B LoRA Fine-Tuning Warm-Started from Spotless External ADME/Cytotox/hERG Pretraining!

Rescues pure-3D Uni-Mol2 1.1B (`unimol2_ext_lora_ft`) as a genuinely orthogonal 3D all-atom geometric foundation pillar:
- Warm-starts LoRA adapters from `cache/ext_adme_unimol2_lora.pt` (pretrained on 24k leak-free 3D external ADME/HEK293/HepG2/MMP/NCATS-HLM/hERG conformers!).
- ZERO 2D-FP / ZERO OneADMET tabular shortcut -> maximum residual decorrelation from TFMs & 2D GNNs!
- Fixes `MDCK < 0` upper bound (-0.50 instead of -3.0) + monotonic ordinal cumulative-link BCE + 3-class CE for `hERG_Tier`!
- Strictly 7-fold pure-novel Taylor-Butina CV (ZERO outer validation peeking, cluster-disjoint inner validation).
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from collections import Counter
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

from eval_leaderboard import bayes_expected_mcc_decode  # noqa: E402
from eval_utils import (  # noqa: E402
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from train_e2e_mol_cofold_net import _ord_to_probs  # noqa: E402
from train_unimol2_lora import _cluster_inner_val  # noqa: E402

warnings.filterwarnings("ignore")


class UniMol2OrdinalLoRA(nn.Module):
    def __init__(self, backbone: nn.Module, hidden: int = 512, drop: float = 0.25) -> None:
        super().__init__()
        self.backbone = backbone
        d = backbone.args.encoder_embed_dim * 2  # 3072
        self.head = nn.Sequential(
            nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(drop)
        )
        self.reg_out = nn.Linear(hidden, 5)
        self.ord_out = nn.Linear(hidden, 2)
        self.cls_out = nn.Linear(hidden, 3)

    def forward(self, batch: dict[str, torch.Tensor]):
        cls_r, mean_r = forward_unimol2_repr(self.backbone, batch)
        h = self.head(torch.cat([cls_r, mean_r], dim=-1).float())
        return self.reg_out(h), self.ord_out(h), self.cls_out(h)


@torch.no_grad()
def _predict(net: UniMol2OrdinalLoRA, feats: list[dict], indices: np.ndarray, bs: int, med: np.ndarray, sc: np.ndarray, device: str = "cuda"):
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
                r, ol, cl = net(batch)
            reg[loc] = r.float().cpu().numpy() * sc + med
            pr[loc] = _ord_to_probs(ol.float(), cl.float()).cpu().numpy()
    reg[:, 3] = np.clip(np.expm1(np.clip(reg[:, 3], -1.0, 5.0)), 0.0, 99.0)
    return reg, pr


def main() -> None:
    t0 = time.monotonic()
    device = "cuda"
    data = load_canonical_data()
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    feats_all = load_or_build_conformers(all_smis)
    feats_tr, feats_te = feats_all[:n_tr], feats_all[n_tr:]

    lora_ckpt = CACHE_DIR / "ext_adme_unimol2_lora.pt"
    ck = torch.load(lora_ckpt, map_location="cpu", weights_only=True)
    pre_lora_sd = ck["lora_state_dict"]
    start_layer = int(ck.get("start_layer", 44))
    lora_r = int(ck.get("lora_r", 16))
    print(f"Loaded pretrained 3D Uni-Mol2 LoRA from {lora_ckpt.name} (start_layer={start_layer}, r={lora_r})", flush=True)

    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    epochs, bs, grad_accum, eval_bs = 10, 12, 4, 48

    for k in range(n_folds):
        tk = time.monotonic()
        torch.manual_seed(142 + k)
        np.random.seed(142 + k)
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        ival = _cluster_inner_val(tr_idx, cluster_ids, frac=0.14, seed=200 + k)
        in_tr_rows = tr_idx[~ival]
        in_va_rows = tr_idx[ival]

        lo_all = data["L"].copy()
        hi_all = data["U"].copy()
        # Fix MDCK `< 0` artificial -3.0 upper bound -> -0.50!
        hi_all[data["lt_mask"][:, 1], 1] = -0.50

        w_all = data["W"].copy()
        cl_cnt = Counter(int(cluster_ids[i]) for i in in_tr_rows)
        cl_w = np.ones(len(w_all), dtype=np.float32)
        raw_cw = np.array([(1.0 / max(cl_cnt[int(cluster_ids[i])], 1)) ** 0.4 for i in in_tr_rows], dtype=np.float32)
        cl_w[in_tr_rows] = raw_cw / np.mean(raw_cw)
        w_all = w_all * cl_w[:, None]
        w_all[data["lt_mask"][:, 0], 0] *= 0.70
        w_all[data["lt_mask"][:, 3], 3] *= 0.35
        tgt_w_t = torch.tensor([1.40, 1.25, 1.00, 1.45, 0.80], dtype=torch.float32, device=device)

        y_ev_t = data["y_eval"].copy()
        for arr in (lo_all, hi_all, y_ev_t):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"]), data["herg_tier"], -1).astype(np.int64)

        med = np.array([float(np.nanmedian(y_ev_t[in_tr_rows, j])) for j in range(5)], dtype=np.float32)
        sc = np.array([max(float(np.nanmean(np.abs(y_ev_t[in_tr_rows, j] - np.nanmean(y_ev_t[in_tr_rows, j])))), 1e-4) for j in range(5)], dtype=np.float32)
        med_t, sc_t = torch.from_numpy(med).to(device), torch.from_numpy(sc).to(device)

        backbone = load_unimol2_1b(device=device, dtype=torch.bfloat16)
        apply_lora_to_unimol2(backbone, r=lora_r, alpha=2.0 * lora_r, dropout=0.05, start_layer=start_layer, target_ffn=False)
        missing, unexpected = backbone.load_state_dict(pre_lora_sd, strict=False)
        assert len(unexpected) == 0, f"Unexpected LoRA keys: {unexpected}"
        enable_gradient_checkpointing(backbone, start_layer=start_layer)
        net = UniMol2OrdinalLoRA(backbone, hidden=512, drop=0.25).to(device)

        lora_params = [p for n, p in net.named_parameters() if p.requires_grad and "lora_" in n]
        head_params = [p for n, p in net.named_parameters() if p.requires_grad and "lora_" not in n]
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": 1.8e-4, "weight_decay": 1e-2}, {"params": head_params, "lr": 8.0e-4, "weight_decay": 1.5e-2}]
        )
        steps_ep = math.ceil(len(in_tr_rows) / bs / grad_accum)
        tot_steps = max(1, steps_ep * epochs)
        warm = max(1, int(0.1 * tot_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda st: (st + 1) / warm if st < warm else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, tot_steps - warm)))),
        )

        y_in_va_orig = data["y_eval"][in_va_rows]
        tier_in_va = tier_all[in_va_rows]
        best_score, best_ce = np.inf, np.inf
        best_sd_reg, best_sd_clf = None, None
        rng = np.random.default_rng(142 + k)

        for ep in range(1, epochs + 1):
            net.train()
            lengths = np.array([len(feats_tr[int(i)]["src_tokens"]) for i in in_tr_rows], dtype=np.float32)
            noisy_len = lengths + rng.uniform(-6.0, 6.0, size=len(in_tr_rows))
            buckets = np.array_split(in_tr_rows[np.argsort(noisy_len)], math.ceil(len(in_tr_rows) / bs))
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
                    pr, ol, cl = net(batch)
                pr_f, ol_f, cl_f = pr.float(), ol.float(), cl.float()
                err = torch.where(hl_b, F.relu(lo_z - pr_f), torch.zeros_like(pr_f)) + torch.where(hh_b, F.relu(pr_f - hi_z), torch.zeros_like(pr_f))
                loss = (tgt_w_t * ((wt_b * err).sum(dim=0) / wt_b.sum(dim=0).clamp(min=1e-4))).sum()
                mt = ty_b >= 0
                if mt.any():
                    yt_b = ty_b[mt]
                    s1 = torch.sigmoid(ol_f[mt, 0])
                    s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                    l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                        s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                    )
                    loss = loss + 0.16 * l_ord + 0.12 * F.cross_entropy(cl_f[mt], yt_b)
                (loss / grad_accum).backward()
                if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(buckets):
                    nn.utils.clip_grad_norm_(lora_params + head_params, 1.5)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                iv_r, iv_p = _predict(net, feats_tr, in_va_rows, eval_bs, med, sc, device)
                raes = []
                for j in range(4):
                    mj = np.isfinite(y_in_va_orig[:, j])
                    if mj.any():
                        yt = y_in_va_orig[mj, j]
                        raes.append(float(np.abs(yt - iv_r[mj, j]).sum() / max(np.abs(yt - yt.mean()).sum(), 1e-8)))
                sc_val = float(np.mean(raes))
                if sc_val < best_score:
                    best_score = sc_val
                    best_sd_reg = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if p.requires_grad}
                mt = tier_in_va >= 0
                if mt.any():
                    ce = float(-np.mean(np.log(np.clip(iv_p[mt, tier_in_va[mt]], 1e-6, 1.0))))
                    if ce < best_ce:
                        best_ce = ce
                        best_sd_clf = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if p.requires_grad}

        if best_sd_reg is not None:
            for n, p in net.named_parameters():
                if n in best_sd_reg:
                    p.data.copy_(best_sd_reg[n].to(device))
        best_va_r, best_va_p = _predict(net, feats_tr, va_idx, eval_bs, med, sc, device)
        best_te_r, best_te_p = _predict(net, feats_te, np.arange(n_te), eval_bs, med, sc, device)
        if best_sd_clf is not None:
            for n, p in net.named_parameters():
                if n in best_sd_clf:
                    p.data.copy_(best_sd_clf[n].to(device))
            _, best_va_p = _predict(net, feats_tr, va_idx, eval_bs, med, sc, device)
            _, best_te_p = _predict(net, feats_te, np.arange(n_te), eval_bs, med, sc, device)

        oof[va_idx] = best_va_r
        te_reg += best_te_r / n_folds
        oof_pr[va_idx] = best_va_p
        te_pr += best_te_p / n_folds
        print(f"  unimol2_ext_lora_ft fold {k}/{n_folds-1} done (inner_MARAE={best_score:.4f}, ce={best_ce:.4f}, {time.monotonic()-tk:.1f}s)", flush=True)
        del net, backbone, opt
        torch.cuda.empty_cache()

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(oof_pr[nov_idx][mhn])))
    print(format_metrics_line("unimol2_ext_lora_ft", m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    save_model_preds(
        "unimol2_ext_lora_ft", oof[nov_idx], te_reg.astype(np.float32),
        herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32),
    )


if __name__ == "__main__":
    main()
