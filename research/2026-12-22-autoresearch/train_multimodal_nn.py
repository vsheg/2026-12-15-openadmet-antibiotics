"""Multi-modal neural architecture suite on canonical 7-fold pure-novel Butina splits (ZERO val peeking).

Key design principles (validated by our feature-store ablations & auditor report):
1. Per-block fold-fit preprocessing: RobustScaler (clipped [-8, 8]) for embeddings (fixes Uni-Mol2 dim-51 -1504 outlier!),
   QuantileTransformer(normal) (clipped [-5, 5]) for tabular/docking/OneADMET-pred blocks,
   fold-fit TruncatedSVD(256) + QT for sparse ProLIF residue IFPs, and strictly nested per-fold C6a censoring probs.
2. ZERO outer validation peeking: inside EACH outer fold k, builds an inner 5-fold cluster-disjoint CV strictly inside
   tr_idx_k (using splits['cluster_id']), selecting per-target best epoch on each inner holdout and bagging all 5 inner
   models to predict outer va_idx_k and test!
3. Exact official OpenADMET RAE target scaling (mean & MAD around mean) + C2_Bounded_MAE_w025 + auxiliary hERG_Tier CE loss.
4. Diverse multi-modal architectures & views:
   - mm_resmlp_core        : Modality-Balanced Multi-View ResMLP on all Tier-1 blocks
   - mm_gated_attn         : Per-Endpoint Cross-Modality Transformer + Task-Specific Attention Pooling
   - mm_tabm_fused         : Heavy-reg Fused TabM (tabm-mini k=32) on balanced fused blocks
   - mm_resmlp_3d_dock     : 3D + 15-Pocket Docked UniMol2 + ProLIF + GNINA + OneADMET specialist
   - mm_resmlp_2d_jepa_oa  : 2D + Mol-JEPA (8 modalities) + OneADMET (CheMeleon + FP-MLP) specialist
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import QuantileTransformer, RobustScaler

from eval_utils import (
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    prior_matched_cutpoints,
    save_model_preds,
    tier_from_cutpoints,
)
from feature_store import load_all_feature_blocks


def _cluster_inner_folds(tr_idx: np.ndarray, cluster_ids: np.ndarray, n_sub: int = 5, seed: int = 42) -> np.ndarray:
    by_cl: dict[int, list[int]] = defaultdict(list)
    for pos, row_i in enumerate(tr_idx):
        by_cl[int(cluster_ids[row_i])].append(pos)
    rng = np.random.default_rng(seed)
    groups = list(by_cl.values())
    order = sorted(range(len(groups)), key=lambda i: (-len(groups[i]), float(rng.random())))
    sizes = [0] * n_sub
    sub = np.zeros(len(tr_idx), dtype=np.int64)
    for gi in order:
        b = int(np.argmin(sizes))
        for p in groups[gi]:
            sub[p] = b
        sizes[b] += len(groups[gi])
    return sub


def _scale_block(
    x_all,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    mode: str,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mode == "robust":
        sc = RobustScaler()
        x_tr = np.nan_to_num(x_all[tr_idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        x_va = np.nan_to_num(x_all[va_idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        x_te = np.nan_to_num(x_all[te_idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        x_tr = np.clip(sc.fit_transform(x_tr), -8.0, 8.0).astype(np.float32)
        x_va = np.clip(sc.transform(x_va), -8.0, 8.0).astype(np.float32)
        x_te = np.clip(sc.transform(x_te), -8.0, 8.0).astype(np.float32)
        return x_tr, x_va, x_te

    if mode == "qt":
        x_tr_r = x_all[tr_idx].astype(np.float64)
        x_va_r = x_all[va_idx].astype(np.float64)
        x_te_r = x_all[te_idx].astype(np.float64)
        med = np.nanmedian(x_tr_r, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        tr64 = np.where(np.isfinite(x_tr_r), x_tr_r, med)
        va64 = np.where(np.isfinite(x_va_r), x_va_r, med)
        te64 = np.where(np.isfinite(x_te_r), x_te_r, med)
        keep = np.ptp(tr64, axis=0) > 1e-12
        qt = QuantileTransformer(n_quantiles=min(512, len(tr64)), output_distribution="normal", random_state=seed)
        return (
            np.clip(qt.fit_transform(tr64[:, keep]), -5.0, 5.0).astype(np.float32),
            np.clip(qt.transform(va64[:, keep]), -5.0, 5.0).astype(np.float32),
            np.clip(qt.transform(te64[:, keep]), -5.0, 5.0).astype(np.float32),
        )

    if mode.startswith("svd_"):
        n_comp = int(mode.split("_")[1])
        svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        tr_s = svd.fit_transform(x_all[tr_idx]).astype(np.float32)
        va_s = svd.transform(x_all[va_idx]).astype(np.float32)
        te_s = svd.transform(x_all[te_idx]).astype(np.float32)
        sc = RobustScaler()
        return (
            np.clip(sc.fit_transform(tr_s), -8.0, 8.0).astype(np.float32),
            np.clip(sc.transform(va_s), -8.0, 8.0).astype(np.float32),
            np.clip(sc.transform(te_s), -8.0, 8.0).astype(np.float32),
        )

    if mode == "passthrough":
        return (
            np.nan_to_num(x_all[tr_idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(x_all[va_idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(x_all[te_idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0),
        )
    raise ValueError(mode)


class ResBlock(nn.Module):
    def __init__(self, d: int, drop: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class MultiViewResMLP(nn.Module):
    """Per-block LayerNorm + balanced projection + modality dropout + deep ResMLP + aux hERG_Tier head."""

    def __init__(self, block_dims: list[int], d_tok: int = 192, d_hid: int = 768, depth: int = 3, drop: float = 0.40, mod_drop: float = 0.12):
        super().__init__()
        self.mod_drop = mod_drop
        self.encoders = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(0.10),
                nn.Linear(d_in, d_tok),
                nn.LayerNorm(d_tok),
                nn.SiLU(),
                nn.Dropout(drop * 0.5),
            )
            for d_in in block_dims
        ])
        cat_dim = d_tok * len(block_dims)
        self.in_proj = nn.Sequential(nn.Linear(cat_dim, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop))
        self.blocks = nn.ModuleList([ResBlock(d_hid, drop) for _ in range(depth)])
        self.reg_head = nn.Linear(d_hid, 5)
        self.tier_head = nn.Linear(d_hid, 3)

    def forward(self, xs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        toks = []
        for enc, x in zip(self.encoders, xs, strict=True):
            t = enc(x)
            if self.training and self.mod_drop > 0 and len(xs) > 2:
                keep = (torch.rand(t.size(0), 1, device=t.device) > self.mod_drop).float()
                t = t * keep / (1.0 - self.mod_drop)
            toks.append(t)
        h = self.in_proj(torch.cat(toks, dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.reg_head(h), self.tier_head(h)


class GatedAttentionMultiViewNet(nn.Module):
    """Cross-modality Transformer + learned per-endpoint attention pooling over modality tokens."""

    def __init__(self, block_dims: list[int], d_tok: int = 256, n_heads: int = 4, n_layers: int = 2, drop: float = 0.35, mod_drop: float = 0.12):
        super().__init__()
        self.mod_drop = mod_drop
        self.n_mods = len(block_dims)
        self.encoders = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(0.10),
                nn.Linear(d_in, d_tok),
                nn.LayerNorm(d_tok),
                nn.SiLU(),
                nn.Dropout(drop * 0.5),
            )
            for d_in in block_dims
        ])
        self.mod_pos = nn.Parameter(torch.randn(1, self.n_mods, d_tok) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_tok,
            nhead=n_heads,
            dim_feedforward=d_tok * 2,
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.post_norm = nn.LayerNorm(d_tok)

        # 5 task queries + 1 shared trunk for per-endpoint modality gating!
        self.task_queries = nn.Parameter(torch.randn(5, d_tok) * 0.05)
        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_tok * 2, d_tok),
                nn.LayerNorm(d_tok),
                nn.SiLU(),
                nn.Dropout(drop),
                nn.Linear(d_tok, 1),
            )
            for _ in range(5)
        ])
        self.tier_head = nn.Sequential(
            nn.Linear(d_tok * 2, d_tok // 2),
            nn.LayerNorm(d_tok // 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_tok // 2, 3),
        )

    def forward(self, xs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        toks = []
        for enc, x in zip(self.encoders, xs, strict=True):
            t = enc(x)
            if self.training and self.mod_drop > 0 and self.n_mods > 2:
                keep = (torch.rand(t.size(0), 1, device=t.device) > self.mod_drop).float()
                t = t * keep / (1.0 - self.mod_drop)
            toks.append(t)
        seq = torch.stack(toks, dim=1) + self.mod_pos  # (B, M, D)
        seq = self.post_norm(self.transformer(seq))    # (B, M, D)
        mean_tok = seq.mean(dim=1)                     # (B, D)

        # Per-task attention pooling over M modalities
        attn_logits = torch.einsum("bmd,td->btm", seq, self.task_queries) / (seq.size(-1) ** 0.5)
        attn_w = F.softmax(attn_logits, dim=-1)        # (B, 5, M)
        task_ctx = torch.einsum("btm,bmd->btd", attn_w, seq)  # (B, 5, D)

        reg_outs = []
        for j in range(5):
            hj = torch.cat([task_ctx[:, j, :], mean_tok], dim=-1)
            reg_outs.append(self.task_heads[j](hj))
        reg = torch.cat(reg_outs, dim=-1)
        tier_logits = self.tier_head(torch.cat([task_ctx[:, 4, :], mean_tok], dim=-1))
        return reg, tier_logits


def _c2_loss(
    pred_z: torch.Tensor,
    lo_z: torch.Tensor,
    hi_z: torch.Tensor,
    has_lo: torch.Tensor,
    has_hi: torch.Tensor,
    wb: torch.Tensor,
    tier_logits: torch.Tensor | None = None,
    tier_y: torch.Tensor | None = None,
    tier_w: float = 0.12,
) -> torch.Tensor:
    err = torch.where(has_lo, F.relu(lo_z - pred_z), torch.zeros_like(pred_z)) + torch.where(
        has_hi, F.relu(pred_z - hi_z), torch.zeros_like(pred_z)
    )
    # Task-balanced exact MA-RAE surrogate: equal weight across all 5 endpoints!
    obs = (wb > 0).sum(dim=0).clamp(min=1).float()
    loss = ((wb * err).sum(dim=0) / obs).sum()
    if tier_logits is not None and tier_y is not None:
        m = tier_y >= 0
        if m.any():
            loss = loss + tier_w * F.cross_entropy(tier_logits[m], tier_y[m])
    return loss


def _train_inner_bagged(
    arch: str,
    xs_tr: list[np.ndarray],
    xs_va: list[np.ndarray],
    xs_te: list[np.ndarray],
    tr_idx: np.ndarray,
    data: dict,
    cluster_ids: np.ndarray,
    epochs: int = 65,
    batch_size: int = 128,
    lr: float = 7e-4,
    wd: float = 2.5e-2,
    n_inner: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Inner 5-fold cluster-disjoint bagging strictly inside tr_idx (ZERO outer val peeking!).

    Returns (va_pred_reg, te_pred_reg, va_tier_probs, te_tier_probs).
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_tr = len(tr_idx)
    n_va = len(xs_va[0])
    n_te = len(xs_te[0])
    block_dims = [x.shape[1] for x in xs_tr]

    lo_tr_all = data["L"][tr_idx]
    hi_tr_all = data["U"][tr_idx]
    w_tr_all = data["W"][tr_idx]
    y_ev_all = data["y_eval"][tr_idx]
    tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=seed)

    va_reg_bag = np.zeros((n_va, 5), dtype=np.float64)
    te_reg_bag = np.zeros((n_te, 5), dtype=np.float64)
    va_prob_bag = np.zeros((n_va, 3), dtype=np.float64)
    te_prob_bag = np.zeros((n_te, 3), dtype=np.float64)

    # Pre-move outer val & test to GPU once
    if arch == "tabm":
        x_va_flat = torch.from_numpy(np.hstack(xs_va)).to(dev)
        x_te_flat = torch.from_numpy(np.hstack(xs_te)).to(dev)
        x_tr_flat_all = np.hstack(xs_tr)
    else:
        xs_va_t = [torch.from_numpy(x).to(dev) for x in xs_va]
        xs_te_t = [torch.from_numpy(x).to(dev) for x in xs_te]

    for s in range(n_inner):
        in_tr = np.flatnonzero(sub != s)
        in_va = np.flatnonzero(sub == s)

        # Target standardization strictly on inner train (exact official mean-denom scale!)
        med_np = np.zeros(5, dtype=np.float32)
        sc_np = np.zeros(5, dtype=np.float32)
        for j in range(5):
            yv = y_ev_all[in_tr, j]
            yv = yv[np.isfinite(yv)]
            med_np[j] = float(np.median(yv)) if len(yv) else 0.0
            sc_np[j] = max(float(np.mean(np.abs(yv - np.mean(yv)))), 1e-4) if len(yv) else 1.0
        med_t = torch.from_numpy(med_np).to(dev)
        sc_t = torch.from_numpy(sc_np).to(dev)

        lo_t = torch.from_numpy(lo_tr_all[in_tr]).to(dev)
        hi_t = torch.from_numpy(hi_tr_all[in_tr]).to(dev)
        wt_t = torch.from_numpy(w_tr_all[in_tr]).to(dev)
        hl_t = torch.isfinite(lo_t)
        hh_t = torch.isfinite(hi_t)
        lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
        hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
        ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

        y_in_va = y_ev_all[in_va]
        tier_in_va = tier_all[in_va]

        torch.manual_seed(seed * 17 + s)
        np.random.seed(seed * 17 + s)

        if arch == "resmlp":
            model = MultiViewResMLP(block_dims, d_tok=192, d_hid=768, depth=3, drop=0.40, mod_drop=0.12).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            xs_in_tr = [torch.from_numpy(x[in_tr]).to(dev) for x in xs_tr]
            xs_in_va = [torch.from_numpy(x[in_va]).to(dev) for x in xs_tr]
        elif arch == "gated_attn":
            model = GatedAttentionMultiViewNet(block_dims, d_tok=256, n_heads=4, n_layers=2, drop=0.35, mod_drop=0.12).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.85, weight_decay=wd)
            xs_in_tr = [torch.from_numpy(x[in_tr]).to(dev) for x in xs_tr]
            xs_in_va = [torch.from_numpy(x[in_va]).to(dev) for x in xs_tr]
        elif arch == "tabm":
            d_in = x_tr_flat_all.shape[1]
            model = TabMModel(
                n_num_features=d_in,
                cat_cardinalities=[],
                n_classes=5,
                backbone={"type": "MLP", "n_blocks": 3, "d_block": 512, "dropout": 0.35},
                bins=None,
                num_embeddings=None,
                arch_type="tabm-mini",
                k=32,
                share_training_batches=True,
            ).to(dev)
            opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.2e-3, weight_decay=1.5e-2)
            x_in_tr_f = torch.from_numpy(x_tr_flat_all[in_tr]).to(dev)
            x_in_va_f = torch.from_numpy(x_tr_flat_all[in_va]).to(dev)
        else:
            raise ValueError(arch)

        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

        best_val_err = np.full(5, np.inf, dtype=np.float64)
        best_tier_ce = np.inf
        best_va_reg = np.zeros((n_va, 5), dtype=np.float32)
        best_te_reg = np.zeros((n_te, 5), dtype=np.float32)
        best_va_prob = np.full((n_va, 3), 1.0 / 3.0, dtype=np.float32)
        best_te_prob = np.full((n_te, 3), 1.0 / 3.0, dtype=np.float32)

        n_in_tr = len(in_tr)
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_in_tr, device=dev)
            for start in range(0, n_in_tr, batch_size):
                bi = perm[start : start + batch_size]
                opt.zero_grad(set_to_none=True)
                if arch == "tabm":
                    pred_z = model(x_in_tr_f[bi], None)  # (B, K, 5)
                    lz, hz = lo_z[bi].unsqueeze(1), hi_z[bi].unsqueeze(1)
                    hl, hh = hl_t[bi].unsqueeze(1), hh_t[bi].unsqueeze(1)
                    wb = wt_t[bi].unsqueeze(1)
                    err = torch.where(hl, F.relu(lz - pred_z), torch.zeros_like(pred_z)) + torch.where(
                        hh, F.relu(pred_z - hz), torch.zeros_like(pred_z)
                    )
                    obs = (wb > 0).sum(dim=0).clamp(min=1).float()
                    loss = ((wb * err).sum(dim=0) / obs).mean(dim=0).sum()
                else:
                    xb = [x[bi] for x in xs_in_tr]
                    pred_z, t_log = model(xb)
                    loss = _c2_loss(pred_z, lo_z[bi], hi_z[bi], hl_t[bi], hh_t[bi], wt_t[bi], t_log, ty_t[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            # Evaluate strictly on INNER cluster-disjoint holdout every 2 epochs (starting ep 10)
            if ep >= 10 and (ep % 2 == 0 or ep == epochs):
                model.eval()
                with torch.inference_mode():
                    if arch == "tabm":
                        iv_p = (torch.cat([model(x_in_va_f[i : i + 512], None).mean(1) for i in range(0, len(in_va), 512)]) * sc_t + med_t).cpu().numpy()
                        iv_tl = None
                    else:
                        iv_chunks, tl_chunks = [], []
                        for i in range(0, len(in_va), 512):
                            p, tl = model([x[i : i + 512] for x in xs_in_va])
                            iv_chunks.append(p * sc_t + med_t)
                            tl_chunks.append(tl)
                        iv_p = torch.cat(iv_chunks).cpu().numpy()
                        iv_tl = torch.cat(tl_chunks)

                    improved_j = []
                    for j in range(5):
                        mj = np.isfinite(y_in_va[:, j])
                        if mj.any():
                            e_j = float(np.mean(np.abs(iv_p[mj, j] - y_in_va[mj, j])))
                            if e_j < best_val_err[j]:
                                best_val_err[j] = e_j
                                improved_j.append(j)
                    tier_improved = False
                    if iv_tl is not None:
                        mt = tier_in_va >= 0
                        if mt.any():
                            ce = float(F.cross_entropy(iv_tl[mt], torch.from_numpy(tier_in_va[mt]).to(dev)).item())
                            if ce < best_tier_ce:
                                best_tier_ce = ce
                                tier_improved = True

                    if improved_j or tier_improved:
                        if arch == "tabm":
                            ov_p = (torch.cat([model(x_va_flat[i : i + 512], None).mean(1) for i in range(0, n_va, 512)]) * sc_t + med_t).cpu().numpy()
                            ot_p = (torch.cat([model(x_te_flat[i : i + 512], None).mean(1) for i in range(0, n_te, 512)]) * sc_t + med_t).cpu().numpy()
                            ov_pr = ot_pr = None
                        else:
                            ov_c, ov_t = [], []
                            for i in range(0, n_va, 512):
                                p, tl = model([x[i : i + 512] for x in xs_va_t])
                                ov_c.append(p * sc_t + med_t)
                                ov_t.append(F.softmax(tl, dim=-1))
                            ov_p = torch.cat(ov_c).cpu().numpy()
                            ov_pr = torch.cat(ov_t).cpu().numpy()

                            ot_c, ot_t = [], []
                            for i in range(0, n_te, 512):
                                p, tl = model([x[i : i + 512] for x in xs_te_t])
                                ot_c.append(p * sc_t + med_t)
                                ot_t.append(F.softmax(tl, dim=-1))
                            ot_p = torch.cat(ot_c).cpu().numpy()
                            ot_pr = torch.cat(ot_t).cpu().numpy()

                        for j in improved_j:
                            best_va_reg[:, j] = ov_p[:, j]
                            best_te_reg[:, j] = ot_p[:, j]
                        if tier_improved and ov_pr is not None:
                            best_va_prob = ov_pr
                            best_te_prob = ot_pr

        va_reg_bag += best_va_reg / n_inner
        te_reg_bag += best_te_reg / n_inner
        va_prob_bag += best_va_prob / n_inner
        te_prob_bag += best_te_prob / n_inner
        del model
        torch.cuda.empty_cache()

    return (
        va_reg_bag.astype(np.float32),
        te_reg_bag.astype(np.float32),
        va_prob_bag.astype(np.float32),
        te_prob_bag.astype(np.float32),
    )


def run_model_spec(name: str, arch: str, block_specs: list[tuple[str, str]], feats: dict, c6a_fold: np.ndarray, data: dict) -> dict:
    t0 = time.monotonic()
    n_tr = len(data["train_ids"])
    n_te = len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_probs = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_probs = np.zeros((n_te, 3), dtype=np.float64)

    for k in range(n_folds):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        xs_tr, xs_va, xs_te = [], [], []
        for bname, mode in block_specs:
            if bname == "c6a":
                x_src = c6a_fold[k]  # strictly fold-k leak-free C6a!
            else:
                x_src = feats[bname]
            tr_b, va_b, te_b = _scale_block(x_src, tr_idx, va_idx, te_idx, mode, seed=42 + k)
            xs_tr.append(tr_b)
            xs_va.append(va_b)
            xs_te.append(te_b)

        va_r, te_r, va_p, te_p = _train_inner_bagged(
            arch, xs_tr, xs_va, xs_te, tr_idx, data, cluster_ids, seed=42 + 10 * k
        )
        oof[va_idx] = va_r
        te_reg += te_r / n_folds
        oof_probs[va_idx] = va_p
        te_probs += te_p / n_folds

    oof_nov = oof[nov_idx]
    m = evaluate_novel_oof(oof_nov, data)
    dt = time.monotonic() - t0
    print(format_metrics_line(name, m, sec=dt), flush=True)
    save_model_preds(
        name,
        oof_nov,
        te_reg.astype(np.float32),
        herg_probs_novel=oof_probs[nov_idx] if arch != "tabm" else None,
        herg_probs_test=te_probs.astype(np.float32) if arch != "tabm" else None,
    )
    return {"model": name, **m, "sec": round(dt, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="", help="Comma-separated subset")
    args = ap.parse_args()

    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]

    # Build grouped composite blocks for clean balanced multi-view tokenization
    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    feats["moljepa_next4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    oa_pred_parts = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_pred_parts.append(feats["oa_molformer_preds"])
    feats["oa_preds_all"] = np.hstack(oa_pred_parts).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]
    ]).astype(np.float32)
    feats["u2_dock_groups"] = np.hstack([
        feats["u2_dock_herg"], feats["u2_dock_cyp6"], feats["u2_dock_ppb3"], feats["u2_dock_efflux2"], feats["u2_dock_renal3"]
    ]).astype(np.float32)
    feats["fp_compact"] = np.hstack([feats["fp_atompair"], feats["fp_maccs"]]).astype(np.float32)

    core_blocks = [
        ("chemeleon", "robust"),
        ("oa_chemeleon_emb", "robust"),
        ("oa_fp_mlp_emb", "robust"),
        *( [("oa_molformer_emb", "robust")] if "oa_molformer_emb" in feats else [] ),
        ("u2_vac_mean_boltz", "robust"),
        ("u2_dock_all15_cnn", "robust"),
        ("moljepa_top4", "robust"),
        ("moljepa_next4", "robust"),
        ("rdkit_2d", "qt"),
        ("oa_preds_all", "qt"),
        ("dock_phys_all", "qt"),
        ("prolif_res_csr", "svd_192"),
        ("c6a", "qt"),
    ]
    dock3d_blocks = [
        ("u2_vac_mean_boltz", "robust"),
        ("u2_dock_all15_cnn", "robust"),
        ("u2_dock_herg", "robust"),
        ("u2_dock_cyp6", "robust"),
        ("u2_dock_ppb3", "robust"),
        ("u2_dock_efflux2", "robust"),
        ("u2_dock_renal3", "robust"),
        ("dock_phys_all", "qt"),
        ("prolif_res_csr", "svd_256"),
        ("rdkit_2d", "qt"),
        ("oa_preds_all", "qt"),
        ("c6a", "qt"),
    ]
    twod_jepa_oa_blocks = [
        ("chemeleon", "robust"),
        ("oa_chemeleon_emb", "robust"),
        ("oa_fp_mlp_emb", "robust"),
        *( [("oa_molformer_emb", "robust")] if "oa_molformer_emb" in feats else [] ),
        ("moljepa_top4", "robust"),
        ("moljepa_next4", "robust"),
        ("fp_compact", "robust"),
        ("rdkit_2d", "qt"),
        ("oa_preds_all", "qt"),
        ("c6a", "qt"),
    ]
    tabm_blocks = [
        ("chemeleon", "svd_256"),
        ("oa_chemeleon_emb", "svd_256"),
        ("oa_fp_mlp_emb", "svd_192"),
        ("u2_vac_mean_boltz", "svd_256"),
        ("u2_dock_all15_cnn", "svd_256"),
        ("moljepa_top4", "svd_256"),
        ("rdkit_2d", "qt"),
        ("oa_preds_all", "qt"),
        ("dock_phys_all", "qt"),
        ("prolif_res_csr", "svd_128"),
        ("c6a", "qt"),
    ]

    catalog = {
        "mm_resmlp_core": ("resmlp", core_blocks),
        "mm_gated_attn": ("gated_attn", core_blocks),
        "mm_tabm_fused": ("tabm", tabm_blocks),
        "mm_resmlp_3d_dock": ("resmlp", dock3d_blocks),
        "mm_resmlp_2d_jepa_oa": ("resmlp", twod_jepa_oa_blocks),
    }
    wanted = [x.strip() for x in args.models.split(",") if x.strip()] if args.models else list(catalog.keys())
    print(f"Training {len(wanted)} multi-modal neural models (inner 5-fold cluster-bagged, ZERO val peeking) ...\n", flush=True)
    rows = []
    for name in wanted:
        arch, bspecs = catalog[name]
        rows.append(run_model_spec(name, arch, bspecs, feats, c6a_fold, data))

    df = pd.DataFrame(rows).sort_values("MA_RAE")
    print("\n=== Multi-Modal Neural Suite Summary (Official MA-RAE ↓) ===")
    print(df[["model", "MA_RAE", "MA_RAE_boot_se", "HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_Inhibition", "hERG_MCC"]].round(4).to_string(index=False))
    df.to_csv(EXP_DIR / "metrics_multimodal_nn.csv", index=False)


if __name__ == "__main__":
    main()
