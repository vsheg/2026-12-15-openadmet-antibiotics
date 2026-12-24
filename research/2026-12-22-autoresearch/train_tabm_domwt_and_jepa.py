"""Native 12-Token Mol-JEPA + 3D/Docked/OneADMET Cross-Modal Transformer (100% inductive, ZERO leakage).

Trains a 2-layer TransformerEncoder directly over all 12 un-compressed 512-d Mol-JEPA modality tokens
plus projected 3D/Docked/OneADMET/RDKit modality tokens (preserving raw token geometry lost in SVD),
using C2_Bounded_MAE_w025 + log1p(RPTEC) + 3-class hERG_Tier head + 6-inner-fold cluster-disjoint bagging.
No published-status weighting, no test-distribution weighting, zero outer-validation peeking.
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_utils import (
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import _align, _fsl_to_f32, load_all_feature_blocks
from src.config import FEATURES_DIR
from train_tabm_v2_and_pocket import _cluster_inner_folds, _qt_fit


class MultiModalTokenTransformer(nn.Module):
    """2-layer Transformer directly over all un-compressed 512-d Mol-JEPA tokens + extra modality tokens."""

    def __init__(self, extra_dims: list[int], d_model: int = 256, n_jepa: int = 12, drop: float = 0.25):
        super().__init__()
        # Vectorized projection across all n_jepa 512-d tokens (eliminates 13x Python kernel dispatch!)
        self.jepa_ln_in = nn.LayerNorm(512)
        self.jepa_drop = nn.Dropout(0.15)
        self.jepa_w = nn.Parameter(torch.empty(n_jepa, 512, d_model))
        self.jepa_b = nn.Parameter(torch.zeros(n_jepa, d_model))
        nn.init.xavier_uniform_(self.jepa_w)
        self.jepa_ln_out = nn.LayerNorm(d_model)

        self.extra_projs = nn.ModuleList(
            [nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, d_model), nn.LayerNorm(d_model)) for dim in extra_dims]
        )
        n_tok = 1 + n_jepa + len(extra_dims)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mod_emb = nn.Parameter(torch.randn(1, n_tok, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model * 2)
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.reg_out = nn.Linear(d_model, 5)
        self.tier_out = nn.Linear(d_model, 3)

    def forward(self, jepa_toks: torch.Tensor, extras: list[torch.Tensor]):
        jt = self.jepa_drop(self.jepa_ln_in(jepa_toks))
        jt = self.jepa_ln_out(torch.einsum("bmd,mdk->bmk", jt, self.jepa_w) + self.jepa_b)
        extra_toks = torch.stack([proj(x) for x, proj in zip(extras, self.extra_projs, strict=True)], dim=1)
        cls = self.cls_tok.expand(jepa_toks.size(0), -1, -1)
        seq = torch.cat([cls, jt, extra_toks], dim=1) + self.mod_emb
        out = self.encoder(seq)
        pooled = self.norm(torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=-1))
        h = self.head(pooled)
        return self.reg_out(h), self.tier_out(h)


def run_moljepa_native_transformer(feats: dict, c6a_fold: np.ndarray, data: dict) -> dict:
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    jepa_keys = sorted(k for k in feats if k.startswith("moljepa_") and feats[k].shape[1] == 512)
    print(f"Native Mol-JEPA Transformer using {len(jepa_keys)} raw 512-d tokens: {jepa_keys}", flush=True)
    X_jepa = np.stack([feats[k].astype(np.float32) for k in jepa_keys], axis=1)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_p = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 40, 256
    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        ex_tr, ex_va, ex_te = [], [], []
        emb_blocks = ["u2_vac_mean_boltz", "u2_dock_all15_cnn", "chemeleon", "oa_mega_emb", "oa_fp_mlp_emb"]
        for bk in sorted(feats):
            if bk.startswith("boltz2_emb_"):
                emb_blocks.append(bk)
        for bname in emb_blocks:
            src = feats[bname].astype(np.float32)
            mu = src[tr_idx].mean(axis=0, keepdims=True)
            sd = np.maximum(src[tr_idx].std(axis=0, keepdims=True), 1e-4)
            ex_tr.append(np.clip((src[tr_idx] - mu) / sd, -6.0, 6.0))
            ex_va.append(np.clip((src[va_idx] - mu) / sd, -6.0, 6.0))
            ex_te.append(np.clip((src[te_idx] - mu) / sd, -6.0, 6.0))
        dom_mat = feats["adme_domain"] if "boltz2_scores_all" not in feats else np.hstack([feats["adme_domain"], feats["boltz2_scores_all"]]).astype(np.float32)
        for mat in (
            feats["rdkit_2d"],
            dom_mat,
            np.hstack([feats["oa_preds_all"], feats["oa_mega_preds"]]),
            np.hstack([feats["dock_phys_all"], c6a_fold[k]]),
        ):
            a, b, c = _qt_fit(mat[tr_idx], mat[va_idx], mat[te_idx], seed=42 + k)
            ex_tr.append(a); ex_va.append(b); ex_te.append(c)

        extra_dims = [x.shape[1] for x in ex_tr]
        jt_tr = torch.from_numpy(X_jepa[tr_idx]).to(dev)
        jt_va = torch.from_numpy(X_jepa[va_idx]).to(dev)
        jt_te = torch.from_numpy(X_jepa[te_idx]).to(dev)
        ex_tr_t = [torch.from_numpy(x).to(dev) for x in ex_tr]
        ex_va_t = [torch.from_numpy(x).to(dev) for x in ex_va]
        ex_te_t = [torch.from_numpy(x).to(dev) for x in ex_te]

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_all = data["L"][tr_idx].copy()
        hi_all = data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        tgt_w_t = torch.tensor([1.30, 1.15, 1.00, 1.40, 0.55], dtype=torch.float32, device=dev)
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx]
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=500 + k)
        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)

            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_t = torch.from_numpy(in_tr).to(dev)
            in_va_t = torch.from_numpy(in_va).to(dev)
            y_in_va = y_ev_orig[in_va]
            tier_in_va = tier_all[in_va]

            torch.manual_seed(777 + 100 * k + s)
            model = MultiModalTokenTransformer(extra_dims, d_model=256, n_jepa=len(jepa_keys), drop=0.28).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_e, best_ce = np.full(5, np.inf), np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            for ep in range(1, epochs + 1):
                model.train()
                perm = torch.randperm(len(in_tr), device=dev)
                for start in range(0, len(in_tr), bs):
                    bi = perm[start : start + bs]
                    gi = in_tr_t[bi]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pz, tl = model(jt_tr[gi], [x[gi] for x in ex_tr_t])
                        err = torch.where(hl_t[bi], F.relu(lo_z[bi] - pz), torch.zeros_like(pz)) + torch.where(hh_t[bi], F.relu(pz - hi_z[bi]), torch.zeros_like(pz))
                        denom = wt_t[bi].sum(dim=0).clamp(min=1e-4)
                        loss = (tgt_w_t * ((wt_t[bi] * err).sum(dim=0) / denom)).sum()
                        mt = ty_t[bi] >= 0
                        if mt.any():
                            loss = loss + 0.15 * F.cross_entropy(tl[mt], ty_t[bi][mt])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    with torch.inference_mode():
                        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                            p_iv, tl_iv = model(jt_tr[in_va_t], [x[in_va_t] for x in ex_tr_t])
                        iv_r = (p_iv.float() * sc_t + med_t).cpu().numpy()
                        iv_r[:, 3] = np.clip(np.expm1(np.clip(iv_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                        imp_j = []
                        for j in range(5):
                            mj = np.isfinite(y_in_va[:, j])
                            if mj.any():
                                ej = float(np.mean(np.abs(iv_r[mj, j] - y_in_va[mj, j])))
                                if ej < best_e[j]:
                                    best_e[j] = ej
                                    imp_j.append(j)
                        t_imp = False
                        mt = tier_in_va >= 0
                        if mt.any():
                            ce = float(F.cross_entropy(tl_iv.float()[mt], torch.from_numpy(tier_in_va[mt]).to(dev)).item())
                            if ce < best_ce:
                                best_ce = ce
                                t_imp = True
                        if imp_j or t_imp:
                            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                                p_ov, tl_ov = model(jt_va, ex_va_t)
                                p_ot, tl_ot = model(jt_te, ex_te_t)
                            ov_r = (p_ov.float() * sc_t + med_t).cpu().numpy()
                            ot_r = (p_ot.float() * sc_t + med_t).cpu().numpy()
                            ov_r[:, 3] = np.clip(np.expm1(np.clip(ov_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                            ot_r[:, 3] = np.clip(np.expm1(np.clip(ot_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                            for j in imp_j:
                                best_va_r[:, j] = ov_r[:, j]
                                best_te_r[:, j] = ot_r[:, j]
                            if t_imp:
                                best_va_p = F.softmax(tl_ov.float(), dim=-1).cpu().numpy()
                                best_te_p = F.softmax(tl_ot.float(), dim=-1).cpu().numpy()
            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_p += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  moljepa_native_trans fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), oof_pr[nov_idx][mhn].argmax(1)))
    dt = time.monotonic() - t0
    print(format_metrics_line("moljepa_native_trans", m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
    save_model_preds("moljepa_native_trans", oof[nov_idx], te_p.astype(np.float32), herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32))
    return {"model": "moljepa_native_trans", **m, "clf_logloss": ll, "clf_mcc_argmax": mcca, "sec": round(dt, 1)}


def main() -> None:
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    # Load ALL Mol-JEPA modalities natively (not just top 8)
    tmj = pq.read_table(FEATURES_DIR / "moljepa" / "ligands.parquet")
    mj_ids = np.array(tmj["ligand_id"].to_pylist(), dtype=object)
    mj_mods = np.array(tmj["modality"].to_pylist(), dtype=object)
    mj_embs = _fsl_to_f32(tmj["emb"])
    for mod in sorted(set(mj_mods.tolist())):
        if f"moljepa_{mod}" not in feats:
            mask = mj_mods == mod
            if int(mask.sum()) == len(data["all_ids"]):
                feats[f"moljepa_{mod}"] = _align(mj_ids[mask].tolist(), mj_embs[mask], data["all_ids"])
    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    oa_p = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_p.append(feats["oa_molformer_preds"])
    p_cb = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        oa_p.append(np.load(p_cb)["preds"].astype(np.float32))
    feats["oa_preds_all"] = np.hstack(oa_p).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]
    ]).astype(np.float32)

    row = run_moljepa_native_transformer(feats, c6a_fold, data)
    pd.DataFrame([row]).to_csv(EXP_DIR / "metrics_moljepa_native_trans.csv", index=False)


if __name__ == "__main__":
    main()
