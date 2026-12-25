"""Wave-F Stage-2 3D-UniMol2 + C2-Censored-Chain + Residual-Boosted TFMs (`wave_f_u2chain_causilo`, `wave_f_u2chain_kumo`).

100% strictly fold-pure (ZERO outer-val leakage!) upgrade combining THREE orthogonal breakthroughs:
1. Adds **3D SE(3) `Uni-Mol2 1.1B` `cf85`** (`ext_adme_unimol2_cf85_feats.npz`: 256 3D preds + 3072-d 3D embeddings)
   alongside 503k Mega-OA + 75.9k Ext-ADME + 281k hERG + MoLFormer-XL + 15/15 Boltz-2 + 5/5 Chai-1 + `local_sar_7f`!
2. Inside EACH outer fold `k`, fits a **4-fold cluster-disjoint inner-CV TabM-C2-Het** on the FULL `cf85 + 3D-UniMol2 +
   15 Boltz-2 + 5 Chai-1 + local_sar_7f + c6a_upgma7f` feature store using **C2 Differentiable Censored Loss** (harvesting
   ALL 3,458 `<`/`>` censored labels!) AND fits a **4-fold cluster-disjoint inner-CV Pure-3D CoFold LGBM** (`cofold_in`).
3. Feeds BOTH `anc_c2` (all 5 targets + 3 HetCDF probs!) AND `cofold_in` (all 5 targets!) AND `anc_c2 - cofold_in`
   disagreement into **Stage-2 Cross-Target-Chained Causilo & Kumo TFMs** (and on HLM/MDCK/PPB/RPTEC/hERG, directly
   tests Residual Boosting `y - anc_c2` vs Direct Target, saving BOTH `wave_f_u2chain_{causilo,kumo}` AND
   `wave_f_residboost_{causilo,kumo}` so our hard minimum-gain gate can pick strictly on honest 7-fold CV!).
"""

from __future__ import annotations

import gc
import os
import time
import warnings
from collections import Counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.config import MODELS_DIR

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import ALL_REG_TARGETS, CACHE_DIR, EXP_DIR
from feature_store import load_all_feature_blocks
from train_boltz2_specialists import B2_TARGET_PK, _svd_std_block
from train_causilo_kumo_v2 import _predict_kumo_n
from train_e2e_mol_cofold_net import _qt_block
from train_finetune_gnn import _cluster_inner_folds
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices
from train_wave_e_e2e_pillars import _gauss_cdf_tier_probs
from wave_f_utils import (
    evaluate_upgma7f_quad,
    format_quad_line,
    load_cf85_curated_slices,
    load_upgma7f_data,
    save_wave_f_preds,
    wave_f_invert_y,
    wave_f_transform_y,
)

warnings.filterwarnings("ignore")


def _fit_inner_c2_tabm_anchor(xtr_np, xva_np, xte_np, tr_idx, data, cluster_ids, dev, seed: int):
    """Strictly cluster-disjoint 4-fold inner-CV TabM-C2 on tr_idx (ZERO va_idx leakage!) -> (N_tr, 8), (N_va, 8), (N_te, 8)."""
    xtr_t = torch.from_numpy(xtr_np).to(dev)
    xva_t = torch.from_numpy(xva_np).to(dev)
    xte_t = torch.from_numpy(xte_np).to(dev)

    cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
    cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
    cl_w /= np.mean(cl_w)
    lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
    w_all = data["W"][tr_idx].copy() * cl_w[:, None]
    w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
    w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
    y_ev_orig = data["y_eval"][tr_idx].copy()
    y_ev_all = y_ev_orig.copy()
    for arr in (lo_all, hi_all, y_ev_all):
        f1 = np.isfinite(arr[:, 1]); arr[f1, 1] = np.clip(arr[f1, 1], -1.6, 1.85)
        f3 = np.isfinite(arr[:, 3]); arr[f3, 3] = np.log1p(np.clip(arr[f3, 3], 0.0, 99.0))
        f4 = np.isfinite(arr[:, 4]); arr[f4, 4] = np.clip(arr[f4, 4], -10.0, 105.0)
    tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

    n_inner, epochs, bs = 4, 45, 128
    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=seed)
    tgt_w_t = torch.tensor([1.45, 1.25, 1.00, 1.45, 0.90], dtype=torch.float32, device=dev)

    oof_tr = np.zeros((len(tr_idx), 8), dtype=np.float32)
    va_acc = np.zeros((len(xva_np), 8), dtype=np.float64)
    te_acc = np.zeros((len(xte_np), 8), dtype=np.float64)

    for s in range(n_inner):
        in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
        med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
        sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
        med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
        lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
        hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
        lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
        hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
        yh_raw_t = torch.from_numpy(y_ev_all[in_tr, 4]).to(dev)
        ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)
        in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
        y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

        torch.manual_seed(seed + 100 * s)
        rng = np.random.default_rng(seed + 100 * s)
        model = TabMModel(
            n_num_features=xtr_t.shape[1], cat_cardinalities=[], n_classes=6,
            backbone={"type": "MLP", "n_blocks": 3, "d_block": 384, "dropout": 0.25},
            bins=None, num_embeddings=None, arch_type="tabm", k=16, share_training_batches=True,
        ).to(dev)
        opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.5e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

        best_err = np.full(5, np.inf)
        best_ce = np.inf
        b_iv = np.zeros((len(in_va), 8), dtype=np.float32)
        b_va = np.zeros((len(xva_np), 8), dtype=np.float32)
        b_te = np.zeros((len(xte_np), 8), dtype=np.float32)

        @torch.no_grad()
        def _ev(Xt):
            out = model(Xt, None)
            out_r_k = out[:, :, :5] * sc_t[None, None, :] + med_t[None, None, :]
            pr_k = _gauss_cdf_tier_probs(out_r_k[:, :, 4], F.softplus(out[:, :, 5]) * 15.0 + 8.0).mean(dim=1)
            out_r = out_r_k.mean(dim=1)
            out_r[:, 3] = torch.clamp(torch.expm1(torch.clamp(out_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
            return out_r.cpu().numpy(), pr_k.cpu().numpy()

        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(len(in_tr))
            for st in range(0, len(in_tr), bs):
                bi = perm[st : st + bs]
                bi_t = torch.from_numpy(bi).to(dev)
                opt.zero_grad(set_to_none=True)
                out = model(xtr_t[in_tr_t[bi_t]], None)
                pz = out[:, :, :5]
                err = torch.where(hl_t[bi_t, None, :], F.relu(lo_z[bi_t, None, :] - pz), torch.zeros_like(pz)) + torch.where(
                    hh_t[bi_t, None, :], F.relu(pz - hi_z[bi_t, None, :]), torch.zeros_like(pz)
                )
                wm = wt_t[bi_t, None, :].expand_as(err)
                loss = (tgt_w_t * ((wm * err).sum(dim=(0, 1)) / wm.sum(dim=(0, 1)).clamp(min=1e-4))).sum()
                mu_h = pz[:, :, 4] * sc_t[4] + med_t[4]
                sig_h = F.softplus(out[:, :, 5]) * 15.0 + 8.0
                yh = yh_raw_t[bi_t]
                mh_b = torch.isfinite(yh)
                if mh_b.any():
                    loss = loss + 0.06 * (0.5 * ((yh[mh_b, None] - mu_h[mh_b]) / sig_h[mh_b]) ** 2 + torch.log(sig_h[mh_b])).mean()
                mt = ty_t[bi_t] >= 0
                if mt.any():
                    loss = loss + 0.20 * F.nll_loss(torch.log(_gauss_cdf_tier_probs(mu_h[mt], sig_h[mt]).mean(dim=1).clamp(min=1e-6)), ty_t[bi_t][mt])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 15 and (ep % 3 == 0 or ep == epochs):
                model.eval()
                ir, ip = _ev(xtr_t[in_va_t])
                imp_j = []
                for j in range(5):
                    mj = np.isfinite(y_iv[:, j])
                    if mj.any():
                        ej = float(np.mean(np.abs(ir[mj, j] - y_iv[mj, j])))
                        if ej < best_err[j]:
                            best_err[j] = ej
                            imp_j.append(j)
                t_imp = False
                mt = t_iv >= 0
                if mt.any():
                    ce = float(-np.mean(np.log(np.clip(ip[mt, t_iv[mt]], 1e-6, 1.0))))
                    if ce < best_ce:
                        best_ce = ce
                        t_imp = True
                if imp_j or t_imp:
                    vr, vp = _ev(xva_t)
                    tr_, tp = _ev(xte_t)
                    for j in imp_j:
                        b_iv[:, j] = ir[:, j]; b_va[:, j] = vr[:, j]; b_te[:, j] = tr_[:, j]
                    if t_imp:
                        b_iv[:, 5:8] = ip; b_va[:, 5:8] = vp; b_te[:, 5:8] = tp

        oof_tr[in_va] = b_iv
        va_acc += b_va / n_inner
        te_acc += b_te / n_inner
        del model
        torch.cuda.empty_cache()

    return oof_tr, va_acc.astype(np.float32), te_acc.astype(np.float32)


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_upgma7f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    for k_e, k_p, fn in (
        ("oa_mega_emb", "oa_mega_preds", "oneadmet_mega_chemeleon_cf85_feats.npz"),
        ("oa_fp_mlp_emb", "oa_fp_mlp_preds", "oneadmet_fp_mlp_cf85_feats.npz"),
        ("ext_adme_ch_emb", "ext_adme_ch_preds", "ext_adme_chemeleon_cf85_feats.npz"),
        ("ext_herg_ch_emb", "ext_herg_ch_preds", "ext_herg_central_cf85_feats.npz"),
        ("ext_adme_mf_emb", "ext_adme_mf_preds", "ext_adme_molformer_cf85_feats.npz"),
        ("ext_adme_u2_emb", "ext_adme_u2_preds", "ext_adme_unimol2_cf85_feats.npz"),
    ):
        pf = CACHE_DIR / fn
        assert pf.exists(), f"Missing {pf}!"
        d_ = np.load(pf)
        feats[k_e] = d_["emb"].astype(np.float32)
        feats[k_p] = d_["preds"].astype(np.float32)
    print(f"[Wave-F Stage-2 U2Chain] Loaded ALL 6 cf85 caches incl. 3D Uni-Mol2 1.1B ({feats['ext_adme_u2_emb'].shape})", flush=True)

    c6a_fold = np.load(CACHE_DIR / "c6a_upgma7f.npz")["c6a_fold"]
    lsar_fold = np.load(CACHE_DIR / "local_sar_7f.npz")["local_sar_fold"]
    pslices = _build_pocket_slices()
    curated = load_cf85_curated_slices()

    # Add curated 3D Uni-Mol2 cf85 task predictions per endpoint!
    d_u2 = np.load(CACHE_DIR / "ext_adme_unimol2_cf85_feats.npz", allow_pickle=True)
    u2_tnames = [str(x) for x in d_u2["task_names"]]
    u2_P = d_u2["preds"].astype(np.float32)
    from train_wave_e_cpu_families import FIXED_CURATED_KEYWORDS
    for tgt, kws in FIXED_CURATED_KEYWORDS.items():
        idx = [i for i, n in enumerate(u2_tnames) if any(k in n.lower() for k in kws)]
        if idx:
            curated[tgt] = np.hstack([curated[tgt], u2_P[:, idx]]).astype(np.float32)

    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    b2_all_emb = np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32)
    c1_all_emb = np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32)
    adme_dom = np.hstack([feats["adme_domain"], feats["boltz2_scores_all"], feats["chai1_scores_all"]]).astype(np.float32)
    scal_base = np.hstack([feats["rdkit_2d"], adme_dom, feats["drugclip_sims"], feats["sand_sims"], feats["u2_dock_shifts"]]).astype(np.float32)
    cur_union = np.hstack([curated[k] for k in sorted(curated)]).astype(np.float32)
    pure3d_base = np.hstack([feats["adme_domain"], feats["boltz2_scores_all"], feats["chai1_scores_all"], feats["rdkit_2d"]]).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    k_budget = (280, 300, 340, 260, 300)
    # 1) Direct cross-target-chained + UniMol2-3D + C2-anchor TFMs (`wave_f_u2chain_{causilo,kumo}`)
    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_oof, pr_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_k_oof, pr_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    clf_c_oof, clf_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    clf_k_oof, clf_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    # 2) True Residual-Boosted TFMs (`y_res = y - anc_c2` -> `anc_c2 + pred_res`, `wave_f_residboost_{causilo,kumo}`)
    oof_rc, te_rc = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_rk, te_rk = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    kumo_cache: dict = {}

    anc_svd_sources = [
        (feats["chemeleon"], 48), (feats["oa_mega_emb"], 64), (feats["ext_adme_ch_emb"], 48),
        (feats["ext_adme_mf_emb"], 40), (feats["ext_adme_u2_emb"], 48), (feats["ext_herg_ch_emb"], 32),
        (feats["u2_vac_mean_boltz"], 48), (feats["u2_dock_all15_cnn"], 48), (b2_all_emb, 64), (c1_all_emb, 64),
    ]

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        # 1. Strictly cluster-disjoint inner-CV TabM-C2 anchor (harvests ALL 3,458 censored rows + UniMol2 3D!)
        scal_k = np.hstack([scal_base, c6a_fold[k], lsar_fold[k]]).astype(np.float32)
        p_tr, p_va, p_te = [], [], []
        for si, mat in enumerate((scal_k, cur_union)):
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=9142 + 17 * si + k)
            p_tr.append(a); p_va.append(b); p_te.append(c)
        for si, (src, nc) in enumerate(anc_svd_sources):
            a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=9342 + 13 * si + k)
            p_tr.append(a); p_va.append(b); p_te.append(c)
        anc_tr, anc_va, anc_te = _fit_inner_c2_tabm_anchor(
            np.hstack(p_tr).astype(np.float32), np.hstack(p_va).astype(np.float32), np.hstack(p_te).astype(np.float32),
            tr_idx, data, cluster_ids, dev, seed=9500 + k,
        )
        del p_tr, p_va, p_te

        # 2. Strictly cluster-disjoint inner-CV Pure-3D CoFold LGBM anchor (5 targets -> gives CoFold vs Multimodal disagreement!)
        sub_3d = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=4, seed=9600 + k)
        b2_tr3, b2_va3, b2_te3 = _svd_std_block(b2_all_emb, tr_idx, va_idx, te_idx, nc=48, seed=9610 + k)
        c1_tr3, c1_va3, c1_te3 = _svd_std_block(c1_all_emb, tr_idx, va_idx, te_idx, nc=48, seed=9620 + k)
        x3_tr = np.hstack([pure3d_base[tr_idx], b2_tr3, c1_tr3]).astype(np.float32)
        x3_va = np.hstack([pure3d_base[va_idx], b2_va3, c1_va3]).astype(np.float32)
        x3_te = np.hstack([pure3d_base[te_idx], b2_te3, c1_te3]).astype(np.float32)
        cf_tr = np.zeros((len(tr_idx), 5), dtype=np.float32)
        cf_va = np.zeros((len(va_idx), 5), dtype=np.float64)
        cf_te = np.zeros((n_te, 5), dtype=np.float64)
        for j in range(5):
            for s in range(4):
                in_tr = (sub_3d != s) & np.isfinite(y_eval[tr_idx, j])
                in_va = sub_3d == s
                yt3 = np.log1p(np.clip(y_eval[tr_idx[in_tr], j], 0.0, 99.0)) if j == 3 else y_eval[tr_idx[in_tr], j]
                m3 = lgb.LGBMRegressor(objective="regression_l1", n_estimators=320, learning_rate=0.035, num_leaves=23, min_child_samples=30, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=9650 + 17 * s + k + j, verbose=-1)
                m3.fit(x3_tr[in_tr], yt3)
                p_iv = m3.predict(x3_tr[in_va]); p_v = m3.predict(x3_va); p_t = m3.predict(x3_te)
                if j == 3:
                    p_iv = np.clip(np.expm1(np.clip(p_iv, -1.0, 5.0)), 0.0, 99.0)
                    p_v = np.clip(np.expm1(np.clip(p_v, -1.0, 5.0)), 0.0, 99.0)
                    p_t = np.clip(np.expm1(np.clip(p_t, -1.0, 5.0)), 0.0, 99.0)
                cf_tr[in_va, j] = p_iv.astype(np.float32)
                cf_va[:, j] += p_v / 4.0
                cf_te[:, j] += p_t / 4.0
        cf_va, cf_te = cf_va.astype(np.float32), cf_te.astype(np.float32)
        # Disagreement features (C2-Multimodal minus Pure-3D CoFold) -> 18 pinned cross-target/C2-anchor features!
        ch_tr = np.hstack([anc_tr, cf_tr, anc_tr[:, :5] - cf_tr]).astype(np.float32)
        ch_va = np.hstack([anc_va, cf_va, anc_va[:, :5] - cf_va]).astype(np.float32)
        ch_te = np.hstack([anc_te, cf_te, anc_te[:, :5] - cf_te]).astype(np.float32)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
            u2_key = TARGET_U2_DOCK[tgt]
            mj_mat = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA[tgt]]).astype(np.float32)
            pocket_phys = np.hstack([feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]]]).astype(np.float32)
            pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
            nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
            pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)

            X_d = np.hstack([adme_dom, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])], feats["rdkit_2d"], curated[tgt], c6a_fold[k], lsar_fold[k]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr, s_va, s_te = [], [], []
            svd_specs = [
                (feats["chemeleon"], 40), (feats["oa_mega_emb"], 48), (feats["ext_adme_ch_emb"], 36),
                (feats["ext_adme_mf_emb"], 32), (feats["ext_adme_u2_emb"], 40), (feats["oa_fp_mlp_emb"], 24),
                (feats[u2_key], 40), (feats["u2_vac_mean_boltz"], 40), (mj_mat, 40), (feats["fp_ecfp4"], 40),
            ]
            if j == 4:
                svd_specs.append((feats["ext_herg_ch_emb"], 36))
            for si, (src, nc) in enumerate(svd_specs):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=9742 + 13 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            b2_tgt = [feats[f"boltz2_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt:
                a, b, c = _svd_std_block(np.hstack(b2_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=9842 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            a, b, c = _svd_std_block(b2_all_emb, tr_idx, va_idx, te_idx, nc=48, seed=9872 + k + j)
            s_tr.append(a); s_va.append(b); s_te.append(c)
            a, b, c = _svd_std_block(c1_all_emb, tr_idx, va_idx, te_idx, nc=64, seed=9892 + k + j)
            s_tr.append(a); s_va.append(b); s_te.append(c)

            if j == 3:
                xtr = np.hstack([X_d[tr_idx], *s_tr, ch_tr]).astype(np.float32)
                xva = np.hstack([X_d[va_idx], *s_va, ch_va]).astype(np.float32)
                xte = np.hstack([X_d[te_idx], *s_te, ch_te]).astype(np.float32)
                n_pin = 0
            else:
                xtr = np.hstack([ch_tr, X_d[tr_idx], *s_tr]).astype(np.float32)
                xva = np.hstack([ch_va, X_d[va_idx], *s_va]).astype(np.float32)
                xte = np.hstack([ch_te, X_d[te_idx], *s_te]).astype(np.float32)
                n_pin = ch_tr.shape[1]

            mj = np.isfinite(y_eval[tr_idx, j])
            y_fit_t, tfm = wave_f_transform_y(y_eval[tr_idx, j][mj], j=j, seed=9942 + k + j)

            imp = np.zeros(xtr.shape[1], dtype=np.float64)
            for s_lgb in (0, 1):
                m_sel = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=280, learning_rate=0.04, num_leaves=23,
                    min_child_samples=30, subsample=0.8, colsample_bytree=0.45, n_jobs=16,
                    random_state=9942 + 41 * s_lgb + k + j, verbose=-1,
                )
                m_sel.fit(xtr[mj], y_fit_t)
                imp += m_sel.booster_.feature_importance(importance_type="gain")
            if n_pin > 0:
                cols = np.sort(np.concatenate([np.arange(n_pin, dtype=np.int64), n_pin + np.argsort(-imp[n_pin:])[: min(k_budget[j] - n_pin, xtr.shape[1] - n_pin)]]))
            else:
                cols = np.sort(np.argsort(-imp)[: min(k_budget[j], xtr.shape[1])])

            # A. Direct Cross-Target-Chained + UniMol2-3D + C2-Anchor Causilo & Kumo!
            if j == 4:
                pc_vt, pc_tt, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], seed=9942 + k, lo_cut=30.0, hi_cut=70.0)
                pk_vt, pk_tt, qkv, qkt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=9942 + k, num_estimators=16, lo_cut=30.0, hi_cut=70.0)
                pr_c_oof[va_idx] = qcv; pr_c_te += qct / n_folds
                pr_k_oof[va_idx] = qkv; pr_k_te += qkt / n_folds
                mt_h = np.isfinite(herg_tier[tr_idx])
                yh_cls = herg_tier[tr_idx][mt_h].astype(int)
                ccv, cct = _predict_causilo(xtr[mt_h][:, cols], yh_cls, xva[:, cols], xte[:, cols], is_clf=True, seed=9942 + k)
                ckv, ckt = _predict_kumo_n(xtr[mt_h][:, cols], yh_cls, xva[:, cols], xte[:, cols], is_clf=True, model_cache=kumo_cache, seed=9942 + k, num_estimators=16)
                clf_c_oof[va_idx] = ccv; clf_c_te += cct / n_folds
                clf_k_oof[va_idx] = ckv; clf_k_te += ckt / n_folds
            else:
                pc_vt, pc_tt = _predict_causilo(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, seed=9942 + k)
                pk_vt, pk_tt = _predict_kumo_n(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=9942 + k, num_estimators=16)
            oof_c[va_idx, j] = wave_f_invert_y(pc_vt, tfm, j); te_c[:, j] += wave_f_invert_y(pc_tt, tfm, j) / n_folds
            oof_k[va_idx, j] = wave_f_invert_y(pk_vt, tfm, j); te_k[:, j] += wave_f_invert_y(pk_tt, tfm, j) / n_folds

            # B. True Stage-2 Residual Boosting (`y_res = y_target_space - anc_c2_target_space`)!
            if j == 3:
                y_r_tr = np.log1p(np.clip(y_eval[tr_idx, j][mj], 0.0, 99.0)) - np.log1p(np.clip(anc_tr[mj, j], 0.0, 99.0))
                b_va_s = np.log1p(np.clip(anc_va[:, j], 0.0, 99.0))
                b_te_s = np.log1p(np.clip(anc_te[:, j], 0.0, 99.0))
            else:
                y_r_tr = y_eval[tr_idx, j][mj] - anc_tr[mj, j]
                b_va_s = anc_va[:, j]
                b_te_s = anc_te[:, j]
            rc_v, rc_t = _predict_causilo(xtr[mj][:, cols], y_r_tr.astype(np.float32), xva[:, cols], xte[:, cols], is_clf=False, seed=10142 + k)
            rk_v, rk_t = _predict_kumo_n(xtr[mj][:, cols], y_r_tr.astype(np.float32), xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=10142 + k, num_estimators=16)
            if j == 3:
                oof_rc[va_idx, j] = np.clip(np.expm1(np.clip(b_va_s + rc_v, -1.0, 5.0)), 0.0, 99.0)
                te_rc[:, j] += np.clip(np.expm1(np.clip(b_te_s + rc_t, -1.0, 5.0)), 0.0, 99.0) / n_folds
                oof_rk[va_idx, j] = np.clip(np.expm1(np.clip(b_va_s + rk_v, -1.0, 5.0)), 0.0, 99.0)
                te_rk[:, j] += np.clip(np.expm1(np.clip(b_te_s + rk_t, -1.0, 5.0)), 0.0, 99.0) / n_folds
            else:
                oof_rc[va_idx, j] = b_va_s + rc_v; te_rc[:, j] += (b_te_s + rc_t) / n_folds
                oof_rk[va_idx, j] = b_va_s + rk_v; te_rk[:, j] += (b_te_s + rk_t) / n_folds

        print(f"  [Wave-F Stage-2 U2Chain + ResidBoost] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    rows = []
    for nm, oo, te, po, pt, co, ct in (
        ("wave_f_u2chain_causilo", oof_c, te_c, pr_c_oof, pr_c_te, clf_c_oof, clf_c_te),
        ("wave_f_u2chain_kumo", oof_k, te_k, pr_k_oof, pr_k_te, clf_k_oof, clf_k_te),
        ("wave_f_residboost_causilo", oof_rc, te_rc, None, None, None, None),
        ("wave_f_residboost_kumo", oof_rk, te_rk, None, None, None, None),
    ):
        q = evaluate_upgma7f_quad(oo, data, probs_all=po, tier_pred=bayes_expected_mcc_decode(po) if po is not None else None)
        print(format_quad_line(nm, q, sec=dt), flush=True)
        save_wave_f_preds(nm, oo, te.astype(np.float32), herg_probs_all=po, herg_probs_test=pt.astype(np.float32) if pt is not None else None, herg_probs_clf_all=co, herg_probs_clf_test=ct.astype(np.float32) if ct is not None else None)
        rows.append({"model": nm, **q["TestIW"], "HiIW_MA_RAE": q["HiIW"]["MA_RAE"], "HiIW_MCC": q["HiIW"]["hERG_MCC"], "All6509_MA_RAE": q["All6509"]["MA_RAE"], "Nov824_MA_RAE": q["Nov824"]["MA_RAE"]})
    pd.DataFrame(rows).to_csv(EXP_DIR / "metrics_wave_f_stage2.csv", index=False)


if __name__ == "__main__":
    main()
