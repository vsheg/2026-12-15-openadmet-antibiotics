"""Wave-F C2-Censored Pillar (`wave_f_tabm_c2_cf85`): Unified 7-Fold BatchEnsemble TabM-16 on ALL 6,509 + 3,458 Censored Rows!

Directly harvests the 1,628 censored HLM, 360 censored MDCK, 664 censored PPB, and 806 censored RPTEC rows that
Causilo & Kumo throw away (`finite(y_eval) == eq_only`), powered by:
- Exact-clone-free `cf85` (503k Mega-OA + 75.9k Ext-ADME + 281k hERG + 109k FP-MLP + MoLFormer-XL + 3D SE(3) Uni-Mol2 1.1B!)
- ALL 15/15 Boltz-2 + ALL 5/5 Chai-1 + 84 3D phys + `local_sar_7f` + cluster-OOF `c6a_upgma7f`
- C2 Differentiable Bounded Censored Loss (`ReLU(L - y_hat) + ReLU(y_hat - U)`) + Heteroscedastic Gaussian-CDF `hERG_Tier`!
"""

from __future__ import annotations

import gc
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import CACHE_DIR, EXP_DIR
from feature_store import load_all_feature_blocks
from train_boltz2_specialists import _svd_std_block
from train_e2e_mol_cofold_net import _qt_block
from train_finetune_gnn import _cluster_inner_folds
from train_wave_e_e2e_pillars import _gauss_cdf_tier_probs
from wave_f_utils import (
    evaluate_upgma7f_quad,
    format_quad_line,
    load_cf85_curated_slices,
    load_upgma7f_data,
    save_wave_f_preds,
)

warnings.filterwarnings("ignore")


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
    ):
        d_ = np.load(CACHE_DIR / fn)
        feats[k_e] = d_["emb"].astype(np.float32)
        feats[k_p] = d_["preds"].astype(np.float32)
    p_u2 = CACHE_DIR / "ext_adme_unimol2_cf85_feats.npz"
    if p_u2.exists():
        d_u2 = np.load(p_u2)
        feats["ext_adme_u2_emb"] = d_u2["emb"].astype(np.float32)
        feats["ext_adme_u2_preds"] = d_u2["preds"].astype(np.float32)
        print(f"[Wave-F TabM-C2] Loaded 3D SE(3) Uni-Mol2 cf85: preds={feats['ext_adme_u2_preds'].shape} emb={feats['ext_adme_u2_emb'].shape}", flush=True)

    curated = load_cf85_curated_slices()
    c6a_fold = np.load(CACHE_DIR / "c6a_upgma7f.npz")["c6a_fold"]
    lsar_fold = np.load(CACHE_DIR / "local_sar_7f.npz")["local_sar_fold"]

    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    b2_all_emb = np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32)
    c1_all_emb = np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32)

    scal_parts = [
        feats["rdkit_2d"], feats["adme_domain"], feats["boltz2_scores_all"], feats["chai1_scores_all"],
        feats["drugclip_sims"], feats["sand_sims"], feats["u2_dock_shifts"],
    ]
    cur_union = np.hstack([curated[k] for k in sorted(curated)]).astype(np.float32)
    if "ext_adme_u2_preds" in feats:
        cur_union = np.hstack([cur_union, feats["ext_adme_u2_preds"]]).astype(np.float32)
    scal_base = np.hstack(scal_parts).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)
    tgt_w_t = torch.tensor([1.45, 1.25, 1.00, 1.45, 0.90], dtype=torch.float32, device=dev)

    svd_sources = [
        (feats["chemeleon"], 48), (feats["oa_mega_emb"], 64), (feats["ext_adme_ch_emb"], 48),
        (feats["ext_adme_mf_emb"], 40), (feats["ext_herg_ch_emb"], 32), (feats["u2_vac_mean_boltz"], 48),
        (feats["u2_dock_all15_cnn"], 48), (b2_all_emb, 64), (c1_all_emb, 64),
    ]
    if "ext_adme_u2_emb" in feats:
        svd_sources.append((feats["ext_adme_u2_emb"], 48))

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        scal_k = np.hstack([scal_base, c6a_fold[k], lsar_fold[k]]).astype(np.float32)
        parts_tr, parts_va, parts_te = [], [], []
        for si, mat in enumerate((scal_k, cur_union)):
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=8142 + 17 * si + k)
            parts_tr.append(a); parts_va.append(b); parts_te.append(c)
        for si, (src, nc) in enumerate(svd_sources):
            a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=8342 + 13 * si + k)
            parts_tr.append(a); parts_va.append(b); parts_te.append(c)

        xtr_t = torch.from_numpy(np.hstack(parts_tr).astype(np.float32)).to(dev)
        xva_t = torch.from_numpy(np.hstack(parts_va).astype(np.float32)).to(dev)
        xte_t = torch.from_numpy(np.hstack(parts_te).astype(np.float32)).to(dev)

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

        n_inner, epochs, bs = 5, 55, 128
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=8600 + k)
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
            yh_raw_t = torch.from_numpy(y_ev_all[in_tr, 4]).to(dev)
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(8742 + 100 * k + s)
            rng = np.random.default_rng(8742 + 100 * k + s)
            model = TabMModel(
                n_num_features=xtr_t.shape[1], cat_cardinalities=[], n_classes=6,
                backbone={"type": "MLP", "n_blocks": 3, "d_block": 384, "dropout": 0.25},
                bins=None, num_embeddings=None, arch_type="tabm", k=16, share_training_batches=True,
            ).to(dev)
            opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.5e-3, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

            best_err = np.full(5, np.inf)
            best_ce = np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_tabm(X_t: torch.Tensor):
                out = model(X_t, None)
                out_r_k = out[:, :, :5] * sc_t[None, None, :] + med_t[None, None, :]
                mu_h_k = out_r_k[:, :, 4]
                sig_h_k = F.softplus(out[:, :, 5]) * 15.0 + 8.0
                pr_k = _gauss_cdf_tier_probs(mu_h_k, sig_h_k).mean(dim=1)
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
                        probs_h = _gauss_cdf_tier_probs(mu_h[mt], sig_h[mt])
                        loss = loss + 0.20 * F.nll_loss(torch.log(probs_h.mean(dim=1).clamp(min=1e-6)), ty_t[bi_t][mt])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 15 and (ep % 3 == 0 or ep == epochs):
                    model.eval()
                    iv_r, iv_p = _eval_tabm(xtr_t[in_va_t])
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_iv[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_r[mj, j] - y_iv[mj, j])))
                            if ej < best_err[j]:
                                best_err[j] = ej
                                imp_j.append(j)
                    t_imp = False
                    mt = t_iv >= 0
                    if mt.any():
                        ce = float(-np.mean(np.log(np.clip(iv_p[mt, t_iv[mt]], 1e-6, 1.0))))
                        if ce < best_ce:
                            best_ce = ce
                            t_imp = True
                    if imp_j or t_imp:
                        ov_r, ov_p = _eval_tabm(xva_t)
                        ot_r, ot_p = _eval_tabm(xte_t)
                        for j in imp_j:
                            best_va_r[:, j] = ov_r[:, j]
                            best_te_r[:, j] = ot_r[:, j]
                        if t_imp:
                            best_va_p = ov_p
                            best_te_p = ot_p

            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  [Wave-F TabM-C2] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    q = evaluate_upgma7f_quad(oof, data, probs_all=oof_pr, tier_pred=bayes_expected_mcc_decode(oof_pr))
    print(format_quad_line("wave_f_tabm_c2_cf85", q, sec=time.monotonic() - t0), flush=True)
    save_wave_f_preds("wave_f_tabm_c2_cf85", oof, te_reg.astype(np.float32), herg_probs_all=oof_pr, herg_probs_test=te_pr.astype(np.float32))
    pd.DataFrame([{"model": "wave_f_tabm_c2_cf85", **q["TestIW"], "HiIW_MA_RAE": q["HiIW"]["MA_RAE"], "HiIW_MCC": q["HiIW"]["hERG_MCC"], "All6509_MA_RAE": q["All6509"]["MA_RAE"], "Nov824_MA_RAE": q["Nov824"]["MA_RAE"]}]).to_csv(EXP_DIR / "metrics_wave_f_tabm_c2.csv", index=False)


if __name__ == "__main__":
    main()
