"""Checkpoint #3 Upgrade — Pillar 3B: E2E GraphGPS CoFold v2 (`ckpt3_graphgps_v2`).

Exact faithful recipe of Checkpoint #3's orthogonal 6-layer PyG GraphGPS (`graphgps_cofold_ft`, 0.7611, hERG 0.5346):
  - 7-fold pure-novel Taylor-Butina (`98.2%` train/fold, 4-fold cluster-disjoint inner bag) + `100%` Full-Data Refit!
  - Upgraded to `ext_adme_plus_graphgps_cf85.pt` (490-task ToxCast/Octant/ADME backbone) + ALL 15/15 Boltz-2
    + ALL 5/5 Chai-1 + 3D Uni-Mol2 cf85 + 84 3D/pH7.4 physics (ZERO gnina/prolif/drugclip/sand/c6a!).
"""

from __future__ import annotations

import os
import time
from collections import Counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss, matthews_corrcoef
from torch_geometric.data import Batch

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    CACHE_DIR,
    PREDS_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
)
from common import (
    GraphGPSBackbone,
    GraphGPSCoFoldNet,
    _cluster_inner_folds,
    _ord_to_probs,
    _qt_block,
    _std_clip,
    featurize_smiles_parallel,
    load_all_wave_g_transfer_pool,
)
from feature_store import load_all_feature_blocks


def _fit_bag_split(
    tr_idx, va_idx, te_idx, pb_graphs, emb_sources, scal_sources, data, cluster_ids, bb_sd, dev, fold_seed,
    n_inner=4, epochs=24, bs=64,
):
    m_tr, m_va, m_te = [], [], []
    for src in emb_sources:
        a, b, c = _std_clip(src, tr_idx, va_idx, te_idx)
        m_tr.append(a); m_va.append(b); m_te.append(c)
    for mat in scal_sources:
        a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=fold_seed)
        m_tr.append(a); m_va.append(b); m_te.append(c)

    tok_dims = [x.shape[1] for x in m_tr]
    m_tr_t = [torch.from_numpy(x).to(dev) for x in m_tr]
    m_va_t = [torch.from_numpy(x).to(dev) for x in m_va]
    m_te_t = [torch.from_numpy(x).to(dev) for x in m_te]
    va_graphs = [pb_graphs[i] for i in va_idx]
    te_graphs = [pb_graphs[i] for i in te_idx]

    cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
    cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
    cl_w /= np.mean(cl_w)
    lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
    w_all = data["W"][tr_idx].copy() * cl_w[:, None]
    w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
    w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
    y_ev_all = data["y_eval"][tr_idx].copy()
    y_ev_orig = data["y_eval"][tr_idx].copy()
    for arr in (lo_all, hi_all, y_ev_all):
        fin = np.isfinite(arr[:, 3])
        arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
    tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=fold_seed + 1000)
    va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((len(te_idx), 5))
    va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((len(te_idx), 3))
    tgt_w_t = torch.tensor([1.40, 1.15, 1.00, 1.50, 0.80], dtype=torch.float32, device=dev)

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

        in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
        in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
        in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
        y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

        torch.manual_seed(fold_seed * 100 + s)
        rng = np.random.default_rng(fold_seed * 100 + s)
        bb = GraphGPSBackbone(d_model=256, n_layers=6, heads=4, drop=0.15)
        bb.load_state_dict(bb_sd)
        model = GraphGPSCoFoldNet(bb, tok_dims, d_model=256, drop=0.28).to(dev)
        opt = torch.optim.AdamW([
            {"params": model.bb.parameters(), "lr": 1.2e-4, "weight_decay": 1.5e-2},
            {"params": [p for n_, p in model.named_parameters() if not n_.startswith("bb.")], "lr": 6.0e-4, "weight_decay": 2.0e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        best_err, best_ce = np.full(5, np.inf), np.inf
        best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((len(te_idx), 5), dtype=np.float32)
        best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((len(te_idx), 3), 1 / 3, dtype=np.float32)

        @torch.no_grad()
        def _eval_batch(graphs_list, mod_list, idx_tensor=None):
            rc, pc = [], []
            for st in range(0, len(graphs_list), 256):
                bg = Batch.from_data_list(graphs_list[st : st + 256]).to(dev)
                ml = [x[idx_tensor[st : st + 256]] for x in mod_list] if idx_tensor is not None else [x[st : st + 256] for x in mod_list]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, ol, cl = model(bg, ml)
                rc.append(pz.float() * sc_t + med_t)
                pc.append(_ord_to_probs(ol.float(), cl.float()))
            r_np = torch.cat(rc).cpu().numpy()
            r_np[:, 3] = np.clip(np.expm1(np.clip(r_np[:, 3], -1.0, 5.0)), 0.0, 99.0)
            return r_np, torch.cat(pc).cpu().numpy()

        for ep in range(1, epochs + 1):
            model.train()
            for p in model.bb.parameters():
                p.requires_grad_(ep > 2)
            perm = rng.permutation(len(in_tr))
            for st in range(0, len(in_tr), bs):
                bi = perm[st : st + bs]
                bg = Batch.from_data_list([in_tr_graphs[i] for i in bi]).to(dev)
                bi_t = torch.from_numpy(bi).to(dev)
                gi = in_tr_t[bi_t]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, ol, cl = model(bg, [x[gi] for x in m_tr_t])
                pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                    hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                )
                loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                mt = ty_t[bi_t] >= 0
                if mt.any():
                    yt_b = ty_t[bi_t][mt]
                    s1 = torch.sigmoid(ol_f[mt, 0])
                    s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                    l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                        s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                    )
                    loss = loss + 0.16 * l_ord + 0.12 * F.cross_entropy(cl_f[mt], yt_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                model.eval()
                iv_r, iv_p = _eval_batch(in_va_graphs, m_tr_t, in_va_t)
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
                    ov_r, ov_p = _eval_batch(va_graphs, m_va_t)
                    ot_r, ot_p = _eval_batch(te_graphs, m_te_t)
                    for j in imp_j:
                        best_va_r[:, j] = ov_r[:, j]
                        best_te_r[:, j] = ot_r[:, j]
                    if t_imp:
                        best_va_p, best_te_p = ov_p, ot_p

        va_r_bag += best_va_r / n_inner
        te_r_bag += best_te_r / n_inner
        va_p_bag += best_va_p / n_inner
        te_p_bag += best_te_p / n_inner
        del model
        torch.cuda.empty_cache()

    return va_r_bag, te_r_bag, va_p_bag, te_p_bag


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    P_all, embs = load_all_wave_g_transfer_pool()

    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    cofold_scal = np.hstack([
        feats["boltz2_scores_all"], feats["chai1_scores_all"],
        feats["adme_domain"], feats["adme_domain_v2"], feats["adme_domain_3d_conf"], feats["adme_domain_3d_dock"],
    ]).astype(np.float32)

    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = featurize_smiles_parallel(all_smis, nw=16)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    gps_ckpt = CACHE_DIR / "ext_adme_plus_graphgps_cf85.pt"
    assert gps_ckpt.exists(), f"Missing {gps_ckpt}"
    bb_sd = torch.load(gps_ckpt, map_location="cpu", weights_only=True)
    print(f"Ckpt3 GraphGPS v2 from {gps_ckpt.name}: {len(b2_keys)} Boltz-2 + {len(c1_keys)} Chai-1", flush=True)

    emb_sources = (
        [feats[ek] for ek in b2_keys + c1_keys + ["u2_dock_all15_cnn", "u2_vac_mean_boltz"]]
        + [embs[k_] for k_ in ("oa_mega_emb", "ext_ch_emb", "ext_mf_emb", "ext_gps_emb", "ext_u2_emb", "ext_herg_emb")]
    )
    scal_sources = [cofold_scal, P_all, feats["rdkit_2d"]]

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        vr, tr, vp, tp = _fit_bag_split(
            tr_idx, va_idx, te_idx, pb_graphs, emb_sources, scal_sources, data, cluster_ids, bb_sd, dev, fold_seed=600 + k
        )
        oof[va_idx], te_reg = vr, te_reg + tr / n_folds
        oof_pr[va_idx], te_pr = vp, te_pr + tp / n_folds
        print(f"  [Ckpt3 GraphGPS v2] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    # 100% Full-Data Refit (all 6,509 train molecules!)
    tk = time.monotonic()
    all_tr = np.arange(n_tr, dtype=np.int64)
    _, te_reg_full, _, te_pr_full = _fit_bag_split(
        all_tr, np.array([0], dtype=np.int64), te_idx, pb_graphs, emb_sources, scal_sources, data, cluster_ids, bb_sd, dev, fold_seed=777
    )
    print(f"  [Ckpt3 GraphGPS v2] 100% full-data refit done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    pn = np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)
    pn /= pn.sum(axis=1, keepdims=True)
    ll = float(log_loss(ht_n[mhn].astype(int), pn, labels=[0, 1, 2]))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(pn)))
    print(format_metrics_line("ckpt3_graphgps_v2", m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    np.savez_compressed(
        PREDS_DIR / "ckpt3_graphgps_v2.npz",
        oof_novel=oof[nov_idx].astype(np.float32),
        test_pred=te_reg.astype(np.float32),
        test_pred_full=te_reg_full.astype(np.float32),
        herg_probs_novel=oof_pr[nov_idx].astype(np.float32),
        herg_probs_test=te_pr.astype(np.float32),
        herg_probs_test_full=te_pr_full.astype(np.float32),
    )


if __name__ == "__main__":
    main()
