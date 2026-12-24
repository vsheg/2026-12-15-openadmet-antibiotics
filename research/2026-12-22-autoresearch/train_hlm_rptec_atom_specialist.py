"""Error-Proportional HLM + Bounded-Linear-RPTEC Atom-Level Transformer + 12-Pocket Boltz-2 Cross-Attention Specialist.

Directly tests the two high-ROI upgrades for the hardest Track-1 endpoints (HLM=0.841 & RPTEC=0.854 = 59% of MA-RAE):
1. Error-proportional multi-task loss weights: [HLM=2.20, MDCK=1.25, PPB=0.75, RPTEC=2.40, hERG=0.80]
   so the shared CheMeleon atom encoder + 2-layer Atom Transformer devotes primary capacity to HLM & RPTEC!
2. Bounded linear-space RPTEC readout (`99.0 * sigmoid(z)`) trained with Smooth-L1 directly in linear [0, 99] units
   (normalized by linear MAD) — eliminates the 50x toxic-tail gradient suppression of `log1p(RPTEC)` WITHOUT
   the instability of unbounded linear regression!

Strictly 7-fold pure-novel Taylor-Butina CV (ZERO outer validation peeking, cluster-disjoint 4-fold inner bagging).
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing
from rdkit import Chem, RDLogger
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from train_atom_attn_cofold_net import AtomAttnCoFoldNet
from train_e2e_mol_cofold_net import _ord_to_probs, _qt_block, _std_clip
from train_finetune_gnn import MEGA_CKPT, OA_CKPT, _cluster_inner_folds

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]

    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    p_mmf = CACHE_DIR / "oneadmet_mega_molformer_feats.npz"
    if p_mmf.exists():
        d_mmf = np.load(p_mmf)
        feats["oa_mega_mf_preds"] = d_mmf["preds"].astype(np.float32)
        feats["oa_mega_mf_emb"] = d_mmf["emb"].astype(np.float32)

    oa_parts = [feats["oa_mega_preds"], feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    for kp in (
        "oa_molformer_preds", "oa_mega_mf_preds", "ext_adme_ch_preds", "ext_herg_ch_preds",
        "ext_adme_mf_preds", "oa_mega_gps_preds", "ext_adme_gps_preds", "ext_herg_gps_preds",
    ):
        if kp in feats:
            oa_parts.append(feats[kp])
    p_cb = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        oa_parts.append(np.load(p_cb)["preds"].astype(np.float32))
    oa_all_preds = np.hstack(oa_parts).astype(np.float32)

    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    cofold_scal = [feats["adme_domain"], feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]]
    if "boltz2_scores_all" in feats:
        cofold_scal.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        cofold_scal.append(feats["chai1_scores_all"])
    cofold_scal_mat = np.hstack(cofold_scal).astype(np.float32)
    print(
        f"HLM+Linear-RPTEC Atom-Attn Specialist: {len(b2_keys)} Boltz-2 + {len(c1_keys)} Chai-1 | "
        f"scal={cofold_scal_mat.shape} | oa={oa_all_preds.shape}",
        flush=True,
    )

    featurizer = SimpleMoleculeMolGraphFeaturizer()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]
    ext_mp = CACHE_DIR / "ext_adme_chemeleon_mp.pt"
    sd = torch.load(ext_mp if ext_mp.exists() else (MEGA_CKPT if MEGA_CKPT.exists() else OA_CKPT), map_location="cpu", weights_only=False)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 24, 64
    # Error-proportional target weights emphasizing HLM (0.841) & RPTEC (0.854)!
    tgt_w_t = torch.tensor([2.20, 1.25, 0.75, 2.40, 0.80], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        m_tr, m_va, m_te = [], [], []
        extra_emb_keys = [
            k_ for k_ in ("oa_mega_mf_emb", "ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb", "ext_adme_gps_emb", "ext_herg_gps_emb")
            if k_ in feats
        ]
        for ek in b2_keys + c1_keys + ["u2_dock_all15_cnn", "u2_vac_mean_boltz", "oa_mega_emb"] + extra_emb_keys:
            a, b, c = _std_clip(feats[ek], tr_idx, va_idx, te_idx)
            m_tr.append(a); m_va.append(b); m_te.append(c)
        for mat in (cofold_scal_mat, oa_all_preds, np.hstack([feats["rdkit_2d"], c6a_fold[k]])):
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=42 + k)
            m_tr.append(a); m_va.append(b); m_te.append(c)

        tok_dims = [x.shape[1] for x in m_tr]
        m_tr_t = [torch.from_numpy(x).to(dev) for x in m_tr]
        m_va_t = [torch.from_numpy(x).to(dev) for x in m_va]
        m_te_t = [torch.from_numpy(x).to(dev) for x in m_te]

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.40
        # Keep RPTEC on EXACT LINEAR [0, 99] scale (bounded sigmoid readout!)
        y_ev_all = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.clip(arr[fin, 3], 0.0, 99.0)
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=3100 + k)
        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            # For RPTEC (j=3), raw model output is logit -> pred_lin = 99 * sigmoid(logit - 2.0), normalized by linear MAD sc_np[3]!
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            lo_rptec = torch.where(hl_t[:, 3], lo_t[:, 3], torch.zeros_like(lo_t[:, 3]))
            hi_rptec = torch.where(hh_t[:, 3], hi_t[:, 3], torch.zeros_like(hi_t[:, 3]))
            sc_rptec = float(sc_np[3])
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_all[in_va], tier_all[in_va]

            torch.manual_seed(7042 + 100 * k + s)
            rng = np.random.default_rng(7042 + 100 * k + s)
            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = AtomAttnCoFoldNet(mp, tok_dims, d_model=256, drop=0.28).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.mp.parameters(), "lr": 9.0e-5, "weight_decay": 1.5e-2},
                    {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 6.0e-4, "weight_decay": 2.0e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err = np.full(5, np.inf)
            best_ce = np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_batch(graphs_list, mod_list, idx_tensor=None):
                rc, pc = [], []
                for st in range(0, len(graphs_list), 256):
                    bmg = BatchMolGraph(graphs_list[st : st + 256])
                    bmg.to(dev)
                    ml = [x[idx_tensor[st : st + 256]] for x in mod_list] if idx_tensor is not None else [x[st : st + 256] for x in mod_list]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg, ml)
                    pf = pz.float()
                    out_r = pf * sc_t + med_t
                    # Bounded linear [0, 99] RPTEC readout centered around ~12% at logit=0!
                    out_r[:, 3] = 99.0 * torch.sigmoid(pf[:, 3] - 2.0)
                    rc.append(out_r)
                    pc.append(_ord_to_probs(ol.float(), cl.float()))
                return torch.cat(rc).cpu().numpy(), torch.cat(pc).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                for p in model.mp.parameters():
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bmg = BatchMolGraph([in_tr_graphs[i] for i in bi])
                    bmg.to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    gi = in_tr_t[bi_t]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg, [x[gi] for x in m_tr_t])
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()

                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    # Replace j=3 with exact bounded linear [0, 99] Smooth-L1 (beta=2.0% cell death) normalized by linear MAD!
                    p_rptec = 99.0 * torch.sigmoid(pz_f[:, 3] - 2.0)
                    v_lo = torch.where(hl_t[bi_t, 3], F.relu(lo_rptec[bi_t] - p_rptec), torch.zeros_like(p_rptec))
                    v_hi = torch.where(hh_t[bi_t, 3], F.relu(p_rptec - hi_rptec[bi_t]), torch.zeros_like(p_rptec))
                    viol = v_lo + v_hi
                    err_r = F.smooth_l1_loss(viol, torch.zeros_like(viol), reduction="none", beta=2.0) / sc_rptec
                    err = torch.cat([err[:, :3], err_r.unsqueeze(1), err[:, 4:5]], dim=1)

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
        print(f"  atom_attn_hlm_rptec fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(oof_pr[nov_idx][mhn])))
    print(format_metrics_line("atom_attn_hlm_rptec", m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    save_model_preds(
        "atom_attn_hlm_rptec", oof[nov_idx], te_reg.astype(np.float32),
        herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32),
    )


if __name__ == "__main__":
    main()
