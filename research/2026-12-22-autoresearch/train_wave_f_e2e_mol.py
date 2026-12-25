"""Wave-F Pillars 3 & 4: Unified 7-Fold Orthogonal E2E Molecular Models (`wave_f_atom_attn_cofold`, `wave_f_molformer_tta8`).

- Pillar 3 (`wave_f_atom_attn_cofold`): E2E 2D Atom Transformer + Dual (GRU + PMA) Readout + 15/15 Boltz-2 + 5/5 Chai-1
  + `adme_domain` (+ 84 3D phys) + `cf85` external token + C2 Differentiable Censored Loss + Heteroscedastic Gaussian-CDF `hERG_Tier`,
  warm-started from `ext_adme_chemeleon_cf85_mp.pt`! (Drops proven-negative `gnina_scores`/`prolif_summary` scalars.)
- Pillar 4 (`wave_f_molformer_tta8`): Pure SMILES Transformer (ZERO tabular/3D shortcuts -> lowest residual correlation r~0.87!),
  warm-started from `ext_adme_molformer_cf85_bb.pt` + 8x randomized SMILES TTA + C2 Censored Loss + Heteroscedastic Gaussian-CDF `hERG_Tier`!
"""

from __future__ import annotations

import gc
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing
from rdkit import Chem, RDLogger
from transformers import AutoModel, AutoTokenizer

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import CACHE_DIR, EXP_DIR
from feature_store import load_all_feature_blocks
from pretrain_ext_adme_tox import MF_DIR
from train_e2e_mol_cofold_net import _qt_block, _std_clip
from train_finetune_gnn import _cluster_inner_folds
from train_wave_e_e2e_pillars import WaveEAtomDualCoFoldNet, _gauss_cdf_tier_probs
from train_wave_e_molformer_upgma5f import WaveEMoLFormerHet
from wave_f_utils import (
    evaluate_upgma7f_quad,
    format_quad_line,
    load_cf85_curated_slices,
    load_upgma7f_data,
    save_wave_f_preds,
)

RDLogger.DisableLog("rdApp.*")


def _train_pillar3_atom_attn(data: dict, dev: torch.device) -> dict:
    t0 = time.monotonic()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    for k_e, k_p, fn in (
        ("oa_mega_emb", "oa_mega_preds", "oneadmet_mega_chemeleon_cf85_feats.npz"),
        ("ext_adme_ch_emb", "ext_adme_ch_preds", "ext_adme_chemeleon_cf85_feats.npz"),
        ("ext_herg_ch_emb", "ext_herg_ch_preds", "ext_herg_central_cf85_feats.npz"),
        ("ext_adme_mf_emb", "ext_adme_mf_preds", "ext_adme_molformer_cf85_feats.npz"),
        ("oa_fp_mlp_emb", "oa_fp_mlp_preds", "oneadmet_fp_mlp_cf85_feats.npz"),
    ):
        d_ = np.load(CACHE_DIR / fn)
        feats[k_e] = d_["emb"].astype(np.float32)
        feats[k_p] = d_["preds"].astype(np.float32)

    curated = load_cf85_curated_slices()
    ext_cur_mat = np.hstack([curated[k] for k in sorted(curated)]).astype(np.float32)
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    b2_all_emb = np.hstack([feats[k] for k in b2_emb_keys]).astype(np.float32)
    c1_all_emb = np.hstack([feats[k] for k in c1_emb_keys]).astype(np.float32)
    feats["b2_all_emb"] = b2_all_emb
    feats["c1_all_emb"] = c1_all_emb

    qt_mats = [
        feats["rdkit_2d"],
        feats["adme_domain"],
        feats["boltz2_scores_all"],
        feats["chai1_scores_all"],
        np.hstack([feats["drugclip_sims"], feats["sand_sims"], feats["u2_dock_shifts"]]).astype(np.float32),
        ext_cur_mat,
    ]
    std_keys = ["u2_vac_mean_boltz", "u2_dock_all15_cnn", "b2_all_emb", "c1_all_emb", "oa_mega_emb", "ext_adme_ch_emb", "ext_adme_mf_emb"]

    smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in smis]

    mp_ckpt = CACHE_DIR / "ext_adme_chemeleon_cf85_mp.pt"
    assert mp_ckpt.exists(), f"Missing {mp_ckpt}!"
    sd = torch.load(mp_ckpt, map_location="cpu", weights_only=False)
    print(f"[Wave-F Pillar 3 AtomAttn] Loaded {mp_ckpt.name} | Boltz2={len(b2_emb_keys)} Chai1={len(c1_emb_keys)}", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 24, 64
    tgt_w_t = torch.tensor([1.45, 1.25, 1.00, 1.45, 0.90], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        m_tr, m_va, m_te = [], [], []
        for ek in std_keys:
            a, b, c = _std_clip(feats[ek], tr_idx, va_idx, te_idx)
            m_tr.append(a); m_va.append(b); m_te.append(c)
        for mat in qt_mats:
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=842 + k)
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
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_orig = data["y_eval"][tr_idx].copy()
        y_ev_all = y_ev_orig.copy()
        for arr in (lo_all, hi_all, y_ev_all):
            f1 = np.isfinite(arr[:, 1]); arr[f1, 1] = np.clip(arr[f1, 1], -1.6, 1.85)
            f3 = np.isfinite(arr[:, 3]); arr[f3, 3] = np.log1p(np.clip(arr[f3, 3], 0.0, 99.0))
            f4 = np.isfinite(arr[:, 4]); arr[f4, 4] = np.clip(arr[f4, 4], -10.0, 105.0)
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=8100 + k)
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

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(8042 + 100 * k + s)
            rng = np.random.default_rng(8042 + 100 * k + s)
            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = WaveEAtomDualCoFoldNet(mp, tok_dims, d_model=256, drop=0.28, mod_drop=0.25).to(dev)
            bb_params = list(model.mp.parameters())
            head_params = [p for n_, p in model.named_parameters() if not n_.startswith("mp.")]
            opt = torch.optim.AdamW([{"params": bb_params, "lr": 1.2e-4, "weight_decay": 1.5e-2}, {"params": head_params, "lr": 6.5e-4, "weight_decay": 2.0e-2}])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err = np.full(5, np.inf)
            best_ce = np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_batch(graphs_list, mod_list, idx_tensor=None):
                rc, pc = [], []
                for st in range(0, len(graphs_list), 256):
                    bg = BatchMolGraph(graphs_list[st : st + 256])
                    bg.to(dev)
                    ml = [x[idx_tensor[st : st + 256]] for x in mod_list] if idx_tensor is not None else [x[st : st + 256] for x in mod_list]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, sig_r = model(bg, ml)
                    pf = pz.float()
                    out_r = pf * sc_t + med_t
                    mu_h = out_r[:, 4]
                    sig_h = F.softplus(sig_r.float()) * 15.0 + 8.0
                    out_r[:, 3] = torch.clamp(torch.expm1(torch.clamp(out_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                    rc.append(out_r)
                    pc.append(_gauss_cdf_tier_probs(mu_h, sig_h))
                return torch.cat(rc).cpu().numpy(), torch.cat(pc).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                for p in bb_params:
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bg = BatchMolGraph([in_tr_graphs[i] for i in bi])
                    bg.to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    gi = in_tr_t[bi_t]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, sig_r = model(bg, [x[gi] for x in m_tr_t])
                    pz_f = pz.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f))
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                    mu_h = pz_f[:, 4] * sc_t[4] + med_t[4]
                    sig_h = F.softplus(sig_r.float()) * 15.0 + 8.0
                    yh = yh_raw_t[bi_t]
                    mh_b = torch.isfinite(yh)
                    if mh_b.any():
                        loss = loss + 0.08 * (0.5 * ((yh[mh_b] - mu_h[mh_b]) / sig_h[mh_b]) ** 2 + torch.log(sig_h[mh_b])).mean()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        probs_h = _gauss_cdf_tier_probs(mu_h[mt], sig_h[mt])
                        loss = loss + 0.25 * F.nll_loss(torch.log(probs_h.clamp(min=1e-6)), ty_t[bi_t][mt])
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

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  [Wave-F Pillar 3 AtomAttn] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    q = evaluate_upgma7f_quad(oof, data, probs_all=oof_pr, tier_pred=bayes_expected_mcc_decode(oof_pr))
    print(format_quad_line("wave_f_atom_attn_cofold", q, sec=time.monotonic() - t0), flush=True)
    save_wave_f_preds("wave_f_atom_attn_cofold", oof, te_reg.astype(np.float32), herg_probs_all=oof_pr, herg_probs_test=te_pr.astype(np.float32))
    torch.cuda.empty_cache()
    gc.collect()
    return {"model": "wave_f_atom_attn_cofold", **q["TestIW"], "HiIW_MA_RAE": q["HiIW"]["MA_RAE"], "HiIW_MCC": q["HiIW"]["hERG_MCC"], "HiIW_LL": q["HiIW"]["hERG_LL"], "All6509_MA_RAE": q["All6509"]["MA_RAE"], "Nov824_MA_RAE": q["Nov824"]["MA_RAE"], "Nov824_MCC": q["Nov824"]["hERG_MCC"]}


def _train_pillar4_molformer(data: dict, dev: torch.device) -> dict:
    t0 = time.monotonic()
    tr_smis = data["train_df"]["SMILES"].astype(str).tolist()
    te_smis = data["test_df"]["SMILES"].astype(str).tolist()
    tr_mols = [Chem.MolFromSmiles(s) for s in tr_smis]
    te_mols = [Chem.MolFromSmiles(s) for s in te_smis]
    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)

    use_bb = CACHE_DIR / "ext_adme_molformer_cf85_bb.pt"
    assert use_bb.exists(), f"Missing {use_bb}!"
    bb_sd = torch.load(use_bb, map_location="cpu", weights_only=True)
    print(f"[Wave-F Pillar 4 MoLFormer] Loaded {use_bb.name} (pure SMILES + 8x TTA)", flush=True)

    n_tr, n_te = len(tr_smis), len(te_smis)
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)
    tgt_w_t = torch.tensor([1.45, 1.25, 1.00, 1.45, 0.90], dtype=torch.float32, device=dev)
    epochs, bs, n_tta = 12, 64, 8

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=7, seed=9200 + k)
        in_tr, in_va = np.flatnonzero(sub != 0), np.flatnonzero(sub == 0)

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

        med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
        sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
        med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
        lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
        hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
        lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
        hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
        yh_raw_t = torch.from_numpy(y_ev_all[in_tr, 4]).to(dev)
        ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

        torch.manual_seed(9242 + k)
        rng = np.random.default_rng(9242 + k)
        bb = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
        bb.load_state_dict(bb_sd, strict=True)
        model = WaveEMoLFormerHet(bb, drop=0.20).to(dev)
        opt = torch.optim.AdamW([
            {"params": model.bb.parameters(), "lr": 5.5e-5, "weight_decay": 1e-2},
            {"params": [p for n_, p in model.named_parameters() if not n_.startswith("bb.")], "lr": 6.5e-4, "weight_decay": 1e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)

        @torch.no_grad()
        def _pred_tta(mols_list, smis_list, n_t: int):
            model.eval()
            r_acc = np.zeros((len(smis_list), 5), dtype=np.float64)
            p_acc = np.zeros((len(smis_list), 3), dtype=np.float64)
            for ti in range(n_t):
                cur = smis_list if ti == 0 else [Chem.MolToSmiles(m, doRandom=True, canonical=False) if m is not None else s for m, s in zip(mols_list, smis_list, strict=True)]
                for st in range(0, len(cur), 256):
                    enc = tok(cur[st : st + 256], padding=True, truncation=True, max_length=202, return_tensors="pt")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, sig_r = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
                    pf = pz.float()
                    out_r = pf * sc_t + med_t
                    mu_h = out_r[:, 4]
                    sig_h = F.softplus(sig_r.float()) * 15.0 + 8.0
                    out_r[:, 3] = torch.clamp(torch.expm1(torch.clamp(out_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                    r_acc[st : st + 256] += out_r.cpu().numpy() / n_t
                    p_acc[st : st + 256] += _gauss_cdf_tier_probs(mu_h, sig_h).cpu().numpy() / n_t
            return r_acc.astype(np.float32), p_acc.astype(np.float32)

        in_va_mols = [tr_mols[tr_idx[i]] for i in in_va]
        in_va_smis = [tr_smis[tr_idx[i]] for i in in_va]
        y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]
        best_sc, best_ce = np.inf, np.inf
        best_sd_r, best_sd_c = None, None

        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(len(in_tr))
            for st in range(0, len(in_tr), bs):
                bi = perm[st : st + bs]
                g_rows = [tr_idx[in_tr[i]] for i in bi]
                b_smis = [
                    Chem.MolToSmiles(tr_mols[r], doRandom=True, canonical=False) if (tr_mols[r] is not None and rng.random() < 0.5) else tr_smis[r]
                    for r in g_rows
                ]
                enc = tok(b_smis, padding=True, truncation=True, max_length=202, return_tensors="pt")
                bi_t = torch.from_numpy(bi).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, sig_r = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
                pz_f = pz.float()
                err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f))
                loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                mu_h = pz_f[:, 4] * sc_t[4] + med_t[4]
                sig_h = F.softplus(sig_r.float()) * 15.0 + 8.0
                yh = yh_raw_t[bi_t]
                mh_b = torch.isfinite(yh)
                if mh_b.any():
                    loss = loss + 0.08 * (0.5 * ((yh[mh_b] - mu_h[mh_b]) / sig_h[mh_b]) ** 2 + torch.log(sig_h[mh_b])).mean()
                mt = ty_t[bi_t] >= 0
                if mt.any():
                    probs_h = _gauss_cdf_tier_probs(mu_h[mt], sig_h[mt])
                    loss = loss + 0.25 * F.nll_loss(torch.log(probs_h.clamp(min=1e-6)), ty_t[bi_t][mt])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 5:
                iv_r, iv_p = _pred_tta(in_va_mols, in_va_smis, n_t=2)
                raes = []
                for j in range(4):
                    mj = np.isfinite(y_iv[:, j])
                    if mj.any():
                        raes.append(float(np.sum(np.abs(iv_r[mj, j] - y_iv[mj, j])) / max(np.sum(np.abs(y_iv[mj, j] - y_iv[mj, j].mean())), 1e-8)))
                sc_now = float(np.mean(raes))
                if sc_now < best_sc:
                    best_sc = sc_now
                    best_sd_r = {k_: v.cpu().clone() for k_, v in model.state_dict().items()}
                mt = t_iv >= 0
                if mt.any():
                    ce = float(-np.mean(np.log(np.clip(iv_p[mt, t_iv[mt]], 1e-6, 1.0))))
                    if ce < best_ce:
                        best_ce = ce
                        best_sd_c = {k_: v.cpu().clone() for k_, v in model.state_dict().items()}

        va_mols = [tr_mols[i] for i in va_idx]
        va_smis = [tr_smis[i] for i in va_idx]
        model.load_state_dict(best_sd_r)
        vr, _ = _pred_tta(va_mols, va_smis, n_t=n_tta)
        tr_p, _ = _pred_tta(te_mols, te_smis, n_t=n_tta)
        oof[va_idx] = vr
        te_reg += tr_p / n_folds

        model.load_state_dict(best_sd_c)
        _, vp = _pred_tta(va_mols, va_smis, n_t=n_tta)
        _, tp = _pred_tta(te_mols, te_smis, n_t=n_tta)
        oof_pr[va_idx] = vp
        te_pr += tp / n_folds
        print(f"  [Wave-F Pillar 4 MoLFormer] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s) | best_in_RAE={best_sc:.4f} CE={best_ce:.4f}", flush=True)

    q = evaluate_upgma7f_quad(oof, data, probs_all=oof_pr, tier_pred=bayes_expected_mcc_decode(oof_pr))
    print(format_quad_line("wave_f_molformer_tta8", q, sec=time.monotonic() - t0), flush=True)
    save_wave_f_preds("wave_f_molformer_tta8", oof, te_reg.astype(np.float32), herg_probs_all=oof_pr, herg_probs_test=te_pr.astype(np.float32))
    return {"model": "wave_f_molformer_tta8", **q["TestIW"], "HiIW_MA_RAE": q["HiIW"]["MA_RAE"], "HiIW_MCC": q["HiIW"]["hERG_MCC"], "HiIW_LL": q["HiIW"]["hERG_LL"], "All6509_MA_RAE": q["All6509"]["MA_RAE"], "Nov824_MA_RAE": q["Nov824"]["MA_RAE"], "Nov824_MCC": q["Nov824"]["hERG_MCC"]}


def main() -> None:
    dev = torch.device("cuda")
    data = load_upgma7f_data()
    rows = [
        _train_pillar3_atom_attn(data, dev),
        _train_pillar4_molformer(data, dev),
    ]
    pd.DataFrame(rows).to_csv(EXP_DIR / "metrics_wave_f_pillars34.csv", index=False)


if __name__ == "__main__":
    main()
