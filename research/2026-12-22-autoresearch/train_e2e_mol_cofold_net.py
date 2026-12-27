"""End-to-End 2D Graph (Mega-CheMeleon D-MPNN) + Multi-Pocket Boltz-2/Chai-1 Co-Folding Cross-Attention Network.

Directly addresses the core molecular/structural modeling bottlenecks (zero leakage, 7-fold pure-novel Butina CV):
1. End-to-end fine-tuned Mega-OneADMET CheMeleon 2D molecular graph encoder (BondMessagePassing, 2-epoch warmup).
2. Native Cross-Attention Transformer over ALL available Boltz-2 (512-d) & Chai-1 (640-d) protein-ligand PairFormer
   interface tokens + 3D Uni-Mol2 (docked & vacuum) tokens + Mega-MoLFormer SMILES token + ADME-domain/co-folding scalar token.
3. Metric-aligned multi-task physics loss:
   - HLM / MDCK / PPB: censoring-aware C2_Bounded_MAE_w025 (handles 27.8% HLM & 9% MDCK left-censoring natively!)
   - RPTEC: log1p(RPTEC) C2_Bounded_MAE during neural training + expm1 inverse (evaluated on exact linear [0, 99] RAE!)
   - hERG: Joint Continuous hERG_Inhibition + Ordinal Cumulative-Link BCE (P(Y>=30), P(Y>=70)) + 3-Class CE!
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem, RDLogger
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import QuantileTransformer

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from train_finetune_gnn import MEGA_CKPT, OA_CKPT, _cluster_inner_folds

RDLogger.DisableLog("rdApp.*")


class GraphCoFoldCrossAttnNet(nn.Module):
    """End-to-end 2D D-MPNN fused with multi-pocket Boltz-2/Chai-1/3D/SMILES tokens via Cross-Attention."""

    def __init__(self, mp: BondMessagePassing, token_dims: list[int], d_model: int = 256, drop: float = 0.25):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        self.g_proj = nn.Sequential(nn.LayerNorm(mp.output_dim), nn.Dropout(0.15), nn.Linear(mp.output_dim, d_model), nn.LayerNorm(d_model))
        self.tok_projs = nn.ModuleList(
            [nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, d_model), nn.LayerNorm(d_model)) for dim in token_dims]
        )
        n_tok = 1 + len(token_dims)
        self.mod_emb = nn.Parameter(torch.randn(1, n_tok, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.xfmr = nn.TransformerEncoder(enc, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(drop),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.reg_out = nn.Linear(d_model, 5)
        # Monotonic ordinal cumulative logits: P(tier >= 1) and P(tier >= 2) + residual 3-class head
        self.ord_out = nn.Linear(d_model, 2)
        self.cls_out = nn.Linear(d_model, 3)

    def forward(self, bmg: BatchMolGraph, mod_tokens: list[torch.Tensor]):
        g_raw = self.agg(self.mp(bmg), bmg.batch)
        g_tok = self.g_proj(g_raw).unsqueeze(1)
        m_toks = torch.stack([p(x) for x, p in zip(mod_tokens, self.tok_projs, strict=True)], dim=1)
        seq = torch.cat([g_tok, m_toks], dim=1) + self.mod_emb
        out = self.xfmr(seq)
        pooled = torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=-1)
        h = self.head(pooled)
        return self.reg_out(h), self.ord_out(h), self.cls_out(h)


def _ord_to_probs(ord_logits: torch.Tensor, cls_logits: torch.Tensor) -> torch.Tensor:
    # Monotonic cumulative survival probabilities: s1 = P(y >= 1), s2 = P(y >= 2) <= s1
    s1 = torch.sigmoid(ord_logits[:, 0])
    s2 = s1 * torch.sigmoid(ord_logits[:, 1])
    p_ord = torch.stack([(1.0 - s1).clamp(min=1e-5), (s1 - s2).clamp(min=1e-5), s2.clamp(min=1e-5)], dim=-1)
    p_ord = p_ord / p_ord.sum(dim=-1, keepdim=True)
    p_cls = F.softmax(cls_logits, dim=-1)
    p = 0.5 * p_ord + 0.5 * p_cls
    return p / p.sum(dim=-1, keepdim=True)


def _std_clip(arr: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray):
    a = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
    med = np.nanmedian(a[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    tr = np.where(np.isfinite(a[tr_idx]), a[tr_idx], med)
    va = np.where(np.isfinite(a[va_idx]), a[va_idx], med)
    te = np.where(np.isfinite(a[te_idx]), a[te_idx], med)
    mu = tr.mean(axis=0, keepdims=True)
    sd = np.maximum(tr.std(axis=0, keepdims=True), 1e-4)
    return np.clip((tr - mu) / sd, -6.0, 6.0), np.clip((va - mu) / sd, -6.0, 6.0), np.clip((te - mu) / sd, -6.0, 6.0)


def _qt_block(arr: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray, seed: int):
    a = arr.astype(np.float64)
    med = np.nanmedian(a[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr = np.where(np.isfinite(a[tr_idx]), a[tr_idx], med)
    va = np.where(np.isfinite(a[va_idx]), a[va_idx], med)
    te = np.where(np.isfinite(a[te_idx]), a[te_idx], med)
    keep = np.ptp(tr, axis=0) > 1e-12
    qt = QuantileTransformer(n_quantiles=min(512, len(tr)), output_distribution="normal", random_state=seed)
    return (
        np.clip(qt.fit_transform(tr[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(va[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(te[:, keep]), -5.0, 5.0).astype(np.float32),
    )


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
    if "oa_molformer_preds" in feats:
        oa_parts.append(feats["oa_molformer_preds"])
    if "oa_mega_mf_preds" in feats:
        oa_parts.append(feats["oa_mega_mf_preds"])
    p_cb = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        oa_parts.append(np.load(p_cb)["preds"].astype(np.float32))
    for ekp in ("ext_adme_ch_preds", "ext_herg_ch_preds", "ext_adme_mf_preds"):
        if ekp in feats:
            oa_parts.append(feats[ekp])
    oa_all_preds = np.hstack(oa_parts).astype(np.float32)

    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    cofold_scal = [feats["adme_domain"], feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]]
    if "boltz2_scores_all" in feats:
        cofold_scal.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        cofold_scal.append(feats["chai1_scores_all"])
    cofold_scal_mat = np.hstack(cofold_scal).astype(np.float32)
    print(f"E2E Graph+CoFold Cross-Attn: {len(b2_keys)} Boltz-2 pockets + {len(c1_keys)} Chai-1 pockets | cofold_scal={cofold_scal_mat.shape}", flush=True)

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
    tgt_w_t = torch.tensor([1.35, 1.20, 1.00, 1.45, 0.65], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        # Build fold-pure native tokens: each Boltz-2 & Chai-1 pocket is its own 512/640-d token + 3D + SMILES + Ext-ADME/hERG + OA + Physics!
        m_tr, m_va, m_te = [], [], []
        extra_emb_keys = [k_ for k_ in ("oa_mega_mf_emb", "ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb") if k_ in feats]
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
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        # Use log1p(RPTEC) inside multi-task neural net for gradient stability (expm1 inverse at eval/inference!)
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=900 + k)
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

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(1042 + 100 * k + s)
            rng = np.random.default_rng(1042 + 100 * k + s)
            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = GraphCoFoldCrossAttnNet(mp, tok_dims, d_model=256, drop=0.28).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.mp.parameters(), "lr": 1.0e-4, "weight_decay": 1.5e-2},
                    {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 6.5e-4, "weight_decay": 2.0e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err = np.full(5, np.inf)
            best_ce = np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            def _eval_batch(graphs_list, mod_list, idx_tensor=None):
                rc, pc = [], []
                n_s = len(graphs_list)
                for st in range(0, n_s, 256):
                    bmg = BatchMolGraph(graphs_list[st : st + 256])
                    bmg.to(dev)
                    if idx_tensor is not None:
                        sl = idx_tensor[st : st + 256]
                        ml = [x[sl] for x in mod_list]
                    else:
                        ml = [x[st : st + 256] for x in mod_list]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg, ml)
                    rc.append(pz.float() * sc_t + med_t)
                    pc.append(_ord_to_probs(ol.float(), cl.float()))
                r_np = torch.cat(rc).cpu().numpy()
                r_np[:, 3] = np.clip(np.expm1(np.clip(r_np[:, 3], -1.0, 5.0)), 0.0, 99.0)
                return r_np, torch.cat(pc).cpu().numpy()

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
                    denom = wt_t[bi_t].sum(dim=0).clamp(min=1e-4)
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / denom)).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        yt_b = ty_t[bi_t][mt]
                        # Joint ordinal cumulative BCE + 3-class CE in fp32!
                        y_ge1 = (yt_b >= 1).float()
                        y_ge2 = (yt_b >= 2).float()
                        s1 = torch.sigmoid(ol_f[mt, 0])
                        s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                        l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), y_ge1) + F.binary_cross_entropy(s2.clamp(1e-5, 1 - 1e-5), y_ge2)
                        l_ce = F.cross_entropy(cl_f[mt], yt_b)
                        loss = loss + 0.14 * l_ord + 0.12 * l_ce
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    with torch.inference_mode():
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
        print(f"  e2e_graph_cofold_xattn fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(oof_pr[nov_idx][mhn])))
    dt = time.monotonic() - t0
    print(format_metrics_line("e2e_graph_cofold_xattn", m, sec=dt) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    save_model_preds(
        "e2e_graph_cofold_xattn", oof[nov_idx], te_reg.astype(np.float32),
        herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32),
    )


if __name__ == "__main__":
    main()
