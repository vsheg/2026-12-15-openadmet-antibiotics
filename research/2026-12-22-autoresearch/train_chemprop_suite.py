"""Strong Chemprop v2 D-MPNN Suite (7-fold pure-novel Butina, ZERO outer validation peeking).

Builds 3 genuinely orthogonal, properly regularized Chemprop v2 graph models:
1. chemprop_mega_pure_graph : Pure 2D Graph Mega-OneADMET-pretrained CheMeleon D-MPNN (NO tabular x_d -> maximum
                              orthogonality to Causilo/Kumo/TabM!), n_inner=6, C2 + log1p(RPTEC) + inv-cluster weights!
2. chemprop_scratch_rdkit   : From-scratch Chemprop v2 D-MPNN (BondMessagePassing d_h=600, depth=4, NormAggregation)
                              + compact RDKit2D + C6a only (classic high-diversity Chemprop v2!), n_inner=6!
3. chemprop_mega_compact_xd : Mega-OneADMET CheMeleon D-MPNN + compact curated x_d (RDKit2D + OA_mega_preds + 84-task
                              OA_chemberta_preds + C6a + pocket phys, NO noisy high-dim SVD bloat!) + TabM-style head,
                              n_inner=6, inv-cluster weights + Track-1 target weights [1.3, 1.1, 1.0, 1.4, 0.5]!
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation, NormAggregation
from rdkit import Chem, RDLogger
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import QuantileTransformer

from eval_utils import (
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from train_finetune_gnn import MEGA_CKPT, _cluster_inner_folds

RDLogger.DisableLog("rdApp.*")


class ChempropV2Net(nn.Module):
    def __init__(
        self,
        mp: BondMessagePassing,
        xd_dim: int = 0,
        d_hid: int = 512,
        drop: float = 0.25,
        use_norm_agg: bool = False,
    ):
        super().__init__()
        self.mp = mp
        self.agg = NormAggregation(norm=100.0) if use_norm_agg else MeanAggregation()
        self.g_norm = nn.LayerNorm(mp.output_dim)
        self.xd_dim = xd_dim
        if xd_dim > 0:
            self.g_proj = nn.Sequential(nn.Dropout(drop * 0.5), nn.Linear(mp.output_dim, 384), nn.LayerNorm(384), nn.SiLU(), nn.Dropout(drop))
            self.x_proj = nn.Sequential(nn.Dropout(0.15), nn.Linear(xd_dim, 384), nn.LayerNorm(384), nn.SiLU(), nn.Dropout(drop))
            in_h = 768
        else:
            self.g_proj = nn.Sequential(nn.Dropout(drop * 0.5), nn.Linear(mp.output_dim, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop))
            self.x_proj = None
            in_h = d_hid
        self.head = nn.Sequential(
            nn.Linear(in_h, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_hid, d_hid // 2),
            nn.LayerNorm(d_hid // 2),
            nn.SiLU(),
            nn.Dropout(drop * 0.8),
        )
        self.reg_out = nn.Linear(d_hid // 2, 5)
        self.tier_out = nn.Linear(d_hid // 2, 3)

    def forward(self, bmg: BatchMolGraph, xd: torch.Tensor | None = None):
        g = self.g_norm(self.agg(self.mp(bmg), bmg.batch))
        if self.x_proj is not None and xd is not None:
            h_in = torch.cat([self.g_proj(g), self.x_proj(xd)], dim=-1)
        else:
            h_in = self.g_proj(g)
        h = self.head(h_in)
        return self.reg_out(h), self.tier_out(h)


def _qt_blocks(mats: list[np.ndarray], tr_idx, va_idx, te_idx, seed: int):
    tr_p, va_p, te_p = [], [], []
    for arr in mats:
        a64 = arr.astype(np.float64)
        med = np.nanmedian(a64[tr_idx], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        tr64 = np.where(np.isfinite(a64[tr_idx]), a64[tr_idx], med)
        va64 = np.where(np.isfinite(a64[va_idx]), a64[va_idx], med)
        te64 = np.where(np.isfinite(a64[te_idx]), a64[te_idx], med)
        keep = np.ptp(tr64, axis=0) > 1e-12
        qt = QuantileTransformer(n_quantiles=min(512, len(tr64)), output_distribution="normal", random_state=seed)
        tr_p.append(np.clip(qt.fit_transform(tr64[:, keep]), -5.0, 5.0).astype(np.float32))
        va_p.append(np.clip(qt.transform(va64[:, keep]), -5.0, 5.0).astype(np.float32))
        te_p.append(np.clip(qt.transform(te64[:, keep]), -5.0, 5.0).astype(np.float32))
    return np.hstack(tr_p), np.hstack(va_p), np.hstack(te_p)


def _inv_cluster_weights(tr_idx: np.ndarray, cluster_ids: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """100% inductive inverse-cluster-size weights strictly inside tr_idx (mean-normalized to 1.0)."""
    cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
    w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** alpha for i in tr_idx], dtype=np.float32)
    return (w / np.mean(w)).astype(np.float32)


def run_chemprop_variant(
    name: str,
    mode: str,
    graphs: list,
    feats: dict,
    c6a_fold: np.ndarray,
    data: dict,
    mega_sd: dict,
    n_inner: int = 6,
    epochs: int = 28,
) -> dict:
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [graphs[i] for i in te_idx]

    # Track-1 aligned target weights (focus trunk on HLM/RPTEC/MDCK/PPB, lighter aux hERG)
    tgt_w_t = torch.tensor([1.30, 1.15, 1.00, 1.40, 0.55], dtype=torch.float32, device=dev)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [graphs[i] for i in va_idx]

        if mode == "pure_graph":
            xd_tr = xd_va = xd_te = None
            xd_dim = 0
        elif mode == "scratch_rdkit":
            blocks = [feats["rdkit_2d"], c6a_fold[k]]
            if "adme_domain" in feats:
                blocks.append(feats["adme_domain"])
            xd_tr, xd_va, xd_te = _qt_blocks(blocks, tr_idx, va_idx, te_idx, seed=42 + k)
            xd_dim = xd_tr.shape[1]
        else:  # compact_xd
            blocks = [feats["rdkit_2d"], feats["oa_preds_all"], feats["dock_phys_all"], c6a_fold[k]]
            if "adme_domain" in feats:
                blocks.append(feats["adme_domain"])
            xd_tr, xd_va, xd_te = _qt_blocks(blocks, tr_idx, va_idx, te_idx, seed=42 + k)
            xd_dim = xd_tr.shape[1]

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=600 + k)
        cl_w_tr = _inv_cluster_weights(tr_idx, cluster_ids, alpha=0.5)

        lo_all = data["L"][tr_idx].copy()
        hi_all = data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w_tr[:, None]
        # Slightly gentler left-censoring weight on HLM (11:1 asymmetric tail)
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx]
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        xd_va_t = torch.from_numpy(xd_va).to(dev) if xd_va is not None else None
        xd_te_t = torch.from_numpy(xd_te).to(dev) if xd_te is not None else None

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

            in_tr_g = [graphs[tr_idx[i]] for i in in_tr]
            in_va_g = [graphs[tr_idx[i]] for i in in_va]
            xd_in_tr = torch.from_numpy(xd_tr[in_tr]).to(dev) if xd_tr is not None else None
            xd_in_va = torch.from_numpy(xd_tr[in_va]).to(dev) if xd_tr is not None else None
            y_in_va, tier_in_va = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(900 + 100 * k + s)
            rng = np.random.default_rng(900 + 100 * k + s)

            if mode == "scratch_rdkit":
                mp = BondMessagePassing(d_h=600, depth=4, dropout=0.15)
                model = ChempropV2Net(mp, xd_dim=xd_dim, d_hid=512, drop=0.25, use_norm_agg=True).to(dev)
                opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1.5e-2)
            else:
                mp = BondMessagePassing(**mega_sd["hyper_parameters"])
                mp.load_state_dict(mega_sd["state_dict"])
                model = ChempropV2Net(mp, xd_dim=xd_dim, d_hid=512, drop=0.30, use_norm_agg=False).to(dev)
                opt = torch.optim.AdamW(
                    [
                        {"params": model.mp.parameters(), "lr": 1.5e-4 if mode == "pure_graph" else 1.0e-4, "weight_decay": 1.5e-2},
                        {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 8e-4, "weight_decay": 2.0e-2},
                    ]
                )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_e, best_ce = np.full(5, np.inf), np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            def _eval_graphs(g_list, xd_t):
                rc, tc = [], []
                for i in range(0, len(g_list), 256):
                    bmg = BatchMolGraph(g_list[i : i + 256])
                    bmg.to(dev)
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        p, tl = model(bmg, xd_t[i : i + 256] if xd_t is not None else None)
                    rc.append(p.float() * sc_t + med_t)
                    tc.append(tl.float())
                r = torch.cat(rc).cpu().numpy()
                r[:, 3] = np.expm1(np.clip(r[:, 3], -1.0, 5.0))
                tl_all = torch.cat(tc)
                return r, tl_all

            bs = 64
            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(in_tr))
                for start in range(0, len(in_tr), bs):
                    bi = perm[start : start + bs]
                    bmg = BatchMolGraph([in_tr_g[i] for i in bi])
                    bmg.to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pz, tl = model(bmg, xd_in_tr[bi_t] if xd_in_tr is not None else None)
                        err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz), torch.zeros_like(pz)) + torch.where(
                            hh_t[bi_t], F.relu(pz - hi_z[bi_t]), torch.zeros_like(pz)
                        )
                        denom = wt_t[bi_t].sum(dim=0).clamp(min=1e-4)
                        loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / denom)).sum()
                        mt = ty_t[bi_t] >= 0
                        if mt.any():
                            loss = loss + 0.15 * F.cross_entropy(tl[mt], ty_t[bi_t][mt])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    with torch.inference_mode():
                        iv_r, iv_tl = _eval_graphs(in_va_g, xd_in_va)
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
                            ce = float(F.cross_entropy(iv_tl[mt], torch.from_numpy(tier_in_va[mt]).to(dev)).item())
                            if ce < best_ce:
                                best_ce = ce
                                t_imp = True
                        if imp_j or t_imp:
                            ov_r, ov_tl = _eval_graphs(va_graphs, xd_va_t)
                            ot_r, ot_tl = _eval_graphs(te_graphs, xd_te_t)
                            for j in imp_j:
                                best_va_r[:, j] = ov_r[:, j]
                                best_te_r[:, j] = ot_r[:, j]
                            if t_imp:
                                best_va_p = F.softmax(ov_tl, dim=-1).cpu().numpy()
                                best_te_p = F.softmax(ot_tl, dim=-1).cpu().numpy()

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
        print(f"    {name} fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), oof_pr[nov_idx][mhn].argmax(1)))
    dt = time.monotonic() - t0
    print(format_metrics_line(name, m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
    save_model_preds(name, oof[nov_idx], te_reg.astype(np.float32), herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32))
    return {"model": name, **m, "clf_logloss": ll, "clf_mcc_argmax": mcca, "sec": round(dt, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="chemprop_mega_pure_graph,chemprop_scratch_rdkit,chemprop_mega_compact_xd")
    args = ap.parse_args()
    wanted = [x.strip() for x in args.models.split(",") if x.strip()]

    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    oa_p = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_p.append(feats["oa_molformer_preds"])
    p_mega = CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz"
    if p_mega.exists():
        oa_p.append(np.load(p_mega)["preds"].astype(np.float32))
    p_cb = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        oa_p.append(np.load(p_cb)["preds"].astype(np.float32))
    feats["oa_preds_all"] = np.hstack(oa_p).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]
    ]).astype(np.float32)

    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
    mega_sd = torch.load(MEGA_CKPT, map_location="cpu", weights_only=False)

    modes = {
        "chemprop_mega_pure_graph": "pure_graph",
        "chemprop_scratch_rdkit": "scratch_rdkit",
        "chemprop_mega_compact_xd": "compact_xd",
    }
    rows = [run_chemprop_variant(nm, modes[nm], graphs, feats, c6a_fold, data, mega_sd) for nm in wanted]
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_chemprop_suite.csv", index=False)


if __name__ == "__main__":
    main()
