"""Cross-Modality Multi-Target Functional Gradient Boosting (100% Zero-Leakage Nested Inner OOF).

Each boosting stage uses a strictly orthogonal modality/architecture trained on the HONEST inner-OOF
multi-target errors (with exact shifted C2 censoring bounds L - y_prev, U - y_prev) of the previous stage:
  - Stage 1 (`mt_boost_s1_2d`)      : Pure 2D + Mol-JEPA + Mega/84-task OneADMET + C6a Multi-Target C2 TabM
                                      (strictly 5-fold cluster-disjoint inner OOF inside tr_idx_k).
  - Stage 2 (`mt_boost_s2_3d_dock`) : Pure 3D Uni-Mol2 (vac + dock all15 + pocket u2_dock) + GNINA + DrugCLIP +
                                      SAND + ProLIF Multi-Target C2 TabM trained on Stage 1's honest shifted errors!
                                      Step size eta_j in [0, 1] fit strictly on inner OOF (ZERO outer-val peeking).
  - Stage 3 (`mt_boost_s3_gnn`)     : End-to-end Pure-Graph Mega-OneADMET CheMeleon D-MPNN (Chemprop v2) trained
                                      on Stage 2's honest shifted errors! Step size eta_j fit strictly on inner OOF.
"""

from __future__ import annotations

import gc
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem, RDLogger
from scipy.optimize import minimize_scalar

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
from train_modality_tabm import _build_view
from train_tabm_v2_and_pocket import _load_u2_vac_cls

RDLogger.DisableLog("rdApp.*")


def _inv_cluster_w(tr_idx: np.ndarray, cluster_ids: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
    w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** alpha for i in tr_idx], dtype=np.float32)
    return (w / np.mean(w)).astype(np.float32)


def _to_work_space(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    fin = np.isfinite(out[:, 3])
    out[fin, 3] = np.log1p(np.clip(out[fin, 3], 0.0, None))
    return out


def _from_work_space(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    out[:, 3] = np.expm1(np.clip(out[:, 3], -1.0, 5.0))
    return out


def _fit_inner_step_sizes(base_tr_w: np.ndarray, resid_tr_w: np.ndarray, y_orig_tr: np.ndarray) -> np.ndarray:
    """Fit per-target shrinkage step size eta_j in [0, 1.2] strictly on inner OOF (original eval space)."""
    etas = np.zeros(5, dtype=np.float32)
    for j in range(5):
        mj = np.isfinite(y_orig_tr[:, j])
        if not mj.any():
            continue
        yt = y_orig_tr[mj, j].astype(np.float64)
        b = base_tr_w[mj, j].astype(np.float64)
        r = resid_tr_w[mj, j].astype(np.float64)

        def loss_fn(eta: float) -> float:
            p = b + eta * r
            if j == 3:
                p = np.expm1(np.clip(p, -1.0, 5.0))
            return float(np.mean(np.abs(yt - p)))

        res = minimize_scalar(loss_fn, bounds=(0.0, 1.2), method="bounded")
        etas[j] = float(res.x)
    return etas


def _run_tabm_inner_oof_stage(
    x_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray,
    tr_idx: np.ndarray, data: dict, cluster_ids: np.ndarray,
    prev_tr_w: np.ndarray | None,
    n_inner: int = 5, epochs: int = 52, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (tr_oof_w, va_w, te_w) in work space (log1p for RPTEC), fitting residual if prev_tr_w is not None."""
    dev = torch.device("cuda")
    lo_all = _to_work_space(data["L"][tr_idx])
    hi_all = _to_work_space(data["U"][tr_idx])
    y_w_all = _to_work_space(data["y_eval"][tr_idx])
    y_orig_all = data["y_eval"][tr_idx]

    cl_w = _inv_cluster_w(tr_idx, cluster_ids, alpha=0.4)
    w_all = data["W"][tr_idx].copy() * cl_w[:, None]
    w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.70

    if prev_tr_w is not None:
        lo_all = np.where(np.isfinite(lo_all), lo_all - prev_tr_w, -np.inf)
        hi_all = np.where(np.isfinite(hi_all), hi_all - prev_tr_w, np.inf)
        y_w_all = np.where(np.isfinite(y_w_all), y_w_all - prev_tr_w, np.nan)

    tgt_w_t = torch.tensor([1.30, 1.15, 1.00, 1.40, 0.55], dtype=torch.float32, device=dev)
    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=seed)
    x_va_t, x_te_t = torch.from_numpy(x_va).to(dev), torch.from_numpy(x_te).to(dev)

    tr_oof_w = np.zeros((len(x_tr), 5), dtype=np.float32)
    va_bag_w = np.zeros((len(x_va), 5), dtype=np.float64)
    te_bag_w = np.zeros((len(x_te), 5), dtype=np.float64)

    for s in range(n_inner):
        in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
        med_np = np.array([float(np.nanmedian(y_w_all[in_tr, j])) for j in range(5)], dtype=np.float32)
        sc_np = np.array([max(float(np.nanmean(np.abs(y_w_all[in_tr, j] - np.nanmean(y_w_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
        med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)

        lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
        hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
        lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
        hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))

        x_in_tr, x_in_va = torch.from_numpy(x_tr[in_tr]).to(dev), torch.from_numpy(x_tr[in_va]).to(dev)
        prev_iv = prev_tr_w[in_va] if prev_tr_w is not None else 0.0
        y_iv_orig = y_orig_all[in_va]

        torch.manual_seed(seed * 37 + s)
        model = TabMModel(
            n_num_features=x_tr.shape[1], cat_cardinalities=[], n_classes=5,
            backbone={"type": "MLP", "n_blocks": 3, "d_block": 448, "dropout": 0.38},
            bins=None, num_embeddings=None, arch_type="tabm-mini", k=32, share_training_batches=True,
        ).to(dev)
        opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.0e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

        best_e = np.full(5, np.inf)
        best_iv = np.zeros((len(in_va), 5), dtype=np.float32)
        best_va = np.zeros((len(x_va), 5), dtype=np.float32)
        best_te = np.zeros((len(x_te), 5), dtype=np.float32)

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(in_tr), device=dev)
            for st in range(0, len(in_tr), 128):
                bi = perm[st : st + 128]
                opt.zero_grad(set_to_none=True)
                pz = model(x_in_tr[bi], None)
                err = torch.where(hl_t[bi].unsqueeze(1), F.relu(lo_z[bi].unsqueeze(1) - pz), torch.zeros_like(pz)) + torch.where(
                    hh_t[bi].unsqueeze(1), F.relu(pz - hi_z[bi].unsqueeze(1)), torch.zeros_like(pz)
                )
                denom = wt_t[bi].unsqueeze(1).sum(dim=0).clamp(min=1e-4)
                loss = (tgt_w_t * ((wt_t[bi].unsqueeze(1) * err).sum(dim=0) / denom).mean(dim=0)).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                model.eval()
                with torch.inference_mode():
                    iv_w = (torch.cat([model(x_in_va[i : i + 512], None).mean(1) for i in range(0, len(in_va), 512)]) * sc_t + med_t).cpu().numpy()
                    iv_eval = _from_work_space(iv_w + prev_iv)
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_iv_orig[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_eval[mj, j] - y_iv_orig[mj, j])))
                            if ej < best_e[j]:
                                best_e[j] = ej
                                imp_j.append(j)
                    if imp_j:
                        ov_w = (torch.cat([model(x_va_t[i : i + 512], None).mean(1) for i in range(0, len(x_va), 512)]) * sc_t + med_t).cpu().numpy()
                        ot_w = (torch.cat([model(x_te_t[i : i + 512], None).mean(1) for i in range(0, len(x_te), 512)]) * sc_t + med_t).cpu().numpy()
                        for j in imp_j:
                            best_iv[:, j] = iv_w[:, j]
                            best_va[:, j] = ov_w[:, j]
                            best_te[:, j] = ot_w[:, j]

        tr_oof_w[in_va] = best_iv
        va_bag_w += best_va / n_inner
        te_bag_w += best_te / n_inner
        del model
        torch.cuda.empty_cache()

    return tr_oof_w, va_bag_w.astype(np.float32), te_bag_w.astype(np.float32)


class PureGraphResidGNN(nn.Module):
    def __init__(self, mp: BondMessagePassing, drop: float = 0.30):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        self.head = nn.Sequential(
            nn.LayerNorm(mp.output_dim),
            nn.Dropout(drop),
            nn.Linear(mp.output_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(drop * 0.8),
            nn.Linear(256, 5),
        )

    def forward(self, bmg: BatchMolGraph) -> torch.Tensor:
        return self.head(self.agg(self.mp(bmg), bmg.batch))


def _run_gnn_inner_oof_stage(
    graphs: list, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray,
    data: dict, cluster_ids: np.ndarray, mega_sd: dict,
    prev_tr_w: np.ndarray, n_inner: int = 4, epochs: int = 18, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dev = torch.device("cuda")
    lo_all = np.where(np.isfinite(_to_work_space(data["L"][tr_idx])), _to_work_space(data["L"][tr_idx]) - prev_tr_w, -np.inf)
    hi_all = np.where(np.isfinite(_to_work_space(data["U"][tr_idx])), _to_work_space(data["U"][tr_idx]) - prev_tr_w, np.inf)
    y_w_all = np.where(np.isfinite(_to_work_space(data["y_eval"][tr_idx])), _to_work_space(data["y_eval"][tr_idx]) - prev_tr_w, np.nan)
    y_orig_all = data["y_eval"][tr_idx]

    cl_w = _inv_cluster_w(tr_idx, cluster_ids, alpha=0.4)
    w_all = data["W"][tr_idx].copy() * cl_w[:, None]
    w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.70

    tgt_w_t = torch.tensor([1.30, 1.15, 1.00, 1.40, 0.55], dtype=torch.float32, device=dev)
    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=seed)
    va_g = [graphs[i] for i in va_idx]
    te_g = [graphs[i] for i in te_idx]

    tr_oof_w = np.zeros((len(tr_idx), 5), dtype=np.float32)
    va_bag_w = np.zeros((len(va_idx), 5), dtype=np.float64)
    te_bag_w = np.zeros((len(te_idx), 5), dtype=np.float64)

    for s in range(n_inner):
        in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
        med_np = np.array([float(np.nanmedian(y_w_all[in_tr, j])) for j in range(5)], dtype=np.float32)
        sc_np = np.array([max(float(np.nanmean(np.abs(y_w_all[in_tr, j] - np.nanmean(y_w_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
        med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)

        lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
        hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
        lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
        hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))

        in_tr_g = [graphs[tr_idx[i]] for i in in_tr]
        in_va_g = [graphs[tr_idx[i]] for i in in_va]
        prev_iv = prev_tr_w[in_va]
        y_iv_orig = y_orig_all[in_va]

        torch.manual_seed(seed * 41 + s)
        rng = np.random.default_rng(seed * 41 + s)
        mp = BondMessagePassing(**mega_sd["hyper_parameters"])
        mp.load_state_dict(mega_sd["state_dict"])
        model = PureGraphResidGNN(mp, drop=0.30).to(dev)
        opt = torch.optim.AdamW(
            [{"params": model.mp.parameters(), "lr": 1.0e-4, "weight_decay": 2e-2}, {"params": model.head.parameters(), "lr": 7e-4, "weight_decay": 2e-2}]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        best_e = np.full(5, np.inf)
        best_iv = np.zeros((len(in_va), 5), dtype=np.float32)
        best_va = np.zeros((len(va_idx), 5), dtype=np.float32)
        best_te = np.zeros((len(te_idx), 5), dtype=np.float32)

        def _pred(gl):
            out = []
            for i in range(0, len(gl), 256):
                bmg = BatchMolGraph(gl[i : i + 256])
                bmg.to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p = model(bmg)
                out.append(p.float() * sc_t + med_t)
            return torch.cat(out).cpu().numpy()

        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(len(in_tr))
            for st in range(0, len(in_tr), 64):
                bi = perm[st : st + 64]
                bmg = BatchMolGraph([in_tr_g[i] for i in bi])
                bmg.to(dev)
                bi_t = torch.from_numpy(bi).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz = model(bmg)
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz), torch.zeros_like(pz)) + torch.where(
                        hh_t[bi_t], F.relu(pz - hi_z[bi_t]), torch.zeros_like(pz)
                    )
                    denom = wt_t[bi_t].sum(dim=0).clamp(min=1e-4)
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / denom)).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                model.eval()
                with torch.inference_mode():
                    iv_w = _pred(in_va_g)
                    iv_eval = _from_work_space(iv_w + prev_iv)
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_iv_orig[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_eval[mj, j] - y_iv_orig[mj, j])))
                            if ej < best_e[j]:
                                best_e[j] = ej
                                imp_j.append(j)
                    if imp_j:
                        ov_w = _pred(va_g)
                        ot_w = _pred(te_g)
                        for j in imp_j:
                            best_iv[:, j] = iv_w[:, j]
                            best_va[:, j] = ov_w[:, j]
                            best_te[:, j] = ot_w[:, j]

        tr_oof_w[in_va] = best_iv
        va_bag_w += best_va / n_inner
        te_bag_w += best_te / n_inner
        del model
        torch.cuda.empty_cache()

    return tr_oof_w, va_bag_w.astype(np.float32), te_bag_w.astype(np.float32)


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    feats["u2_vac_cls_boltz"] = _load_u2_vac_cls(data)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    feats["moljepa_next4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    oa_p = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_p.append(feats["oa_molformer_preds"])
    p_cb = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        dcb = np.load(p_cb)
        oa_p.append(dcb["preds"].astype(np.float32))
    feats["oa_preds_all"] = np.hstack(oa_p).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]
    ]).astype(np.float32)

    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
    mega_sd = torch.load(MEGA_CKPT, map_location="cpu", weights_only=False)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    oof_s1, te_s1 = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_s2, te_s2 = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_s3, te_s3 = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        y_tr_orig = data["y_eval"][tr_idx]

        # Stage 1: Pure 2D + Mol-JEPA + OneADMET Multi-Target C2 TabM
        x2_tr, x2_va, x2_te = _build_view("2d_jepa_oa", feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
        s1_tr_w, s1_va_w, s1_te_w = _run_tabm_inner_oof_stage(x2_tr, x2_va, x2_te, tr_idx, data, cluster_ids, prev_tr_w=None, seed=100 + k)
        oof_s1[va_idx] = _from_work_space(s1_va_w)
        te_s1 += _from_work_space(s1_te_w) / n_folds
        del x2_tr, x2_va, x2_te

        # Stage 2: Pure 3D + Docking Multi-Target C2 TabM trained on Stage 1's honest errors!
        x3_tr, x3_va, x3_te = _build_view("3d_dock", feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=242 + k)
        r2_tr_w, r2_va_w, r2_te_w = _run_tabm_inner_oof_stage(x3_tr, x3_va, x3_te, tr_idx, data, cluster_ids, prev_tr_w=s1_tr_w, seed=200 + k)
        eta2 = _fit_inner_step_sizes(s1_tr_w, r2_tr_w, y_tr_orig)
        s2_tr_w = s1_tr_w + eta2[None, :] * r2_tr_w
        s2_va_w = s1_va_w + eta2[None, :] * r2_va_w
        s2_te_w = s1_te_w + eta2[None, :] * r2_te_w
        oof_s2[va_idx] = _from_work_space(s2_va_w)
        te_s2 += _from_work_space(s2_te_w) / n_folds
        del x3_tr, x3_va, x3_te

        # Stage 3: End-to-End Pure-Graph CheMeleon D-MPNN trained on Stage 2's honest errors!
        r3_tr_w, r3_va_w, r3_te_w = _run_gnn_inner_oof_stage(graphs, tr_idx, va_idx, te_idx, data, cluster_ids, mega_sd, prev_tr_w=s2_tr_w, seed=300 + k)
        eta3 = _fit_inner_step_sizes(s2_tr_w, r3_tr_w, y_tr_orig)
        s3_va_w = s2_va_w + eta3[None, :] * r3_va_w
        s3_te_w = s2_te_w + eta3[None, :] * r3_te_w
        oof_s3[va_idx] = _from_work_space(s3_va_w)
        te_s3 += _from_work_space(s3_te_w) / n_folds

        print(f"  MT-Boost fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s) | eta2={np.round(eta2, 2)} eta3={np.round(eta3, 2)}", flush=True)
        gc.collect()

    dt = time.monotonic() - t0
    rows = []
    for nm, oo, te in (
        ("mt_boost_s1_2d", oof_s1, te_s1),
        ("mt_boost_s2_3d_on_2d", oof_s2, te_s2),
        ("mt_boost_s3_gnn_on_2d3d", oof_s3, te_s3),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        print(format_metrics_line(nm, m, sec=dt), flush=True)
        save_model_preds(nm, oo[nov_idx], te.astype(np.float32))
        rows.append({"model": nm, **m})
    pd.DataFrame(rows).to_csv(EXP_DIR / "metrics_mt_boosting.csv", index=False)


if __name__ == "__main__":
    main()
