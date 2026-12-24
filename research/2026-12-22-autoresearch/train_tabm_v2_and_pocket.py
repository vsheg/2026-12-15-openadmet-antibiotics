"""Upgraded TabM (k=32) Multi-Task Mega + Target-Specific Pocket TabM + Log1p-RPTEC & Huber variants (ZERO val peeking).

Builds directly on our #1 single-model architecture (`mm_tabm_fused = 0.7492`):
1. mm_tabm_mega      : All Tier-1 blocks + Mega-OneADMET (300-d proteome/ADMET preds + 256-d SVD emb) + MoLFormer-OA emb
                       + Mol-JEPA (all 8 modalities) + Uni-Mol2 (vac atom_mean + vac cls + dock all15) + ProLIF + C6a,
                       with 8-inner-fold cluster-disjoint bagging (87.5% of tr_idx per bag, checks from ep >= 4).
2. mm_tabm_log_rptec : Same features, trains RPTEC_Cytotoxicity on log1p(clip(y, 0)) -> expm1 back-transform to cure
                       right-tail over-dispersion on non-toxic novel compounds!
3. ts_pocket_tabm    : Target-Specific Pocket-Focused TabM (each endpoint trained with C2_Bounded_MAE_w025 on its exact
                       matched protein pockets' undiluted ProLIF residue contacts, GNINA/DrugCLIP/SAND, pocket u2_dock,
                       Mega-OneADMET preds, RDKit2D, embeddings SVDs, and C6a!).
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import QuantileTransformer, RobustScaler

from eval_utils import (
    ALL_REG_TARGETS,
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import KT_300K, _fsl_to_f32, load_all_feature_blocks
from src.config import FEATURES_DIR
from train_target_specific import TARGET_MOLJEPA, TARGET_POCKETS, TARGET_U2_DOCK, _build_pocket_slices
import scipy.sparse as sp


def _cluster_inner_folds(tr_idx: np.ndarray, cluster_ids: np.ndarray, n_sub: int = 8, seed: int = 42) -> np.ndarray:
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


def _load_u2_vac_cls(data: dict) -> np.ndarray:
    id_to_all = data["id_to_all"]
    n_all = len(data["all_ids"])
    et = pq.read_table(FEATURES_DIR / "etkdgv3" / "energies.parquet")
    e_rows = np.array([id_to_all[lid] for lid in et["ligand_id"].to_pylist()], dtype=np.int64)
    rel_e = et["rel_energy_kcal"].to_numpy(zero_copy_only=False).astype(np.float64)
    ew = np.exp(-np.clip(rel_e, 0.0, 50.0) / KT_300K)
    ebw = (ew / np.maximum(np.bincount(e_rows, weights=ew, minlength=n_all)[e_rows], 1e-12)).astype(np.float32)
    u2_cls = _fsl_to_f32(pq.read_table(FEATURES_DIR / "unimol2" / "etkdgv3.parquet", columns=["cls"])["cls"])
    w_vac = sp.csr_matrix((ebw, (e_rows, np.arange(len(e_rows)))), shape=(n_all, len(e_rows)), dtype=np.float32)
    return np.asarray(w_vac @ u2_cls, dtype=np.float32)


def _qt_fit(x_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray, seed: int):
    tr64, va64, te64 = x_tr.astype(np.float64), x_va.astype(np.float64), x_te.astype(np.float64)
    med = np.nanmedian(tr64, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr64 = np.where(np.isfinite(tr64), tr64, med)
    va64 = np.where(np.isfinite(va64), va64, med)
    te64 = np.where(np.isfinite(te64), te64, med)
    keep = np.ptp(tr64, axis=0) > 1e-12
    qt = QuantileTransformer(n_quantiles=min(512, len(tr64)), output_distribution="normal", random_state=seed)
    return (
        np.clip(qt.fit_transform(tr64[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(va64[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(te64[:, keep]), -5.0, 5.0).astype(np.float32),
    )


def _svd_rob(x_src, tr_idx, va_idx, te_idx, nc: int, seed: int):
    svd = TruncatedSVD(n_components=min(nc, x_src.shape[1] - 1), random_state=seed)
    tr_s = svd.fit_transform(x_src[tr_idx]).astype(np.float32)
    va_s = svd.transform(x_src[va_idx]).astype(np.float32)
    te_s = svd.transform(x_src[te_idx]).astype(np.float32)
    sc = RobustScaler()
    return (
        np.clip(sc.fit_transform(tr_s), -8.0, 8.0).astype(np.float32),
        np.clip(sc.transform(va_s), -8.0, 8.0).astype(np.float32),
        np.clip(sc.transform(te_s), -8.0, 8.0).astype(np.float32),
    )


def _build_mega_tabm_fold(feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, seed: int):
    tr_p, va_p, te_p = [], [], []
    svd_specs = [
        ("chemeleon", 256),
        ("oa_chemeleon_emb", 256),
        *( [("oa_mega_emb", 256)] if "oa_mega_emb" in feats else [] ),
        ("oa_fp_mlp_emb", 192),
        *( [("oa_molformer_emb", 128)] if "oa_molformer_emb" in feats else [] ),
        ("u2_vac_mean_boltz", 256),
        ("u2_vac_cls_boltz", 128),
        ("u2_dock_all15_cnn", 256),
        ("moljepa_top4", 256),
        ("moljepa_next4", 128),
        ("prolif_res_csr", 160),
    ]
    for bname, nc in svd_specs:
        a, b, c = _svd_rob(feats[bname], tr_idx, va_idx, te_idx, nc, seed=seed)
        tr_p.append(a); va_p.append(b); te_p.append(c)

    qt_mats = [feats["rdkit_2d"], feats["oa_preds_all"], feats["dock_phys_all"], c6a_k]
    if "oa_mega_preds" in feats:
        qt_mats.append(feats["oa_mega_preds"])
    for mat in qt_mats:
        a, b, c = _qt_fit(mat[tr_idx], mat[va_idx], mat[te_idx], seed=seed)
        tr_p.append(a); va_p.append(b); te_p.append(c)
    return np.hstack(tr_p), np.hstack(va_p), np.hstack(te_p)


def _train_tabm_multitask(
    x_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray,
    tr_idx: np.ndarray, data: dict, cluster_ids: np.ndarray,
    log_rptec: bool = False, huber_beta: float = 0.0, n_inner: int = 8, epochs: int = 60, seed: int = 42,
):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lo_all = data["L"][tr_idx].copy()
    hi_all = data["U"][tr_idx].copy()
    w_all = data["W"][tr_idx].copy()
    y_ev_all = data["y_eval"][tr_idx].copy()

    if log_rptec:
        # Transform RPTEC (col 3) into log1p(clip(y, 0)) space; back-transform via expm1!
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))

    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=seed)
    x_va_t = torch.from_numpy(x_va).to(dev)
    x_te_t = torch.from_numpy(x_te).to(dev)

    va_bag = np.zeros((len(x_va), 5), dtype=np.float64)
    te_bag = np.zeros((len(x_te), 5), dtype=np.float64)

    for s in range(n_inner):
        in_tr = np.flatnonzero(sub != s)
        in_va = np.flatnonzero(sub == s)

        med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
        sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
        med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)

        lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
        hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
        lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
        hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))

        x_in_tr = torch.from_numpy(x_tr[in_tr]).to(dev)
        x_in_va = torch.from_numpy(x_tr[in_va]).to(dev)
        y_in_va_orig = data["y_eval"][tr_idx[in_va]]  # ALWAYS evaluate early-stopping MAE in ORIGINAL eval space!

        torch.manual_seed(seed * 19 + s)
        model = TabMModel(
            n_num_features=x_tr.shape[1],
            cat_cardinalities=[],
            n_classes=5,
            backbone={"type": "MLP", "n_blocks": 3, "d_block": 512, "dropout": 0.35},
            bins=None,
            num_embeddings=None,
            arch_type="tabm-mini",
            k=32,
            share_training_batches=True,
        ).to(dev)
        opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.1e-3, weight_decay=2.0e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

        best_e = np.full(5, np.inf)
        best_va = np.zeros((len(x_va), 5), dtype=np.float32)
        best_te = np.zeros((len(x_te), 5), dtype=np.float32)

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(in_tr), device=dev)
            for start in range(0, len(in_tr), 128):
                bi = perm[start : start + 128]
                opt.zero_grad(set_to_none=True)
                pz = model(x_in_tr[bi], None)  # (B, K, 5)
                lz, hz = lo_z[bi].unsqueeze(1), hi_z[bi].unsqueeze(1)
                hl, hh = hl_t[bi].unsqueeze(1), hh_t[bi].unsqueeze(1)
                wb = wt_t[bi].unsqueeze(1)
                raw_err = torch.where(hl, F.relu(lz - pz), torch.zeros_like(pz)) + torch.where(
                    hh, F.relu(pz - hz), torch.zeros_like(pz)
                )
                if huber_beta > 0:
                    err = torch.where(raw_err < huber_beta, 0.5 * raw_err * raw_err / huber_beta, raw_err - 0.5 * huber_beta)
                else:
                    err = raw_err
                obs = (wb > 0).sum(dim=0).clamp(min=1).float()
                loss = ((wb * err).sum(dim=0) / obs).mean(dim=0).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                model.eval()
                with torch.inference_mode():
                    iv_p = (torch.cat([model(x_in_va[i : i + 512], None).mean(1) for i in range(0, len(in_va), 512)]) * sc_t + med_t).cpu().numpy()
                    if log_rptec:
                        iv_p[:, 3] = np.expm1(np.clip(iv_p[:, 3], -1.0, 5.0))
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_in_va_orig[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_p[mj, j] - y_in_va_orig[mj, j])))
                            if ej < best_e[j]:
                                best_e[j] = ej
                                imp_j.append(j)
                    if imp_j:
                        ov = (torch.cat([model(x_va_t[i : i + 512], None).mean(1) for i in range(0, len(x_va), 512)]) * sc_t + med_t).cpu().numpy()
                        ot = (torch.cat([model(x_te_t[i : i + 512], None).mean(1) for i in range(0, len(x_te), 512)]) * sc_t + med_t).cpu().numpy()
                        if log_rptec:
                            ov[:, 3] = np.expm1(np.clip(ov[:, 3], -1.0, 5.0))
                            ot[:, 3] = np.expm1(np.clip(ot[:, 3], -1.0, 5.0))
                        for j in imp_j:
                            best_va[:, j] = ov[:, j]
                            best_te[:, j] = ot[:, j]

        va_bag += best_va / n_inner
        te_bag += best_te / n_inner
        del model
        torch.cuda.empty_cache()

    return va_bag.astype(np.float32), te_bag.astype(np.float32)


def run_pocket_tabm(feats: dict, c6a_fold: np.ndarray, data: dict) -> dict:
    """Target-specific pocket-focused TabM (k=32, C2 loss, inner 6-fold cluster bagging)."""
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pslices = _build_pocket_slices()
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)

    for j, tgt in enumerate(ALL_REG_TARGETS):
        tj = time.monotonic()
        ps = pslices[tgt]
        u2_key = TARGET_U2_DOCK[tgt]
        mj_mat = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA[tgt]]).astype(np.float32)
        pocket_phys = np.hstack([
            feats["gnina_scores"][:, ps["gnina"]],
            feats["prolif_summary"][:, ps["prolif_sum"]],
            feats["drugclip_sims"][:, ps["dclip"]],
            feats["sand_sims"][:, ps["sand"]],
            feats["u2_dock_shifts"][:, ps["shifts"]],
        ]).astype(np.float32)
        pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]

        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

            tr_p, va_p, te_p = [], [], []
            for src, nc in (
                (feats["chemeleon"], 224),
                (feats["oa_chemeleon_emb"], 224),
                *( [(feats["oa_mega_emb"], 224)] if "oa_mega_emb" in feats else [] ),
                (feats["oa_fp_mlp_emb"], 160),
                *( [(feats["oa_molformer_emb"], 128)] if "oa_molformer_emb" in feats else [] ),
                (feats["u2_vac_mean_boltz"], 224),
                (feats[u2_key], 224),
                (mj_mat, 224),
                (pr_csr, 128),
            ):
                a, b, c = _svd_rob(src, tr_idx, va_idx, te_idx, nc, seed=42 + k)
                tr_p.append(a); va_p.append(b); te_p.append(c)

            qt_mats = [pocket_phys, feats["rdkit_2d"], feats["oa_preds_all"], c6a_fold[k]]
            if "oa_mega_preds" in feats:
                qt_mats.append(feats["oa_mega_preds"])
            for mat in qt_mats:
                a, b, c = _qt_fit(mat[tr_idx], mat[va_idx], mat[te_idx], seed=42 + k)
                tr_p.append(a); va_p.append(b); te_p.append(c)

            xtr, xva, xte = np.hstack(tr_p), np.hstack(va_p), np.hstack(te_p)
            xva_t, xte_t = torch.from_numpy(xva).to(dev), torch.from_numpy(xte).to(dev)

            lo_all, hi_all, w_all = data["L"][tr_idx, j], data["U"][tr_idx, j], data["W"][tr_idx, j]
            y_ev_all = data["y_eval"][tr_idx, j]
            obs_any = w_all > 0
            n_inner = 6
            sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=600 + 10 * k + j)

            va_bag = np.zeros(len(va_idx), dtype=np.float64)
            te_bag = np.zeros(n_te, dtype=np.float64)

            for s in range(n_inner):
                in_tr = np.flatnonzero((sub != s) & obs_any)
                in_va = np.flatnonzero((sub == s) & np.isfinite(y_ev_all))
                yv = y_ev_all[in_tr]
                yv = yv[np.isfinite(yv)]
                med = float(np.median(yv))
                sc = max(float(np.mean(np.abs(yv - np.mean(yv)))), 1e-4)

                lo_t = torch.from_numpy(lo_all[in_tr]).to(dev)
                hi_t = torch.from_numpy(hi_all[in_tr]).to(dev)
                wt_t = torch.from_numpy(w_all[in_tr]).to(dev)
                hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
                lo_z = torch.where(hl_t, (lo_t - med) / sc, torch.zeros_like(lo_t))
                hi_z = torch.where(hh_t, (hi_t - med) / sc, torch.zeros_like(hi_t))

                xin_tr = torch.from_numpy(xtr[in_tr]).to(dev)
                xin_va = torch.from_numpy(xtr[in_va]).to(dev)
                yin_va = y_ev_all[in_va]

                torch.manual_seed(700 + 100 * k + 10 * j + s)
                model = TabMModel(
                    n_num_features=xtr.shape[1], cat_cardinalities=[], n_classes=1,
                    backbone={"type": "MLP", "n_blocks": 3, "d_block": 384, "dropout": 0.35},
                    bins=None, num_embeddings=None, arch_type="tabm-mini", k=32, share_training_batches=True,
                ).to(dev)
                opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.0e-3, weight_decay=2.0e-2)
                epochs = 55
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

                best_e = np.inf
                best_va = np.zeros(len(va_idx), dtype=np.float32)
                best_te = np.zeros(n_te, dtype=np.float32)

                for ep in range(1, epochs + 1):
                    model.train()
                    perm = torch.randperm(len(in_tr), device=dev)
                    for start in range(0, len(in_tr), 128):
                        bi = perm[start : start + 128]
                        opt.zero_grad(set_to_none=True)
                        pz = model(xin_tr[bi], None).squeeze(-1)  # (B, K)
                        lz, hz = lo_z[bi].unsqueeze(1), hi_z[bi].unsqueeze(1)
                        hl, hh = hl_t[bi].unsqueeze(1), hh_t[bi].unsqueeze(1)
                        wb = wt_t[bi].unsqueeze(1)
                        err = torch.where(hl, F.relu(lz - pz), torch.zeros_like(pz)) + torch.where(
                            hh, F.relu(pz - hz), torch.zeros_like(pz)
                        )
                        loss = ((wb * err).sum(dim=0) / (wb > 0).sum(dim=0).clamp(min=1).float()).mean()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                        model.eval()
                        with torch.inference_mode():
                            iv = (model(xin_va, None).squeeze(-1).mean(1) * sc + med).cpu().numpy()
                            ej = float(np.mean(np.abs(iv - yin_va)))
                            if ej < best_e:
                                best_e = ej
                                best_va = (model(xva_t, None).squeeze(-1).mean(1) * sc + med).cpu().numpy()
                                best_te = (torch.cat([model(xte_t[i : i + 512], None).squeeze(-1).mean(1) for i in range(0, n_te, 512)]) * sc + med).cpu().numpy()

                va_bag += best_va / n_inner
                te_bag += best_te / n_inner
                del model
                torch.cuda.empty_cache()

            oof[va_idx, j] = va_bag.astype(np.float32)
            te_reg[:, j] += te_bag / n_folds
        print(f"  ts_pocket_tabm [{tgt:19s}] done ({time.monotonic()-tj:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    dt = time.monotonic() - t0
    print(format_metrics_line("ts_pocket_tabm", m, sec=dt), flush=True)
    save_model_preds("ts_pocket_tabm", oof[nov_idx], te_reg.astype(np.float32))
    return {"model": "ts_pocket_tabm", **m, "sec": round(dt, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="mm_tabm_mega,mm_tabm_log_rptec,mm_tabm_huber,ts_pocket_tabm")
    args = ap.parse_args()
    wanted = [x.strip() for x in args.models.split(",") if x.strip()]

    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    feats["u2_vac_cls_boltz"] = _load_u2_vac_cls(data)
    p_mega = CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz"
    if p_mega.exists():
        d_m = np.load(p_mega)
        feats["oa_mega_preds"] = d_m["preds"].astype(np.float32)
        feats["oa_mega_emb"] = d_m["emb"].astype(np.float32)
        print(f"Loaded Mega-OneADMET: preds={feats['oa_mega_preds'].shape}, emb={feats['oa_mega_emb'].shape}", flush=True)

    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    feats["moljepa_next4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    oa_p = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_p.append(feats["oa_molformer_preds"])
    feats["oa_preds_all"] = np.hstack(oa_p).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]
    ]).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    rows = []
    mt_models = [x for x in wanted if x in ("mm_tabm_mega", "mm_tabm_log_rptec", "mm_tabm_huber")]
    if mt_models:
        print("Pre-building 7 fold-pure Mega TabM matrices ...", flush=True)
        fold_mats = []
        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            fold_mats.append(_build_mega_tabm_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k))
        print(f"Mega TabM fold dim = {fold_mats[0][0].shape[1]}", flush=True)

        for mname in mt_models:
            t0 = time.monotonic()
            oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
            te_reg = np.zeros((n_te, 5), dtype=np.float64)
            for k in range(n_folds):
                tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
                va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
                xtr, xva, xte = fold_mats[k]
                va_r, te_r = _train_tabm_multitask(
                    xtr, xva, xte, tr_idx, data, cluster_ids,
                    log_rptec=(mname == "mm_tabm_log_rptec"),
                    huber_beta=(0.35 if mname == "mm_tabm_huber" else 0.0),
                    n_inner=8, epochs=60, seed=42 + 10 * k + (100 if mname != "mm_tabm_mega" else 0),
                )
                oof[va_idx] = va_r
                te_reg += te_r / n_folds
            m = evaluate_novel_oof(oof[nov_idx], data)
            dt = time.monotonic() - t0
            print(format_metrics_line(mname, m, sec=dt), flush=True)
            save_model_preds(mname, oof[nov_idx], te_reg.astype(np.float32))
            rows.append({"model": mname, **m, "sec": round(dt, 1)})

    if "ts_pocket_tabm" in wanted:
        rows.append(run_pocket_tabm(feats, c6a_fold, data))

    if rows:
        pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_tabm_v2.csv", index=False)


if __name__ == "__main__":
    main()
