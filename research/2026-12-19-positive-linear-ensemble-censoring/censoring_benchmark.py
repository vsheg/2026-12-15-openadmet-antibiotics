"""Systematic benchmark of 8 censoring techniques across 3 diverse backbones (5-fold Murcko scaffold CV)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import erf
from sklearn.preprocessing import RobustScaler
from torch import nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from data_utils import (
    ASSAY_BOUNDS,
    CENSORED_TARGETS,
    compute_rae,
    load_aligned_datasets,
    load_or_build_feature_matrices,
    load_unimol2_docked_matrices,
    nested_l1_spline_calibrate,
    truncated_laplace_median,
    truncated_normal_median,
)

from src.config import SMILES_COL

PREDS_DIR = _THIS_DIR / "preds" / "censoring"
PREDS_DIR.mkdir(parents=True, exist_ok=True)


# ── Exact Differentiable Censoring Losses (PyTorch) ──────────────────────────


def _torch_log_laplace_cdf(z: torch.Tensor) -> torch.Tensor:
    """Numerically exact log F_Laplace(z) for all z in (-inf, +inf)."""
    neg = z < 0.0
    # z < 0: log(0.5 * exp(z)) = z - log(2)
    # z >= 0: log(1 - 0.5 * exp(-z)) = log1p(-0.5 * exp(-z))
    pos_val = torch.log1p((-0.5 * torch.exp(-z.clamp(min=0.0))).clamp(min=-0.999999))
    return torch.where(neg, z - np.log(2.0), pos_val)


def _torch_log_norm_cdf(z: torch.Tensor) -> torch.Tensor:
    """Numerically stable log Phi(z) using exact erfc + asymptotic tail for z < -6."""
    # For z >= -6: log(0.5 * erfc(-z / sqrt(2)))
    safe = z.clamp(min=-6.0)
    exact = torch.log((0.5 * torch.erfc(-safe / np.sqrt(2.0))).clamp(min=1e-12))
    # Asymptotic Mill's expansion for z < -6: -0.5*z^2 - log(-z) - 0.5*log(2*pi)
    z_neg = z.clamp(max=-6.0)
    asymp = -0.5 * z_neg * z_neg - torch.log(-z_neg) - 0.5 * np.log(2.0 * np.pi)
    return torch.where(z < -6.0, asymp, exact)


def censored_loss_torch(
    pred: torch.Tensor,
    y: torch.Tensor,
    mod_code: torch.Tensor,
    log_scale: torch.Tensor,
    method: str,
) -> torch.Tensor:
    """Compute per-sample censored loss. mod_code: 0='=', 1='<', 2='>'."""
    eq = mod_code == 0
    lt = mod_code == 1

    if method == "C0_Uncensored_MAE":
        return torch.abs(pred - y)[eq].mean()

    if method == "C1_Naive_Bound_L1":
        return torch.abs(pred - y).mean()

    if method in ("C2_Bounded_MAE_w025", "C3_Bounded_MAE_w100"):
        alpha = 0.25 if method == "C2_Bounded_MAE_w025" else 1.0
        l_eq = torch.abs(pred - y)
        l_lt = alpha * F.relu(pred - y)
        l_gt = alpha * F.relu(y - pred)
        loss = torch.where(eq, l_eq, torch.where(lt, l_lt, l_gt))
        return loss.mean()

    if method == "C4_Laplace_Tobit_MLE":
        b = torch.exp(log_scale.clamp(-4.0, 4.0))
        l_eq = torch.abs(y - pred) / b + torch.log(2.0 * b)
        l_lt = -_torch_log_laplace_cdf((y - pred) / b)
        l_gt = -_torch_log_laplace_cdf((pred - y) / b)
        return torch.where(eq, l_eq, torch.where(lt, l_lt, l_gt)).mean()

    if method == "C5_Gaussian_Tobit_MLE":
        s = torch.exp(log_scale.clamp(-4.0, 4.0))
        l_eq = 0.5 * ((y - pred) / s) ** 2 + torch.log(s) + 0.5 * np.log(2.0 * np.pi)
        l_lt = -_torch_log_norm_cdf((y - pred) / s)
        l_gt = -_torch_log_norm_cdf((pred - y) / s)
        return torch.where(eq, l_eq, torch.where(lt, l_lt, l_gt)).mean()

    raise ValueError(f"Unknown torch censoring method: {method}")


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _CensoredResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 512, depth: int = 3, dropout: float = 0.40) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.blocks = nn.ModuleList([_ResBlock(hidden_dim, dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


def fit_predict_resmlp_censor(
    x_tr_full: np.ndarray,
    x_te_full: np.ndarray,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    lt_m: np.ndarray,
    gt_m: np.ndarray,
    fold_id: np.ndarray,
    method: str,
    seeds: tuple[int, ...] = (42, 43),
    epochs: int = 55,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train 5-fold scaffold-CV UniMol2DockedResMLP with specified censoring method."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    any_m = eq_m | lt_m | gt_m
    mod_all = np.where(eq_m, 0, np.where(lt_m, 1, 2)).astype(np.int64)

    oof = np.zeros(len(y_all), dtype=np.float64)
    test_pred = np.zeros(len(x_te_full), dtype=np.float64)
    scales: list[float] = []

    for k in range(5):
        va_all = fold_id == k
        va_eq = va_all & eq_m
        tr_mask = (fold_id != k) & (eq_m if method == "C0_Uncensored_MAE" else any_m)

        scaler = RobustScaler()
        xtr = np.clip(scaler.fit_transform(x_tr_full[tr_mask]), -10.0, 10.0).astype(np.float32)
        xva_all = np.clip(scaler.transform(x_tr_full[va_all]), -10.0, 10.0).astype(np.float32)
        xva_eq = np.clip(scaler.transform(x_tr_full[va_eq]), -10.0, 10.0).astype(np.float32)
        xte = np.clip(scaler.transform(x_te_full), -10.0, 10.0).astype(np.float32)

        ytr_raw = y_all[tr_mask].astype(np.float32)
        mtr = mod_all[tr_mask]
        yva_eq_raw = y_all[va_eq].astype(np.float32)

        # Standardize target by uncensored fold median & MAD for numerical stability
        y_eq_tr = y_all[(fold_id != k) & eq_m]
        ymed = float(np.median(y_eq_tr))
        ystd = max(float(np.std(y_eq_tr)), 1e-4)
        ytr = ((ytr_raw - ymed) / ystd).astype(np.float32)
        yva_eq = ((yva_eq_raw - ymed) / ystd).astype(np.float32)

        xtr_t = torch.from_numpy(xtr).to(device)
        ytr_t = torch.from_numpy(ytr).to(device)
        mtr_t = torch.from_numpy(mtr).to(device)
        xva_eq_t = torch.from_numpy(xva_eq).to(device)
        xva_all_t = torch.from_numpy(xva_all).to(device)
        xte_t = torch.from_numpy(xte).to(device)

        fold_va = np.zeros(int(va_all.sum()), dtype=np.float64)
        fold_te = np.zeros(len(x_te_full), dtype=np.float64)

        for seed in seeds:
            torch.manual_seed(seed + 100 * k)
            np.random.seed(seed + 100 * k)
            model = _CensoredResMLP(xtr.shape[1], hidden_dim=512, depth=3, dropout=0.40).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_val = float("inf")
            best_state = None
            best_scale = ystd * 0.5
            n_tr = len(xtr_t)

            for _ep in range(epochs):
                model.train()
                perm = torch.randperm(n_tr, device=device)
                for st in range(0, n_tr, batch_size):
                    idx = perm[st : st + batch_size]
                    opt.zero_grad(set_to_none=True)
                    pred = model(xtr_t[idx])
                    loss = censored_loss_torch(pred, ytr_t[idx], mtr_t[idx], model.log_scale, method)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    vp = model(xva_eq_t).cpu().numpy()
                    # Monitor exact uncensored validation MAE
                    val_mae = float(np.mean(np.abs(vp - yva_eq)))
                    if val_mae < best_val:
                        best_val = val_mae
                        best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
                        best_scale = float(torch.exp(model.log_scale.detach().clamp(-4.0, 4.0)).item()) * ystd

            assert best_state is not None
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                p_va = model(xva_all_t).cpu().numpy() * ystd + ymed
                p_te = model(xte_t).cpu().numpy() * ystd + ymed
            fold_va += p_va / len(seeds)
            fold_te += p_te / len(seeds)
            scales.append(best_scale)

        oof[va_all] = fold_va
        test_pred += fold_te / 5.0

    # Fallback scale for non-MLE methods = empirical uncensored OOF MAE
    emp_scale = float(np.mean(np.abs(y_all[eq_m] - oof[eq_m])))
    est_scale = float(np.median(scales)) if method in ("C4_Laplace_Tobit_MLE", "C5_Gaussian_Tobit_MLE") else emp_scale
    return oof, test_pred, est_scale


# ── Exact Custom-Objective Censored LightGBM ─────────────────────────────────


def _make_lgb_censor_obj(mod_tr: np.ndarray, scale: float, method: str):
    """Return exact (grad, hess) custom objective for LightGBM censoring methods."""
    eq = mod_tr == 0
    lt = mod_tr == 1
    s = max(float(scale), 1e-4)
    eps = 0.08 * s

    def _obj(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        y = train_data.get_label()
        diff = preds - y  # positive when pred > y

        if method in ("C2_Bounded_MAE_w025", "C3_Bounded_MAE_w100"):
            alpha = 0.25 if method == "C2_Bounded_MAE_w025" else 1.0
            # Smooth pseudo-Huber L1 on '='
            r_eq = np.sqrt(diff * diff + eps * eps)
            g_eq = diff / r_eq
            h_eq = (eps * eps) / (r_eq**3)
            # One-sided smooth hinge on '<' (penalize pred > y)
            d_lt = np.maximum(diff, 0.0)
            r_lt = np.sqrt(d_lt * d_lt + eps * eps)
            g_lt = alpha * (d_lt / r_lt)
            h_lt = alpha * np.where(diff > 0.0, (eps * eps) / (r_lt**3), 0.02)
            # One-sided smooth hinge on '>' (penalize pred < y)
            d_gt = np.maximum(-diff, 0.0)
            r_gt = np.sqrt(d_gt * d_gt + eps * eps)
            g_gt = -alpha * (d_gt / r_gt)
            h_gt = alpha * np.where(diff < 0.0, (eps * eps) / (r_gt**3), 0.02)
            g = np.where(eq, g_eq, np.where(lt, g_lt, g_gt))
            h = np.maximum(np.where(eq, h_eq, np.where(lt, h_lt, h_gt)), 1e-3)
            return g, h

        if method == "C4_Laplace_Tobit_MLE":
            # Exact derivatives of -log F_Laplace((y - mu)/b) w.r.t. mu (preds)
            r_eq = np.sqrt(diff * diff + eps * eps)
            g_eq = diff / (s * r_eq)
            h_eq = (eps * eps) / (s * (r_eq**3))

            # Left censored (<): z = (y - mu)/b, loss = -log F(z), dz/dmu = -1/b
            # For z < 0 (mu > y): loss = -z + log 2 -> g = +1/b, h ~ 0 (use small floor)
            # For z >= 0 (mu <= y): F = 1 - 0.5*e^{-z}, f = 0.5*e^{-z} -> g = f/(b*F), h = (f/F)*(1 + f/F)/b^2
            z_lt = (y - preds) / s
            e_lt = 0.5 * np.exp(-np.clip(z_lt, 0.0, 40.0))
            ratio_lt = e_lt / np.maximum(1.0 - e_lt, 1e-9)
            g_lt = np.where(z_lt < 0.0, 1.0 / s, ratio_lt / s)
            h_lt = np.where(z_lt < 0.0, 0.05 / (s * s), ratio_lt * (1.0 + ratio_lt) / (s * s))

            # Right censored (>): symmetric z_gt = (mu - y)/b
            z_gt = (preds - y) / s
            e_gt = 0.5 * np.exp(-np.clip(z_gt, 0.0, 40.0))
            ratio_gt = e_gt / np.maximum(1.0 - e_gt, 1e-9)
            g_gt = np.where(z_gt < 0.0, -1.0 / s, -ratio_gt / s)
            h_gt = np.where(z_gt < 0.0, 0.05 / (s * s), ratio_gt * (1.0 + ratio_gt) / (s * s))

            g = np.where(eq, g_eq, np.where(lt, g_lt, g_gt))
            h = np.clip(np.where(eq, h_eq, np.where(lt, h_lt, h_gt)), 1e-3, 100.0)
            return g, h

        if method == "C5_Gaussian_Tobit_MLE":
            g_eq = diff / (s * s)
            h_eq = np.full_like(diff, 1.0 / (s * s))

            def _inv_mills(z: np.ndarray) -> np.ndarray:
                # phi(z) / Phi(z), numerically exact for z >= -6 and asymptotic -z - 1/z for z < -6
                zc = np.clip(z, -6.0, 30.0)
                phi = np.exp(-0.5 * zc * zc) / np.sqrt(2.0 * np.pi)
                cdf = np.maximum(0.5 * (1.0 + erf(zc / np.sqrt(2.0))), 1e-12)
                zn = np.minimum(z, -6.0)
                return np.where(z < -6.0, -zn - 1.0 / zn, phi / cdf)

            z_lt = (y - preds) / s
            lam_lt = _inv_mills(z_lt)
            g_lt = lam_lt / s
            h_lt = lam_lt * (lam_lt + z_lt) / (s * s)

            z_gt = (preds - y) / s
            lam_gt = _inv_mills(z_gt)
            g_gt = -lam_gt / s
            h_gt = lam_gt * (lam_gt + z_gt) / (s * s)

            g = np.where(eq, g_eq, np.where(lt, g_lt, g_gt))
            h = np.clip(np.where(eq, h_eq, np.where(lt, h_lt, h_gt)), 1e-3, 100.0)
            return g, h

        raise ValueError(method)

    return _obj


def fit_predict_lgb_censor(
    x_tr_full: np.ndarray,
    x_te_full: np.ndarray,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    lt_m: np.ndarray,
    gt_m: np.ndarray,
    fold_id: np.ndarray,
    method: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train 5-fold scaffold-CV LightGBM across censoring techniques."""
    any_m = eq_m | lt_m | gt_m
    mod_all = np.where(eq_m, 0, np.where(lt_m, 1, 2)).astype(np.int64)
    oof = np.zeros(len(y_all), dtype=np.float64)
    test_pred = np.zeros(len(x_te_full), dtype=np.float64)
    scales: list[float] = []

    base_params = {
        "learning_rate": 0.025,
        "num_leaves": 31,
        "min_child_samples": 25,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": 16,
        "verbose": -1,
        "seed": 42,
    }

    for k in range(5):
        va_all = fold_id == k
        va_eq = va_all & eq_m
        tr_mask = (fold_id != k) & (eq_m if method == "C0_Uncensored_MAE" else any_m)

        y_eq_tr = y_all[(fold_id != k) & eq_m]
        scale_k = (
            float(np.mean(np.abs(y_eq_tr - np.median(y_eq_tr)))) * 0.75
            if method != "C5_Gaussian_Tobit_MLE"
            else float(np.std(y_eq_tr)) * 0.75
        )
        scales.append(scale_k)

        dtr = lgb.Dataset(x_tr_full[tr_mask], label=y_all[tr_mask])
        dva = lgb.Dataset(x_tr_full[va_eq], label=y_all[va_eq], reference=dtr)

        params = dict(base_params)
        if method in ("C0_Uncensored_MAE", "C1_Naive_Bound_L1"):
            params["objective"] = "regression_l1"
            params["metric"] = "mae"
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=1800,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
        else:
            params["objective"] = _make_lgb_censor_obj(mod_all[tr_mask], scale_k, method)
            params["metric"] = "mae"
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=1800,
                valid_sets=[dva],
                feval=lambda p, d: ("mae", float(np.mean(np.abs(p - d.get_label()))), False),
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )

        oof[va_all] = bst.predict(x_tr_full[va_all])
        test_pred += bst.predict(x_te_full) / 5.0

    emp_scale = float(np.mean(np.abs(y_all[eq_m] - oof[eq_m])))
    return oof, test_pred, emp_scale


# ── Stage 1A: Strict 5-Fold Scaffold Censoring Probability Classifier ────────


def fit_censor_probability_features(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    censor: dict,
    fold_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Train strict 5-fold scaffold-CV classifiers for P(left '<') & P(right '>') on all raw labeled rows."""
    out_path = PREDS_DIR / "censor_probs.npz"
    if out_path.exists():
        z = np.load(out_path, allow_pickle=True)
        return z["oof_probs"], z["test_probs"], [str(c) for c in z["col_names"].tolist()]

    oof_cols, te_cols, col_names = [], [], []
    print("=== Stage 1A: Strict 5-Fold Scaffold Censoring Probability Classifiers ===", flush=True)
    for tgt in CENSORED_TARGETS:
        cd = censor[tgt]
        any_m = cd["any"]
        for side, mask in [("lt", cd["lt"]), ("gt", cd["gt"])]:
            n_pos = int(mask.sum())
            if n_pos < 20:
                continue
            oof_p = np.zeros(len(x_tr), dtype=np.float32)
            te_p = np.zeros(len(x_te), dtype=np.float32)
            y_bin = mask.astype(int)
            for k in range(5):
                tr_m = (fold_id != k) & any_m
                va_all = fold_id == k
                va_any = va_all & any_m
                clf = lgb.LGBMClassifier(
                    n_estimators=900,
                    learning_rate=0.03,
                    num_leaves=31,
                    min_child_samples=25,
                    subsample=0.8,
                    colsample_bytree=0.5,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    n_jobs=16,
                    random_state=42 + k,
                    verbose=-1,
                )
                clf.fit(
                    x_tr[tr_m],
                    y_bin[tr_m],
                    eval_set=[(x_tr[va_any], y_bin[va_any])],
                    callbacks=[lgb.early_stopping(60, verbose=False)],
                )
                oof_p[va_all] = clf.predict_proba(x_tr[va_all])[:, 1]
                te_p += clf.predict_proba(x_te)[:, 1] / 5.0
            from sklearn.metrics import roc_auc_score

            auc = roc_auc_score(y_bin[any_m], oof_p[any_m])
            print(f"  [{tgt:20s} {side}] n_pos={n_pos:4d}/{int(any_m.sum())} | 5-fold scaffold AUROC = {auc:.4f}", flush=True)
            log_oof = np.log(np.clip(oof_p, 1e-4, 1 - 1e-4) / np.clip(1.0 - oof_p, 1e-4, 1 - 1e-4))
            log_te = np.log(np.clip(te_p, 1e-4, 1 - 1e-4) / np.clip(1.0 - te_p, 1e-4, 1 - 1e-4))
            oof_cols.extend([oof_p, log_oof])
            te_cols.extend([te_p, log_te])
            col_names.extend([f"censor_p_{side}_{tgt}", f"censor_logit_{side}_{tgt}"])

    oof_mat = np.column_stack(oof_cols).astype(np.float32)
    te_mat = np.column_stack(te_cols).astype(np.float32)
    np.savez_compressed(out_path, oof_probs=oof_mat, test_probs=te_mat, col_names=np.array(col_names))
    return oof_mat, te_mat, col_names


# ── Stage 1C: Chemprop CheMeleon Censoring Benchmark (PyTorch Lightning) ─────


def fit_predict_chemeleon_censor(
    smiles_tr: list[str],
    smiles_te: list[str],
    y_all: np.ndarray,
    eq_m: np.ndarray,
    lt_m: np.ndarray,
    gt_m: np.ndarray,
    fold_id: np.ndarray,
    method: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train 5-fold scaffold-CV CheMeleon MPNN with exact uncensored, Bounded-MAE, or Laplace-Tobit loss."""
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat
    from chemprop import models as cp_models
    from chemprop import nn as cp_nn

    ckpt_path = Path("models/foundation/.chemprop/chemeleon_mp.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    any_m = eq_m | lt_m | gt_m
    mod_all = np.where(eq_m, 0, np.where(lt_m, 1, 2)).astype(np.int64)

    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mols_tr = [cp_data.MoleculeDatapoint.from_smi(s, y=np.array([0.0])) for s in smiles_tr]
    mols_te = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_te]
    ds_te = cp_data.MoleculeDataset(mols_te, featurizer)
    dl_te = cp_data.build_dataloader(ds_te, batch_size=256, shuffle=False, num_workers=0)

    oof = np.zeros(len(y_all), dtype=np.float64)
    test_pred = np.zeros(len(smiles_te), dtype=np.float64)
    scales: list[float] = []

    mp_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    for k in range(5):
        va_all = fold_id == k
        va_all & eq_m
        tr_mask = (fold_id != k) & (eq_m if method == "C0_Uncensored_MAE" else any_m)

        y_eq_tr = y_all[(fold_id != k) & eq_m]
        ymed = float(np.median(y_eq_tr))
        ystd = max(float(np.std(y_eq_tr)), 1e-4)

        tr_idx = np.where(tr_mask)[0]
        va_idx = np.where(va_all)[0]
        va_eq_rel = eq_m[va_idx]

        # Build datasets carrying [y_norm, mod_code]
        tr_dps = [
            cp_data.MoleculeDatapoint(mols_tr[i].mol, y=np.array([(y_all[i] - ymed) / ystd, float(mod_all[i])]))
            for i in tr_idx
        ]
        va_dps = [cp_data.MoleculeDatapoint(mols_tr[i].mol) for i in va_idx]
        ds_tr = cp_data.MoleculeDataset(tr_dps, featurizer)
        ds_va = cp_data.MoleculeDataset(va_dps, featurizer)
        dl_tr = cp_data.build_dataloader(ds_tr, batch_size=64, shuffle=True, num_workers=0)
        dl_va = cp_data.build_dataloader(ds_va, batch_size=256, shuffle=False, num_workers=0)

        torch.manual_seed(42 + k)
        mp = cp_nn.BondMessagePassing(**mp_ckpt["hyper_parameters"])
        mp.load_state_dict(mp_ckpt["state_dict"])
        agg = cp_nn.MeanAggregation()
        ffn = cp_nn.RegressionFFN(input_dim=mp.output_dim, hidden_dim=512, n_layers=2, dropout=0.15)
        mpnn = cp_models.MPNN(mp, agg, ffn, batch_norm=False).to(device)
        log_scale = nn.Parameter(torch.tensor(0.0, device=device))

        opt = torch.optim.AdamW([*mpnn.parameters(), log_scale], lr=3e-4, weight_decay=1e-4)
        epochs = 22
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = float("inf")
        best_state = None
        best_sc = ystd * 0.5
        yva_eq_norm = ((y_all[va_idx][va_eq_rel] - ymed) / ystd).astype(np.float32)

        for _ep in range(epochs):
            mpnn.train()
            for batch in dl_tr:
                bmg = batch.bmg
                bmg.to(device)
                yb = batch.Y.to(device)
                yt, mt = yb[:, 0], yb[:, 1].long()
                opt.zero_grad(set_to_none=True)
                pr = mpnn(bmg).squeeze(-1)
                loss = censored_loss_torch(pr, yt, mt, log_scale, method)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mpnn.parameters(), 2.0)
                opt.step()
            sched.step()

            mpnn.eval()
            preds_va = []
            with torch.no_grad():
                for batch in dl_va:
                    batch.bmg.to(device)
                    preds_va.append(mpnn(batch.bmg).squeeze(-1).cpu().numpy())
            pva = np.concatenate(preds_va)
            v_mae = float(np.mean(np.abs(pva[va_eq_rel] - yva_eq_norm)))
            if v_mae < best_val:
                best_val = v_mae
                best_state = {kk: vv.detach().cpu().clone() for kk, vv in mpnn.state_dict().items()}
                best_sc = float(torch.exp(log_scale.detach().clamp(-4.0, 4.0)).item()) * ystd

        assert best_state is not None
        mpnn.load_state_dict(best_state)
        mpnn.eval()
        pva_list, pte_list = [], []
        with torch.no_grad():
            for batch in dl_va:
                batch.bmg.to(device)
                pva_list.append(mpnn(batch.bmg).squeeze(-1).cpu().numpy())
            for batch in dl_te:
                batch.bmg.to(device)
                pte_list.append(mpnn(batch.bmg).squeeze(-1).cpu().numpy())
        oof[va_all] = np.concatenate(pva_list) * ystd + ymed
        test_pred += (np.concatenate(pte_list) * ystd + ymed) / 5.0
        scales.append(best_sc)
        del mpnn

    emp_scale = float(np.mean(np.abs(y_all[eq_m] - oof[eq_m])))
    est_scale = float(np.median(scales)) if method in ("C4_Laplace_Tobit_MLE", "C5_Gaussian_Tobit_MLE") else emp_scale
    return oof, test_pred, est_scale


# ── Main Benchmark Runner ────────────────────────────────────────────────────


def _evaluate_and_save(
    backbone: str,
    method: str,
    tgt: str,
    oof_raw: np.ndarray,
    te_raw: np.ndarray,
    scale: float,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
    rows: list[dict],
) -> None:
    lo, hi = ASSAY_BOUNDS[tgt]
    rae_raw = compute_rae(y_all[eq_m], oof_raw[eq_m])
    oof_clip = np.clip(oof_raw, lo, hi)
    te_clip = np.clip(te_raw, lo, hi)
    rae_clip = compute_rae(y_all[eq_m], oof_clip[eq_m])

    # Analytical Truncated-Distribution Conditional Median (Laplace or Normal)
    if "Gaussian" in method:
        oof_trunc = truncated_normal_median(oof_raw, scale, lo, hi)
        te_trunc = truncated_normal_median(te_raw, scale, lo, hi)
    else:
        oof_trunc = truncated_laplace_median(oof_raw, scale, lo, hi)
        te_trunc = truncated_laplace_median(te_raw, scale, lo, hi)
    rae_trunc = compute_rae(y_all[eq_m], oof_trunc[eq_m])

    # Nested-CV L1 Monotone-Smooth Spline Calibration
    oof_spl, te_spl = nested_l1_spline_calibrate(oof_raw, te_raw, y_all, eq_m, fold_id, lo, hi)
    rae_spl = compute_rae(y_all[eq_m], oof_spl[eq_m])

    # Tail (bottom/top 15% of uncensored) vs Interior (middle 70%) RAE diagnostic
    q15, q85 = np.quantile(y_all[eq_m], [0.15, 0.85])
    tail_m = eq_m & ((y_all <= q15) | (y_all >= q85))
    int_m = eq_m & (~tail_m)
    mad_all = float(np.mean(np.abs(y_all[eq_m] - np.mean(y_all[eq_m]))))
    best_cal_name, best_oof, best_te, best_rae = min(
        [
            ("raw", oof_raw, te_raw, rae_raw),
            ("clip", oof_clip, te_clip, rae_clip),
            ("trunc_median", oof_trunc, te_trunc, rae_trunc),
            ("spline_l1", oof_spl, te_spl, rae_spl),
        ],
        key=lambda x: x[3],
    )
    tail_err_raw = float(np.mean(np.abs(y_all[tail_m] - oof_raw[tail_m])) / mad_all)
    tail_err_best = float(np.mean(np.abs(y_all[tail_m] - best_oof[tail_m])) / mad_all)
    int_err_best = float(np.mean(np.abs(y_all[int_m] - best_oof[int_m])) / mad_all)

    np.savez_compressed(
        PREDS_DIR / f"{backbone}__{method}__{tgt}.npz",
        oof_raw=oof_raw.astype(np.float32),
        test_raw=te_raw.astype(np.float32),
        oof_trunc=oof_trunc.astype(np.float32),
        test_trunc=te_trunc.astype(np.float32),
        oof_spline=oof_spl.astype(np.float32),
        test_spline=te_spl.astype(np.float32),
        oof_best=best_oof.astype(np.float32),
        test_best=best_te.astype(np.float32),
        scale=np.array([scale], dtype=np.float32),
    )

    rec = {
        "backbone": backbone,
        "method": method,
        "target": tgt,
        "rae_raw": round(rae_raw, 5),
        "rae_clip": round(rae_clip, 5),
        "rae_trunc_median": round(rae_trunc, 5),
        "rae_spline_l1": round(rae_spl, 5),
        "best_cal": best_cal_name,
        "best_rae": round(best_rae, 5),
        "tail_rae_raw": round(tail_err_raw, 5),
        "tail_rae_best": round(tail_err_best, 5),
        "interior_rae_best": round(int_err_best, 5),
        "est_scale": round(scale, 5),
    }
    rows.append(rec)
    print(
        f"  [{backbone:14s} | {method:22s} | {tgt:18s}] "
        f"raw={rae_raw:.4f} | clip={rae_clip:.4f} | trunc={rae_trunc:.4f} | spl={rae_spl:.4f} -> BEST={best_rae:.4f} ({best_cal_name})",
        flush=True,
    )


def _load_if_cached(
    backbone: str,
    method: str,
    tgt: str,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
    rows: list[dict],
) -> tuple[np.ndarray, float] | None:
    fp = PREDS_DIR / f"{backbone}__{method}__{tgt}.npz"
    if not fp.exists():
        return None
    z = np.load(fp)
    oof_raw = z["oof_raw"].astype(np.float64)
    te_raw = z["test_raw"].astype(np.float64)
    scale = float(z["scale"][0])
    _evaluate_and_save(backbone, method, tgt, oof_raw, te_raw, scale, y_all, eq_m, fold_id, rows)
    return oof_raw, scale


def main() -> None:
    t0 = time.monotonic()
    data = load_aligned_datasets()
    tr, te, fold_id, censor = data["train"], data["test"], data["fold_id"], data["censor"]
    x_tr, x_te, feat_names = load_or_build_feature_matrices(tr, te)
    u_tr, u_te = load_unimol2_docked_matrices(tr, te, x_tr, x_te, feat_names)

    # Stage 1A: Strict OOF censoring probability features (trained on ALL raw rows)
    cprob_oof, cprob_te, _cprob_names = fit_censor_probability_features(x_tr, x_te, censor, fold_id)
    x_tr_aug = np.hstack([x_tr, cprob_oof]).astype(np.float32)
    x_te_aug = np.hstack([x_te, cprob_te]).astype(np.float32)
    u_tr_aug = np.hstack([u_tr, cprob_oof]).astype(np.float32)
    u_te_aug = np.hstack([u_te, cprob_te]).astype(np.float32)

    rows: list[dict] = []

    # ── Backbone 1: UniMol2DockedResMLP (all 8 censoring methods) ────────────
    print("\n=== Stage 1B-1: UniMol2DockedResMLP x 8 Censoring Techniques ===", flush=True)
    mlp_methods = [
        "C0_Uncensored_MAE",
        "C1_Naive_Bound_L1",
        "C2_Bounded_MAE_w025",
        "C3_Bounded_MAE_w100",
        "C4_Laplace_Tobit_MLE",
        "C5_Gaussian_Tobit_MLE",
    ]
    for tgt in CENSORED_TARGETS:
        cd = censor[tgt]
        y_all, eq_m, lt_m, gt_m = cd["y"], cd["eq"], cd["lt"], cd["gt"]
        c4_oof, c4_scale = None, 0.25
        for method in mlp_methods:
            cached = _load_if_cached("UniMol2DockMLP", method, tgt, y_all, eq_m, fold_id, rows)
            if cached is not None:
                oof, sc = cached
            else:
                oof, tp, sc = fit_predict_resmlp_censor(u_tr, u_te, y_all, eq_m, lt_m, gt_m, fold_id, method)
                _evaluate_and_save("UniMol2DockMLP", method, tgt, oof, tp, sc, y_all, eq_m, fold_id, rows)
            if method == "C4_Laplace_Tobit_MLE":
                c4_oof, c4_scale = oof, sc

        if _load_if_cached("UniMol2DockMLP", "C6a_Hurdle_Prob_Aug", tgt, y_all, eq_m, fold_id, rows) is None:
            oof_h, tp_h, sc_h = fit_predict_resmlp_censor(
                u_tr_aug, u_te_aug, y_all, eq_m, lt_m, gt_m, fold_id, "C0_Uncensored_MAE"
            )
            _evaluate_and_save("UniMol2DockMLP", "C6a_Hurdle_Prob_Aug", tgt, oof_h, tp_h, sc_h, y_all, eq_m, fold_id, rows)

        if _load_if_cached("UniMol2DockMLP", "C6b_EM_Tobit_Impute", tgt, y_all, eq_m, fold_id, rows) is None:
            assert c4_oof is not None
            y_em = y_all.copy()
            y_em[lt_m] = np.minimum(y_all[lt_m], c4_oof[lt_m]) - 0.693 * c4_scale
            y_em[gt_m] = np.maximum(y_all[gt_m], c4_oof[gt_m]) + 0.693 * c4_scale
            oof_em, tp_em, _sc_em = fit_predict_resmlp_censor(
                u_tr_aug, u_te_aug, y_em, eq_m, lt_m, gt_m, fold_id, "C1_Naive_Bound_L1"
            )
            _evaluate_and_save("UniMol2DockMLP", "C6b_EM_Tobit_Impute", tgt, oof_em, tp_em, c4_scale, y_all, eq_m, fold_id, rows)

    # ── Backbone 2: LightGBM Custom-Objective (all 8 censoring methods) ──────
    print("\n=== Stage 1B-2: LightGBM Custom-Objective x 8 Censoring Techniques ===", flush=True)
    for tgt in CENSORED_TARGETS:
        cd = censor[tgt]
        y_all, eq_m, lt_m, gt_m = cd["y"], cd["eq"], cd["lt"], cd["gt"]
        c4_oof, c4_scale = None, 0.25
        for method in mlp_methods:
            cached = _load_if_cached("LightGBM", method, tgt, y_all, eq_m, fold_id, rows)
            if cached is not None:
                oof, sc = cached
            else:
                oof, tp, sc = fit_predict_lgb_censor(x_tr, x_te, y_all, eq_m, lt_m, gt_m, fold_id, method)
                _evaluate_and_save("LightGBM", method, tgt, oof, tp, sc, y_all, eq_m, fold_id, rows)
            if method == "C4_Laplace_Tobit_MLE":
                c4_oof, c4_scale = oof, sc

        if _load_if_cached("LightGBM", "C6a_Hurdle_Prob_Aug", tgt, y_all, eq_m, fold_id, rows) is None:
            oof_h, tp_h, sc_h = fit_predict_lgb_censor(
                x_tr_aug, x_te_aug, y_all, eq_m, lt_m, gt_m, fold_id, "C0_Uncensored_MAE"
            )
            _evaluate_and_save("LightGBM", "C6a_Hurdle_Prob_Aug", tgt, oof_h, tp_h, sc_h, y_all, eq_m, fold_id, rows)

        if _load_if_cached("LightGBM", "C6b_EM_Tobit_Impute", tgt, y_all, eq_m, fold_id, rows) is None:
            assert c4_oof is not None
            y_em = y_all.copy()
            y_em[lt_m] = np.minimum(y_all[lt_m], c4_oof[lt_m]) - 0.693 * c4_scale
            y_em[gt_m] = np.maximum(y_all[gt_m], c4_oof[gt_m]) + 0.693 * c4_scale
            oof_em, tp_em, _sc_em = fit_predict_lgb_censor(
                x_tr_aug, x_te_aug, y_em, eq_m, lt_m, gt_m, fold_id, "C1_Naive_Bound_L1"
            )
            _evaluate_and_save("LightGBM", "C6b_EM_Tobit_Impute", tgt, oof_em, tp_em, c4_scale, y_all, eq_m, fold_id, rows)

    # ── Backbone 3: Chemprop CheMeleon MPNN (4 core censoring losses) ────────
    print("\n=== Stage 1B-3: Chemprop CheMeleon x 4 Core Censoring Losses ===", flush=True)
    smis_tr = tr[SMILES_COL].astype(str).tolist()
    smis_te = te[SMILES_COL].astype(str).tolist()
    for tgt in CENSORED_TARGETS:
        cd = censor[tgt]
        y_all, eq_m, lt_m, gt_m = cd["y"], cd["eq"], cd["lt"], cd["gt"]
        for method in ("C0_Uncensored_MAE", "C2_Bounded_MAE_w025", "C4_Laplace_Tobit_MLE", "C5_Gaussian_Tobit_MLE"):
            if _load_if_cached("CheMeleon", method, tgt, y_all, eq_m, fold_id, rows) is None:
                oof, tp, sc = fit_predict_chemeleon_censor(smis_tr, smis_te, y_all, eq_m, lt_m, gt_m, fold_id, method)
                _evaluate_and_save("CheMeleon", method, tgt, oof, tp, sc, y_all, eq_m, fold_id, rows)

    df = pd.DataFrame(rows)
    df.to_csv(_THIS_DIR / "censoring_benchmark.csv", index=False)

    # Print macro MA-RAE summary by (backbone, method)
    print("\n=== STAGE 1 SUMMARY: Macro 4-Endpoint MA-RAE by (Backbone, Censoring Method) ===", flush=True)
    piv = (
        df.groupby(["backbone", "method"], as_index=False)[["rae_raw", "rae_trunc_median", "rae_spline_l1", "best_rae"]]
        .mean()
        .sort_values(["backbone", "best_rae"])
    )
    print(piv.to_string(index=False), flush=True)
    (_THIS_DIR / "censoring_summary.json").write_text(json.dumps(piv.to_dict("records"), indent=2))
    print(f"\nStage 1 censoring benchmark complete in {(time.monotonic() - t0) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
