"""Round 2 Base Zoo Booster: Multi-Task C2-Censored 2D/3D GNNs, TabPFN-2.6, Nori-30M, Dense & Inside-Fold Top-300 TFMs."""

from __future__ import annotations

import gc
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("HOME", "/tmp")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import data_utils  # noqa: F401
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from data_utils import (
    ALL_REG_TARGETS,
    compute_rae,
    load_aligned_datasets,
    load_or_build_feature_matrices,
    load_unimol2_docked_matrices,
)
from scipy.special import softmax
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import RobustScaler
from torch import nn

from src.config import SMILES_COL

warnings.filterwarnings("ignore")

BASE_PREDS_DIR = _THIS_DIR / "preds" / "base"
BASE_PREDS_DIR.mkdir(parents=True, exist_ok=True)
CENSOR_PROBS_PATH = _THIS_DIR / "preds" / "censoring" / "censor_probs.npz"


def _save_base(target: str, model_name: str, oof: np.ndarray, test_pred: np.ndarray) -> None:
    np.savez_compressed(
        BASE_PREDS_DIR / f"{target}__{model_name}.npz",
        oof=oof.astype(np.float32),
        test=test_pred.astype(np.float32),
    )


def _exists(target: str, model_name: str) -> bool:
    return (BASE_PREDS_DIR / f"{target}__{model_name}.npz").exists()


def _log_reg(target: str, model_name: str, y: np.ndarray, eq: np.ndarray, oof: np.ndarray, dt: float) -> float:
    rae = compute_rae(y[eq], oof[eq])
    print(f"  [R2 {target:20s} | {model_name:30s}] RAE={rae:.4f} ({dt:.1f}s)", flush=True)
    return rae


def _log_clf(target: str, model_name: str, y_tier: np.ndarray, eq: np.ndarray, probs: np.ndarray, dt: float) -> float:
    yt = y_tier[eq].astype(int)
    p = np.clip(probs[eq], 1e-7, 1.0 - 1e-7)
    p = p / p.sum(axis=1, keepdims=True)
    ll = log_loss(yt, p, labels=[0, 1, 2])
    mcc = matthews_corrcoef(yt, np.argmax(p, axis=1))
    print(f"  [R2 {target:20s} | {model_name:30s}] MCC={mcc:.4f} | LogLoss={ll:.4f} ({dt:.1f}s)", flush=True)
    return mcc


# ── 1. Multi-Task + C2_Bounded_MAE_w025 ResMLP (Per-Target Best Epoch!) ──────


class _ResMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 512, depth: int = 3, dropout: float = 0.40) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = F.silu(h + blk(h))
        return self.head(h)


def _c2_multitask_loss(
    pred: torch.Tensor,
    y_norm: torch.Tensor,
    eq_m: torch.Tensor,
    left_m: torch.Tensor,
    right_m: torch.Tensor,
    censor_w: float = 0.25,
) -> torch.Tensor:
    """Vectorized joint multi-task C2_Bounded_MAE loss across all 5 endpoints."""
    eq_loss = torch.abs(pred - y_norm) * eq_m
    left_loss = F.relu(pred - y_norm) * left_m
    right_loss = F.relu(y_norm - pred) * right_m
    denom = eq_m.sum() + censor_w * (left_m.sum() + right_m.sum()) + 1e-8
    return (eq_loss.sum() + censor_w * (left_loss.sum() + right_loss.sum())) / denom


def train_resmlp_multitask_c2(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    censor: dict,
    fold_id: np.ndarray,
    hidden_dim: int = 576,
    dropout: float = 0.40,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    epochs: int = 75,
    censor_w: float = 0.25,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """5-seed Joint 5-Endpoint Multi-Task ResMLP with C2_Bounded_MAE_w025 + per-target best epoch selection."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_list = ALL_REG_TARGETS
    n_t = len(t_list)
    y_mat = np.column_stack([censor[c]["y"] for c in t_list]).astype(np.float32)
    eq_mat = np.column_stack([censor[c]["eq"] for c in t_list]).astype(np.float32)
    left_mat = np.column_stack([censor[c]["lt"] for c in t_list]).astype(np.float32)
    right_mat = np.column_stack([censor[c]["gt"] for c in t_list]).astype(np.float32)
    any_obs = (eq_mat + left_mat + right_mat) > 0

    oofs = {c: np.zeros(len(x_tr), dtype=np.float64) for c in t_list}
    tests = {c: np.zeros(len(x_te), dtype=np.float64) for c in t_list}

    for k in range(5):
        va_all = fold_id == k
        tr_all = (fold_id != k) & any_obs.any(axis=1)

        sc = RobustScaler()
        xtr = np.clip(sc.fit_transform(x_tr[tr_all]), -10.0, 10.0).astype(np.float32)
        xva = np.clip(sc.transform(x_tr[va_all]), -10.0, 10.0).astype(np.float32)
        xte = np.clip(sc.transform(x_te), -10.0, 10.0).astype(np.float32)

        meds = np.zeros(n_t, dtype=np.float32)
        stds = np.ones(n_t, dtype=np.float32)
        for j in range(n_t):
            vals = y_mat[tr_all & (eq_mat[:, j] > 0), j]
            meds[j] = float(np.median(vals))
            stds[j] = max(float(np.std(vals)), 1e-4)

        ytr_n = np.nan_to_num((y_mat[tr_all] - meds) / stds, nan=0.0).astype(np.float32)
        yva_n = np.nan_to_num((y_mat[va_all] - meds) / stds, nan=0.0).astype(np.float32)
        eq_tr_t = torch.from_numpy(eq_mat[tr_all]).to(device)
        lf_tr_t = torch.from_numpy(left_mat[tr_all]).to(device)
        rt_tr_t = torch.from_numpy(right_mat[tr_all]).to(device)
        eq_va = eq_mat[va_all] > 0

        xtr_t = torch.from_numpy(xtr).to(device)
        ytr_t = torch.from_numpy(ytr_n).to(device)
        xva_t = torch.from_numpy(xva).to(device)
        xte_t = torch.from_numpy(xte).to(device)

        f_va = np.zeros((int(va_all.sum()), n_t), dtype=np.float64)
        f_te = np.zeros((len(x_te), n_t), dtype=np.float64)

        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            model = _ResMLP(xtr.shape[1], n_t, hidden_dim=hidden_dim, depth=3, dropout=dropout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_v = np.full(n_t, float("inf"), dtype=np.float64)
            best_va_pred = np.zeros((int(va_all.sum()), n_t), dtype=np.float64)
            best_te_pred = np.zeros((len(x_te), n_t), dtype=np.float64)

            for _ep in range(epochs):
                model.train()
                perm = torch.randperm(len(xtr_t), device=device)
                for st in range(0, len(xtr_t), 128):
                    idx = perm[st : st + 128]
                    opt.zero_grad(set_to_none=True)
                    loss = _c2_multitask_loss(
                        model(xtr_t[idx]),
                        ytr_t[idx],
                        eq_tr_t[idx],
                        lf_tr_t[idx],
                        rt_tr_t[idx],
                        censor_w=censor_w,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    vp = model(xva_t).cpu().numpy()
                    improved = []
                    for j in range(n_t):
                        m_j = eq_va[:, j]
                        vm = float(np.mean(np.abs(vp[m_j, j] - yva_n[m_j, j])))
                        if vm < best_v[j]:
                            best_v[j] = vm
                            best_va_pred[:, j] = vp[:, j] * stds[j] + meds[j]
                            improved.append(j)
                    if improved:
                        tp = model(xte_t).cpu().numpy()
                        for j in improved:
                            best_te_pred[:, j] = tp[:, j] * stds[j] + meds[j]

            f_va += best_va_pred / len(seeds)
            f_te += best_te_pred / len(seeds)

        for j, c in enumerate(t_list):
            oofs[c][va_all] = f_va[:, j]
            tests[c] += f_te[:, j] / 5.0
    return oofs, tests


def train_resmlp_clf_5seed(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    y_tier: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    epochs: int = 55,
) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof = np.zeros((len(y_tier), 3), dtype=np.float64)
    test_p = np.zeros((len(x_te), 3), dtype=np.float64)

    for k in range(5):
        va_all = fold_id == k
        va_eq = va_all & eq_m
        tr_m = (fold_id != k) & eq_m
        sc = RobustScaler()
        xtr = np.clip(sc.fit_transform(x_tr[tr_m]), -10.0, 10.0).astype(np.float32)
        xva_eq = np.clip(sc.transform(x_tr[va_eq]), -10.0, 10.0).astype(np.float32)
        xva_all = np.clip(sc.transform(x_tr[va_all]), -10.0, 10.0).astype(np.float32)
        xte = np.clip(sc.transform(x_te), -10.0, 10.0).astype(np.float32)

        ytr_t = torch.from_numpy(y_tier[tr_m].astype(np.int64)).to(device)
        yva = y_tier[va_eq].astype(np.int64)
        xtr_t = torch.from_numpy(xtr).to(device)
        xva_eq_t = torch.from_numpy(xva_eq).to(device)
        xva_all_t = torch.from_numpy(xva_all).to(device)
        xte_t = torch.from_numpy(xte).to(device)

        f_va = np.zeros((int(va_all.sum()), 3), dtype=np.float64)
        f_te = np.zeros((len(x_te), 3), dtype=np.float64)
        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            model = _ResMLP(xtr.shape[1], 3, hidden_dim=576, depth=3, dropout=0.42).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best_v, best_st = float("inf"), None
            for _ep in range(epochs):
                model.train()
                perm = torch.randperm(len(xtr_t), device=device)
                for st in range(0, len(xtr_t), 128):
                    idx = perm[st : st + 128]
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(xtr_t[idx]), ytr_t[idx], label_smoothing=0.03)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    probs = softmax(model(xva_eq_t).cpu().numpy(), axis=1)
                    vll = log_loss(yva, probs, labels=[0, 1, 2])
                    if vll < best_v:
                        best_v = vll
                        best_st = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
            assert best_st is not None
            model.load_state_dict(best_st)
            model.eval()
            with torch.no_grad():
                f_va += softmax(model(xva_all_t).cpu().numpy(), axis=1) / len(seeds)
                f_te += softmax(model(xte_t).cpu().numpy(), axis=1) / len(seeds)
        oof[va_all] = f_va
        test_p += f_te / 5.0
    return oof, test_p


# ── 2. Chemprop v2 (CheMeleon & Scratch D-MPNN) + X_d Aux + C2 Censoring ────


def _build_mpnn_aux(
    xd_dim: int,
    out_dim: int,
    pretrained_ckpt: dict | None,
    is_clf: bool = False,
) -> nn.Module:
    from chemprop import models as cp_models
    from chemprop import nn as cp_nn

    if pretrained_ckpt is not None:
        mp = cp_nn.BondMessagePassing(**pretrained_ckpt["hyper_parameters"])
        mp.load_state_dict(pretrained_ckpt["state_dict"])
        h_dim = 512
    else:
        mp = cp_nn.BondMessagePassing(d_h=512, depth=4, dropout=0.15)
        h_dim = 512

    agg = cp_nn.MeanAggregation()
    in_dim = mp.output_dim + xd_dim
    if is_clf:
        ffn = cp_nn.MulticlassClassificationFFN(n_classes=out_dim, input_dim=in_dim, hidden_dim=h_dim, n_layers=2, dropout=0.25)
    else:
        ffn = cp_nn.RegressionFFN(input_dim=in_dim, hidden_dim=h_dim, n_layers=2, dropout=0.20, n_tasks=out_dim)
    return cp_models.MPNN(mp, agg, ffn, batch_norm=True)


def train_gnn_multitask_c2_aux(
    smiles_tr: list[str],
    smiles_te: list[str],
    xd_tr: np.ndarray,
    xd_te: np.ndarray,
    censor: dict,
    fold_id: np.ndarray,
    use_chemeleon: bool = True,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 26,
    censor_w: float = 0.25,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """3-seed Joint 5-Endpoint CheMeleon or Scratch D-MPNN + X_d Aux Descriptors + C2_Bounded_MAE_w025."""
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp_ckpt = torch.load(Path("models/foundation/.chemprop/chemeleon_mp.pt"), map_location="cpu", weights_only=True) if use_chemeleon else None

    t_list = ALL_REG_TARGETS
    n_t = len(t_list)
    y_mat = np.column_stack([censor[c]["y"] for c in t_list]).astype(np.float32)
    eq_mat = np.column_stack([censor[c]["eq"] for c in t_list]).astype(np.float32)
    left_mat = np.column_stack([censor[c]["lt"] for c in t_list]).astype(np.float32)
    right_mat = np.column_stack([censor[c]["gt"] for c in t_list]).astype(np.float32)
    any_obs = (eq_mat + left_mat + right_mat) > 0

    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mols_tr = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_tr]
    mols_te = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_te]
    ds_te_base = cp_data.MoleculeDataset(mols_te, featurizer)
    dl_te = cp_data.build_dataloader(ds_te_base, batch_size=256, shuffle=False, num_workers=0)

    oofs = {c: np.zeros(len(smiles_tr), dtype=np.float64) for c in t_list}
    tests = {c: np.zeros(len(smiles_te), dtype=np.float64) for c in t_list}

    for k in range(5):
        va_all = fold_id == k
        tr_idx = np.where((fold_id != k) & any_obs.any(axis=1))[0]
        va_idx = np.where(va_all)[0]

        sc = RobustScaler()
        xd_tr_s = np.clip(sc.fit_transform(xd_tr[tr_idx]), -8.0, 8.0).astype(np.float32)
        xd_va_s = np.clip(sc.transform(xd_tr[va_idx]), -8.0, 8.0).astype(np.float32)
        xd_te_s = np.clip(sc.transform(xd_te), -8.0, 8.0).astype(np.float32)

        meds = np.zeros(n_t, dtype=np.float32)
        stds = np.ones(n_t, dtype=np.float32)
        for j in range(n_t):
            vals = y_mat[tr_idx[eq_mat[tr_idx, j] > 0], j]
            meds[j] = float(np.median(vals))
            stds[j] = max(float(np.std(vals)), 1e-4)

        ytr_n = np.nan_to_num((y_mat[tr_idx] - meds) / stds, nan=0.0).astype(np.float32)
        yva_n = np.nan_to_num((y_mat[va_idx] - meds) / stds, nan=0.0).astype(np.float32)
        eq_va = eq_mat[va_idx] > 0

        # Pack [y_norm (5), eq (5), left (5), right (5)] into datapoint.y (20 cols) and xd into x_d!
        tr_dps = [
            cp_data.MoleculeDatapoint(
                mol=mols_tr[i].mol,
                y=np.concatenate([ytr_n[pos], eq_mat[i], left_mat[i], right_mat[i]]).astype(np.float32),
                x_d=xd_tr_s[pos],
            )
            for pos, i in enumerate(tr_idx)
        ]
        va_dps = [cp_data.MoleculeDatapoint(mol=mols_tr[i].mol, x_d=xd_va_s[pos]) for pos, i in enumerate(va_idx)]
        te_dps = [cp_data.MoleculeDatapoint(mol=mols_te[pos].mol, x_d=xd_te_s[pos]) for pos in range(len(mols_te))]

        dl_tr = cp_data.build_dataloader(cp_data.MoleculeDataset(tr_dps, featurizer), batch_size=64, shuffle=True, num_workers=0)
        dl_va = cp_data.build_dataloader(cp_data.MoleculeDataset(va_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)
        dl_te = cp_data.build_dataloader(cp_data.MoleculeDataset(te_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)

        f_va = np.zeros((len(va_idx), n_t), dtype=np.float64)
        f_te = np.zeros((len(smiles_te), n_t), dtype=np.float64)

        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            mpnn = _build_mpnn_aux(xd_tr.shape[1], n_t, mp_ckpt, is_clf=False).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": mpnn.message_passing.parameters(), "lr": 1.2e-4 if use_chemeleon else 8e-4},
                    {"params": mpnn.predictor.parameters(), "lr": 8e-4},
                ],
                weight_decay=1.5e-2,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_v = np.full(n_t, float("inf"), dtype=np.float64)
            best_va_p = np.zeros((len(va_idx), n_t), dtype=np.float64)
            best_te_p = np.zeros((len(smiles_te), n_t), dtype=np.float64)

            for _ep in range(epochs):
                mpnn.train()
                for batch in dl_tr:
                    bmg, _, X_d, targets, *_ = batch
                    bmg.to(device)
                    X_d = X_d.to(device)
                    targets = targets.to(device)
                    opt.zero_grad(set_to_none=True)
                    preds = mpnn(bmg, None, X_d)
                    loss = _c2_multitask_loss(
                        preds,
                        targets[:, :n_t],
                        targets[:, n_t : 2 * n_t],
                        targets[:, 2 * n_t : 3 * n_t],
                        targets[:, 3 * n_t : 4 * n_t],
                        censor_w=censor_w,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mpnn.parameters(), 2.0)
                    opt.step()
                sched.step()

                mpnn.eval()
                vp_list = []
                with torch.no_grad():
                    for batch in dl_va:
                        bmg, _, X_d, *_ = batch
                        bmg.to(device)
                        vp_list.append(mpnn(bmg, None, X_d.to(device)).cpu().numpy())
                vp = np.vstack(vp_list)
                improved = []
                for j in range(n_t):
                    m_j = eq_va[:, j]
                    vm = float(np.mean(np.abs(vp[m_j, j] - yva_n[m_j, j])))
                    if vm < best_v[j]:
                        best_v[j] = vm
                        best_va_p[:, j] = vp[:, j] * stds[j] + meds[j]
                        improved.append(j)
                if improved:
                    tp_list = []
                    with torch.no_grad():
                        for batch in dl_te:
                            bmg, _, X_d, *_ = batch
                            bmg.to(device)
                            tp_list.append(mpnn(bmg, None, X_d.to(device)).cpu().numpy())
                    tp = np.vstack(tp_list)
                    for j in improved:
                        best_te_p[:, j] = tp[:, j] * stds[j] + meds[j]

            f_va += best_va_p / len(seeds)
            f_te += best_te_p / len(seeds)
            del mpnn
            torch.cuda.empty_cache()

        for j, c in enumerate(t_list):
            oofs[c][va_idx] = f_va[:, j]
            tests[c] += f_te[:, j] / 5.0
    return oofs, tests


def train_chemeleon_single_c2_aux(
    smiles_tr: list[str],
    smiles_te: list[str],
    xd_tr: np.ndarray,
    xd_te: np.ndarray,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    left_m: np.ndarray,
    right_m: np.ndarray,
    fold_id: np.ndarray,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 24,
    censor_w: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """3-seed Single-Task CheMeleon + X_d Aux Descriptors + C2_Bounded_MAE_w025."""
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp_ckpt = torch.load(Path("models/foundation/.chemprop/chemeleon_mp.pt"), map_location="cpu", weights_only=True)
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mols_tr = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_tr]
    mols_te = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_te]
    any_obs = eq_m | left_m | right_m

    oof = np.zeros(len(smiles_tr), dtype=np.float64)
    test_p = np.zeros(len(smiles_te), dtype=np.float64)

    for k in range(5):
        va_idx = np.where(fold_id == k)[0]
        tr_idx = np.where((fold_id != k) & any_obs)[0]
        tr_eq = np.where((fold_id != k) & eq_m)[0]

        sc = RobustScaler()
        xd_tr_s = np.clip(sc.fit_transform(xd_tr[tr_idx]), -8.0, 8.0).astype(np.float32)
        xd_va_s = np.clip(sc.transform(xd_tr[va_idx]), -8.0, 8.0).astype(np.float32)
        xd_te_s = np.clip(sc.transform(xd_te), -8.0, 8.0).astype(np.float32)

        med = float(np.median(y_all[tr_eq]))
        std = max(float(np.std(y_all[tr_eq])), 1e-4)
        ytr_n = ((y_all[tr_idx] - med) / std).astype(np.float32)
        yva_n = np.nan_to_num((y_all[va_idx] - med) / std, nan=0.0).astype(np.float32)
        va_eq_loc = eq_m[va_idx]

        tr_dps = [
            cp_data.MoleculeDatapoint(
                mol=mols_tr[i].mol,
                y=np.array([ytr_n[pos], float(eq_m[i]), float(left_m[i]), float(right_m[i])], dtype=np.float32),
                x_d=xd_tr_s[pos],
            )
            for pos, i in enumerate(tr_idx)
        ]
        va_dps = [cp_data.MoleculeDatapoint(mol=mols_tr[i].mol, x_d=xd_va_s[pos]) for pos, i in enumerate(va_idx)]
        te_dps = [cp_data.MoleculeDatapoint(mol=mols_te[pos].mol, x_d=xd_te_s[pos]) for pos in range(len(mols_te))]

        dl_tr = cp_data.build_dataloader(cp_data.MoleculeDataset(tr_dps, featurizer), batch_size=64, shuffle=True, num_workers=0)
        dl_va = cp_data.build_dataloader(cp_data.MoleculeDataset(va_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)
        dl_te = cp_data.build_dataloader(cp_data.MoleculeDataset(te_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)

        f_va = np.zeros(len(va_idx), dtype=np.float64)
        f_te = np.zeros(len(smiles_te), dtype=np.float64)

        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            mpnn = _build_mpnn_aux(xd_tr.shape[1], 1, mp_ckpt, is_clf=False).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": mpnn.message_passing.parameters(), "lr": 1.2e-4},
                    {"params": mpnn.predictor.parameters(), "lr": 8e-4},
                ],
                weight_decay=1.5e-2,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best_v, best_st = float("inf"), None
            for _ep in range(epochs):
                mpnn.train()
                for batch in dl_tr:
                    bmg, _, X_d, targets, *_ = batch
                    bmg.to(device)
                    X_d = X_d.to(device)
                    targets = targets.to(device)
                    opt.zero_grad(set_to_none=True)
                    preds = mpnn(bmg, None, X_d).squeeze(-1)
                    loss = _c2_multitask_loss(
                        preds.unsqueeze(-1),
                        targets[:, 0:1],
                        targets[:, 1:2],
                        targets[:, 2:3],
                        targets[:, 3:4],
                        censor_w=censor_w,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mpnn.parameters(), 2.0)
                    opt.step()
                sched.step()
                mpnn.eval()
                vp_list = []
                with torch.no_grad():
                    for batch in dl_va:
                        bmg, _, X_d, *_ = batch
                        bmg.to(device)
                        vp_list.append(mpnn(bmg, None, X_d.to(device)).squeeze(-1).cpu().numpy())
                vp = np.concatenate(vp_list)
                vm = float(np.mean(np.abs(vp[va_eq_loc] - yva_n[va_eq_loc])))
                if vm < best_v:
                    best_v = vm
                    best_st = {kk: vv.detach().cpu().clone() for kk, vv in mpnn.state_dict().items()}
            assert best_st is not None
            mpnn.load_state_dict(best_st)
            mpnn.eval()
            vp_list, tp_list = [], []
            with torch.no_grad():
                for batch in dl_va:
                    bmg, _, X_d, *_ = batch
                    bmg.to(device)
                    vp_list.append(mpnn(bmg, None, X_d.to(device)).squeeze(-1).cpu().numpy())
                for batch in dl_te:
                    bmg, _, X_d, *_ = batch
                    bmg.to(device)
                    tp_list.append(mpnn(bmg, None, X_d.to(device)).squeeze(-1).cpu().numpy())
            f_va += (np.concatenate(vp_list) * std + med) / len(seeds)
            f_te += (np.concatenate(tp_list) * std + med) / len(seeds)
            del mpnn
            torch.cuda.empty_cache()

        oof[va_idx] = f_va
        test_p += f_te / 5.0
    return oof, test_p


def train_chemeleon_clf_aux(
    smiles_tr: list[str],
    smiles_te: list[str],
    xd_tr: np.ndarray,
    xd_te: np.ndarray,
    y_tier: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """3-seed CheMeleon 3-class classifier + X_d auxiliary features + OOF hERG_Inh."""
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp_ckpt = torch.load(Path("models/foundation/.chemprop/chemeleon_mp.pt"), map_location="cpu", weights_only=True)
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mols_tr = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_tr]
    mols_te = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_te]

    oof = np.zeros((len(smiles_tr), 3), dtype=np.float64)
    test_p = np.zeros((len(smiles_te), 3), dtype=np.float64)

    for k in range(5):
        va_idx = np.where(fold_id == k)[0]
        tr_idx = np.where((fold_id != k) & eq_m)[0]
        va_eq_loc = eq_m[va_idx]
        yva = y_tier[va_idx][va_eq_loc].astype(np.int64)

        sc = RobustScaler()
        xd_tr_s = np.clip(sc.fit_transform(xd_tr[tr_idx]), -8.0, 8.0).astype(np.float32)
        xd_va_s = np.clip(sc.transform(xd_tr[va_idx]), -8.0, 8.0).astype(np.float32)
        xd_te_s = np.clip(sc.transform(xd_te), -8.0, 8.0).astype(np.float32)

        tr_dps = [
            cp_data.MoleculeDatapoint(mol=mols_tr[i].mol, y=np.array([float(y_tier[i])], dtype=np.float32), x_d=xd_tr_s[pos])
            for pos, i in enumerate(tr_idx)
        ]
        va_dps = [cp_data.MoleculeDatapoint(mol=mols_tr[i].mol, x_d=xd_va_s[pos]) for pos, i in enumerate(va_idx)]
        te_dps = [cp_data.MoleculeDatapoint(mol=mols_te[pos].mol, x_d=xd_te_s[pos]) for pos in range(len(mols_te))]

        dl_tr = cp_data.build_dataloader(cp_data.MoleculeDataset(tr_dps, featurizer), batch_size=64, shuffle=True, num_workers=0)
        dl_va = cp_data.build_dataloader(cp_data.MoleculeDataset(va_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)
        dl_te = cp_data.build_dataloader(cp_data.MoleculeDataset(te_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)

        f_va = np.zeros((len(va_idx), 3), dtype=np.float64)
        f_te = np.zeros((len(smiles_te), 3), dtype=np.float64)

        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            mpnn = _build_mpnn_aux(xd_tr.shape[1], 3, mp_ckpt, is_clf=True).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": mpnn.message_passing.parameters(), "lr": 1.2e-4},
                    {"params": mpnn.predictor.parameters(), "lr": 8e-4},
                ],
                weight_decay=1.5e-2,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best_v, best_st = float("inf"), None
            for _ep in range(epochs):
                mpnn.train()
                for batch in dl_tr:
                    bmg, _, X_d, targets, *_ = batch
                    bmg.to(device)
                    X_d = X_d.to(device)
                    yb = targets.squeeze(-1).long().to(device)
                    opt.zero_grad(set_to_none=True)
                    logits = mpnn.predictor.train_step(mpnn.fingerprint(bmg, None, X_d))
                    if logits.ndim == 3:
                        logits = logits.squeeze(1)
                    loss = F.cross_entropy(logits, yb, label_smoothing=0.03)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mpnn.parameters(), 2.0)
                    opt.step()
                sched.step()
                mpnn.eval()
                vp_list = []
                with torch.no_grad():
                    for batch in dl_va:
                        bmg, _, X_d, *_ = batch
                        bmg.to(device)
                        out = mpnn(bmg, None, X_d.to(device))
                        if out.ndim == 3:
                            out = out.squeeze(1)
                        vp_list.append(out.cpu().numpy())
                vp = np.vstack(vp_list)
                vll = log_loss(yva, np.clip(vp[va_eq_loc], 1e-7, 1.0), labels=[0, 1, 2])
                if vll < best_v:
                    best_v = vll
                    best_st = {kk: vv.detach().cpu().clone() for kk, vv in mpnn.state_dict().items()}
            assert best_st is not None
            mpnn.load_state_dict(best_st)
            mpnn.eval()
            vp_list, tp_list = [], []
            with torch.no_grad():
                for batch in dl_va:
                    bmg, _, X_d, *_ = batch
                    bmg.to(device)
                    out = mpnn(bmg, None, X_d.to(device))
                    vp_list.append((out.squeeze(1) if out.ndim == 3 else out).cpu().numpy())
                for batch in dl_te:
                    bmg, _, X_d, *_ = batch
                    bmg.to(device)
                    out = mpnn(bmg, None, X_d.to(device))
                    tp_list.append((out.squeeze(1) if out.ndim == 3 else out).cpu().numpy())
            f_va += np.vstack(vp_list) / len(seeds)
            f_te += np.vstack(tp_list) / len(seeds)
            del mpnn
            torch.cuda.empty_cache()

        oof[va_idx] = f_va
        test_p += f_te / 5.0
    return oof, test_p


# ── 3. Offline AutoGluon Single-Model Runner (Full, Dense, & Inside-Fold Top-K)


def _select_top_k_indices(
    x_tr: np.ndarray,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
    k_feat: int = 300,
    is_clf: bool = False,
) -> list[np.ndarray]:
    """Compute strict inside-fold LightGBM gain-selected Top-K column indices (100% leak-free)."""
    fold_cols: list[np.ndarray] = []
    for k in range(5):
        tr_m = (fold_id != k) & eq_m
        if is_clf:
            m = lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.5,
                n_jobs=16,
                random_state=42 + k,
                verbose=-1,
            )
            m.fit(x_tr[tr_m], y_all[tr_m].astype(int))
        else:
            m = lgb.LGBMRegressor(
                n_estimators=400,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.5,
                objective="regression_l1",
                n_jobs=16,
                random_state=42 + k,
                verbose=-1,
            )
            m.fit(x_tr[tr_m], y_all[tr_m])
        imp = m.booster_.feature_importance(importance_type="gain")
        top_idx = np.argsort(-imp)[: min(k_feat, x_tr.shape[1])]
        fold_cols.append(np.sort(top_idx))
    return fold_cols


def run_ag_single_model_cv(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
    ag_key: str,
    ag_params: dict,
    problem_type: str = "regression",
    fold_col_indices: list[np.ndarray] | None = None,
    time_limit_per_fold: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one offline AutoGluon TFM model on frozen 5-fold scaffold CV (optionally with per-fold Top-K columns)."""
    from autogluon.tabular import TabularPredictor

    is_clf = problem_type == "multiclass"
    oof = np.zeros((len(y_all), 3) if is_clf else len(y_all), dtype=np.float64)
    test_p = np.zeros((len(x_te), 3) if is_clf else len(x_te), dtype=np.float64)

    for k in range(5):
        va_all = fold_id == k
        va_eq = va_all & eq_m
        tr_m = (fold_id != k) & eq_m

        if fold_col_indices is not None:
            idx = fold_col_indices[k]
            cols = [f"f{i}" for i in range(len(idx))]
            df_tr = pd.DataFrame(x_tr[tr_m][:, idx], columns=cols)
            df_va_eq = pd.DataFrame(x_tr[va_eq][:, idx], columns=cols)
            df_va_all = pd.DataFrame(x_tr[va_all][:, idx], columns=cols)
            df_te = pd.DataFrame(x_te[:, idx], columns=cols)
        else:
            cols = [f"f{i}" for i in range(x_tr.shape[1])]
            df_tr = pd.DataFrame(x_tr[tr_m], columns=cols)
            df_va_eq = pd.DataFrame(x_tr[va_eq], columns=cols)
            df_va_all = pd.DataFrame(x_tr[va_all], columns=cols)
            df_te = pd.DataFrame(x_te, columns=cols)

        df_tr["__y__"] = y_all[tr_m].astype(int) if is_clf else y_all[tr_m].astype(np.float32)
        df_va_eq["__y__"] = y_all[va_eq].astype(int) if is_clf else y_all[va_eq].astype(np.float32)

        tmp = Path(tempfile.mkdtemp(prefix=f"ag_r2_{ag_key.lower()}_f{k}_", dir="/tmp"))
        try:
            pred = TabularPredictor(
                label="__y__",
                problem_type=problem_type,
                eval_metric="log_loss" if is_clf else "mean_absolute_error",
                path=str(tmp),
                verbosity=0,
            )
            pred.fit(
                train_data=df_tr,
                tuning_data=df_va_eq,
                use_bag_holdout=False,
                hyperparameters={ag_key: [dict(ag_params)]},
                num_bag_folds=0,
                num_stack_levels=0,
                fit_weighted_ensemble=False,
                time_limit=time_limit_per_fold,
                ag_args_fit={"num_gpus": 1, "num_cpus": 8},
                feature_generator=None,
            )
            if is_clf:
                p_va = pred.predict_proba(df_va_all, as_pandas=True)
                p_te = pred.predict_proba(df_te, as_pandas=True)
                oof[va_all] = np.column_stack([p_va[c].to_numpy() for c in [0, 1, 2]])
                test_p += np.column_stack([p_te[c].to_numpy() for c in [0, 1, 2]]) / 5.0
            else:
                oof[va_all] = pred.predict(df_va_all).to_numpy(dtype=np.float64)
                test_p += pred.predict(df_te).to_numpy(dtype=np.float64) / 5.0
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return oof, test_p


def main() -> None:
    from autogluon.tabular.configs.hyperparameter_configs import hyperparameter_config_dict
    from unimol2_featurizer import get_unimol2_cache

    grand_t0 = time.monotonic()
    data = load_aligned_datasets()
    tr, te, fold_id, censor, herg_tier = data["train"], data["test"], data["fold_id"], data["censor"], data["herg_tier"]
    x_tr, x_te, feat_names = load_or_build_feature_matrices(tr, te)
    u_tr, u_te = load_unimol2_docked_matrices(tr, te, x_tr, x_te, feat_names)

    zc = np.load(CENSOR_PROBS_PATH, allow_pickle=True)
    cp_tr, cp_te = zc["oof_probs"].astype(np.float32), zc["test_probs"].astype(np.float32)

    x_tr_aug = np.hstack([x_tr, cp_tr]).astype(np.float32)
    x_te_aug = np.hstack([x_te, cp_te]).astype(np.float32)
    u_tr_aug = np.hstack([u_tr, cp_tr]).astype(np.float32)
    u_te_aug = np.hstack([u_te, cp_te]).astype(np.float32)

    # Vacuum UniMol2 + RDKit/SAND/DrugCLIP + CensorProbs
    u_cache = get_unimol2_cache()
    smis_tr = tr[SMILES_COL].astype(str).tolist()
    smis_te = te[SMILES_COL].astype(str).tolist()
    r2d_idx = [i for i, c in enumerate(feat_names) if c.startswith(("r2d_", "sand_sim_", "dclip_sim_")) and "_pca_" not in c]
    uv_raw_tr = u_cache.embeddings(smis_tr, mode="both").astype(np.float32)
    uv_raw_te = u_cache.embeddings(smis_te, mode="both").astype(np.float32)
    uv_tr_aug = np.hstack([uv_raw_tr, x_tr[:, r2d_idx], cp_tr]).astype(np.float32)
    uv_te_aug = np.hstack([uv_raw_te, x_te[:, r2d_idx], cp_te]).astype(np.float32)

    # Full Combined 3D+Docking+Vacuum+PhysChem+CensorProbs matrix for MultiTask ResMLP
    ufull_tr = np.hstack([u_tr_aug, uv_raw_tr]).astype(np.float32)
    ufull_te = np.hstack([u_te_aug, uv_raw_te]).astype(np.float32)

    # Clean Dense (NO sparse binary/count Morgan/MACCS bits!) view for TFMs & Chemprop X_d
    dense_idx = [i for i, c in enumerate(feat_names) if not c.startswith(("maccs_", "morgan_"))]
    xdense_tr = np.hstack([x_tr[:, dense_idx], cp_tr]).astype(np.float32)
    xdense_te = np.hstack([x_te[:, dense_idx], cp_te]).astype(np.float32)
    print(f"Round 2 matrices: full={x_tr_aug.shape[1]}, dense={xdense_tr.shape[1]}, ufull={ufull_tr.shape[1]}", flush=True)

    # ── 0. Fix RPTEC XGBoost_Huber_d5 (scale huber_slope=15.0 for 0..100 scale!)
    broken_p = BASE_PREDS_DIR / "RPTEC_Cytotoxicity__XGBoost_Huber_d5.npz"
    if broken_p.exists():
        z_chk = np.load(broken_p)
        cd_r = censor["RPTEC_Cytotoxicity"]
        if compute_rae(cd_r["y"][cd_r["eq"]], z_chk["oof"][cd_r["eq"]]) > 1.5:
            print("Fixing mis-scaled RPTEC_Cytotoxicity__XGBoost_Huber_d5 (huber_slope=15.0)...", flush=True)
            t0 = time.monotonic()
            oof = np.zeros(len(x_tr_aug), dtype=np.float64)
            tp = np.zeros(len(x_te_aug), dtype=np.float64)
            for k in range(5):
                tr_m = (fold_id != k) & cd_r["eq"]
                va_all = fold_id == k
                va_eq = va_all & cd_r["eq"]
                m = xgb.XGBRegressor(
                    n_estimators=2500,
                    learning_rate=0.02,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.45,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    objective="reg:pseudohubererror",
                    huber_slope=15.0,
                    eval_metric="mae",
                    tree_method="hist",
                    device="cuda",
                    early_stopping_rounds=100,
                    random_state=42 + k,
                )
                m.fit(x_tr_aug[tr_m], cd_r["y"][tr_m], eval_set=[(x_tr_aug[va_eq], cd_r["y"][va_eq])], verbose=False)
                oof[va_all] = m.predict(x_tr_aug[va_all])
                tp += m.predict(x_te_aug) / 5.0
            _save_base("RPTEC_Cytotoxicity", "XGBoost_Huber_d5", oof, tp)
            _log_reg("RPTEC_Cytotoxicity", "XGBoost_Huber_d5", cd_r["y"], cd_r["eq"], oof, time.monotonic() - t0)

    # ── Stage 2D: Multi-Task + C2_Bounded_MAE_w025 3D & 2D GNN Powerhouses ───
    print("\n=== Stage 2D: Multi-Task + C2_Bounded_MAE_w025 3D & 2D GNN Models ===", flush=True)

    for mname, mat_tr, mat_te, hdim in [
        ("UniMol2Dock_MultiTask_C2", u_tr_aug, u_te_aug, 576),
        ("UniMol2Vac_MultiTask_C2", uv_tr_aug, uv_te_aug, 576),
        ("UniMol2Full_MultiTask_C2", ufull_tr, ufull_te, 768),
    ]:
        if not all(_exists(c, mname) for c in ALL_REG_TARGETS):
            t0 = time.monotonic()
            oofs, tests = train_resmlp_multitask_c2(mat_tr, mat_te, censor, fold_id, hidden_dim=hdim)
            dt = time.monotonic() - t0
            for c in ALL_REG_TARGETS:
                _save_base(c, mname, oofs[c], tests[c])
                _log_reg(c, mname, censor[c]["y"], censor[c]["eq"], oofs[c], dt / 5.0)

    # Joint 5-Endpoint CheMeleon + X_d Aux + C2_Bounded_MAE_w025 (3 seeds!)
    if not all(_exists(c, "CheMeleon_MultiTask_C2_Aux") for c in ALL_REG_TARGETS):
        t0 = time.monotonic()
        oofs, tests = train_gnn_multitask_c2_aux(smis_tr, smis_te, xdense_tr, xdense_te, censor, fold_id, use_chemeleon=True)
        dt = time.monotonic() - t0
        for c in ALL_REG_TARGETS:
            _save_base(c, "CheMeleon_MultiTask_C2_Aux", oofs[c], tests[c])
            _log_reg(c, "CheMeleon_MultiTask_C2_Aux", censor[c]["y"], censor[c]["eq"], oofs[c], dt / 5.0)

    # From-Scratch 2D D-MPNN + X_d Aux + C2_Bounded_MAE_w025 (3 seeds!)
    if not all(_exists(c, "Chemprop_DMPNN_MT_C2_Aux") for c in ALL_REG_TARGETS):
        t0 = time.monotonic()
        oofs, tests = train_gnn_multitask_c2_aux(smis_tr, smis_te, xdense_tr, xdense_te, censor, fold_id, use_chemeleon=False)
        dt = time.monotonic() - t0
        for c in ALL_REG_TARGETS:
            _save_base(c, "Chemprop_DMPNN_MT_C2_Aux", oofs[c], tests[c])
            _log_reg(c, "Chemprop_DMPNN_MT_C2_Aux", censor[c]["y"], censor[c]["eq"], oofs[c], dt / 5.0)

    # Single-Task 3-seed CheMeleon + X_d Aux + C2_Bounded_MAE_w025 for all 5 targets!
    for tgt in ALL_REG_TARGETS:
        mname = "CheMeleon_Single_C2_Aux"
        if _exists(tgt, mname):
            continue
        t0 = time.monotonic()
        cd = censor[tgt]
        oof, tp = train_chemeleon_single_c2_aux(
            smis_tr, smis_te, xdense_tr, xdense_te, cd["y"], cd["eq"], cd["lt"], cd["gt"], fold_id
        )
        _save_base(tgt, mname, oof, tp)
        _log_reg(tgt, mname, cd["y"], cd["eq"], oof, time.monotonic() - t0)

    # ── Stage 2E: TabPFN-2.6 (Full), Nori-30M, Dense View & Top-300 View ────
    print("\n=== Stage 2E: TabPFN-2.6, Nori-30M, Dense & Inside-Fold Top-300 TFMs + GBDTs ===", flush=True)
    tabfm_gpu = hyperparameter_config_dict["zeroshot_2025_12_18_gpu"]
    comm_2026 = hyperparameter_config_dict["commercial_2026_08_05"]
    realmlp_r9 = dict(comm_2026["REALMLP"][0])
    realmlp_r9.pop("ag.min_rows", None)
    tabm_r99 = dict(tabfm_gpu["TABM"][0])

    for tgt in ALL_REG_TARGETS:
        print(f"\n--- Round 2 TFMs & Focused Views for {tgt} ---", flush=True)
        cd = censor[tgt]
        y_all, eq_m = cd["y"], cd["eq"]

        # 1. Fixed TabPFN26_Full on targets where it previously skipped
        if not _exists(tgt, "TabPFN26_Full"):
            t0 = time.monotonic()
            try:
                oof, tp = run_ag_single_model_cv(
                    x_tr_aug, x_te_aug, y_all, eq_m, fold_id, "TABPFN-2.6", {"ag.max_gpu_memory_usage_ratio": 20.0}
                )
                _save_base(tgt, "TabPFN26_Full", oof, tp)
                _log_reg(tgt, "TabPFN26_Full", y_all, eq_m, oof, time.monotonic() - t0)
            except (RuntimeError, ValueError, OSError) as exc:
                print(f"  [SKIP {tgt} | TabPFN26_Full] {type(exc).__name__}: {str(exc)[:180]}", flush=True)

        # 2. Clean Dense View (No noisy sparse Morgan/MACCS bits!)
        dense_specs = [
            ("TabPFN3_Dense", "TABPFN-3", {"ag.max_gpu_memory_usage_ratio": 20.0}),
            ("TabPFN26_Dense", "TABPFN-2.6", {"ag.max_gpu_memory_usage_ratio": 20.0}),
            ("TabPFN25_Dense", "REALTABPFN-V2.5", {"ag.max_gpu_memory_usage_ratio": 20.0}),
            ("Nori30M_Dense", "NORI", {"model": "nori-30m", "ag.max_gpu_memory_usage_ratio": 20.0}),
            ("TabICLv2_Dense", "TABICL", {"batch_size": 1, "ag.max_gpu_memory_usage_ratio": 20.0}),
            ("TabM_r99_Dense", "TABM", tabm_r99),
            ("RealMLP_r9_Dense", "REALMLP", realmlp_r9),
        ]
        for mname, ag_key, ag_p in dense_specs:
            if _exists(tgt, mname):
                continue
            t0 = time.monotonic()
            try:
                oof, tp = run_ag_single_model_cv(xdense_tr, xdense_te, y_all, eq_m, fold_id, ag_key, ag_p)
                _save_base(tgt, mname, oof, tp)
                _log_reg(tgt, mname, y_all, eq_m, oof, time.monotonic() - t0)
            except (RuntimeError, ValueError, OSError) as exc:
                print(f"  [SKIP {tgt} | {mname}] {type(exc).__name__}: {str(exc)[:180]}", flush=True)

        # 3. Strict Inside-Fold Top-300 Gain-Selected View (100% leak-free!)
        top300_cols = _select_top_k_indices(x_tr_aug, y_all, eq_m, fold_id, k_feat=300, is_clf=False)
        top_specs = [
            ("TabPFN3_Top300", "TABPFN-3", {"ag.max_gpu_memory_usage_ratio": 20.0}),
            ("TabPFN26_Top300", "TABPFN-2.6", {"ag.max_gpu_memory_usage_ratio": 20.0}),
            ("TabPFN25_Top300", "REALTABPFN-V2.5", {"ag.max_gpu_memory_usage_ratio": 20.0}),
            ("Nori30M_Top300", "NORI", {"model": "nori-30m", "ag.max_gpu_memory_usage_ratio": 20.0}),
            ("TabM_r99_Top300", "TABM", tabm_r99),
            ("RealMLP_r9_Top300", "REALMLP", realmlp_r9),
        ]
        for mname, ag_key, ag_p in top_specs:
            if _exists(tgt, mname):
                continue
            t0 = time.monotonic()
            try:
                oof, tp = run_ag_single_model_cv(
                    x_tr_aug, x_te_aug, y_all, eq_m, fold_id, ag_key, ag_p, fold_col_indices=top300_cols
                )
                _save_base(tgt, mname, oof, tp)
                _log_reg(tgt, mname, y_all, eq_m, oof, time.monotonic() - t0)
            except (RuntimeError, ValueError, OSError) as exc:
                print(f"  [SKIP {tgt} | {mname}] {type(exc).__name__}: {str(exc)[:180]}", flush=True)

        # Fast CatBoost & LightGBM XT on Top-300
        if not _exists(tgt, "CatBoost_L1_Top300"):
            t0 = time.monotonic()
            oof, tp = np.zeros(len(y_all), dtype=np.float64), np.zeros(len(x_te_aug), dtype=np.float64)
            for k in range(5):
                idx = top300_cols[k]
                tr_m, va_all = (fold_id != k) & eq_m, fold_id == k
                va_eq = va_all & eq_m
                cb = CatBoostRegressor(
                    iterations=3500, learning_rate=0.025, depth=6, loss_function="MAE", eval_metric="MAE",
                    l2_leaf_reg=5.0, random_seed=42 + k, task_type="CPU", thread_count=16, verbose=0,
                )
                cb.fit(x_tr_aug[tr_m][:, idx], y_all[tr_m], eval_set=(x_tr_aug[va_eq][:, idx], y_all[va_eq]), early_stopping_rounds=150)
                oof[va_all] = cb.predict(x_tr_aug[va_all][:, idx])
                tp += cb.predict(x_te_aug[:, idx]) / 5.0
            _save_base(tgt, "CatBoost_L1_Top300", oof, tp)
            _log_reg(tgt, "CatBoost_L1_Top300", y_all, eq_m, oof, time.monotonic() - t0)

        if not _exists(tgt, "LightGBM_XT_Top300"):
            t0 = time.monotonic()
            oof, tp = np.zeros(len(y_all), dtype=np.float64), np.zeros(len(x_te_aug), dtype=np.float64)
            for k in range(5):
                idx = top300_cols[k]
                tr_m, va_all = (fold_id != k) & eq_m, fold_id == k
                va_eq = va_all & eq_m
                m = lgb.LGBMRegressor(
                    n_estimators=2500, learning_rate=0.02, num_leaves=63, min_child_samples=25,
                    subsample=0.8, colsample_bytree=0.5, extra_trees=True, reg_alpha=1.0, reg_lambda=5.0,
                    objective="regression_l1", n_jobs=16, random_state=42 + k, verbose=-1,
                )
                m.fit(
                    x_tr_aug[tr_m][:, idx], y_all[tr_m],
                    eval_set=[(x_tr_aug[va_eq][:, idx], y_all[va_eq])],
                    eval_metric="l1",
                    callbacks=[lgb.early_stopping(100, verbose=False)],
                )
                oof[va_all] = m.predict(x_tr_aug[va_all][:, idx])
                tp += m.predict(x_te_aug[:, idx]) / 5.0
            _save_base(tgt, "LightGBM_XT_Top300", oof, tp)
            _log_reg(tgt, "LightGBM_XT_Top300", y_all, eq_m, oof, time.monotonic() - t0)

    # ── Stage 2F: Focused hERG_Tier Classifiers (Aux GNN + Dense + Top-300) ──
    print("\n=== Stage 2F: Round 2 hERG_Tier Classifiers (GNN Aux + Dense + Top-300) ===", flush=True)
    ht_eq = np.isfinite(herg_tier)

    # Gather strict 5-fold OOF hERG_Inhibition predictions from our top diverse base models!
    hi_feats_tr, hi_feats_te = [], []
    for hi_m in [
        "UniMol2Dock_MultiTask_C2",
        "UniMol2Full_MultiTask_C2",
        "CheMeleon_MultiTask_C2_Aux",
        "CheMeleon_Single_C2_Aux",
        "TabPFN3_Dense",
        "TabPFN26_Dense",
        "TabPFN25_Dense",
        "TabM_r99_Dense",
        "RealMLP_r9_Dense",
        "LightGBM_XT_Top300",
    ]:
        p = BASE_PREDS_DIR / f"hERG_Inhibition__{hi_m}.npz"
        if p.exists():
            zz = np.load(p)
            hi_feats_tr.append(zz["oof"].astype(np.float32))
            hi_feats_te.append(zz["test"].astype(np.float32))

    hi_tr_mat = np.column_stack(hi_feats_tr)
    hi_te_mat = np.column_stack(hi_feats_te)
    # Add mean, median, std across top hERG_Inh base models as explicit uncertainty features!
    hi_stats_tr = np.column_stack([hi_tr_mat, hi_tr_mat.mean(1), np.median(hi_tr_mat, 1), hi_tr_mat.std(1)]).astype(np.float32)
    hi_stats_te = np.column_stack([hi_te_mat, hi_te_mat.mean(1), np.median(hi_te_mat, 1), hi_te_mat.std(1)]).astype(np.float32)
    print(f"hERG_Tier enriched with +{hi_stats_tr.shape[1]} strict OOF hERG_Inhibition features.", flush=True)

    ht_dense_tr = np.hstack([xdense_tr, hi_stats_tr]).astype(np.float32)
    ht_dense_te = np.hstack([xdense_te, hi_stats_te]).astype(np.float32)
    ht_full_tr = np.hstack([x_tr_aug, hi_stats_tr]).astype(np.float32)
    ht_full_te = np.hstack([x_te_aug, hi_stats_te]).astype(np.float32)
    ht_ufull_tr = np.hstack([ufull_tr, hi_stats_tr]).astype(np.float32)
    ht_ufull_te = np.hstack([ufull_te, hi_stats_te]).astype(np.float32)

    if not _exists("hERG_Tier", "UniMol2Full_Clf"):
        t0 = time.monotonic()
        oof, tp = train_resmlp_clf_5seed(ht_ufull_tr, ht_ufull_te, herg_tier, ht_eq, fold_id)
        _save_base("hERG_Tier", "UniMol2Full_Clf", oof, tp)
        _log_clf("hERG_Tier", "UniMol2Full_Clf", herg_tier, ht_eq, oof, time.monotonic() - t0)

    if not _exists("hERG_Tier", "CheMeleon_Clf_Aux"):
        t0 = time.monotonic()
        oof, tp = train_chemeleon_clf_aux(smis_tr, smis_te, ht_dense_tr, ht_dense_te, herg_tier, ht_eq, fold_id)
        _save_base("hERG_Tier", "CheMeleon_Clf_Aux", oof, tp)
        _log_clf("hERG_Tier", "CheMeleon_Clf_Aux", herg_tier, ht_eq, oof, time.monotonic() - t0)

    clf_dense_specs = [
        ("TabPFN26_Dense_Clf", "TABPFN-2.6", {"ag.max_gpu_memory_usage_ratio": 20.0}),
        ("TabPFN3_Dense_Clf", "TABPFN-3", {"ag.max_gpu_memory_usage_ratio": 20.0}),
        ("TabPFN25_Dense_Clf", "REALTABPFN-V2.5", {"ag.max_gpu_memory_usage_ratio": 20.0}),
        ("TabICLv2_Dense_Clf", "TABICL", {"batch_size": 1, "ag.max_gpu_memory_usage_ratio": 20.0}),
        ("TabM_r99_Dense_Clf", "TABM", tabm_r99),
        ("RealMLP_r9_Dense_Clf", "REALMLP", realmlp_r9),
    ]
    for mname, ag_key, ag_p in clf_dense_specs:
        if _exists("hERG_Tier", mname):
            continue
        t0 = time.monotonic()
        try:
            oof, tp = run_ag_single_model_cv(
                ht_dense_tr, ht_dense_te, herg_tier, ht_eq, fold_id, ag_key, ag_p, problem_type="multiclass"
            )
            _save_base("hERG_Tier", mname, oof, tp)
            _log_clf("hERG_Tier", mname, herg_tier, ht_eq, oof, time.monotonic() - t0)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"  [SKIP hERG_Tier | {mname}] {type(exc).__name__}: {str(exc)[:180]}", flush=True)

    ht_top300 = _select_top_k_indices(ht_full_tr, herg_tier, ht_eq, fold_id, k_feat=300, is_clf=True)
    clf_top_specs = [
        ("TabPFN26_Top300_Clf", "TABPFN-2.6", {"ag.max_gpu_memory_usage_ratio": 20.0}),
        ("TabPFN3_Top300_Clf", "TABPFN-3", {"ag.max_gpu_memory_usage_ratio": 20.0}),
        ("TabPFN25_Top300_Clf", "REALTABPFN-V2.5", {"ag.max_gpu_memory_usage_ratio": 20.0}),
        ("TabICLv2_Top300_Clf", "TABICL", {"batch_size": 1, "ag.max_gpu_memory_usage_ratio": 20.0}),
    ]
    for mname, ag_key, ag_p in clf_top_specs:
        if _exists("hERG_Tier", mname):
            continue
        t0 = time.monotonic()
        try:
            oof, tp = run_ag_single_model_cv(
                ht_full_tr, ht_full_te, herg_tier, ht_eq, fold_id, ag_key, ag_p,
                problem_type="multiclass", fold_col_indices=ht_top300,
            )
            _save_base("hERG_Tier", mname, oof, tp)
            _log_clf("hERG_Tier", mname, herg_tier, ht_eq, oof, time.monotonic() - t0)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"  [SKIP hERG_Tier | {mname}] {type(exc).__name__}: {str(exc)[:180]}", flush=True)

    if not _exists("hERG_Tier", "CatBoost_Top300_Clf"):
        t0 = time.monotonic()
        oof, tp = np.zeros((len(herg_tier), 3), dtype=np.float64), np.zeros((len(ht_full_te), 3), dtype=np.float64)
        for k in range(5):
            idx = ht_top300[k]
            tr_m, va_all = (fold_id != k) & ht_eq, fold_id == k
            va_eq = va_all & ht_eq
            cb = CatBoostClassifier(
                iterations=2500, learning_rate=0.025, depth=6, loss_function="MultiClass",
                l2_leaf_reg=5.0, random_seed=42 + k, task_type="GPU", verbose=0,
            )
            cb.fit(ht_full_tr[tr_m][:, idx], herg_tier[tr_m].astype(int), eval_set=(ht_full_tr[va_eq][:, idx], herg_tier[va_eq].astype(int)), early_stopping_rounds=120)
            oof[va_all] = cb.predict_proba(ht_full_tr[va_all][:, idx])
            tp += cb.predict_proba(ht_full_te[:, idx]) / 5.0
        _save_base("hERG_Tier", "CatBoost_Top300_Clf", oof, tp)
        _log_clf("hERG_Tier", "CatBoost_Top300_Clf", herg_tier, ht_eq, oof, time.monotonic() - t0)

    if not _exists("hERG_Tier", "LightGBM_XT_Top300_Clf"):
        t0 = time.monotonic()
        oof, tp = np.zeros((len(herg_tier), 3), dtype=np.float64), np.zeros((len(ht_full_te), 3), dtype=np.float64)
        for k in range(5):
            idx = ht_top300[k]
            tr_m, va_all = (fold_id != k) & ht_eq, fold_id == k
            va_eq = va_all & ht_eq
            m = lgb.LGBMClassifier(
                n_estimators=2000, learning_rate=0.02, num_leaves=63, min_child_samples=25,
                subsample=0.8, colsample_bytree=0.5, extra_trees=True, reg_alpha=1.0, reg_lambda=5.0,
                n_jobs=16, random_state=42 + k, verbose=-1,
            )
            m.fit(
                ht_full_tr[tr_m][:, idx], herg_tier[tr_m].astype(int),
                eval_set=[(ht_full_tr[va_eq][:, idx], herg_tier[va_eq].astype(int))],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            oof[va_all] = m.predict_proba(ht_full_tr[va_all][:, idx])
            tp += m.predict_proba(ht_full_te[:, idx]) / 5.0
        _save_base("hERG_Tier", "LightGBM_XT_Top300_Clf", oof, tp)
        _log_clf("hERG_Tier", "LightGBM_XT_Top300_Clf", herg_tier, ht_eq, oof, time.monotonic() - t0)

    print(f"\nRound 2 base zoo booster complete in {(time.monotonic() - grand_t0) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
