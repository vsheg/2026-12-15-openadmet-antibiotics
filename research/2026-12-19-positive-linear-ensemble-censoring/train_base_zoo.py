"""Train an ultra-diverse 10-family base model zoo on frozen 5-fold Murcko scaffold CV (all 6 targets)."""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import softmax
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR
from torch import nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from data_utils import (
    ALL_REG_TARGETS,
    compute_rae,
    load_aligned_datasets,
    load_or_build_feature_matrices,
    load_unimol2_docked_matrices,
)

from src.config import SMILES_COL

warnings.filterwarnings("ignore")

BASE_PREDS_DIR = _THIS_DIR / "preds" / "base"
BASE_PREDS_DIR.mkdir(parents=True, exist_ok=True)
CENSOR_PROBS_PATH = _THIS_DIR / "preds" / "censoring" / "censor_probs.npz"


def _save_base(target: str, name: str, oof: np.ndarray, test: np.ndarray, meta: dict | None = None) -> None:
    np.savez_compressed(
        BASE_PREDS_DIR / f"{target}__{name}.npz",
        oof=oof.astype(np.float32),
        test=test.astype(np.float32),
        meta=np.array([str(meta or {})]),
    )


def _exists(target: str, name: str) -> bool:
    return (BASE_PREDS_DIR / f"{target}__{name}.npz").exists()


def _log_reg(target: str, name: str, y_true: np.ndarray, eq_m: np.ndarray, oof: np.ndarray, dt: float) -> None:
    rae = compute_rae(y_true[eq_m], oof[eq_m])
    print(f"  [BASE {target:18s} | {name:26s}] RAE={rae:.4f} ({dt:.1f}s)", flush=True)


def _log_clf(target: str, name: str, y_true: np.ndarray, eq_m: np.ndarray, oof_p: np.ndarray, dt: float) -> None:
    yt = y_true[eq_m].astype(int)
    p = np.clip(oof_p[eq_m], 1e-7, 1.0 - 1e-7)
    p /= p.sum(axis=1, keepdims=True)
    ll = log_loss(yt, p, labels=[0, 1, 2])
    mcc = matthews_corrcoef(yt, np.argmax(p, axis=1))
    print(f"  [BASE {target:18s} | {name:26s}] MCC={mcc:.4f} | LogLoss={ll:.4f} ({dt:.1f}s)", flush=True)


# ── 1. Deep Residual MLPs (Single-Task + Multi-Task + Classifier) ───────────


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


class _ResMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 512, depth: int = 3, dropout: float = 0.40) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.blocks = nn.ModuleList([_ResBlock(hidden_dim, dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def train_resmlp_reg(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
    hidden_dim: int = 512,
    depth: int = 3,
    dropout: float = 0.40,
    lr: float = 8e-4,
    loss_type: str = "l1",
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 55,
) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof = np.zeros(len(y_all), dtype=np.float64)
    test_p = np.zeros(len(x_te), dtype=np.float64)

    for k in range(5):
        va_all = fold_id == k
        va_eq = va_all & eq_m
        tr_m = (fold_id != k) & eq_m
        sc = RobustScaler()
        xtr = np.clip(sc.fit_transform(x_tr[tr_m]), -10.0, 10.0).astype(np.float32)
        xva_eq = np.clip(sc.transform(x_tr[va_eq]), -10.0, 10.0).astype(np.float32)
        xva_all = np.clip(sc.transform(x_tr[va_all]), -10.0, 10.0).astype(np.float32)
        xte = np.clip(sc.transform(x_te), -10.0, 10.0).astype(np.float32)

        ymed = float(np.median(y_all[tr_m]))
        ystd = max(float(np.std(y_all[tr_m])), 1e-4)
        ytr = ((y_all[tr_m] - ymed) / ystd).astype(np.float32)
        yva = ((y_all[va_eq] - ymed) / ystd).astype(np.float32)

        xtr_t = torch.from_numpy(xtr).to(device)
        ytr_t = torch.from_numpy(ytr).to(device)
        xva_eq_t = torch.from_numpy(xva_eq).to(device)
        xva_all_t = torch.from_numpy(xva_all).to(device)
        xte_t = torch.from_numpy(xte).to(device)

        f_va = np.zeros(int(va_all.sum()), dtype=np.float64)
        f_te = np.zeros(len(x_te), dtype=np.float64)
        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            np.random.seed(sd + 100 * k)
            model = _ResMLP(xtr.shape[1], 1, hidden_dim, depth, dropout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best_v, best_st = float("inf"), None
            for _ep in range(epochs):
                model.train()
                perm = torch.randperm(len(xtr_t), device=device)
                for st in range(0, len(xtr_t), 128):
                    idx = perm[st : st + 128]
                    opt.zero_grad(set_to_none=True)
                    pr = model(xtr_t[idx]).squeeze(-1)
                    loss = F.huber_loss(pr, ytr_t[idx], delta=0.5) if loss_type == "huber" else F.l1_loss(pr, ytr_t[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    vp = model(xva_eq_t).squeeze(-1).cpu().numpy()
                    vm = float(np.mean(np.abs(vp - yva)))
                    if vm < best_v:
                        best_v = vm
                        best_st = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
            assert best_st is not None
            model.load_state_dict(best_st)
            model.eval()
            with torch.no_grad():
                f_va += (model(xva_all_t).squeeze(-1).cpu().numpy() * ystd + ymed) / len(seeds)
                f_te += (model(xte_t).squeeze(-1).cpu().numpy() * ystd + ymed) / len(seeds)
        oof[va_all] = f_va
        test_p += f_te / 5.0
    return oof, test_p


def train_resmlp_multitask(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    censor: dict,
    fold_id: np.ndarray,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 60,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Joint 5-endpoint Multi-Task ResMLP with masked L1 loss (shares biological signal across assays)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_list = ALL_REG_TARGETS
    n_t = len(t_list)
    y_mat = np.column_stack([censor[c]["y"] for c in t_list]).astype(np.float32)
    m_mat = np.column_stack([censor[c]["eq"] for c in t_list])

    oofs = {c: np.zeros(len(x_tr), dtype=np.float64) for c in t_list}
    tests = {c: np.zeros(len(x_te), dtype=np.float64) for c in t_list}

    for k in range(5):
        va_all = fold_id == k
        tr_any = (fold_id != k) & m_mat.any(axis=1)
        sc = RobustScaler()
        xtr = np.clip(sc.fit_transform(x_tr[tr_any]), -10.0, 10.0).astype(np.float32)
        xva = np.clip(sc.transform(x_tr[va_all]), -10.0, 10.0).astype(np.float32)
        xte = np.clip(sc.transform(x_te), -10.0, 10.0).astype(np.float32)

        meds = np.zeros(n_t, dtype=np.float32)
        stds = np.ones(n_t, dtype=np.float32)
        for j in range(n_t):
            mj = (fold_id != k) & m_mat[:, j]
            meds[j] = float(np.median(y_mat[mj, j]))
            stds[j] = max(float(np.std(y_mat[mj, j])), 1e-4)

        ytr = np.where(m_mat[tr_any], (y_mat[tr_any] - meds) / stds, 0.0).astype(np.float32)
        mtr = m_mat[tr_any].astype(np.float32)
        yva_norm = np.where(m_mat[va_all], (y_mat[va_all] - meds) / stds, 0.0).astype(np.float32)
        mva = m_mat[va_all]

        xtr_t = torch.from_numpy(xtr).to(device)
        ytr_t = torch.from_numpy(ytr).to(device)
        mtr_t = torch.from_numpy(mtr).to(device)
        xva_t = torch.from_numpy(xva).to(device)
        xte_t = torch.from_numpy(xte).to(device)

        f_va = np.zeros((int(va_all.sum()), n_t), dtype=np.float64)
        f_te = np.zeros((len(x_te), n_t), dtype=np.float64)
        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            model = _ResMLP(xtr.shape[1], n_t, hidden_dim=768, depth=3, dropout=0.40).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best_v, best_st = float("inf"), None
            for _ep in range(epochs):
                model.train()
                perm = torch.randperm(len(xtr_t), device=device)
                for st in range(0, len(xtr_t), 128):
                    idx = perm[st : st + 128]
                    opt.zero_grad(set_to_none=True)
                    pr = model(xtr_t[idx])
                    # Macro-averaged masked L1 across tasks
                    diff = torch.abs(pr - ytr_t[idx]) * mtr_t[idx]
                    per_t = diff.sum(dim=0) / mtr_t[idx].sum(dim=0).clamp(min=1.0)
                    loss = per_t.mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    vp = model(xva_t).cpu().numpy()
                    vm = float(np.mean([np.mean(np.abs(vp[mva[:, j], j] - yva_norm[mva[:, j], j])) for j in range(n_t)]))
                    if vm < best_v:
                        best_v = vm
                        best_st = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
            assert best_st is not None
            model.load_state_dict(best_st)
            model.eval()
            with torch.no_grad():
                f_va += (model(xva_t).cpu().numpy() * stds + meds) / len(seeds)
                f_te += (model(xte_t).cpu().numpy() * stds + meds) / len(seeds)

        for j, c in enumerate(t_list):
            oofs[c][va_all] = f_va[:, j]
            tests[c] += f_te[:, j] / 5.0
    return oofs, tests


def train_resmlp_clf(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    y_tier: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth log-loss 3-class ResMLP classifier returning calibrated probabilities [N, 3]."""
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

        ytr = y_tier[tr_m].astype(np.int64)
        yva = y_tier[va_eq].astype(np.int64)
        xtr_t = torch.from_numpy(xtr).to(device)
        ytr_t = torch.from_numpy(ytr).to(device)
        xva_eq_t = torch.from_numpy(xva_eq).to(device)
        xva_all_t = torch.from_numpy(xva_all).to(device)
        xte_t = torch.from_numpy(xte).to(device)

        f_va = np.zeros((int(va_all.sum()), 3), dtype=np.float64)
        f_te = np.zeros((len(x_te), 3), dtype=np.float64)
        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            model = _ResMLP(xtr.shape[1], 3, hidden_dim=512, depth=3, dropout=0.40).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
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
                    logits = model(xva_eq_t).cpu().numpy()
                    probs = softmax(logits, axis=1)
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


# ── 2. Chemprop CheMeleon Multi-Task + Classifier ───────────────────────────


def train_chemeleon_multitask(
    smiles_tr: list[str],
    smiles_te: list[str],
    censor: dict,
    fold_id: np.ndarray,
    epochs: int = 24,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Joint 5-endpoint Multi-Task CheMeleon MPNN with masked L1 loss."""
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat
    from chemprop import models as cp_models
    from chemprop import nn as cp_nn

    ckpt_path = Path("models/foundation/.chemprop/chemeleon_mp.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_list = ALL_REG_TARGETS
    n_t = len(t_list)
    y_mat = np.column_stack([censor[c]["y"] for c in t_list]).astype(np.float32)
    m_mat = np.column_stack([censor[c]["eq"] for c in t_list])

    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mols_tr = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_tr]
    mols_te = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_te]
    dl_te = cp_data.build_dataloader(cp_data.MoleculeDataset(mols_te, featurizer), batch_size=256, shuffle=False, num_workers=0)
    mp_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    oofs = {c: np.zeros(len(smiles_tr), dtype=np.float64) for c in t_list}
    tests = {c: np.zeros(len(smiles_te), dtype=np.float64) for c in t_list}

    for k in range(5):
        va_all = fold_id == k
        tr_idx = np.where((fold_id != k) & m_mat.any(axis=1))[0]
        va_idx = np.where(va_all)[0]

        meds = np.zeros(n_t, dtype=np.float32)
        stds = np.ones(n_t, dtype=np.float32)
        for j in range(n_t):
            mj = (fold_id != k) & m_mat[:, j]
            meds[j] = float(np.median(y_mat[mj, j]))
            stds[j] = max(float(np.std(y_mat[mj, j])), 1e-4)

        tr_dps = []
        for i in tr_idx:
            yv = np.where(m_mat[i], (y_mat[i] - meds) / stds, 0.0).astype(np.float32)
            mv = m_mat[i].astype(np.float32)
            tr_dps.append(cp_data.MoleculeDatapoint(mols_tr[i].mol, y=np.concatenate([yv, mv])))
        va_dps = [cp_data.MoleculeDatapoint(mols_tr[i].mol) for i in va_idx]
        dl_tr = cp_data.build_dataloader(cp_data.MoleculeDataset(tr_dps, featurizer), batch_size=64, shuffle=True, num_workers=0)
        dl_va = cp_data.build_dataloader(cp_data.MoleculeDataset(va_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)

        torch.manual_seed(42 + k)
        mp = cp_nn.BondMessagePassing(**mp_ckpt["hyper_parameters"])
        mp.load_state_dict(mp_ckpt["state_dict"])
        mpnn = cp_models.MPNN(
            mp, cp_nn.MeanAggregation(), cp_nn.RegressionFFN(input_dim=mp.output_dim, hidden_dim=768, n_layers=2, dropout=0.15, n_tasks=n_t), batch_norm=False
        ).to(device)
        opt = torch.optim.AdamW(mpnn.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        mva = m_mat[va_idx]
        yva_norm = np.where(mva, (y_mat[va_idx] - meds) / stds, 0.0)
        best_v, best_st = float("inf"), None

        for _ep in range(epochs):
            mpnn.train()
            for batch in dl_tr:
                batch.bmg.to(device)
                yb = batch.Y.to(device)
                yt, mt = yb[:, :n_t], yb[:, n_t:]
                opt.zero_grad(set_to_none=True)
                pr = mpnn(batch.bmg)
                diff = torch.abs(pr - yt) * mt
                loss = (diff.sum(dim=0) / mt.sum(dim=0).clamp(min=1.0)).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mpnn.parameters(), 2.0)
                opt.step()
            sched.step()
            mpnn.eval()
            pva_l = []
            with torch.no_grad():
                for batch in dl_va:
                    batch.bmg.to(device)
                    pva_l.append(mpnn(batch.bmg).cpu().numpy())
            pva = np.vstack(pva_l)
            vm = float(np.mean([np.mean(np.abs(pva[mva[:, j], j] - yva_norm[mva[:, j], j])) for j in range(n_t)]))
            if vm < best_v:
                best_v = vm
                best_st = {kk: vv.detach().cpu().clone() for kk, vv in mpnn.state_dict().items()}

        assert best_st is not None
        mpnn.load_state_dict(best_st)
        mpnn.eval()
        pva_l, pte_l = [], []
        with torch.no_grad():
            for batch in dl_va:
                batch.bmg.to(device)
                pva_l.append(mpnn(batch.bmg).cpu().numpy())
            for batch in dl_te:
                batch.bmg.to(device)
                pte_l.append(mpnn(batch.bmg).cpu().numpy())
        pva = np.vstack(pva_l) * stds + meds
        pte = np.vstack(pte_l) * stds + meds
        for j, c in enumerate(t_list):
            oofs[c][va_all] = pva[:, j]
            tests[c] += pte[:, j] / 5.0
    return oofs, tests


def train_chemeleon_clf(
    smiles_tr: list[str], smiles_te: list[str], y_tier: np.ndarray, eq_m: np.ndarray, fold_id: np.ndarray, epochs: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat
    from chemprop import models as cp_models
    from chemprop import nn as cp_nn

    ckpt_path = Path("models/foundation/.chemprop/chemeleon_mp.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mols_tr = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_tr]
    mols_te = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_te]
    dl_te = cp_data.build_dataloader(cp_data.MoleculeDataset(mols_te, featurizer), batch_size=256, shuffle=False, num_workers=0)
    mp_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    oof = np.zeros((len(smiles_tr), 3), dtype=np.float64)
    test_p = np.zeros((len(smiles_te), 3), dtype=np.float64)
    for k in range(5):
        va_all = fold_id == k
        tr_idx = np.where((fold_id != k) & eq_m)[0]
        va_idx = np.where(va_all)[0]
        va_eq_rel = eq_m[va_idx]
        tr_dps = [cp_data.MoleculeDatapoint(mols_tr[i].mol, y=np.array([float(y_tier[i])])) for i in tr_idx]
        va_dps = [cp_data.MoleculeDatapoint(mols_tr[i].mol) for i in va_idx]
        dl_tr = cp_data.build_dataloader(cp_data.MoleculeDataset(tr_dps, featurizer), batch_size=64, shuffle=True, num_workers=0)
        dl_va = cp_data.build_dataloader(cp_data.MoleculeDataset(va_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)

        torch.manual_seed(42 + k)
        mp = cp_nn.BondMessagePassing(**mp_ckpt["hyper_parameters"])
        mp.load_state_dict(mp_ckpt["state_dict"])
        mpnn = cp_models.MPNN(
            mp, cp_nn.MeanAggregation(), cp_nn.RegressionFFN(input_dim=mp.output_dim, hidden_dim=512, n_layers=2, dropout=0.15, n_tasks=3), batch_norm=False
        ).to(device)
        opt = torch.optim.AdamW(mpnn.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_v, best_st = float("inf"), None
        yva_int = y_tier[va_idx][va_eq_rel].astype(int)
        for _ep in range(epochs):
            mpnn.train()
            for batch in dl_tr:
                batch.bmg.to(device)
                yb = batch.Y.to(device).squeeze(-1).long()
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mpnn(batch.bmg), yb, label_smoothing=0.03)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mpnn.parameters(), 2.0)
                opt.step()
            sched.step()
            mpnn.eval()
            pva_l = []
            with torch.no_grad():
                for batch in dl_va:
                    batch.bmg.to(device)
                    pva_l.append(mpnn(batch.bmg).cpu().numpy())
            probs = softmax(np.vstack(pva_l), axis=1)
            vll = log_loss(yva_int, probs[va_eq_rel], labels=[0, 1, 2])
            if vll < best_v:
                best_v = vll
                best_st = {kk: vv.detach().cpu().clone() for kk, vv in mpnn.state_dict().items()}
        assert best_st is not None
        mpnn.load_state_dict(best_st)
        mpnn.eval()
        pva_l, pte_l = [], []
        with torch.no_grad():
            for batch in dl_va:
                batch.bmg.to(device)
                pva_l.append(mpnn(batch.bmg).cpu().numpy())
            for batch in dl_te:
                batch.bmg.to(device)
                pte_l.append(mpnn(batch.bmg).cpu().numpy())
        oof[va_all] = softmax(np.vstack(pva_l), axis=1)
        test_p += softmax(np.vstack(pte_l), axis=1) / 5.0
    return oof, test_p


# ── 3. Direct TFM Wrappers (TabPFN-3, TabPFN-2.6, TabPFN-2.5, TabICLv2, TabDPT, RealMLP, TabM) ──


def _fit_predict_tfm_via_ag(
    model_key: str,
    hp_cfg: dict,
    x_tr: np.ndarray,
    x_te: np.ndarray,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
    problem_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Run any AutoGluon TFM / TabArena model cleanly on our exact frozen 5-fold scaffold splits."""
    import shutil
    import tempfile

    from autogluon.tabular import TabularPredictor

    cols = [f"f_{i}" for i in range(x_tr.shape[1])]
    df_tr = pd.DataFrame(x_tr, columns=cols)
    df_tr["__fold__"] = fold_id
    df_tr["__y__"] = y_all.astype(int) if problem_type == "multiclass" else y_all.astype(np.float32)
    df_te = pd.DataFrame(x_te, columns=cols)

    metric = "log_loss" if problem_type == "multiclass" else "mean_absolute_error"
    tmp = Path(tempfile.mkdtemp(prefix=f"tfm_{model_key}_", dir="/tmp"))
    try:
        p = TabularPredictor(
            label="__y__",
            problem_type=problem_type,
            eval_metric=metric,
            path=str(tmp),
            groups="__fold__",
            verbosity=0,
        ).fit(
            train_data=df_tr.loc[eq_m].reset_index(drop=True),
            hyperparameters={model_key: [hp_cfg]},
            feature_generator="auto",
            num_bag_folds=5,
            num_bag_sets=1,
            num_stack_levels=0,
            dynamic_stacking=False,
            ag_args_fit={"num_gpus": 1},
            time_limit=1200,
        )
        if problem_type == "multiclass":
            oof = np.zeros((len(x_tr), 3), dtype=np.float64)
            oof[eq_m] = p.predict_proba_oof()[[0, 1, 2]].to_numpy(dtype=np.float64)
            if (~eq_m).any():
                oof[~eq_m] = p.predict_proba(df_tr.loc[~eq_m, cols])[[0, 1, 2]].to_numpy(dtype=np.float64)
            test_p = p.predict_proba(df_te)[[0, 1, 2]].to_numpy(dtype=np.float64)
            return oof, test_p
        oof = np.zeros(len(x_tr), dtype=np.float64)
        oof[eq_m] = p.predict_oof().to_numpy(dtype=np.float64)
        if (~eq_m).any():
            oof[~eq_m] = p.predict(df_tr.loc[~eq_m, cols]).to_numpy(dtype=np.float64)
        test_p = p.predict(df_te).to_numpy(dtype=np.float64)
        return oof, test_p
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ── 4. GBDT + Kernel + Linear Base Models ───────────────────────────────────


def _tanimoto_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = a @ b.T
    na = np.sum(a * a, axis=1, keepdims=True)
    nb = np.sum(b * b, axis=1, keepdims=True).T
    return dot / np.maximum(na + nb - dot, 1e-12)


def train_tanimoto_models(
    x_fp_tr: np.ndarray, x_fp_te: np.ndarray, y_all: np.ndarray, eq_m: np.ndarray, fold_id: np.ndarray, is_clf: bool
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    k_tr = _tanimoto_kernel(x_fp_tr, x_fp_tr).astype(np.float64)
    k_te = _tanimoto_kernel(x_fp_te, x_fp_tr).astype(np.float64)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    if is_clf:
        oof = np.zeros((len(y_all), 3), dtype=np.float64)
        tp = np.zeros((len(x_fp_te), 3), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            clf = SVC(kernel="precomputed", C=2.0, probability=True, random_state=42 + k)
            clf.fit(k_tr[np.ix_(tr_m, tr_m)], y_all[tr_m].astype(int))
            oof[va_all] = clf.predict_proba(k_tr[np.ix_(va_all, tr_m)])
            tp += clf.predict_proba(k_te[:, tr_m]) / 5.0
        out["Tanimoto_SVC"] = (oof, tp)
        return out

    for name, est_fn in [
        ("Tanimoto_SVR", lambda: SVR(kernel="precomputed", C=3.0, epsilon=0.05)),
        ("Tanimoto_KRR", lambda: KernelRidge(kernel="precomputed", alpha=0.35)),
    ]:
        oof = np.zeros(len(y_all), dtype=np.float64)
        tp = np.zeros(len(x_fp_te), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            ymed = float(np.median(y_all[tr_m]))
            ystd = max(float(np.std(y_all[tr_m])), 1e-4)
            m = est_fn()
            m.fit(k_tr[np.ix_(tr_m, tr_m)], (y_all[tr_m] - ymed) / ystd)
            oof[va_all] = m.predict(k_tr[np.ix_(va_all, tr_m)]) * ystd + ymed
            tp += (m.predict(k_te[:, tr_m]) * ystd + ymed) / 5.0
        out[name] = (oof, tp)
    return out


def train_rbf_svr_and_huber(
    x_tr: np.ndarray, x_te: np.ndarray, y_all: np.ndarray, eq_m: np.ndarray, fold_id: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, fn in [
        ("RBF_SVR_Full", lambda: SVR(kernel="rbf", C=3.0, epsilon=0.05)),
        ("Huber_Linear", lambda: HuberRegressor(alpha=50.0, max_iter=300)),
    ]:
        oof = np.zeros(len(y_all), dtype=np.float64)
        tp = np.zeros(len(x_te), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            sc = StandardScaler()
            xtr = np.clip(sc.fit_transform(x_tr[tr_m]), -6.0, 6.0)
            xva = np.clip(sc.transform(x_tr[va_all]), -6.0, 6.0)
            xte_s = np.clip(sc.transform(x_te), -6.0, 6.0)
            ymed = float(np.median(y_all[tr_m]))
            ystd = max(float(np.std(y_all[tr_m])), 1e-4)
            m = fn()
            m.fit(xtr, (y_all[tr_m] - ymed) / ystd)
            oof[va_all] = m.predict(xva) * ystd + ymed
            tp += (m.predict(xte_s) * ystd + ymed) / 5.0
        out[name] = (oof, tp)
    return out


def train_gbdt_suite_reg(
    x_tr: np.ndarray, x_te: np.ndarray, y_all: np.ndarray, eq_m: np.ndarray, fold_id: np.ndarray, tgt: str
) -> None:
    # 1. CatBoost L1 d6, d8, and RMSE d6
    for name, loss_fn, depth, lr in [
        ("CatBoost_L1_d6", "MAE", 6, 0.03),
        ("CatBoost_L1_d8", "MAE", 8, 0.025),
        ("CatBoost_RMSE_d6", "RMSE", 6, 0.03),
    ]:
        if _exists(tgt, name):
            continue
        t0 = time.monotonic()
        oof = np.zeros(len(y_all), dtype=np.float64)
        tp = np.zeros(len(x_te), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            va_eq = va_all & eq_m
            cb = CatBoostRegressor(
                iterations=3000,
                learning_rate=lr,
                depth=depth,
                loss_function=loss_fn,
                eval_metric="MAE",
                l2_leaf_reg=5.0,
                random_seed=42 + k,
                task_type="CPU",
                thread_count=16,
                verbose=0,
            )
            cb.fit(x_tr[tr_m], y_all[tr_m], eval_set=(x_tr[va_eq], y_all[va_eq]), early_stopping_rounds=120)
            oof[va_all] = cb.predict(x_tr[va_all])
            tp += cb.predict(x_te) / 5.0
        _save_base(tgt, name, oof, tp)
        _log_reg(tgt, name, y_all, eq_m, oof, time.monotonic() - t0)

    # 2. LightGBM L1, ExtraTrees L1, Huber
    for name, obj, extra_t in [
        ("LightGBM_L1", "regression_l1", False),
        ("LightGBM_XT_L1", "regression_l1", True),
        ("LightGBM_Huber", "huber", False),
    ]:
        if _exists(tgt, name):
            continue
        t0 = time.monotonic()
        oof = np.zeros(len(y_all), dtype=np.float64)
        tp = np.zeros(len(x_te), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            va_eq = va_all & eq_m
            m = lgb.LGBMRegressor(
                n_estimators=2500,
                learning_rate=0.02,
                num_leaves=31 if not extra_t else 63,
                min_child_samples=25,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.45,
                extra_trees=extra_t,
                objective=obj,
                reg_alpha=1.0,
                reg_lambda=5.0,
                n_jobs=16,
                random_state=42 + k,
                verbose=-1,
            )
            m.fit(
                x_tr[tr_m],
                y_all[tr_m],
                eval_set=[(x_tr[va_eq], y_all[va_eq])],
                eval_metric="l1",
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            oof[va_all] = m.predict(x_tr[va_all])
            tp += m.predict(x_te) / 5.0
        _save_base(tgt, name, oof, tp)
        _log_reg(tgt, name, y_all, eq_m, oof, time.monotonic() - t0)

    # 3. XGBoost L1 & PseudoHuber (GPU hist)
    for name, obj, depth in [
        ("XGBoost_L1_d6", "reg:absoluteerror", 6),
        ("XGBoost_Huber_d5", "reg:pseudohubererror", 5),
    ]:
        if _exists(tgt, name):
            continue
        t0 = time.monotonic()
        oof = np.zeros(len(y_all), dtype=np.float64)
        tp = np.zeros(len(x_te), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            va_eq = va_all & eq_m
            m = xgb.XGBRegressor(
                n_estimators=2500,
                learning_rate=0.02,
                max_depth=depth,
                subsample=0.8,
                colsample_bytree=0.45,
                reg_alpha=1.0,
                reg_lambda=5.0,
                objective=obj,
                eval_metric="mae",
                tree_method="hist",
                device="cuda",
                early_stopping_rounds=100,
                random_state=42 + k,
            )
            m.fit(x_tr[tr_m], y_all[tr_m], eval_set=[(x_tr[va_eq], y_all[va_eq])], verbose=False)
            oof[va_all] = m.predict(x_tr[va_all])
            tp += m.predict(x_te) / 5.0
        _save_base(tgt, name, oof, tp)
        _log_reg(tgt, name, y_all, eq_m, oof, time.monotonic() - t0)


def train_gbdt_suite_clf(
    x_tr: np.ndarray, x_te: np.ndarray, y_tier: np.ndarray, eq_m: np.ndarray, fold_id: np.ndarray
) -> None:
    tgt = "hERG_Tier"
    # CatBoost MultiClass d6 & d8 (smooth log-loss!)
    for name, depth in [("CatBoost_Multi_d6", 6), ("CatBoost_Multi_d8", 8)]:
        if _exists(tgt, name):
            continue
        t0 = time.monotonic()
        oof = np.zeros((len(y_tier), 3), dtype=np.float64)
        tp = np.zeros((len(x_te), 3), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            va_eq = va_all & eq_m
            cb = CatBoostClassifier(
                iterations=2500,
                learning_rate=0.025,
                depth=depth,
                loss_function="MultiClass",
                l2_leaf_reg=5.0,
                random_seed=42 + k,
                task_type="GPU",
                verbose=0,
            )
            cb.fit(x_tr[tr_m], y_tier[tr_m].astype(int), eval_set=(x_tr[va_eq], y_tier[va_eq].astype(int)), early_stopping_rounds=120)
            oof[va_all] = cb.predict_proba(x_tr[va_all])
            tp += cb.predict_proba(x_te) / 5.0
        _save_base(tgt, name, oof, tp)
        _log_clf(tgt, name, y_tier, eq_m, oof, time.monotonic() - t0)

    # LightGBM MultiClass + ExtraTrees + OrdinalLGBM
    for name, extra_t in [("LightGBM_Multi", False), ("LightGBM_XT_Multi", True)]:
        if _exists(tgt, name):
            continue
        t0 = time.monotonic()
        oof = np.zeros((len(y_tier), 3), dtype=np.float64)
        tp = np.zeros((len(x_te), 3), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            va_eq = va_all & eq_m
            m = lgb.LGBMClassifier(
                n_estimators=2000,
                learning_rate=0.02,
                num_leaves=31 if not extra_t else 63,
                min_child_samples=25,
                subsample=0.8,
                colsample_bytree=0.45,
                extra_trees=extra_t,
                reg_alpha=1.0,
                reg_lambda=5.0,
                n_jobs=16,
                random_state=42 + k,
                verbose=-1,
            )
            m.fit(
                x_tr[tr_m],
                y_tier[tr_m].astype(int),
                eval_set=[(x_tr[va_eq], y_tier[va_eq].astype(int))],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            oof[va_all] = m.predict_proba(x_tr[va_all])
            tp += m.predict_proba(x_te) / 5.0
        _save_base(tgt, name, oof, tp)
        _log_clf(tgt, name, y_tier, eq_m, oof, time.monotonic() - t0)

    # Ordinal LightGBM (cumulative P(y>=1) & P(y>=2))
    if not _exists(tgt, "OrdinalLGBM"):
        t0 = time.monotonic()
        oof = np.zeros((len(y_tier), 3), dtype=np.float64)
        tp = np.zeros((len(x_te), 3), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            va_eq = va_all & eq_m
            p_ge_va, p_ge_te = [], []
            for thr in (1, 2):
                m = lgb.LGBMClassifier(
                    n_estimators=1800,
                    learning_rate=0.02,
                    num_leaves=31,
                    min_child_samples=25,
                    subsample=0.8,
                    colsample_bytree=0.45,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    n_jobs=16,
                    random_state=42 + k + 10 * thr,
                    verbose=-1,
                )
                m.fit(
                    x_tr[tr_m],
                    (y_tier[tr_m] >= thr).astype(int),
                    eval_set=[(x_tr[va_eq], (y_tier[va_eq] >= thr).astype(int))],
                    callbacks=[lgb.early_stopping(100, verbose=False)],
                )
                p_ge_va.append(m.predict_proba(x_tr[va_all])[:, 1])
                p_ge_te.append(m.predict_proba(x_te)[:, 1])
            for arr, dst, div in [(p_ge_va, oof[va_all], 1.0), (p_ge_te, tp, 5.0)]:
                p1, p2 = arr[0], np.minimum(arr[0], arr[1])
                probs = np.column_stack([1.0 - p1, p1 - p2, p2])
                probs = np.clip(probs, 1e-6, 1.0)
                probs /= probs.sum(axis=1, keepdims=True)
                if div == 1.0:
                    oof[va_all] = probs
                else:
                    tp += probs / div
        _save_base(tgt, "OrdinalLGBM", oof, tp)
        _log_clf(tgt, "OrdinalLGBM", y_tier, eq_m, oof, time.monotonic() - t0)

    # XGBoost MultiClass d5 & d7
    for name, depth in [("XGBoost_Multi_d5", 5), ("XGBoost_Multi_d7", 7)]:
        if _exists(tgt, name):
            continue
        t0 = time.monotonic()
        oof = np.zeros((len(y_tier), 3), dtype=np.float64)
        tp = np.zeros((len(x_te), 3), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            va_eq = va_all & eq_m
            m = xgb.XGBClassifier(
                n_estimators=2200,
                learning_rate=0.02,
                max_depth=depth,
                subsample=0.8,
                colsample_bytree=0.45,
                reg_alpha=1.0,
                reg_lambda=5.0,
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                tree_method="hist",
                device="cuda",
                early_stopping_rounds=100,
                random_state=42 + k,
            )
            m.fit(x_tr[tr_m], y_tier[tr_m].astype(int), eval_set=[(x_tr[va_eq], y_tier[va_eq].astype(int))], verbose=False)
            oof[va_all] = m.predict_proba(x_tr[va_all])
            tp += m.predict_proba(x_te) / 5.0
        _save_base(tgt, name, oof, tp)
        _log_clf(tgt, name, y_tier, eq_m, oof, time.monotonic() - t0)


def main() -> None:
    from autogluon.tabular.configs.hyperparameter_configs import hyperparameter_config_dict

    grand_t0 = time.monotonic()
    data = load_aligned_datasets()
    tr, te, fold_id, censor, herg_tier = data["train"], data["test"], data["fold_id"], data["censor"], data["herg_tier"]
    x_tr, x_te, feat_names = load_or_build_feature_matrices(tr, te)
    u_tr, u_te = load_unimol2_docked_matrices(tr, te, x_tr, x_te, feat_names)

    # Augment features with strict 5-fold OOF censoring probabilities from Stage 1A!
    if CENSOR_PROBS_PATH.exists():
        zc = np.load(CENSOR_PROBS_PATH, allow_pickle=True)
        x_tr_aug = np.hstack([x_tr, zc["oof_probs"]]).astype(np.float32)
        x_te_aug = np.hstack([x_te, zc["test_probs"]]).astype(np.float32)
        u_tr_aug = np.hstack([u_tr, zc["oof_probs"]]).astype(np.float32)
        u_te_aug = np.hstack([u_te, zc["test_probs"]]).astype(np.float32)
        print(f"Loaded Stage 1A strict OOF censoring probabilities: +{zc['oof_probs'].shape[1]} features.", flush=True)
    else:
        x_tr_aug, x_te_aug, u_tr_aug, u_te_aug = x_tr, x_te, u_tr, u_te

    # Vacuum-only UniMol2 matrix (for clean docked vs vacuum diversity)
    from unimol2_featurizer import get_unimol2_cache

    u_cache = get_unimol2_cache()
    r2d_idx = [i for i, c in enumerate(feat_names) if c.startswith(("r2d_", "sand_sim_", "dclip_sim_")) and "_pca_" not in c]
    uv_tr = np.hstack([u_cache.embeddings(tr[SMILES_COL].astype(str).tolist(), mode="both"), x_tr[:, r2d_idx]]).astype(np.float32)
    uv_te = np.hstack([u_cache.embeddings(te[SMILES_COL].astype(str).tolist(), mode="both"), x_te[:, r2d_idx]]).astype(np.float32)

    # Morgan + MACCS binary fingerprint block for Tanimoto kernels
    fp_idx = [i for i, c in enumerate(feat_names) if c.startswith(("maccs_", "morgan_bin_"))]
    fp_tr, fp_te = x_tr[:, fp_idx].astype(np.float32), x_te[:, fp_idx].astype(np.float32)

    # ── A. Multi-Task 3D UniMol2 & CheMeleon (shared across all 5 regression targets!) ──
    print("\n=== Stage 2A: Joint 5-Endpoint Multi-Task Models (UniMol2Docked + CheMeleon) ===", flush=True)
    if not all(_exists(c, "UniMol2Dock_MultiTask") for c in ALL_REG_TARGETS):
        t0 = time.monotonic()
        oofs, tests = train_resmlp_multitask(u_tr_aug, u_te_aug, censor, fold_id)
        dt = time.monotonic() - t0
        for c in ALL_REG_TARGETS:
            _save_base(c, "UniMol2Dock_MultiTask", oofs[c], tests[c])
            _log_reg(c, "UniMol2Dock_MultiTask", censor[c]["y"], censor[c]["eq"], oofs[c], dt / 5.0)

    smis_tr = tr[SMILES_COL].astype(str).tolist()
    smis_te = te[SMILES_COL].astype(str).tolist()
    if not all(_exists(c, "CheMeleon_MultiTask") for c in ALL_REG_TARGETS):
        t0 = time.monotonic()
        oofs, tests = train_chemeleon_multitask(smis_tr, smis_te, censor, fold_id)
        dt = time.monotonic() - t0
        for c in ALL_REG_TARGETS:
            _save_base(c, "CheMeleon_MultiTask", oofs[c], tests[c])
            _log_reg(c, "CheMeleon_MultiTask", censor[c]["y"], censor[c]["eq"], oofs[c], dt / 5.0)

    # ── B. Per-Target Diverse Base Zoo (All 5 Regression Targets) ────────────
    tabfm_gpu = hyperparameter_config_dict["zeroshot_2025_12_18_gpu"]
    comm_2026 = hyperparameter_config_dict["commercial_2026_08_05"]
    realmlp_r9 = dict(comm_2026["REALMLP"][0])
    realmlp_r9.pop("ag.min_rows", None)

    tfm_specs: list[tuple[str, str, dict]] = [
        ("TabPFN3_Full", "TABPFN-3", {}),
        ("TabPFN26_Full", "TABPFN-2.6", {}),
        ("TabPFN25_Full", "REALTABPFN-V2.5", {}),
        ("TabICLv2_Full", "TABICL", {"batch_size": 1, "ag.max_gpu_memory_usage_ratio": 20.0}),
        ("TabDPT_Turbo", "TABDPT-TURBO", {}),
        ("TabDPT_r20", "TABDPT", dict(tabfm_gpu["TABDPT"][1])),
        ("TabM_r99", "TABM", dict(tabfm_gpu["TABM"][0])),
        ("TabM_r184", "TABM", dict(tabfm_gpu["TABM"][3])),
        ("TabM_r124", "TABM", dict(tabfm_gpu["TABM"][1])),
        ("RealMLP_r9", "REALMLP", realmlp_r9),
        ("RealMLP_default", "REALMLP", {}),
    ]

    for tgt in ALL_REG_TARGETS:
        print(f"\n=== Stage 2B: Base Zoo for {tgt} ===", flush=True)
        cd = censor[tgt]
        y_all, eq_m = cd["y"], cd["eq"]

        # 1. ResMLP variants (Docked L1, Docked Wide Huber, Vacuum L1)
        for name, xtr_m, xte_m, hdim, drop, ltype in [
            ("UniMol2DockMLP_L1", u_tr_aug, u_te_aug, 512, 0.40, "l1"),
            ("UniMol2DockMLP_WideHuber", u_tr_aug, u_te_aug, 768, 0.45, "huber"),
            ("UniMol2VacMLP_L1", uv_tr, uv_te, 512, 0.35, "l1"),
        ]:
            if not _exists(tgt, name):
                t0 = time.monotonic()
                oof, tp = train_resmlp_reg(xtr_m, xte_m, y_all, eq_m, fold_id, hidden_dim=hdim, dropout=drop, loss_type=ltype)
                _save_base(tgt, name, oof, tp)
                _log_reg(tgt, name, y_all, eq_m, oof, time.monotonic() - t0)

        # 2. GBDT suite (CatBoost L1/RMSE, LightGBM L1/XT/Huber, XGBoost L1/Huber)
        train_gbdt_suite_reg(x_tr_aug, x_te_aug, y_all, eq_m, fold_id, tgt)

        # 3. Kernel & Linear models (Tanimoto SVR/KRR, RBF SVR, Huber Linear)
        if not (_exists(tgt, "Tanimoto_SVR") and _exists(tgt, "Tanimoto_KRR")):
            t0 = time.monotonic()
            res = train_tanimoto_models(fp_tr, fp_te, y_all, eq_m, fold_id, is_clf=False)
            for name, (oof, tp) in res.items():
                _save_base(tgt, name, oof, tp)
                _log_reg(tgt, name, y_all, eq_m, oof, time.monotonic() - t0)

        if not (_exists(tgt, "RBF_SVR_Full") and _exists(tgt, "Huber_Linear")):
            t0 = time.monotonic()
            res = train_rbf_svr_and_huber(x_tr_aug, x_te_aug, y_all, eq_m, fold_id)
            for name, (oof, tp) in res.items():
                _save_base(tgt, name, oof, tp)
                _log_reg(tgt, name, y_all, eq_m, oof, time.monotonic() - t0)

        # 4. Tabular Foundation Models (11 TFMs / TabArena NNs on GPU!)
        for name, mkey, cfg in tfm_specs:
            if _exists(tgt, name):
                continue
            t0 = time.monotonic()
            try:
                oof, tp = _fit_predict_tfm_via_ag(mkey, cfg, x_tr_aug, x_te_aug, y_all, eq_m, fold_id, "regression")
                _save_base(tgt, name, oof, tp)
                _log_reg(tgt, name, y_all, eq_m, oof, time.monotonic() - t0)
            except (RuntimeError, ValueError, MemoryError) as e:
                print(f"  [SKIP {tgt} | {name}] {type(e).__name__}: {str(e)[:140]}", flush=True)

    # ── C. Track 2 (hERG_Tier 3-Class Smooth Log-Loss Base Zoo) ──────────────
    print("\n=== Stage 2C: Base Zoo for hERG_Tier (Smooth Log-Loss 3-Class) ===", flush=True)
    ht_eq = np.isfinite(herg_tier)
    # 1. ResMLP Docked + Vacuum classifiers
    for name, xtr_m, xte_m in [("UniMol2DockMLP_Clf", u_tr_aug, u_te_aug), ("UniMol2VacMLP_Clf", uv_tr, uv_te)]:
        if not _exists("hERG_Tier", name):
            t0 = time.monotonic()
            oof, tp = train_resmlp_clf(xtr_m, xte_m, herg_tier, ht_eq, fold_id)
            _save_base("hERG_Tier", name, oof, tp)
            _log_clf("hERG_Tier", name, herg_tier, ht_eq, oof, time.monotonic() - t0)

    # 2. CheMeleon 3-class classifier
    if not _exists("hERG_Tier", "CheMeleon_Clf"):
        t0 = time.monotonic()
        oof, tp = train_chemeleon_clf(smis_tr, smis_te, herg_tier, ht_eq, fold_id)
        _save_base("hERG_Tier", "CheMeleon_Clf", oof, tp)
        _log_clf("hERG_Tier", "CheMeleon_Clf", herg_tier, ht_eq, oof, time.monotonic() - t0)

    # 3. GBDT & Ordinal classifiers
    train_gbdt_suite_clf(x_tr_aug, x_te_aug, herg_tier, ht_eq, fold_id)

    # 4. Tanimoto SVC
    if not _exists("hERG_Tier", "Tanimoto_SVC"):
        t0 = time.monotonic()
        res = train_tanimoto_models(fp_tr, fp_te, herg_tier, ht_eq, fold_id, is_clf=True)
        for name, (oof, tp) in res.items():
            _save_base("hERG_Tier", name, oof, tp)
            _log_clf("hERG_Tier", name, herg_tier, ht_eq, oof, time.monotonic() - t0)

    # 5. All 11 TFMs / TabArena NNs for hERG_Tier (augmented with strict OOF hERG_Inhibition from UniMol2Dock + CheMeleon!)
    herg_inh_oofs, herg_inh_tes = [], []
    for ref_m in ("UniMol2DockMLP_L1", "UniMol2Dock_MultiTask", "CheMeleon_MultiTask", "TabPFN3_Full", "RealMLP_r9"):
        fp = BASE_PREDS_DIR / f"hERG_Inhibition__{ref_m}.npz"
        if fp.exists():
            z = np.load(fp)
            herg_inh_oofs.append(z["oof"])
            herg_inh_tes.append(z["test"])
    x_tr_ht = np.column_stack([x_tr_aug, *herg_inh_oofs]).astype(np.float32) if herg_inh_oofs else x_tr_aug
    x_te_ht = np.column_stack([x_te_aug, *herg_inh_tes]).astype(np.float32) if herg_inh_tes else x_te_aug
    print(f"  hERG_Tier TFM features: {x_tr_ht.shape[1]} (includes +{len(herg_inh_oofs)} strict OOF hERG_Inhibition preds)", flush=True)

    for name, mkey, cfg in tfm_specs:
        if _exists("hERG_Tier", name):
            continue
        t0 = time.monotonic()
        try:
            oof, tp = _fit_predict_tfm_via_ag(mkey, cfg, x_tr_ht, x_te_ht, herg_tier, ht_eq, fold_id, "multiclass")
            _save_base("hERG_Tier", name, oof, tp)
            _log_clf("hERG_Tier", name, herg_tier, ht_eq, oof, time.monotonic() - t0)
        except (RuntimeError, ValueError, MemoryError) as e:
            print(f"  [SKIP hERG_Tier | {name}] {type(e).__name__}: {str(e)[:140]}", flush=True)

    print(f"\nStage 2 full base zoo complete in {(time.monotonic() - grand_t0) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
