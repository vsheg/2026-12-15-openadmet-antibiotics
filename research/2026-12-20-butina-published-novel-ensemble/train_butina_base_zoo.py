"""Train full 10-family diverse base model zoo on Taylor-Butina (Tc >= 0.35) cluster-disjoint novel-val folds."""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("HOME", "/tmp")

ROOT = Path(__file__).resolve().parents[2]
_THIS_DIR = Path(__file__).resolve().parent
_PREV_DIR = ROOT / "research" / "2026-12-19-positive-linear-ensemble-censoring"
for _p in (str(ROOT), str(_PREV_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
    ASSAY_BOUNDS,
    CENSORED_TARGETS,
    compute_rae,
    load_aligned_datasets,
    load_or_build_feature_matrices,
    load_unimol2_docked_matrices,
    nested_l1_spline_calibrate,
)
from scipy.special import logit, ndtr
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import log_loss, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC, SVR
from train_base_zoo_round2 import (
    _build_mpnn_aux,
    _c2_multitask_loss,
    _ResMLP,
)

from src.config import SMILES_COL

warnings.filterwarnings("ignore")

SPLIT_JSON = ROOT / "data" / "processed" / "butina_tc35_novel_5fold_splits.json"
PREDS_DIR = _THIS_DIR / "preds" / "base"
PREDS_DIR.mkdir(parents=True, exist_ok=True)
CENSOR_PROBS_PATH = _THIS_DIR / "preds" / "butina_censor_probs.npz"


def _save_base(target: str, model_name: str, oof: np.ndarray, test_pred: np.ndarray) -> None:
    np.savez_compressed(
        PREDS_DIR / f"{target}__{model_name}.npz",
        oof=oof.astype(np.float32),
        test=test_pred.astype(np.float32),
    )


def _exists(target: str, model_name: str) -> bool:
    return (PREDS_DIR / f"{target}__{model_name}.npz").exists()


def _log_reg(target: str, model_name: str, y: np.ndarray, eval_m: np.ndarray, oof: np.ndarray, dt: float) -> float:
    rae = compute_rae(y[eval_m], oof[eval_m])
    print(f"  [BUTINA {target:19s} | {model_name:28s}] Novel-OOF RAE={rae:.4f} ({dt:.1f}s)", flush=True)
    return rae


def _log_clf(target: str, model_name: str, y_tier: np.ndarray, eval_m: np.ndarray, probs: np.ndarray, dt: float) -> float:
    yt = y_tier[eval_m].astype(int)
    p = np.clip(probs[eval_m], 1e-7, 1.0 - 1e-7)
    p = p / p.sum(axis=1, keepdims=True)
    ll = log_loss(yt, p, labels=[0, 1, 2])
    mcc = matthews_corrcoef(yt, np.argmax(p, axis=1))
    print(f"  [BUTINA {target:19s} | {model_name:28s}] Novel-OOF MCC={mcc:.4f} | LL={ll:.4f} ({dt:.1f}s)", flush=True)
    return mcc


def load_butina_splits() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (fold_id [-1 for lit, 0..4 for novel], cluster_id, lit_mask, novel_mask)."""
    sp = json.loads(SPLIT_JSON.read_text())
    fold_id = np.array(sp["fold_id"], dtype=int)
    cluster_id = np.array(sp["cluster_id"], dtype=int)
    lit_mask = fold_id == -1
    novel_mask = fold_id >= 0
    return fold_id, cluster_id, lit_mask, novel_mask


def _assign_cluster_subfolds(cluster_id: np.ndarray, mask: np.ndarray, n_sub: int = 5) -> np.ndarray:
    """Deterministic cluster-disjoint 5-fold split over a subset of rows (used for honest lit-row aux features)."""
    sub = np.full(len(cluster_id), -1, dtype=int)
    uniq = sorted({int(c) for c in cluster_id[mask]})
    # Sort clusters largest first
    sizes = {c: int(np.sum(mask & (cluster_id == c))) for c in uniq}
    loads = np.zeros(n_sub, dtype=int)
    for c in sorted(uniq, key=lambda x: sizes[x], reverse=True):
        f = int(np.argmin(loads))
        sub[mask & (cluster_id == c)] = f
        loads[f] += sizes[c]
    return sub


# ── Stage A: Leak-Free Butina Censoring Probability Features (+14 cols) ──────


def compute_butina_censor_probs(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    censor: dict,
    fold_id: np.ndarray,
    cluster_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit strict cluster-disjoint binary LightGBM censoring classifiers (honest OOF for both lit & novel rows)."""
    if CENSOR_PROBS_PATH.exists():
        z = np.load(CENSOR_PROBS_PATH)
        return z["oof_probs"].astype(np.float32), z["test_probs"].astype(np.float32)

    print("\n=== Stage A: Butina Cluster-Disjoint Censoring Probability Classifiers ===", flush=True)
    lit_mask = fold_id == -1
    novel_mask = fold_id >= 0
    lit_sub = _assign_cluster_subfolds(cluster_id, lit_mask, n_sub=5)

    oof_cols, te_cols = [], []
    for tgt in CENSORED_TARGETS:
        cd = censor[tgt]
        any_m = cd["any"]
        for side_name, side_m in [("lt", cd["lt"]), ("gt", cd["gt"])]:
            if int(side_m.sum()) < 25:
                continue
            y_bin = side_m.astype(int)
            p_oof = np.zeros(len(x_tr), dtype=np.float64)
            p_te = np.zeros(len(x_te), dtype=np.float64)

            # 1. Outer 5 novel Butina folds (strictly fold_id != k)
            for k in range(5):
                tr_m = (fold_id != k) & any_m
                va_all = fold_id == k
                m = lgb.LGBMClassifier(
                    n_estimators=450, learning_rate=0.03, num_leaves=31, min_child_samples=25,
                    subsample=0.8, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=5.0,
                    n_jobs=16, random_state=42 + k, verbose=-1,
                )
                m.fit(x_tr[tr_m], y_bin[tr_m])
                p_oof[va_all] = m.predict_proba(x_tr[va_all])[:, 1]
                p_te += m.predict_proba(x_te)[:, 1] / 5.0

            # 2. Honest out-of-cluster predictions for literature-known rows (trained on other lit clusters only!)
            for j in range(5):
                tr_lit = lit_mask & (lit_sub != j) & any_m
                va_lit = lit_mask & (lit_sub == j)
                if int(y_bin[tr_lit].sum()) < 5 or int((1 - y_bin[tr_lit]).sum()) < 5:
                    p_oof[va_lit] = float(y_bin[lit_mask & any_m].mean())
                    continue
                m = lgb.LGBMClassifier(
                    n_estimators=350, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                    subsample=0.8, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=5.0,
                    n_jobs=16, random_state=142 + j, verbose=-1,
                )
                m.fit(x_tr[tr_lit], y_bin[tr_lit])
                p_oof[va_lit] = m.predict_proba(x_tr[va_lit])[:, 1]

            eval_nov = novel_mask & any_m
            auc = roc_auc_score(y_bin[eval_nov], p_oof[eval_nov]) if len(np.unique(y_bin[eval_nov])) == 2 else float("nan")
            print(f"  [CensorProb {tgt:19s} {side_name}] Novel-OOF AUROC={auc:.4f} (n_pos_nov={int(y_bin[eval_nov].sum())})", flush=True)
            p_clip = np.clip(p_oof, 1e-4, 1.0 - 1e-4)
            t_clip = np.clip(p_te, 1e-4, 1.0 - 1e-4)
            oof_cols.extend([p_clip, logit(p_clip)])
            te_cols.extend([t_clip, logit(t_clip)])

    oof_mat = np.column_stack(oof_cols).astype(np.float32)
    te_mat = np.column_stack(te_cols).astype(np.float32)
    CENSOR_PROBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CENSOR_PROBS_PATH, oof_probs=oof_mat, test_probs=te_mat)
    return oof_mat, te_mat


# ── Stage B: Multi-Task + Single-Task Neural Models (Butina Folds) ───────────


def train_resmlp_multitask_butina(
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
    """5-seed Joint 5-Endpoint Multi-Task ResMLP on Butina folds (censor_w=0.0 for uncensored, 0.25 for C2)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_list = ALL_REG_TARGETS
    n_t = len(t_list)
    y_mat = np.column_stack([censor[c]["y"] for c in t_list]).astype(np.float32)
    eq_mat = np.column_stack([censor[c]["eq"] for c in t_list]).astype(np.float32)
    lt_mat = np.column_stack([censor[c]["lt"] for c in t_list]).astype(np.float32)
    gt_mat = np.column_stack([censor[c]["gt"] for c in t_list]).astype(np.float32)
    any_obs = (eq_mat + (lt_mat + gt_mat if censor_w > 0 else 0.0)) > 0

    oofs = {c: np.full(len(x_tr), np.nan, dtype=np.float64) for c in t_list}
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
        lt_tr_t = torch.from_numpy(lt_mat[tr_all]).to(device)
        gt_tr_t = torch.from_numpy(gt_mat[tr_all]).to(device)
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
            best_va_p = np.zeros((int(va_all.sum()), n_t), dtype=np.float64)
            best_te_p = np.zeros((len(x_te), n_t), dtype=np.float64)

            for _ep in range(epochs):
                model.train()
                perm = torch.randperm(len(xtr_t), device=device)
                for st in range(0, len(xtr_t), 128):
                    idx = perm[st : st + 128]
                    opt.zero_grad(set_to_none=True)
                    loss = _c2_multitask_loss(
                        model(xtr_t[idx]), ytr_t[idx], eq_tr_t[idx], lt_tr_t[idx], gt_tr_t[idx], censor_w=censor_w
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
                            best_va_p[:, j] = vp[:, j] * stds[j] + meds[j]
                            improved.append(j)
                    if improved:
                        tp = model(xte_t).cpu().numpy()
                        for j in improved:
                            best_te_p[:, j] = tp[:, j] * stds[j] + meds[j]

            f_va += best_va_p / len(seeds)
            f_te += best_te_p / len(seeds)

        for j, c in enumerate(t_list):
            oofs[c][va_all] = f_va[:, j]
            tests[c] += f_te[:, j] / 5.0
    return oofs, tests


def train_resmlp_single_butina(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    cd: dict,
    fold_id: np.ndarray,
    hidden_dim: int = 512,
    dropout: float = 0.40,
    loss_type: str = "l1",
    censor_w: float = 0.0,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-task ResMLP (L1, Huber, or C2_Bounded_MAE_w025) on Butina folds."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_all, eq_m, lt_m, gt_m = cd["y"], cd["eq"], cd["lt"], cd["gt"]
    obs_m = (eq_m | lt_m | gt_m) if censor_w > 0 else eq_m

    oof = np.full(len(x_tr), np.nan, dtype=np.float64)
    test_p = np.zeros(len(x_te), dtype=np.float64)

    for k in range(5):
        va_all = fold_id == k
        tr_m = (fold_id != k) & obs_m
        tr_eq = (fold_id != k) & eq_m

        sc = RobustScaler()
        xtr = np.clip(sc.fit_transform(x_tr[tr_m]), -10.0, 10.0).astype(np.float32)
        xva = np.clip(sc.transform(x_tr[va_all]), -10.0, 10.0).astype(np.float32)
        xte = np.clip(sc.transform(x_te), -10.0, 10.0).astype(np.float32)

        med = float(np.median(y_all[tr_eq]))
        std = max(float(np.std(y_all[tr_eq])), 1e-4)
        ytr_n = ((y_all[tr_m] - med) / std).astype(np.float32)
        yva_n = np.nan_to_num((y_all[va_all] - med) / std, nan=0.0).astype(np.float32)
        va_eq_loc = eq_m[va_all]

        xtr_t = torch.from_numpy(xtr).to(device)
        ytr_t = torch.from_numpy(ytr_n).to(device)
        eq_t = torch.from_numpy(eq_m[tr_m].astype(np.float32)).to(device)
        lt_t = torch.from_numpy(lt_m[tr_m].astype(np.float32)).to(device)
        gt_t = torch.from_numpy(gt_m[tr_m].astype(np.float32)).to(device)
        xva_t = torch.from_numpy(xva).to(device)
        xte_t = torch.from_numpy(xte).to(device)

        f_va = np.zeros(int(va_all.sum()), dtype=np.float64)
        f_te = np.zeros(len(x_te), dtype=np.float64)
        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            model = _ResMLP(xtr.shape[1], 1, hidden_dim=hidden_dim, depth=3, dropout=dropout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best_v, best_st = float("inf"), None
            for _ep in range(epochs):
                model.train()
                perm = torch.randperm(len(xtr_t), device=device)
                for st in range(0, len(xtr_t), 128):
                    idx = perm[st : st + 128]
                    opt.zero_grad(set_to_none=True)
                    pr = model(xtr_t[idx]).squeeze(-1)
                    if censor_w > 0:
                        loss = _c2_multitask_loss(
                            pr.unsqueeze(-1), ytr_t[idx].unsqueeze(-1),
                            eq_t[idx].unsqueeze(-1), lt_t[idx].unsqueeze(-1), gt_t[idx].unsqueeze(-1),
                            censor_w=censor_w,
                        )
                    elif loss_type == "huber":
                        loss = F.huber_loss(pr, ytr_t[idx], delta=1.0)
                    else:
                        loss = F.l1_loss(pr, ytr_t[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    vp = model(xva_t).squeeze(-1).cpu().numpy()
                    vm = float(np.mean(np.abs(vp[va_eq_loc] - yva_n[va_eq_loc])))
                    if vm < best_v:
                        best_v = vm
                        best_st = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
            assert best_st is not None
            model.load_state_dict(best_st)
            model.eval()
            with torch.no_grad():
                f_va += (model(xva_t).squeeze(-1).cpu().numpy() * std + med) / len(seeds)
                f_te += (model(xte_t).squeeze(-1).cpu().numpy() * std + med) / len(seeds)
        oof[va_all] = f_va
        test_p += f_te / 5.0
    return oof, test_p


def train_gnn_multitask_butina(
    smiles_tr: list[str],
    smiles_te: list[str],
    xd_tr: np.ndarray | None,
    xd_te: np.ndarray | None,
    censor: dict,
    fold_id: np.ndarray,
    use_chemeleon: bool = True,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 26,
    censor_w: float = 0.25,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """3-seed Joint 5-Endpoint CheMeleon or Scratch D-MPNN (+ optional X_d) + C2_Bounded_MAE_w025 on Butina folds."""
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp_ckpt = torch.load(Path("models/foundation/.chemprop/chemeleon_mp.pt"), map_location="cpu", weights_only=True) if use_chemeleon else None

    t_list = ALL_REG_TARGETS
    n_t = len(t_list)
    y_mat = np.column_stack([censor[c]["y"] for c in t_list]).astype(np.float32)
    eq_mat = np.column_stack([censor[c]["eq"] for c in t_list]).astype(np.float32)
    lt_mat = np.column_stack([censor[c]["lt"] for c in t_list]).astype(np.float32)
    gt_mat = np.column_stack([censor[c]["gt"] for c in t_list]).astype(np.float32)
    any_obs = (eq_mat + lt_mat + gt_mat) > 0

    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mols_tr = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_tr]
    mols_te = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_te]
    xd_dim = 0 if xd_tr is None else xd_tr.shape[1]

    oofs = {c: np.full(len(smiles_tr), np.nan, dtype=np.float64) for c in t_list}
    tests = {c: np.zeros(len(smiles_te), dtype=np.float64) for c in t_list}

    for k in range(5):
        va_idx = np.where(fold_id == k)[0]
        tr_idx = np.where((fold_id != k) & any_obs.any(axis=1))[0]

        if xd_tr is not None and xd_te is not None:
            sc = RobustScaler()
            xd_tr_s = np.clip(sc.fit_transform(xd_tr[tr_idx]), -8.0, 8.0).astype(np.float32)
            xd_va_s = np.clip(sc.transform(xd_tr[va_idx]), -8.0, 8.0).astype(np.float32)
            xd_te_s = np.clip(sc.transform(xd_te), -8.0, 8.0).astype(np.float32)
        else:
            xd_tr_s = xd_va_s = xd_te_s = None

        meds = np.zeros(n_t, dtype=np.float32)
        stds = np.ones(n_t, dtype=np.float32)
        for j in range(n_t):
            vals = y_mat[tr_idx[eq_mat[tr_idx, j] > 0], j]
            meds[j] = float(np.median(vals))
            stds[j] = max(float(np.std(vals)), 1e-4)

        ytr_n = np.nan_to_num((y_mat[tr_idx] - meds) / stds, nan=0.0).astype(np.float32)
        yva_n = np.nan_to_num((y_mat[va_idx] - meds) / stds, nan=0.0).astype(np.float32)
        eq_va = eq_mat[va_idx] > 0

        tr_dps = [
            cp_data.MoleculeDatapoint(
                mol=mols_tr[i].mol,
                y=np.concatenate([ytr_n[pos], eq_mat[i], lt_mat[i], gt_mat[i]]).astype(np.float32),
                x_d=None if xd_tr_s is None else xd_tr_s[pos],
            )
            for pos, i in enumerate(tr_idx)
        ]
        va_dps = [cp_data.MoleculeDatapoint(mol=mols_tr[i].mol, x_d=None if xd_va_s is None else xd_va_s[pos]) for pos, i in enumerate(va_idx)]
        te_dps = [cp_data.MoleculeDatapoint(mol=mols_te[pos].mol, x_d=None if xd_te_s is None else xd_te_s[pos]) for pos in range(len(mols_te))]

        dl_tr = cp_data.build_dataloader(cp_data.MoleculeDataset(tr_dps, featurizer), batch_size=64, shuffle=True, num_workers=0)
        dl_va = cp_data.build_dataloader(cp_data.MoleculeDataset(va_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)
        dl_te = cp_data.build_dataloader(cp_data.MoleculeDataset(te_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)

        f_va = np.zeros((len(va_idx), n_t), dtype=np.float64)
        f_te = np.zeros((len(smiles_te), n_t), dtype=np.float64)

        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            mpnn = _build_mpnn_aux(xd_dim, n_t, mp_ckpt, is_clf=False).to(device)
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
                    X_d_dev = None if X_d is None else X_d.to(device)
                    targets = targets.to(device)
                    opt.zero_grad(set_to_none=True)
                    preds = mpnn(bmg, None, X_d_dev)
                    loss = _c2_multitask_loss(
                        preds, targets[:, :n_t], targets[:, n_t : 2 * n_t],
                        targets[:, 2 * n_t : 3 * n_t], targets[:, 3 * n_t : 4 * n_t], censor_w=censor_w,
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
                        vp_list.append(mpnn(bmg, None, None if X_d is None else X_d.to(device)).cpu().numpy())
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
                            tp_list.append(mpnn(bmg, None, None if X_d is None else X_d.to(device)).cpu().numpy())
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


def train_chemeleon_single_butina(
    smiles_tr: list[str],
    smiles_te: list[str],
    xd_tr: np.ndarray | None,
    xd_te: np.ndarray | None,
    cd: dict,
    fold_id: np.ndarray,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 24,
    censor_w: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """3-seed Single-Task CheMeleon (+ optional X_d) + C2_Bounded_MAE_w025 on Butina folds."""
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp_ckpt = torch.load(Path("models/foundation/.chemprop/chemeleon_mp.pt"), map_location="cpu", weights_only=True)
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mols_tr = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_tr]
    mols_te = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_te]

    y_all, eq_m, lt_m, gt_m = cd["y"], cd["eq"], cd["lt"], cd["gt"]
    any_obs = eq_m | lt_m | gt_m
    xd_dim = 0 if xd_tr is None else xd_tr.shape[1]

    oof = np.full(len(smiles_tr), np.nan, dtype=np.float64)
    test_p = np.zeros(len(smiles_te), dtype=np.float64)

    for k in range(5):
        va_idx = np.where(fold_id == k)[0]
        tr_idx = np.where((fold_id != k) & any_obs)[0]
        tr_eq = np.where((fold_id != k) & eq_m)[0]

        if xd_tr is not None and xd_te is not None:
            sc = RobustScaler()
            xd_tr_s = np.clip(sc.fit_transform(xd_tr[tr_idx]), -8.0, 8.0).astype(np.float32)
            xd_va_s = np.clip(sc.transform(xd_tr[va_idx]), -8.0, 8.0).astype(np.float32)
            xd_te_s = np.clip(sc.transform(xd_te), -8.0, 8.0).astype(np.float32)
        else:
            xd_tr_s = xd_va_s = xd_te_s = None

        med = float(np.median(y_all[tr_eq]))
        std = max(float(np.std(y_all[tr_eq])), 1e-4)
        ytr_n = ((y_all[tr_idx] - med) / std).astype(np.float32)
        yva_n = np.nan_to_num((y_all[va_idx] - med) / std, nan=0.0).astype(np.float32)
        va_eq_loc = eq_m[va_idx]

        tr_dps = [
            cp_data.MoleculeDatapoint(
                mol=mols_tr[i].mol,
                y=np.array([ytr_n[pos], float(eq_m[i]), float(lt_m[i]), float(gt_m[i])], dtype=np.float32),
                x_d=None if xd_tr_s is None else xd_tr_s[pos],
            )
            for pos, i in enumerate(tr_idx)
        ]
        va_dps = [cp_data.MoleculeDatapoint(mol=mols_tr[i].mol, x_d=None if xd_va_s is None else xd_va_s[pos]) for pos, i in enumerate(va_idx)]
        te_dps = [cp_data.MoleculeDatapoint(mol=mols_te[pos].mol, x_d=None if xd_te_s is None else xd_te_s[pos]) for pos in range(len(mols_te))]

        dl_tr = cp_data.build_dataloader(cp_data.MoleculeDataset(tr_dps, featurizer), batch_size=64, shuffle=True, num_workers=0)
        dl_va = cp_data.build_dataloader(cp_data.MoleculeDataset(va_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)
        dl_te = cp_data.build_dataloader(cp_data.MoleculeDataset(te_dps, featurizer), batch_size=256, shuffle=False, num_workers=0)

        f_va = np.zeros(len(va_idx), dtype=np.float64)
        f_te = np.zeros(len(smiles_te), dtype=np.float64)

        for sd in seeds:
            torch.manual_seed(sd + 100 * k)
            mpnn = _build_mpnn_aux(xd_dim, 1, mp_ckpt, is_clf=False).to(device)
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
                    targets = targets.to(device)
                    opt.zero_grad(set_to_none=True)
                    pr = mpnn(bmg, None, None if X_d is None else X_d.to(device))
                    loss = _c2_multitask_loss(pr, targets[:, 0:1], targets[:, 1:2], targets[:, 2:3], targets[:, 3:4], censor_w=censor_w)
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
                        vp_list.append(mpnn(bmg, None, None if X_d is None else X_d.to(device)).squeeze(-1).cpu().numpy())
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
                    vp_list.append(mpnn(bmg, None, None if X_d is None else X_d.to(device)).squeeze(-1).cpu().numpy())
                for batch in dl_te:
                    bmg, _, X_d, *_ = batch
                    bmg.to(device)
                    tp_list.append(mpnn(bmg, None, None if X_d is None else X_d.to(device)).squeeze(-1).cpu().numpy())
            f_va += (np.concatenate(vp_list) * std + med) / len(seeds)
            f_te += (np.concatenate(tp_list) * std + med) / len(seeds)
            del mpnn
            torch.cuda.empty_cache()

        oof[va_idx] = f_va
        test_p += f_te / 5.0
    return oof, test_p


# ── Helpers: Inside-Fold Top-K, Offline AG TFM Runner, Tanimoto Kernel ───────


def _select_top_k_butina(
    x_tr: np.ndarray, y_all: np.ndarray, eq_m: np.ndarray, fold_id: np.ndarray, k_feat: int = 300, is_clf: bool = False
) -> list[np.ndarray]:
    fold_cols: list[np.ndarray] = []
    for k in range(5):
        tr_m = (fold_id != k) & eq_m
        if is_clf:
            m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.5, n_jobs=16, random_state=42 + k, verbose=-1)
            m.fit(x_tr[tr_m], y_all[tr_m].astype(int))
        else:
            m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.5, objective="regression_l1", n_jobs=16, random_state=42 + k, verbose=-1)
            m.fit(x_tr[tr_m], y_all[tr_m])
        imp = m.booster_.feature_importance(importance_type="gain")
        fold_cols.append(np.sort(np.argsort(-imp)[: min(k_feat, x_tr.shape[1])]))
    return fold_cols


def run_ag_butina_cv(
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
    from autogluon.tabular import TabularPredictor

    is_clf = problem_type == "multiclass"
    oof = np.full((len(y_all), 3) if is_clf else len(y_all), np.nan, dtype=np.float64)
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

        tmp = Path(tempfile.mkdtemp(prefix=f"ag_but_{ag_key.lower()}_f{k}_", dir="/tmp"))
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


def _tanimoto_gram(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_b = (a > 0).astype(np.float32)
    b_b = (b > 0).astype(np.float32)
    inter = a_b @ b_b.T
    denom = a_b.sum(axis=1, keepdims=True) + b_b.sum(axis=1, keepdims=True).T - inter
    return np.where(denom > 0, inter / np.maximum(denom, 1e-8), 0.0).astype(np.float64)


def _make_tobit_obj(sigma: float, eq_k: np.ndarray, lt_k: np.ndarray, gt_k: np.ndarray):
    def _tobit_obj(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = (y_true - y_pred) / sigma
        g = np.zeros_like(y_pred)
        h = np.ones_like(y_pred) * (1.0 / (sigma * sigma))
        g[eq_k] = (y_pred[eq_k] - y_true[eq_k]) / (sigma * sigma)
        if lt_k.any():
            zl = np.clip(z[lt_k], -8.0, 8.0)
            pdf = np.exp(-0.5 * zl * zl) / np.sqrt(2.0 * np.pi)
            cdf = np.maximum(ndtr(zl), 1e-7)
            lam = pdf / cdf
            g[lt_k] = lam / sigma
            h[lt_k] = np.clip(lam * (lam + zl) / (sigma * sigma), 1e-4, 5.0 / (sigma * sigma))
        if gt_k.any():
            zg = np.clip(-z[gt_k], -8.0, 8.0)
            pdf = np.exp(-0.5 * zg * zg) / np.sqrt(2.0 * np.pi)
            cdf = np.maximum(ndtr(zg), 1e-7)
            lam = pdf / cdf
            g[gt_k] = -lam / sigma
            h[gt_k] = np.clip(lam * (lam + zg) / (sigma * sigma), 1e-4, 5.0 / (sigma * sigma))
        return g, h

    return _tobit_obj


def train_lgbm_c5_tobit_butina(
    x_tr: np.ndarray, x_te: np.ndarray, cd: dict, fold_id: np.ndarray, tgt: str
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian Tobit LightGBM + nested-Butina-fold monotone L1 spline calibration (strong on HLM)."""
    y_all, eq_m, lt_m, gt_m, any_m = cd["y"], cd["eq"], cd["lt"], cd["gt"], cd["any"]
    oof_raw = np.full(len(x_tr), np.nan, dtype=np.float64)
    te_raw = np.zeros(len(x_te), dtype=np.float64)
    for k in range(5):
        va_all = fold_id == k
        tr_m = (fold_id != k) & any_m
        tr_eq = (fold_id != k) & eq_m
        sigma = max(float(np.std(y_all[tr_eq])) * 0.55, 0.15)
        y_tr_k = y_all[tr_m]
        eq_k, lt_k, gt_k = eq_m[tr_m], lt_m[tr_m], gt_m[tr_m]

        m = lgb.LGBMRegressor(
            n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=25,
            subsample=0.8, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=8.0,
            objective=_make_tobit_obj(sigma, eq_k, lt_k, gt_k), n_jobs=16, random_state=42 + k, verbose=-1,
        )
        m.fit(x_tr[tr_m], y_tr_k)
        oof_raw[va_all] = m.predict(x_tr[va_all])
        te_raw += m.predict(x_te) / 5.0

    # Nested Butina-fold monotone L1 spline calibration strictly on novel validation folds!
    nov_idx = np.where(fold_id >= 0)[0]
    oof_cal = np.full(len(x_tr), np.nan, dtype=np.float64)
    lo, hi = ASSAY_BOUNDS[tgt]
    oc_sub, te_cal = nested_l1_spline_calibrate(
        oof_raw[nov_idx], te_raw, y_all[nov_idx], eq_m[nov_idx], fold_id[nov_idx], lo, hi
    )
    oof_cal[nov_idx] = oc_sub
    return oof_cal, te_cal


def main() -> None:
    from autogluon.tabular.configs.hyperparameter_configs import hyperparameter_config_dict
    from train_base_zoo_round2 import train_chemeleon_clf_aux, train_resmlp_clf_5seed
    from unimol2_featurizer import get_unimol2_cache

    grand_t0 = time.monotonic()
    data = load_aligned_datasets()
    tr, te, censor, herg_tier = data["train"], data["test"], data["censor"], data["herg_tier"]
    fold_id, cluster_id, lit_mask, novel_mask = load_butina_splits()
    print(
        f"Loaded Butina Tc>=0.35 splits: N={len(tr)} | lit_train_only={int(lit_mask.sum())} | novel_oof_val={int(novel_mask.sum())}",
        flush=True,
    )

    x_tr, x_te, feat_names = load_or_build_feature_matrices(tr, te)
    u_tr, u_te = load_unimol2_docked_matrices(tr, te, x_tr, x_te, feat_names)

    # Stage A: Strict Butina censoring probability features
    cp_tr, cp_te = compute_butina_censor_probs(x_tr, x_te, censor, fold_id, cluster_id)

    x_tr_aug = np.hstack([x_tr, cp_tr]).astype(np.float32)
    x_te_aug = np.hstack([x_te, cp_te]).astype(np.float32)
    u_tr_aug = np.hstack([u_tr, cp_tr]).astype(np.float32)
    u_te_aug = np.hstack([u_te, cp_te]).astype(np.float32)

    u_cache = get_unimol2_cache()
    smis_tr = tr[SMILES_COL].astype(str).tolist()
    smis_te = te[SMILES_COL].astype(str).tolist()
    r2d_idx = [i for i, c in enumerate(feat_names) if c.startswith(("r2d_", "sand_sim_", "dclip_sim_")) and "_pca_" not in c]
    uv_raw_tr = u_cache.embeddings(smis_tr, mode="both").astype(np.float32)
    uv_raw_te = u_cache.embeddings(smis_te, mode="both").astype(np.float32)
    uv_tr_aug = np.hstack([uv_raw_tr, x_tr[:, r2d_idx], cp_tr]).astype(np.float32)
    uv_te_aug = np.hstack([uv_raw_te, x_te[:, r2d_idx], cp_te]).astype(np.float32)
    ufull_tr = np.hstack([u_tr_aug, uv_raw_tr]).astype(np.float32)
    ufull_te = np.hstack([u_te_aug, uv_raw_te]).astype(np.float32)

    dense_idx = [i for i, c in enumerate(feat_names) if not c.startswith(("maccs_", "morgan_"))]
    xdense_tr = np.hstack([x_tr[:, dense_idx], cp_tr]).astype(np.float32)
    xdense_te = np.hstack([x_te[:, dense_idx], cp_te]).astype(np.float32)

    fp_idx = [i for i, c in enumerate(feat_names) if c.startswith(("maccs_", "morgan_bin_"))]
    fp_tr, fp_te = x_tr[:, fp_idx].astype(np.float32), x_te[:, fp_idx].astype(np.float32)

    # ── Stage B: Multi-Task + C2_Bounded_MAE_w025 3D & 2D GNN Powerhouses ────
    print("\n=== Stage B: Multi-Task + C2_Bounded_MAE_w025 3D & 2D GNN Models (Butina Folds) ===", flush=True)
    for mname, mat_tr, mat_te, hdim, cw in [
        ("UniMol2Dock_MultiTask_C2", u_tr_aug, u_te_aug, 576, 0.25),
        ("UniMol2Vac_MultiTask_C2", uv_tr_aug, uv_te_aug, 576, 0.25),
        ("UniMol2Full_MultiTask_C2", ufull_tr, ufull_te, 768, 0.25),
        ("UniMol2Dock_MultiTask", u_tr_aug, u_te_aug, 576, 0.0),
    ]:
        if not all(_exists(c, mname) for c in ALL_REG_TARGETS):
            t0 = time.monotonic()
            oofs, tests = train_resmlp_multitask_butina(mat_tr, mat_te, censor, fold_id, hidden_dim=hdim, censor_w=cw)
            dt = time.monotonic() - t0
            for c in ALL_REG_TARGETS:
                _save_base(c, mname, oofs[c], tests[c])
                _log_reg(c, mname, censor[c]["y"], novel_mask & censor[c]["eq"], oofs[c], dt / 5.0)

    for mname, use_ch, x_a, x_b in [
        ("CheMeleon_MultiTask_C2_Aux", True, xdense_tr, xdense_te),
        ("Chemprop_DMPNN_MT_C2_Aux", False, xdense_tr, xdense_te),
    ]:
        if not all(_exists(c, mname) for c in ALL_REG_TARGETS):
            t0 = time.monotonic()
            oofs, tests = train_gnn_multitask_butina(smis_tr, smis_te, x_a, x_b, censor, fold_id, use_chemeleon=use_ch)
            dt = time.monotonic() - t0
            for c in ALL_REG_TARGETS:
                _save_base(c, mname, oofs[c], tests[c])
                _log_reg(c, mname, censor[c]["y"], novel_mask & censor[c]["eq"], oofs[c], dt / 5.0)

    for tgt in ALL_REG_TARGETS:
        cd = censor[tgt]
        ev_m = novel_mask & cd["eq"]
        for mname, x_a, x_b in [
            ("CheMeleon_Single_C2_Aux", xdense_tr, xdense_te),
            ("CheMeleon_C2_GraphOnly", None, None),
        ]:
            if _exists(tgt, mname):
                continue
            t0 = time.monotonic()
            oof, tp = train_chemeleon_single_butina(smis_tr, smis_te, x_a, x_b, cd, fold_id)
            _save_base(tgt, mname, oof, tp)
            _log_reg(tgt, mname, cd["y"], ev_m, oof, time.monotonic() - t0)

    # ── Stage C: Per-Target Diverse Base Zoo (3D MLPs, GBDTs, Kernels, TFMs) ─
    tabfm_gpu = hyperparameter_config_dict["zeroshot_2025_12_18_gpu"]
    comm_2026 = hyperparameter_config_dict["commercial_2026_08_05"]
    realmlp_r9 = dict(comm_2026["REALMLP"][0])
    realmlp_r9.pop("ag.min_rows", None)
    tabm_r99 = dict(tabfm_gpu["TABM"][0])

    for tgt in ALL_REG_TARGETS:
        print(f"\n=== Stage C: Diverse Base Zoo for {tgt} (Butina Folds) ===", flush=True)
        cd = censor[tgt]
        y_all, eq_m = cd["y"], cd["eq"]
        ev_m = novel_mask & eq_m

        # 1. Single-Task ResMLPs
        for mname, mat_tr, mat_te, hdim, drop, lt, cw in [
            ("UniMol2DockMLP_L1", u_tr_aug, u_te_aug, 512, 0.40, "l1", 0.0),
            ("UniMol2DockMLP_C2", u_tr_aug, u_te_aug, 512, 0.40, "l1", 0.25),
            ("UniMol2DockMLP_WideHuber", u_tr_aug, u_te_aug, 768, 0.45, "huber", 0.0),
            ("UniMol2VacMLP_L1", uv_tr_aug, uv_te_aug, 512, 0.35, "l1", 0.0),
        ]:
            if _exists(tgt, mname):
                continue
            t0 = time.monotonic()
            oof, tp = train_resmlp_single_butina(mat_tr, mat_te, cd, fold_id, hidden_dim=hdim, dropout=drop, loss_type=lt, censor_w=cw)
            _save_base(tgt, mname, oof, tp)
            _log_reg(tgt, mname, y_all, ev_m, oof, time.monotonic() - t0)

        # 2. GBDTs (CatBoost, LightGBM, XGBoost, LightGBM_C5_Tobit)
        top300 = _select_top_k_butina(x_tr_aug, y_all, eq_m, fold_id, k_feat=300, is_clf=False)

        for mname, use_top in [("CatBoost_L1_d6", False), ("CatBoost_L1_Top300", True)]:
            if _exists(tgt, mname):
                continue
            t0 = time.monotonic()
            oof, tp = np.full(len(y_all), np.nan, dtype=np.float64), np.zeros(len(x_te_aug), dtype=np.float64)
            for k in range(5):
                tr_m, va_all = (fold_id != k) & eq_m, fold_id == k
                va_eq = va_all & eq_m
                idx = top300[k] if use_top else slice(None)
                cb = CatBoostRegressor(
                    iterations=3500, learning_rate=0.025, depth=6, loss_function="MAE", eval_metric="MAE",
                    l2_leaf_reg=5.0, random_seed=42 + k, task_type="CPU", thread_count=16, verbose=0,
                )
                cb.fit(x_tr_aug[tr_m][:, idx], y_all[tr_m], eval_set=(x_tr_aug[va_eq][:, idx], y_all[va_eq]), early_stopping_rounds=150)
                oof[va_all] = cb.predict(x_tr_aug[va_all][:, idx])
                tp += cb.predict(x_te_aug[:, idx]) / 5.0
            _save_base(tgt, mname, oof, tp)
            _log_reg(tgt, mname, y_all, ev_m, oof, time.monotonic() - t0)

        for mname, extra_t, use_top in [
            ("LightGBM_L1", False, False),
            ("LightGBM_XT_L1", True, False),
            ("LightGBM_XT_Top300", True, True),
        ]:
            if _exists(tgt, mname):
                continue
            t0 = time.monotonic()
            oof, tp = np.full(len(y_all), np.nan, dtype=np.float64), np.zeros(len(x_te_aug), dtype=np.float64)
            for k in range(5):
                tr_m, va_all = (fold_id != k) & eq_m, fold_id == k
                va_eq = va_all & eq_m
                idx = top300[k] if use_top else slice(None)
                m = lgb.LGBMRegressor(
                    n_estimators=2500, learning_rate=0.02, num_leaves=63 if extra_t else 31, min_child_samples=25,
                    subsample=0.8, colsample_bytree=0.45, extra_trees=extra_t, reg_alpha=1.0, reg_lambda=5.0,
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
            _save_base(tgt, mname, oof, tp)
            _log_reg(tgt, mname, y_all, ev_m, oof, time.monotonic() - t0)

        if tgt in CENSORED_TARGETS and not _exists(tgt, "LightGBM_C5_Tobit"):
            t0 = time.monotonic()
            oof, tp = train_lgbm_c5_tobit_butina(x_tr_aug, x_te_aug, cd, fold_id, tgt)
            _save_base(tgt, "LightGBM_C5_Tobit", oof, tp)
            _log_reg(tgt, "LightGBM_C5_Tobit", y_all, ev_m, oof, time.monotonic() - t0)

        for mname, obj, depth in [("XGBoost_L1_d6", "reg:absoluteerror", 6), ("XGBoost_Huber_d5", "reg:pseudohubererror", 5)]:
            if _exists(tgt, mname):
                continue
            t0 = time.monotonic()
            oof, tp = np.full(len(y_all), np.nan, dtype=np.float64), np.zeros(len(x_te_aug), dtype=np.float64)
            extra_kw = {"huber_slope": 15.0} if (obj == "reg:pseudohubererror" and tgt in ("RPTEC_Cytotoxicity", "hERG_Inhibition")) else {}
            for k in range(5):
                tr_m, va_all = (fold_id != k) & eq_m, fold_id == k
                va_eq = va_all & eq_m
                m = xgb.XGBRegressor(
                    n_estimators=2500, learning_rate=0.02, max_depth=depth, subsample=0.8, colsample_bytree=0.45,
                    reg_alpha=1.0, reg_lambda=5.0, objective=obj, eval_metric="mae", tree_method="hist",
                    device="cuda", early_stopping_rounds=100, random_state=42 + k, **extra_kw,
                )
                m.fit(x_tr_aug[tr_m], y_all[tr_m], eval_set=[(x_tr_aug[va_eq], y_all[va_eq])], verbose=False)
                oof[va_all] = m.predict(x_tr_aug[va_all])
                tp += m.predict(x_te_aug) / 5.0
            _save_base(tgt, mname, oof, tp)
            _log_reg(tgt, mname, y_all, ev_m, oof, time.monotonic() - t0)

        # 3. Kernels & Linear (direct extrapolation comparison vs 3D/GNN/TFM!)
        if not _exists(tgt, "Tanimoto_SVR"):
            t0 = time.monotonic()
            oof, tp = np.full(len(y_all), np.nan, dtype=np.float64), np.zeros(len(x_te_aug), dtype=np.float64)
            for k in range(5):
                tr_m, va_all = (fold_id != k) & eq_m, fold_id == k
                k_tr = _tanimoto_gram(fp_tr[tr_m], fp_tr[tr_m])
                k_va = _tanimoto_gram(fp_tr[va_all], fp_tr[tr_m])
                k_te = _tanimoto_gram(fp_te, fp_tr[tr_m])
                sv = SVR(kernel="precomputed", C=2.0, epsilon=0.05)
                sv.fit(k_tr, y_all[tr_m])
                oof[va_all] = sv.predict(k_va)
                tp += sv.predict(k_te) / 5.0
            _save_base(tgt, "Tanimoto_SVR", oof, tp)
            _log_reg(tgt, "Tanimoto_SVR", y_all, ev_m, oof, time.monotonic() - t0)

        if not _exists(tgt, "RBF_SVR_Full") or not _exists(tgt, "Huber_Linear"):
            t0 = time.monotonic()
            oof_s, tp_s = np.full(len(y_all), np.nan, dtype=np.float64), np.zeros(len(x_te_aug), dtype=np.float64)
            oof_h, tp_h = np.full(len(y_all), np.nan, dtype=np.float64), np.zeros(len(x_te_aug), dtype=np.float64)
            for k in range(5):
                tr_m, va_all = (fold_id != k) & eq_m, fold_id == k
                sc = RobustScaler()
                xtr_s = np.clip(sc.fit_transform(x_tr_aug[tr_m]), -8.0, 8.0)
                xva_s = np.clip(sc.transform(x_tr_aug[va_all]), -8.0, 8.0)
                xte_s = np.clip(sc.transform(x_te_aug), -8.0, 8.0)
                sv = SVR(kernel="rbf", C=3.0, epsilon=0.05)
                sv.fit(xtr_s, y_all[tr_m])
                oof_s[va_all] = sv.predict(xva_s)
                tp_s += sv.predict(xte_s) / 5.0
                hb = HuberRegressor(alpha=100.0, max_iter=300)
                hb.fit(xtr_s, y_all[tr_m])
                oof_h[va_all] = hb.predict(xva_s)
                tp_h += hb.predict(xte_s) / 5.0
            _save_base(tgt, "RBF_SVR_Full", oof_s, tp_s)
            _save_base(tgt, "Huber_Linear", oof_h, tp_h)
            dt = time.monotonic() - t0
            _log_reg(tgt, "RBF_SVR_Full", y_all, ev_m, oof_s, dt)
            _log_reg(tgt, "Huber_Linear", y_all, ev_m, oof_h, dt)

        # 4. Offline GPU Tabular Foundation Models (1 clean view per slow family + fast TabPFN-3 Dense)
        tfm_specs = [
            ("TabPFN3_Full", "TABPFN-3", {"ag.max_gpu_memory_usage_ratio": 20.0}, x_tr_aug, x_te_aug),
            ("TabPFN3_Dense", "TABPFN-3", {"ag.max_gpu_memory_usage_ratio": 20.0}, xdense_tr, xdense_te),
            ("TabPFN26_Full", "TABPFN-2.6", {"ag.max_gpu_memory_usage_ratio": 20.0}, x_tr_aug, x_te_aug),
            ("TabPFN25_Full", "REALTABPFN-V2.5", {"ag.max_gpu_memory_usage_ratio": 20.0}, x_tr_aug, x_te_aug),
            ("TabICLv2_Full", "TABICL", {"batch_size": 1, "ag.max_gpu_memory_usage_ratio": 20.0}, x_tr_aug, x_te_aug),
            ("TabDPT_Turbo", "TABDPT-TURBO", {}, x_tr_aug, x_te_aug),
            ("TabM_r99", "TABM", tabm_r99, x_tr_aug, x_te_aug),
            ("RealMLP_r9", "REALMLP", realmlp_r9, x_tr_aug, x_te_aug),
        ]
        for mname, ag_key, ag_p, mat_tr, mat_te in tfm_specs:
            if _exists(tgt, mname):
                continue
            t0 = time.monotonic()
            try:
                oof, tp = run_ag_butina_cv(mat_tr, mat_te, y_all, eq_m, fold_id, ag_key, ag_p)
                _save_base(tgt, mname, oof, tp)
                _log_reg(tgt, mname, y_all, ev_m, oof, time.monotonic() - t0)
            except (RuntimeError, ValueError, OSError) as exc:
                print(f"  [SKIP {tgt} | {mname}] {type(exc).__name__}: {str(exc)[:160]}", flush=True)

    # ── Stage D: Smooth Log-Loss hERG_Tier Classifiers on Butina Folds ───────
    print("\n=== Stage D: Smooth Log-Loss hERG_Tier Classifiers (Butina Folds) ===", flush=True)
    ht_eq = np.isfinite(herg_tier)
    ht_ev = novel_mask & ht_eq

    # Build honest out-of-cluster hERG_Inh features for BOTH novel folds (from Stage B/C) AND lit rows (via 5-fold lit cluster CV)
    hi_cd = censor["hERG_Inhibition"]
    hi_y, hi_eq = hi_cd["y"], hi_cd["eq"]
    lit_sub = _assign_cluster_subfolds(cluster_id, lit_mask, n_sub=5)

    # Fast 3-family honest OOF hERG_Inh on literature rows so lit_mask has zero NaN / zero in-sample leakage!
    lit_hi_preds = []
    for kind in ("lgb", "cb", "mlp"):
        arr = np.zeros(len(tr), dtype=np.float32)
        for j in range(5):
            tr_l = lit_mask & (lit_sub != j) & hi_eq
            va_l = lit_mask & (lit_sub == j)
            if kind == "lgb":
                m = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=63, extra_trees=True, objective="regression_l1", n_jobs=16, random_state=42 + j, verbose=-1)
                m.fit(x_tr_aug[tr_l], hi_y[tr_l])
                arr[va_l] = m.predict(x_tr_aug[va_l])
            elif kind == "cb":
                cb = CatBoostRegressor(iterations=1200, learning_rate=0.03, depth=6, loss_function="MAE", task_type="CPU", thread_count=16, random_seed=42 + j, verbose=0)
                cb.fit(x_tr_aug[tr_l], hi_y[tr_l])
                arr[va_l] = cb.predict(x_tr_aug[va_l])
            else:
                sc = RobustScaler()
                xtr_s = np.clip(sc.fit_transform(u_tr_aug[tr_l]), -10, 10).astype(np.float32)
                xva_s = np.clip(sc.transform(u_tr_aug[va_l]), -10, 10).astype(np.float32)
                med, std = float(np.median(hi_y[tr_l])), max(float(np.std(hi_y[tr_l])), 1e-4)
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                torch.manual_seed(42 + j)
                net = _ResMLP(xtr_s.shape[1], 1, hidden_dim=512, depth=3, dropout=0.40).to(dev)
                opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=2.5e-2)
                xt_t = torch.from_numpy(xtr_s).to(dev)
                yt_t = torch.from_numpy(((hi_y[tr_l] - med) / std).astype(np.float32)).to(dev)
                for _ in range(40):
                    net.train()
                    perm = torch.randperm(len(xt_t), device=dev)
                    for st in range(0, len(xt_t), 128):
                        idx = perm[st : st + 128]
                        opt.zero_grad(set_to_none=True)
                        F.l1_loss(net(xt_t[idx]).squeeze(-1), yt_t[idx]).backward()
                        opt.step()
                net.eval()
                with torch.no_grad():
                    arr[va_l] = net(torch.from_numpy(xva_s).to(dev)).squeeze(-1).cpu().numpy() * std + med
        lit_hi_preds.append(arr)
    lit_hi_mean = np.mean(lit_hi_preds, axis=0)
    lit_hi_std = np.std(lit_hi_preds, axis=0)

    hi_tr_cols, hi_te_cols = [], []
    for hi_m in [
        "UniMol2Dock_MultiTask_C2",
        "UniMol2Vac_MultiTask_C2",
        "CheMeleon_MultiTask_C2_Aux",
        "TabPFN26_Dense",
        "TabPFN3_Dense",
        "RealMLP_r9_Dense",
        "LightGBM_XT_L1",
    ]:
        p = PREDS_DIR / f"hERG_Inhibition__{hi_m}.npz"
        if p.exists():
            zz = np.load(p)
            col_tr = zz["oof"].astype(np.float32).copy()
            col_tr[lit_mask] = lit_hi_mean[lit_mask]
            hi_tr_cols.append(col_tr)
            hi_te_cols.append(zz["test"].astype(np.float32))

    hi_tr_m = np.column_stack(hi_tr_cols)
    hi_te_m = np.column_stack(hi_te_cols)
    hi_tr_std = hi_tr_m.std(axis=1)
    hi_tr_std[lit_mask] = lit_hi_std[lit_mask]
    hi_aug_tr = np.column_stack([hi_tr_m, hi_tr_m.mean(1), np.median(hi_tr_m, 1), hi_tr_std]).astype(np.float32)
    hi_aug_te = np.column_stack([hi_te_m, hi_te_m.mean(1), np.median(hi_te_m, 1), hi_te_m.std(1)]).astype(np.float32)

    ht_full_tr = np.hstack([x_tr_aug, hi_aug_tr]).astype(np.float32)
    ht_full_te = np.hstack([x_te_aug, hi_aug_te]).astype(np.float32)
    ht_dense_tr = np.hstack([xdense_tr, hi_aug_tr]).astype(np.float32)
    ht_dense_te = np.hstack([xdense_te, hi_aug_te]).astype(np.float32)
    ht_ufull_tr = np.hstack([ufull_tr, hi_aug_tr]).astype(np.float32)
    ht_ufull_te = np.hstack([ufull_te, hi_aug_te]).astype(np.float32)

    # Neural & GNN classifiers
    if not _exists("hERG_Tier", "UniMol2Full_Clf"):
        t0 = time.monotonic()
        oof, tp = train_resmlp_clf_5seed(ht_ufull_tr, ht_ufull_te, herg_tier, ht_eq, fold_id)
        oof[lit_mask] = np.nan
        _save_base("hERG_Tier", "UniMol2Full_Clf", oof, tp)
        _log_clf("hERG_Tier", "UniMol2Full_Clf", herg_tier, ht_ev, oof, time.monotonic() - t0)

    if not _exists("hERG_Tier", "CheMeleon_Clf_Aux"):
        t0 = time.monotonic()
        oof, tp = train_chemeleon_clf_aux(smis_tr, smis_te, ht_dense_tr, ht_dense_te, herg_tier, ht_eq, fold_id)
        oof[lit_mask] = np.nan
        _save_base("hERG_Tier", "CheMeleon_Clf_Aux", oof, tp)
        _log_clf("hERG_Tier", "CheMeleon_Clf_Aux", herg_tier, ht_ev, oof, time.monotonic() - t0)

    # GBDT & Tanimoto classifiers
    ht_top300 = _select_top_k_butina(ht_full_tr, herg_tier, ht_eq, fold_id, k_feat=300, is_clf=True)

    for mname, use_top in [("CatBoost_Multi_d6", False), ("CatBoost_Top300_Clf", True)]:
        if _exists("hERG_Tier", mname):
            continue
        t0 = time.monotonic()
        oof, tp = np.full((len(herg_tier), 3), np.nan), np.zeros((len(ht_full_te), 3))
        for k in range(5):
            tr_m, va_all = (fold_id != k) & ht_eq, fold_id == k
            va_eq = va_all & ht_eq
            idx = ht_top300[k] if use_top else slice(None)
            cb = CatBoostClassifier(iterations=2500, learning_rate=0.025, depth=6, loss_function="MultiClass", l2_leaf_reg=5.0, random_seed=42 + k, task_type="GPU", verbose=0)
            cb.fit(ht_full_tr[tr_m][:, idx], herg_tier[tr_m].astype(int), eval_set=(ht_full_tr[va_eq][:, idx], herg_tier[va_eq].astype(int)), early_stopping_rounds=120)
            oof[va_all] = cb.predict_proba(ht_full_tr[va_all][:, idx])
            tp += cb.predict_proba(ht_full_te[:, idx]) / 5.0
        _save_base("hERG_Tier", mname, oof, tp)
        _log_clf("hERG_Tier", mname, herg_tier, ht_ev, oof, time.monotonic() - t0)

    for mname, extra_t, use_top in [("LightGBM_Multi", False, False), ("LightGBM_XT_Top300_Clf", True, True)]:
        if _exists("hERG_Tier", mname):
            continue
        t0 = time.monotonic()
        oof, tp = np.full((len(herg_tier), 3), np.nan), np.zeros((len(ht_full_te), 3))
        for k in range(5):
            tr_m, va_all = (fold_id != k) & ht_eq, fold_id == k
            va_eq = va_all & ht_eq
            idx = ht_top300[k] if use_top else slice(None)
            m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=63 if extra_t else 31, min_child_samples=25, subsample=0.8, colsample_bytree=0.45, extra_trees=extra_t, reg_alpha=1.0, reg_lambda=5.0, n_jobs=16, random_state=42 + k, verbose=-1)
            m.fit(ht_full_tr[tr_m][:, idx], herg_tier[tr_m].astype(int), eval_set=[(ht_full_tr[va_eq][:, idx], herg_tier[va_eq].astype(int))], callbacks=[lgb.early_stopping(100, verbose=False)])
            oof[va_all] = m.predict_proba(ht_full_tr[va_all][:, idx])
            tp += m.predict_proba(ht_full_te[:, idx]) / 5.0
        _save_base("hERG_Tier", mname, oof, tp)
        _log_clf("hERG_Tier", mname, herg_tier, ht_ev, oof, time.monotonic() - t0)

    if not _exists("hERG_Tier", "XGBoost_Multi_d5"):
        t0 = time.monotonic()
        oof, tp = np.full((len(herg_tier), 3), np.nan), np.zeros((len(ht_full_te), 3))
        for k in range(5):
            tr_m, va_all = (fold_id != k) & ht_eq, fold_id == k
            va_eq = va_all & ht_eq
            m = xgb.XGBClassifier(n_estimators=2200, learning_rate=0.02, max_depth=5, subsample=0.8, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=5.0, objective="multi:softprob", num_class=3, eval_metric="mlogloss", tree_method="hist", device="cuda", early_stopping_rounds=100, random_state=42 + k)
            m.fit(ht_full_tr[tr_m], herg_tier[tr_m].astype(int), eval_set=[(ht_full_tr[va_eq], herg_tier[va_eq].astype(int))], verbose=False)
            oof[va_all] = m.predict_proba(ht_full_tr[va_all])
            tp += m.predict_proba(ht_full_te) / 5.0
        _save_base("hERG_Tier", "XGBoost_Multi_d5", oof, tp)
        _log_clf("hERG_Tier", "XGBoost_Multi_d5", herg_tier, ht_ev, oof, time.monotonic() - t0)

    if not _exists("hERG_Tier", "Tanimoto_SVC"):
        t0 = time.monotonic()
        oof, tp = np.full((len(herg_tier), 3), np.nan), np.zeros((len(ht_full_te), 3))
        for k in range(5):
            tr_m, va_all = (fold_id != k) & ht_eq, fold_id == k
            sv = SVC(kernel="precomputed", C=2.0, probability=True, random_state=42 + k)
            sv.fit(_tanimoto_gram(fp_tr[tr_m], fp_tr[tr_m]), herg_tier[tr_m].astype(int))
            oof[va_all] = sv.predict_proba(_tanimoto_gram(fp_tr[va_all], fp_tr[tr_m]))
            tp += sv.predict_proba(_tanimoto_gram(fp_te, fp_tr[tr_m])) / 5.0
        _save_base("hERG_Tier", "Tanimoto_SVC", oof, tp)
        _log_clf("hERG_Tier", "Tanimoto_SVC", herg_tier, ht_ev, oof, time.monotonic() - t0)

    # TFM Classifiers (strongest diverse view per family!)
    clf_tfm_specs = [
        ("TabPFN3_Dense_Clf", "TABPFN-3", {"ag.max_gpu_memory_usage_ratio": 20.0}, ht_dense_tr, ht_dense_te, None),
        ("TabPFN3_Top300_Clf", "TABPFN-3", {"ag.max_gpu_memory_usage_ratio": 20.0}, ht_full_tr, ht_full_te, ht_top300),
        ("TabPFN26_Dense_Clf", "TABPFN-2.6", {"ag.max_gpu_memory_usage_ratio": 20.0}, ht_dense_tr, ht_dense_te, None),
        ("TabPFN25_Full", "REALTABPFN-V2.5", {"ag.max_gpu_memory_usage_ratio": 20.0}, ht_full_tr, ht_full_te, None),
        ("TabICLv2_Dense_Clf", "TABICL", {"batch_size": 1, "ag.max_gpu_memory_usage_ratio": 20.0}, ht_dense_tr, ht_dense_te, None),
        ("TabDPT_Turbo", "TABDPT-TURBO", {}, ht_full_tr, ht_full_te, None),
        ("TabM_r99", "TABM", tabm_r99, ht_full_tr, ht_full_te, None),
        ("RealMLP_r9", "REALMLP", realmlp_r9, ht_full_tr, ht_full_te, None),
    ]
    for mname, ag_key, ag_p, mat_tr, mat_te, fcols in clf_tfm_specs:
        if _exists("hERG_Tier", mname):
            continue
        t0 = time.monotonic()
        try:
            oof, tp = run_ag_butina_cv(
                mat_tr, mat_te, herg_tier, ht_eq, fold_id, ag_key, ag_p, problem_type="multiclass", fold_col_indices=fcols
            )
            _save_base("hERG_Tier", mname, oof, tp)
            _log_clf("hERG_Tier", mname, herg_tier, ht_ev, oof, time.monotonic() - t0)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"  [SKIP hERG_Tier | {mname}] {type(exc).__name__}: {str(exc)[:160]}", flush=True)

    print(f"\nAll Butina Tc>=0.35 base models complete in {(time.monotonic() - grand_t0) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
