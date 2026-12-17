"""Custom AutoGluon AbstractModel subclasses for molecular graphs, Tanimoto kernels, and ordinal LGBM."""

from __future__ import annotations

import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from autogluon.core.models import AbstractModel
from chemprop import data as cp_data
from chemprop import nn as cp_nn
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from torch import nn

from src.ag_featurizers import get_smiles_cache
from src.config import MODELS_DIR, SMILES_COL

CHEMELEON_CKPT = MODELS_DIR / "foundation/.chemprop/chemeleon_mp.pt"
EXTRA_DESC_PREFIXES = ("r2d_", "sand_sim_", "dclip_sim_")


def _tanimoto_bin(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a32, b32 = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    dot = a32 @ b32.T
    sa, sb = a32.sum(axis=1)[:, None], b32.sum(axis=1)[None, :]
    return np.clip(dot / (sa + sb - dot + 1e-12), 0.0, 1.0).astype(np.float64)


def _tanimoto_cnt(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a32, b32 = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    dot = a32 @ b32.T
    na = (a32 * a32).sum(axis=1)[:, None]
    nb = (b32 * b32).sum(axis=1)[None, :]
    return np.clip(dot / (na + nb - dot + 1e-12), 0.0, 1.0).astype(np.float64)


class _MPNNNet(nn.Module):
    def __init__(self, mp_hp: dict, d_extra: int, hidden_dim: int, dropout: float, out_dim: int):
        super().__init__()
        self.mp = cp_nn.BondMessagePassing(**mp_hp)
        self.agg = cp_nn.MeanAggregation()
        self.head = nn.Sequential(
            nn.Linear(self.mp.output_dim + d_extra, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, bmg: cp_data.collate.BatchMolGraph, x_d: torch.Tensor) -> torch.Tensor:
        h = self.agg(self.mp(bmg), bmg.batch)
        return self.head(torch.cat([h, x_d], dim=-1))


class ChempropMPNNModel(AbstractModel):
    """Chemprop D-MPNN fusing molecular graphs with RDKit2D + SAND + DrugCLIP similarity features."""

    def _set_default_params(self) -> None:
        self._set_default_param_value("use_chemeleon", False)
        self._set_default_param_value("loss", "mae")
        self._set_default_param_value("target_name", "")
        self._set_default_param_value("hidden_dim", 512)
        self._set_default_param_value("mp_d_h", 300)
        self._set_default_param_value("mp_depth", 3)
        self._set_default_param_value("dropout", 0.2)
        self._set_default_param_value("lr", 1e-3)
        self._set_default_param_value("weight_decay", 1e-4)
        self._set_default_param_value("batch_size", 64)
        self._set_default_param_value("epochs", 35)
        self._set_default_param_value("patience", 8)
        self._set_default_param_value("seed", 42)
        super()._set_default_params()

    def _get_default_auxiliary_params(self) -> dict:
        aux = super()._get_default_auxiliary_params()
        aux.update(
            {"valid_raw_types": ["object", "float", "int"], "ignored_type_group_special": []}
        )
        return aux

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        time_limit: float | None = None,
        **kwargs: Any,
    ):
        t0 = time.monotonic()
        p = self._get_model_params()
        cache = get_smiles_cache()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        torch.manual_seed(p["seed"])
        rng = np.random.default_rng(p["seed"])

        desc_cols = [c for c in X.columns if c.startswith(EXTRA_DESC_PREFIXES)]
        tr_smis = X[SMILES_COL].astype(str).tolist()
        tr_graphs = cache.mol_graphs(tr_smis)
        scaler = StandardScaler()
        x_tr_d = np.clip(
            scaler.fit_transform(X[desc_cols].to_numpy(dtype=np.float32)), -10.0, 10.0
        ).astype(np.float32)

        is_reg = self.problem_type == "regression"
        if is_reg:
            y_arr = y.to_numpy(dtype=np.float32)
            y_mean = float(y_arr.mean())
            y_std = float(y_arr.std()) if float(y_arr.std()) > 1e-8 else 1.0
            y_tr_t = torch.tensor((y_arr - y_mean) / y_std, dtype=torch.float32)
            out_dim = 1
            loss_fn: nn.Module = nn.L1Loss()
        else:
            y_mean, y_std = 0.0, 1.0
            y_tr_t = torch.tensor(y.to_numpy(dtype=np.int64), dtype=torch.long)
            out_dim = int(self.num_classes)
            loss_fn = nn.CrossEntropyLoss()

        target_name = p["target_name"] or (y.name if isinstance(y.name, str) else "")
        use_bounds = p["loss"] == "bounded_mae" and is_reg and bool(target_name)
        if use_bounds:
            lt_arr, gt_arr = cache.censor_masks(target_name, tr_smis)
            lt_tr, gt_tr = torch.from_numpy(lt_arr), torch.from_numpy(gt_arr)
        else:
            lt_tr = gt_tr = None

        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        if has_val:
            va_graphs = cache.mol_graphs(X_val[SMILES_COL].astype(str).tolist())
            x_va_d = np.clip(
                scaler.transform(X_val[desc_cols].to_numpy(dtype=np.float32)), -10.0, 10.0
            ).astype(np.float32)
            if is_reg:
                y_va_t = torch.tensor(
                    (y_val.to_numpy(dtype=np.float32) - y_mean) / y_std, dtype=torch.float32
                )
            else:
                y_va_t = torch.tensor(y_val.to_numpy(dtype=np.int64), dtype=torch.long)

        if p["use_chemeleon"]:
            ckpt = torch.load(CHEMELEON_CKPT, weights_only=True)
            mp_hp = dict(ckpt["hyper_parameters"])
            net = _MPNNNet(
                mp_hp, len(desc_cols), int(p["hidden_dim"]), float(p["dropout"]), out_dim
            )
            net.mp.load_state_dict(ckpt["state_dict"])
        else:
            mp_hp = {
                "d_h": int(p["mp_d_h"]),
                "depth": int(p["mp_depth"]),
                "dropout": float(p["dropout"]),
            }
            net = _MPNNNet(
                mp_hp, len(desc_cols), int(p["hidden_dim"]), float(p["dropout"]), out_dim
            )
        net.to(device)

        opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        epochs = int(p["epochs"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
        bs, patience = int(p["batch_size"]), int(p["patience"])

        best_val = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        no_imp = 0

        for ep in range(epochs):
            if time_limit is not None and ep > 0 and (time.monotonic() - t0) > time_limit * 0.85:
                break
            net.train()
            perm = rng.permutation(len(tr_graphs))
            for i in range(0, len(tr_graphs), bs):
                idx = perm[i : i + bs]
                bmg = cp_data.collate.BatchMolGraph([tr_graphs[j] for j in idx])
                bmg.to(device)
                xd = torch.from_numpy(x_tr_d[idx]).to(device)
                out = net(bmg, xd)
                if use_bounds and lt_tr is not None and gt_tr is not None:
                    err = out.squeeze(-1) - y_tr_t[idx].to(device)
                    lt_b, gt_b = lt_tr[idx].to(device), gt_tr[idx].to(device)
                    loss = torch.where(
                        lt_b, torch.relu(err), torch.where(gt_b, torch.relu(-err), err.abs())
                    ).mean()
                elif is_reg:
                    loss = loss_fn(out.squeeze(-1), y_tr_t[idx].to(device))
                else:
                    loss = loss_fn(out, y_tr_t[idx].to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

            if has_val:
                net.eval()
                val_losses = []
                with torch.no_grad():
                    for i in range(0, len(va_graphs), 256):
                        sl = slice(i, i + 256)
                        bmg = cp_data.collate.BatchMolGraph(va_graphs[sl])
                        bmg.to(device)
                        xd = torch.from_numpy(x_va_d[sl]).to(device)
                        out = net(bmg, xd)
                        vl = (
                            loss_fn(out.squeeze(-1), y_va_t[sl].to(device)).item()
                            if is_reg
                            else loss_fn(out, y_va_t[sl].to(device)).item()
                        )
                        val_losses.append(vl * len(va_graphs[sl]))
                val_loss = sum(val_losses) / len(va_graphs)
                if val_loss < best_val - 1e-5:
                    best_val = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= patience:
                        break
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        self.model = {
            "state_dict": best_state,
            "mp_hp": mp_hp,
            "desc_cols": desc_cols,
            "hidden_dim": int(p["hidden_dim"]),
            "dropout": float(p["dropout"]),
            "out_dim": out_dim,
            "scaler": scaler,
            "y_mean": y_mean,
            "y_std": y_std,
        }
        del net, opt, sched
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def _predict_proba(self, X: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        cache = get_smiles_cache()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = self.model
        graphs = cache.mol_graphs(X[SMILES_COL].astype(str).tolist())
        x_d = np.clip(
            m["scaler"].transform(X[m["desc_cols"]].to_numpy(dtype=np.float32)), -10.0, 10.0
        ).astype(np.float32)

        net = _MPNNNet(
            m["mp_hp"], len(m["desc_cols"]), m["hidden_dim"], m["dropout"], m["out_dim"]
        )
        net.load_state_dict(m["state_dict"])
        net.to(device).eval()

        preds = []
        with torch.no_grad():
            for i in range(0, len(graphs), 256):
                sl = slice(i, i + 256)
                bmg = cp_data.collate.BatchMolGraph(graphs[sl])
                bmg.to(device)
                xd = torch.from_numpy(x_d[sl]).to(device)
                out = net(bmg, xd)
                if self.problem_type == "regression":
                    preds.append(out.squeeze(-1).cpu().numpy())
                else:
                    preds.append(torch.softmax(out, dim=-1).cpu().numpy())

        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        arr = np.concatenate(preds, axis=0).astype(np.float32)
        if self.problem_type == "regression":
            return (arr * m["y_std"] + m["y_mean"]).astype(np.float32)
        return arr


class TanimotoKernelModel(AbstractModel):
    """Tanimoto FP + RBF (RDKit2D + SAND + DrugCLIP) kernel machine (`estimator`: "svr" or "krr")."""

    def _set_default_params(self) -> None:
        self._set_default_param_value("estimator", "svr")
        self._set_default_param_value("w_fp", 0.65)
        self._set_default_param_value("gamma_scale", 1.0)
        self._set_default_param_value("C", 3.0)
        self._set_default_param_value("epsilon", 0.05)
        self._set_default_param_value("alpha", 0.25)
        super()._set_default_params()

    def _get_default_auxiliary_params(self) -> dict:
        aux = super()._get_default_auxiliary_params()
        aux.update(
            {"valid_raw_types": ["object", "float", "int"], "ignored_type_group_special": []}
        )
        return aux

    @staticmethod
    def _kernel(
        left_smis: list[str],
        right_smis: list[str],
        z_left: np.ndarray,
        z_right: np.ndarray,
        w_fp: float,
        gamma_scale: float,
    ) -> np.ndarray:
        cache = get_smiles_cache()
        l_bin, l_cnt = cache.fp_pair(left_smis)
        r_bin, r_cnt = (l_bin, l_cnt) if left_smis is right_smis else cache.fp_pair(right_smis)
        k_fp = 0.5 * _tanimoto_bin(l_bin, r_bin) + 0.5 * _tanimoto_cnt(l_cnt, r_cnt)
        if w_fp >= 0.9999:
            return k_fp
        d_sq = pairwise_distances(z_left, z_right, metric="sqeuclidean").astype(np.float64)
        return w_fp * k_fp + (1.0 - w_fp) * np.exp(-(gamma_scale / float(z_left.shape[1])) * d_sq)

    def _fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any):
        p = self._get_model_params()
        desc_cols = [c for c in X.columns if c.startswith(EXTRA_DESC_PREFIXES)]
        tr_smis = X[SMILES_COL].astype(str).tolist()
        scaler = StandardScaler()
        z_tr = np.clip(
            scaler.fit_transform(X[desc_cols].to_numpy(dtype=np.float32)), -10.0, 10.0
        ).astype(np.float32)
        k_tr = self._kernel(tr_smis, tr_smis, z_tr, z_tr, p["w_fp"], p["gamma_scale"])

        kind = p["estimator"]
        if self.problem_type == "regression":
            y_arr = y.to_numpy(dtype=np.float64)
            y_mean = float(y_arr.mean())
            y_std = float(y_arr.std()) if float(y_arr.std()) > 1e-8 else 1.0
            if kind == "krr":
                est = KernelRidge(kernel="precomputed", alpha=float(p["alpha"]))
                est.fit(k_tr, (y_arr - y_mean) / y_std)
                payload: dict[str, Any] = {
                    "kind": "krr",
                    "dual_coef": est.dual_coef_.astype(np.float64),
                }
            else:
                est = SVR(kernel="precomputed", C=float(p["C"]), epsilon=float(p["epsilon"]))
                est.fit(k_tr, (y_arr - y_mean) / y_std)
                payload = {"kind": "svr", "est": est}
        else:
            y_mean, y_std = 0.0, 1.0
            est = SVC(
                kernel="precomputed",
                C=float(p["C"]),
                probability=True,
                class_weight="balanced",
                random_state=42,
            )
            est.fit(k_tr, y.to_numpy(dtype=int))
            payload = {"kind": "svc", "est": est}

        self.model = {
            **payload,
            "tr_smis": tr_smis,
            "desc_cols": desc_cols,
            "scaler": scaler,
            "z_tr": z_tr,
            "w_fp": float(p["w_fp"]),
            "gamma_scale": float(p["gamma_scale"]),
            "y_mean": y_mean,
            "y_std": y_std,
        }
        return self

    def _predict_proba(self, X: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        m = self.model
        ev_smis = X[SMILES_COL].astype(str).tolist()
        z_ev = np.clip(
            m["scaler"].transform(X[m["desc_cols"]].to_numpy(dtype=np.float32)), -10.0, 10.0
        ).astype(np.float32)
        k_ev = self._kernel(ev_smis, m["tr_smis"], z_ev, m["z_tr"], m["w_fp"], m["gamma_scale"])
        if m["kind"] == "krr":
            return ((k_ev @ m["dual_coef"]) * m["y_std"] + m["y_mean"]).astype(np.float32)
        if m["kind"] == "svr":
            return (m["est"].predict(k_ev) * m["y_std"] + m["y_mean"]).astype(np.float32)
        return m["est"].predict_proba(k_ev).astype(np.float32)


class OrdinalLGBMModel(AbstractModel):
    """Frank & Hall ordinal cumulative binary LightGBM on AutoGluon's preprocessed numeric features."""

    def _get_default_auxiliary_params(self) -> dict:
        aux = super()._get_default_auxiliary_params()
        aux.update({"valid_raw_types": ["int", "float"]})
        return aux

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        **kwargs: Any,
    ):
        x_tr = self.preprocess(X).to_numpy(dtype=np.float32)
        y_tr = y.to_numpy(dtype=int)
        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        x_va = self.preprocess(X_val).to_numpy(dtype=np.float32) if has_val else None
        y_va = y_val.to_numpy(dtype=int) if has_val else None

        common = {
            "n_estimators": 1500,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "colsample_bytree": 0.35,
            "subsample": 0.8,
            "subsample_freq": 1,
            "min_child_samples": 20,
            "n_jobs": 16,
            "random_state": 42,
            "verbose": -1,
        }
        cb = [lgb.early_stopping(60, verbose=False)] if has_val else None
        m1 = lgb.LGBMClassifier(objective="binary", **common)
        m1.fit(
            x_tr,
            (y_tr >= 1).astype(int),
            eval_set=[(x_va, (y_va >= 1).astype(int))] if has_val and y_va is not None else None,
            callbacks=cb,
        )
        m2 = lgb.LGBMClassifier(objective="binary", **common)
        m2.fit(
            x_tr,
            (y_tr >= 2).astype(int),
            eval_set=[(x_va, (y_va >= 2).astype(int))] if has_val and y_va is not None else None,
            callbacks=cb,
        )
        self.model = {"m1": m1, "m2": m2}
        return self

    def _predict_proba(self, X: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        x_ev = self.preprocess(X).to_numpy(dtype=np.float32)
        q1 = np.clip(self.model["m1"].predict_proba(x_ev)[:, 1], 1e-6, 1.0 - 1e-6)
        q2 = np.clip(np.minimum(self.model["m2"].predict_proba(x_ev)[:, 1], q1), 1e-6, 1.0 - 1e-6)
        probs = np.column_stack([1.0 - q1, np.clip(q1 - q2, 1e-6, 1.0), q2])
        return (probs / probs.sum(axis=1, keepdims=True)).astype(np.float32)
