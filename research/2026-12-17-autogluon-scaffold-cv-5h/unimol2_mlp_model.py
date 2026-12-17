"""Trainable AutoGluon AbstractModel for Residual MLP on full 3072d Uni-Mol2 1.1B + RDKit2D."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from autogluon.core.models import AbstractModel
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

_UNIMOL_EXP_DIR = str(Path(__file__).resolve().parent.parent / "2026-12-17-unimol2-1b")
if _UNIMOL_EXP_DIR not in sys.path:
    sys.path.append(_UNIMOL_EXP_DIR)

from unimol2_featurizer import get_unimol2_cache


class _ResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, depth: int, dropout: float, out_dim: int) -> None:
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout)
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                )
                for _ in range(depth)
            ]
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for blk in self.blocks:
            h = self.act(h + blk(h))
        return self.head(h)


class UniMol2ResMLPModel(AbstractModel):
    """GPU Residual MLP operating directly on full 3072d Uni-Mol2 1.1B + RDKit2D + chained preds."""

    ag_key = "UNIMOL2_MLP"
    ag_name = "UniMol2ResMLP"

    def _get_default_auxiliary_params(self) -> dict:
        params = super()._get_default_auxiliary_params()
        params["valid_raw_types"] = ["object", "float", "int"]
        return params

    def _extract_matrix(self, X: pd.DataFrame) -> np.ndarray:
        smis = X["SMILES"].astype(str).tolist()
        emb = get_unimol2_cache().embeddings(smis, mode="both")
        extra_cols = [c for c in X.columns if c.startswith(("r2d_", "pred_", "sand_sim_", "dclip_sim_"))]
        if extra_cols:
            extra = X[extra_cols].to_numpy(dtype=np.float32, copy=True)
            extra = np.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0)
            return np.hstack([emb, extra]).astype(np.float32)
        return emb.astype(np.float32)

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        **kwargs: Any,
    ) -> None:
        hp = self._get_model_params()
        hidden = int(hp.get("hidden_dim", 512))
        depth = int(hp.get("depth", 3))
        dropout = float(hp.get("dropout", 0.35))
        lr = float(hp.get("lr", 1e-3))
        wd = float(hp.get("weight_decay", 1e-3))
        epochs = int(hp.get("epochs", 70))
        patience = int(hp.get("patience", 12))
        seeds = tuple(hp.get("seeds", (42, 43)))
        batch_size = int(hp.get("batch_size", 128))

        device = "cuda" if torch.cuda.is_available() else "cpu"
        is_cls = self.problem_type == "multiclass"
        out_dim = int(self.num_classes) if is_cls else 1

        x_tr_raw = self._extract_matrix(X)
        self._scaler = StandardScaler().fit(x_tr_raw)
        x_tr = np.clip(self._scaler.transform(x_tr_raw), -10.0, 10.0).astype(np.float32)
        y_tr_np = y.to_numpy()

        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        if has_val:
            x_va = np.clip(self._scaler.transform(self._extract_matrix(X_val)), -10.0, 10.0).astype(
                np.float32
            )
            t_va = torch.tensor(x_va, device=device)
            y_va_np = y_val.to_numpy()

        if is_cls:
            y_tr_t = torch.tensor(y_tr_np.astype(np.int64))
            counts = np.bincount(y_tr_np.astype(np.int64), minlength=out_dim).astype(np.float32)
            cw = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
            cw = cw / cw.mean()
            cw_t = torch.tensor(cw, dtype=torch.float32, device=device)
            self._y_med, self._y_mad = 0.0, 1.0
        else:
            y_f = y_tr_np.astype(np.float32)
            self._y_med = float(np.median(y_f))
            mad = float(np.mean(np.abs(y_f - float(np.mean(y_f)))))
            self._y_mad = mad if mad > 1e-8 else 1.0
            y_tr_t = torch.tensor((y_f - self._y_med) / self._y_mad, dtype=torch.float32)
            cw_t = None

        self._meta = {
            "in_dim": x_tr.shape[1],
            "hidden": hidden,
            "depth": depth,
            "dropout": dropout,
            "out_dim": out_dim,
            "is_cls": is_cls,
        }
        self._states: list[dict[str, torch.Tensor]] = []

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            ds = TensorDataset(torch.tensor(x_tr), y_tr_t)
            dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
            net = _ResMLP(x_tr.shape[1], hidden, depth, dropout, out_dim).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_val = float("inf")
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            wait = 0

            for _ in range(epochs):
                net.train()
                for bx, by in dl:
                    bx, by = bx.to(device), by.to(device)
                    out = net(bx)
                    if is_cls:
                        loss = F.cross_entropy(out, by, weight=cw_t)
                    else:
                        loss = torch.abs(out.squeeze(-1) - by).mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

                if has_val:
                    net.eval()
                    with torch.no_grad():
                        vo = net(t_va)
                        if is_cls:
                            v_loss = float(
                                F.cross_entropy(
                                    vo, torch.tensor(y_va_np.astype(np.int64), device=device)
                                ).item()
                            )
                        else:
                            vp = vo.squeeze(-1).cpu().numpy() * self._y_mad + self._y_med
                            v_loss = float(np.mean(np.abs(vp - y_va_np.astype(np.float32))))
                    if v_loss < best_val - 1e-5:
                        best_val = v_loss
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                        wait = 0
                    else:
                        wait += 1
                        if wait >= patience:
                            break
                else:
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

            self._states.append(best_state)
            del net, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _predict_proba(self, X: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x_in = np.clip(self._scaler.transform(self._extract_matrix(X)), -10.0, 10.0).astype(
            np.float32
        )
        m = self._meta
        net = _ResMLP(m["in_dim"], m["hidden"], m["depth"], m["dropout"], m["out_dim"]).to(device)
        t_x = torch.tensor(x_in, device=device)

        preds = []
        for state in self._states:
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                out = net(t_x)
                if m["is_cls"]:
                    preds.append(F.softmax(out, dim=-1).cpu().numpy())
                else:
                    preds.append(out.squeeze(-1).cpu().numpy() * self._y_mad + self._y_med)
        del net, t_x
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return np.mean(preds, axis=0)
