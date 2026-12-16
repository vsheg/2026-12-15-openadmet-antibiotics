"""AutoGluon MultilabelPredictor (tabular-multilabel.html) with leak-free OOF label chaining."""

from __future__ import annotations

import os
import pickle
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor


class MultilabelPredictor:
    """Multi-target AutoGluon predictor following tabular-multilabel.html.

    When `consider_labels_correlation=True`, each label `i` is conditioned on leak-free
    out-of-fold predictions of preceding labels `0..i-1` during training and on their
    predicted values at inference time (avoiding train/test shift and sparse-label NaN loss).
    """

    multi_predictor_file = "multilabel_predictor.pkl"

    def __init__(
        self,
        labels: list[str],
        path: str | Path,
        problem_types: list[str] | None = None,
        eval_metrics: list[str] | None = None,
        consider_labels_correlation: bool = True,
        **kwargs: Any,
    ) -> None:
        if len(labels) < 2:
            raise ValueError("MultilabelPredictor requires at least 2 labels.")
        self.labels = list(labels)
        self.path = str(path)
        self.consider_labels_correlation = consider_labels_correlation
        self.predictors: dict[str, str] = {}
        self.eval_metrics: dict[str, str | None] = {}
        self.problem_types: dict[str, str | None] = {}
        self.oof_predictions: pd.DataFrame | None = None
        self.fit_summary: dict[str, dict[str, Any]] = {}
        self.leaderboards: dict[str, list[dict[str, Any]]] = {}

        os.makedirs(self.path, exist_ok=True)
        for i, label in enumerate(self.labels):
            p_path = os.path.join(self.path, f"Predictor_{label}")
            pt = problem_types[i] if problem_types is not None else None
            em = eval_metrics[i] if eval_metrics is not None else None
            self.predictors[label] = p_path
            self.problem_types[label] = pt
            self.eval_metrics[label] = em
            self._init_kwargs = kwargs

    def fit(
        self,
        train_data: pd.DataFrame,
        feature_generator_fn: Callable[[], Any],
        hyperparameters_fn: Callable[[str], dict],
        time_limit_per_label: int = 3200,
        prune_non_best: bool = True,
        resume: bool = False,
        **fit_kwargs: Any,
    ) -> MultilabelPredictor:
        base_features = [c for c in train_data.columns if c not in self.labels]
        x_chain = train_data[base_features].copy()
        oof_df = pd.DataFrame(index=train_data.index)

        for label in self.labels:
            t0 = time.monotonic()
            y_series = train_data[label]
            mask = y_series.notna().to_numpy()
            pt = self.problem_types[label]
            p_path = self.predictors[label]
            can_resume = resume and os.path.exists(os.path.join(p_path, "predictor.pkl"))

            if can_resume:
                predictor = TabularPredictor.load(p_path)
            else:
                tr_df = x_chain.loc[mask].copy()
                tr_df[label] = (
                    y_series.loc[mask].astype(int)
                    if pt in ("binary", "multiclass")
                    else y_series.loc[mask].astype(np.float32)
                )
                predictor = TabularPredictor(
                    label=label,
                    problem_type=pt,
                    eval_metric=self.eval_metrics[label],
                    path=p_path,
                    **self._init_kwargs,
                ).fit(
                    train_data=tr_df,
                    feature_generator=feature_generator_fn(),
                    hyperparameters=hyperparameters_fn(label),
                    time_limit=time_limit_per_label,
                    **fit_kwargs,
                )

            if pt == "multiclass":
                probs = np.zeros((len(train_data), 3), dtype=np.float64)
                probs[mask] = predictor.predict_proba_oof()[[0, 1, 2]].to_numpy(dtype=np.float64)
                if (~mask).any():
                    probs[~mask] = predictor.predict_proba(x_chain.loc[~mask])[[0, 1, 2]].to_numpy(
                        dtype=np.float64
                    )
                oof_vals = np.zeros(len(train_data), dtype=int)
                oof_vals[mask] = predictor.predict_oof().to_numpy(dtype=int)
                if (~mask).any():
                    oof_vals[~mask] = predictor.predict(x_chain.loc[~mask]).to_numpy(dtype=int)
                oof_df[label] = oof_vals
                for c in range(3):
                    oof_df[f"{label}_p{c}"] = probs[:, c]
                if self.consider_labels_correlation:
                    for c in range(3):
                        x_chain[f"pred_{label}_p{c}"] = probs[:, c].astype(np.float32)
            else:
                oof_vals = np.full(len(train_data), np.nan, dtype=np.float64)
                oof_vals[mask] = predictor.predict_oof().to_numpy(dtype=np.float64)
                if (~mask).any():
                    oof_vals[~mask] = predictor.predict(x_chain.loc[~mask]).to_numpy(
                        dtype=np.float64
                    )
                oof_df[label] = oof_vals
                if self.consider_labels_correlation:
                    x_chain[f"pred_{label}"] = oof_vals.astype(np.float32)

            lb = predictor.leaderboard(silent=True)
            self.leaderboards[label] = (
                lb[["model", "score_val", "stack_level"]].head(25).to_dict(orient="records")
            )
            self.fit_summary[label] = {
                "best_model": predictor.model_best,
                "score_val": float(lb.iloc[0]["score_val"]),
                "eval_metric": self.eval_metrics[label],
                "n_models": len(lb),
                "n_chained_inputs": len(x_chain.columns) - len(base_features),
                "runtime_s": round(time.monotonic() - t0, 1),
            }
            if prune_non_best and not can_resume:
                predictor.delete_models(models_to_keep="best", dry_run=False)

            print(
                f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [{label:20s}] "
                f"{self.fit_summary[label]['runtime_s']:6.1f}s | {len(lb):3d} models | "
                f"best={predictor.model_best} (score_val={self.fit_summary[label]['score_val']:.4f})",
                flush=True,
            )

        self.oof_predictions = oof_df
        self.save()
        return self

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        x_chain = data.drop(columns=[c for c in self.labels if c in data.columns]).copy()
        preds = pd.DataFrame(index=data.index)
        for label in self.labels:
            predictor = self.get_predictor(label)
            if self.problem_types[label] == "multiclass":
                probs = predictor.predict_proba(x_chain)[[0, 1, 2]].to_numpy(dtype=np.float64)
                preds[label] = predictor.predict(x_chain).to_numpy(dtype=int)
                if self.consider_labels_correlation:
                    for c in range(3):
                        x_chain[f"pred_{label}_p{c}"] = probs[:, c].astype(np.float32)
            else:
                vals = predictor.predict(x_chain).to_numpy(dtype=np.float64)
                preds[label] = vals
                if self.consider_labels_correlation:
                    x_chain[f"pred_{label}"] = vals.astype(np.float32)
        return preds

    def get_predictor(self, label: str) -> TabularPredictor:
        return TabularPredictor.load(self.predictors[label])

    def save(self) -> None:
        with open(os.path.join(self.path, self.multi_predictor_file), "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> MultilabelPredictor:
        with open(os.path.join(str(path), cls.multi_predictor_file), "rb") as f:
            return pickle.load(f)
