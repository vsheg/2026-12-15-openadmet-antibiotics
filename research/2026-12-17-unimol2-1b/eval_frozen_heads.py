"""Clean 5-fold scaffold-CV evaluation of frozen Uni-Mol2 1.1B representations (Ridge, GPU L1 MLP, LightGBM)."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from unimol2_encoder import EMBEDDING_CACHE_PATH

from src.config import (
    ID_COL,
    LOG10_TARGETS,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.features import load_or_build_features
from src.metrics import derive_herg_tier, evaluate_oof, print_metrics_summary
from src.splits import load_splits

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.abs(y_true - y_pred).sum() / np.abs(y_true - y_true.mean()).sum())


def _ma_rae(y_true: np.ndarray, y_pred: np.ndarray, cols: list[str]) -> float:
    vals = []
    for j, c in enumerate(cols):
        if c not in SUBMISSION_REGRESSION_TARGETS:
            continue
        m = ~np.isnan(y_true[:, j])
        vals.append(_rae(y_true[m, j], y_pred[m, j]))
    return float(np.mean(vals))


def fit_ridge_oof(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    y: np.ndarray,
    splits: list[dict[str, list[int]]],
    alphas: tuple[float, ...] = (300.0,),
) -> tuple[np.ndarray, np.ndarray]:
    n, k = y.shape
    oof = np.zeros((n, k), dtype=np.float32)
    test_preds = np.zeros((len(x_te), k), dtype=np.float32)

    for sp in splits:
        tr_idx = np.asarray(sp["train"])
        va_idx = np.asarray(sp["val"])
        te_idx = np.asarray(sp["test"])
        trva_idx = np.concatenate([tr_idx, va_idx])

        if len(alphas) == 1:
            sc = StandardScaler().fit(x_tr[trva_idx])
            x_fit = np.clip(sc.transform(x_tr[trva_idx]), -10, 10)
            x_hold = np.clip(sc.transform(x_tr[te_idx]), -10, 10)
            x_sub = np.clip(sc.transform(x_te), -10, 10)
            for j in range(k):
                m = ~np.isnan(y[trva_idx, j])
                reg = Ridge(alpha=alphas[0]).fit(x_fit[m], y[trva_idx[m], j])
                oof[te_idx, j] = reg.predict(x_hold)
                test_preds[:, j] += reg.predict(x_sub) / len(splits)
        else:
            sc_in = StandardScaler().fit(x_tr[tr_idx])
            x_in_tr = np.clip(sc_in.transform(x_tr[tr_idx]), -10, 10)
            x_in_va = np.clip(sc_in.transform(x_tr[va_idx]), -10, 10)

            sc = StandardScaler().fit(x_tr[trva_idx])
            x_fit = np.clip(sc.transform(x_tr[trva_idx]), -10, 10)
            x_hold = np.clip(sc.transform(x_tr[te_idx]), -10, 10)
            x_sub = np.clip(sc.transform(x_te), -10, 10)

            for j in range(k):
                m_tr = ~np.isnan(y[tr_idx, j])
                m_va = ~np.isnan(y[va_idx, j])
                best_a, best_s = alphas[0], 1e9
                for a in alphas:
                    p = Ridge(alpha=a).fit(x_in_tr[m_tr], y[tr_idx[m_tr], j]).predict(x_in_va[m_va])
                    s = _rae(y[va_idx[m_va], j], p)
                    if s < best_s:
                        best_s, best_a = s, a
                m_all = ~np.isnan(y[trva_idx, j])
                reg = Ridge(alpha=best_a).fit(x_fit[m_all], y[trva_idx[m_all], j])
                oof[te_idx, j] = reg.predict(x_hold)
                test_preds[:, j] += reg.predict(x_sub) / len(splits)

    return oof, test_preds


class ResL1MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, depth: int = 3, dropout: float = 0.35, out_dim: int = 5):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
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


def fit_mlp_oof(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    y: np.ndarray,
    splits: list[dict[str, list[int]]],
    seeds: tuple[int, ...] = (42, 43, 44),
    hidden: int = 512,
    depth: int = 3,
    dropout: float = 0.35,
    lr: float = 1e-3,
    wd: float = 1e-3,
    epochs: int = 80,
    patience: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n, k = y.shape
    oof = np.zeros((n, k), dtype=np.float32)
    test_preds = np.zeros((len(x_te), k), dtype=np.float32)

    for sp in splits:
        tr_idx = np.asarray(sp["train"])
        va_idx = np.asarray(sp["val"])
        te_idx = np.asarray(sp["test"])

        sc = StandardScaler().fit(x_tr[tr_idx])
        xt_tr = np.clip(sc.transform(x_tr[tr_idx]), -10, 10).astype(np.float32)
        xt_va = np.clip(sc.transform(x_tr[va_idx]), -10, 10).astype(np.float32)
        xt_te = np.clip(sc.transform(x_tr[te_idx]), -10, 10).astype(np.float32)
        xt_sub = np.clip(sc.transform(x_te), -10, 10).astype(np.float32)

        y_tr = y[tr_idx]
        y_va = y[va_idx]
        med = np.nanmedian(y_tr, axis=0)
        mad = np.array([np.nanmean(np.abs(y_tr[:, j] - np.nanmean(y_tr[:, j]))) for j in range(k)])
        mad = np.where(mad > 1e-8, mad, 1.0).astype(np.float32)
        y_tr_norm = np.where(np.isnan(y_tr), 0.0, (y_tr - med) / mad).astype(np.float32)
        m_tr = (~np.isnan(y_tr)).astype(np.float32)

        t_va = torch.tensor(xt_va, device=device)
        t_te = torch.tensor(xt_te, device=device)
        t_sub = torch.tensor(xt_sub, device=device)

        fold_te_pred = np.zeros((len(te_idx), k), dtype=np.float32)
        fold_sub_pred = np.zeros((len(x_te), k), dtype=np.float32)

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            ds = TensorDataset(
                torch.tensor(xt_tr), torch.tensor(y_tr_norm), torch.tensor(m_tr)
            )
            dl = DataLoader(ds, batch_size=128, shuffle=True)
            net = ResL1MLP(xt_tr.shape[1], hidden=hidden, depth=depth, dropout=dropout, out_dim=k).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_score, best_state, wait = 1e9, None, 0
            for _ in range(epochs):
                net.train()
                for bx, by, bm in dl:
                    bx, by, bm = bx.to(device), by.to(device), bm.to(device)
                    pred = net(bx)
                    # Masked per-target mean L1 (directly mirrors MA-RAE)
                    per_t = (torch.abs(pred - by) * bm).sum(dim=0) / bm.sum(dim=0).clamp_min(1.0)
                    loss = per_t.mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

                net.eval()
                with torch.no_grad():
                    va_p = net(t_va).cpu().numpy() * mad + med
                score = _ma_rae(y_va, va_p, REGRESSION_TARGETS)
                if score < best_score - 1e-5:
                    best_score = score
                    best_state = {kk: vv.detach().cpu().clone() for kk, vv in net.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        break

            assert best_state is not None
            net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                fold_te_pred += (net(t_te).cpu().numpy() * mad + med) / len(seeds)
                fold_sub_pred += (net(t_sub).cpu().numpy() * mad + med) / len(seeds)

        oof[te_idx] = fold_te_pred
        test_preds += fold_sub_pred / len(splits)

    return oof, test_preds


def fit_lgbm_oof(
    emb_tr: np.ndarray,
    emb_te: np.ndarray,
    r2d_tr: np.ndarray,
    r2d_te: np.ndarray,
    y: np.ndarray,
    splits: list[dict[str, list[int]]],
    pca_dim: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    n, k = y.shape
    oof = np.zeros((n, k), dtype=np.float32)
    test_preds = np.zeros((len(emb_te), k), dtype=np.float32)

    for sp in splits:
        tr_idx = np.asarray(sp["train"])
        va_idx = np.asarray(sp["val"])
        te_idx = np.asarray(sp["test"])

        pca = PCA(n_components=pca_dim, random_state=42).fit(emb_tr[tr_idx])
        x_tr = np.hstack([pca.transform(emb_tr[tr_idx]), r2d_tr[tr_idx]]).astype(np.float32)
        x_va = np.hstack([pca.transform(emb_tr[va_idx]), r2d_tr[va_idx]]).astype(np.float32)
        x_te = np.hstack([pca.transform(emb_tr[te_idx]), r2d_tr[te_idx]]).astype(np.float32)
        x_sub = np.hstack([pca.transform(emb_te), r2d_te]).astype(np.float32)

        for j in range(k):
            m_tr = ~np.isnan(y[tr_idx, j])
            m_va = ~np.isnan(y[va_idx, j])
            model = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=2000,
                learning_rate=0.025,
                num_leaves=31,
                min_child_samples=35,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.25,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=8,
                verbose=-1,
            )
            model.fit(
                x_tr[m_tr],
                y[tr_idx[m_tr], j],
                eval_set=[(x_va[m_va], y[va_idx[m_va], j])],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            oof[te_idx, j] = model.predict(x_te)
            test_preds[:, j] += model.predict(x_sub) / len(splits)

    return oof, test_preds


def nested_simplex_blend(
    oofs: list[np.ndarray],
    tests: list[np.ndarray],
    y: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
    n, k = y.shape
    m = len(oofs)
    blend_oof = np.zeros((n, k), dtype=np.float32)
    blend_test = np.zeros((len(tests[0]), k), dtype=np.float32)
    avg_w: dict[str, list[float]] = {}

    for j, col in enumerate(REGRESSION_TARGETS):
        fold_ws = []
        for sp in splits:
            te_idx = np.asarray(sp["test"])
            in_idx = np.setdiff1d(np.arange(n), te_idx)
            valid = ~np.isnan(y[in_idx, j])
            in_v = in_idx[valid]
            yt = y[in_v, j]
            P_in = np.column_stack([o[in_v, j] for o in oofs])
            P_te = np.column_stack([o[te_idx, j] for o in oofs])
            P_sub = np.column_stack([t[:, j] for t in tests])

            def obj(w: np.ndarray, _yt: np.ndarray = yt, _p: np.ndarray = P_in) -> float:
                ww = np.maximum(w, 0.0)
                ww = ww / max(ww.sum(), 1e-12)
                return float(np.mean(np.abs(_yt - _p @ ww)))

            res = minimize(
                obj,
                np.ones(m) / m,
                bounds=[(0.0, 1.0)] * m,
                constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
                method="SLSQP",
            )
            w = np.maximum(res.x, 0.0)
            w /= w.sum()
            fold_ws.append(w)
            blend_oof[te_idx, j] = P_te @ w
            blend_test[:, j] += (P_sub @ w) / len(splits)
        avg_w[col] = [round(float(x), 4) for x in np.mean(fold_ws, axis=0)]

    return blend_oof, blend_test, avg_w


def nested_herg_thresholds(
    herg_oof: np.ndarray,
    herg_test: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    n = len(y_tier)
    oof_tier = np.zeros(n, dtype=int)
    t1s, t2s = [], []
    grid1 = np.linspace(22.0, 48.0, 27)
    grid2 = np.linspace(46.0, 74.0, 29)

    for sp in splits:
        te_idx = np.asarray(sp["test"])
        in_idx = np.setdiff1d(np.arange(n), te_idx)
        m = ~np.isnan(y_tier[in_idx])
        yv = y_tier[in_idx[m]].astype(int)
        pv = herg_oof[in_idx[m]]
        best_mcc, best_pair = -1.0, (30.0, 70.0)
        for t1 in grid1:
            for t2 in grid2:
                if t2 <= t1 + 4.0:
                    continue
                mcc = matthews_corrcoef(yv, derive_herg_tier(pv, t1, t2))
                if mcc > best_mcc:
                    best_mcc, best_pair = mcc, (float(t1), float(t2))
        t1s.append(best_pair[0])
        t2s.append(best_pair[1])
        oof_tier[te_idx] = derive_herg_tier(herg_oof[te_idx], *best_pair)

    mean_t = (float(np.mean(t1s)), float(np.mean(t2s)))
    test_tier = derive_herg_tier(herg_test, *mean_t)
    return oof_tier, test_tier, mean_t


def fit_herg_logreg_oof(
    x_tr: np.ndarray, y_tier: np.ndarray, splits: list[dict[str, list[int]]]
) -> float:
    oof = np.zeros(len(y_tier), dtype=int)
    for sp in splits:
        tr_idx = np.asarray(sp["train"])
        va_idx = np.asarray(sp["val"])
        te_idx = np.asarray(sp["test"])
        trva = np.concatenate([tr_idx, va_idx])
        sc = StandardScaler().fit(x_tr[trva])
        x_fit = np.clip(sc.transform(x_tr[trva]), -10, 10)
        x_hold = np.clip(sc.transform(x_tr[te_idx]), -10, 10)
        m = ~np.isnan(y_tier[trva])
        clf = LogisticRegression(C=0.01, max_iter=500).fit(x_fit[m], y_tier[trva[m]].astype(int))
        oof[te_idx] = clf.predict(x_hold)
    m_all = ~np.isnan(y_tier)
    return float(matthews_corrcoef(y_tier[m_all].astype(int), oof[m_all]))


def main() -> None:
    t0 = time.time()
    splits = load_splits()
    train_raw = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    test_raw = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")

    y_df = train_raw[[*REGRESSION_TARGETS, "hERG_Tier"]].copy()
    for c in LOG10_TARGETS:
        y_df[c] = np.log10(y_df[c])
    y_reg = y_df[REGRESSION_TARGETS].to_numpy(dtype=np.float32)
    y_tier = y_df["hERG_Tier"].to_numpy(dtype=np.float32)

    z = np.load(EMBEDDING_CACHE_PATH)
    tr_cls, te_cls = z["train_cls"], z["test_cls"]
    tr_mean, te_mean = z["train_mean"], z["test_mean"]
    tr_both = np.hstack([tr_cls, tr_mean])
    te_both = np.hstack([te_cls, te_mean])

    feats = load_or_build_features()
    tr_2d = signed_log1p(feats["train_rdkit2d"])
    te_2d = signed_log1p(feats["test_rdkit2d"])

    herg_idx = REGRESSION_TARGETS.index("hERG_Inhibition")
    results: dict[str, dict] = {}
    print("=== 1. Representation Ablation (Fixed Ridge alpha=300, 5-Fold Scaffold CV) ===", flush=True)
    for name, xtr, xte in [
        ("UniMol2-1.1B CLS (1536d)", tr_cls, te_cls),
        ("UniMol2-1.1B Mean (1536d)", tr_mean, te_mean),
        ("UniMol2-1.1B CLS+Mean (3072d)", tr_both, te_both),
        ("UniMol2-1.1B CLS + RDKit2D", np.hstack([tr_cls, tr_2d]), np.hstack([te_cls, te_2d])),
        ("UniMol2-1.1B CLS+Mean + RDKit2D", np.hstack([tr_both, tr_2d]), np.hstack([te_both, te_2d])),
    ]:
        oof, _ = fit_ridge_oof(xtr, xte, y_reg, splits, alphas=(300.0,))
        ma = _ma_rae(y_reg, oof, REGRESSION_TARGETS)
        m_valid = ~np.isnan(y_tier)
        mcc30 = float(matthews_corrcoef(y_tier[m_valid].astype(int), derive_herg_tier(oof[m_valid, herg_idx])))
        per = {c: round(_rae(y_reg[~np.isnan(y_reg[:, j]), j], oof[~np.isnan(y_reg[:, j]), j]), 4) for j, c in enumerate(REGRESSION_TARGETS)}
        results[f"ridge300_{name}"] = {"ma_rae": round(ma, 4), "mcc_30_70": round(mcc30, 4), "per_target": per}
        print(f"  {name:35s} | MA-RAE={ma:.4f} | hERG MCC(30/70)={mcc30:.4f} | {per}", flush=True)

    print("\n=== 2. Standalone Heads on Frozen Uni-Mol2 1.1B (5-Fold Scaffold CV) ===", flush=True)
    # 2A. Tuned Ridge (UniMol2 only & +2D)
    oof_r_pure, te_r_pure = fit_ridge_oof(tr_both, te_both, y_reg, splits, alphas=(100, 300, 1000, 3000, 10000))
    oof_r_2d, te_r_2d = fit_ridge_oof(
        np.hstack([tr_both, tr_2d]), np.hstack([te_both, te_2d]), y_reg, splits, alphas=(100, 300, 1000, 3000, 10000)
    )
    print(f"  Tuned Ridge (UniMol2 only)     : MA-RAE={_ma_rae(y_reg, oof_r_pure, REGRESSION_TARGETS):.4f}", flush=True)
    print(f"  Tuned Ridge (UniMol2 + RDKit2D): MA-RAE={_ma_rae(y_reg, oof_r_2d, REGRESSION_TARGETS):.4f}", flush=True)

    # 2B. Multitask GPU Residual L1 MLP (3-seed bag): UniMol2-only AND UniMol2+RDKit2D
    oof_mlp_pure, te_mlp_pure = fit_mlp_oof(tr_both, te_both, y_reg, splits, hidden=512, depth=3, dropout=0.35)
    oof_mlp_2d, te_mlp_2d = fit_mlp_oof(
        np.hstack([tr_both, tr_2d]), np.hstack([te_both, te_2d]), y_reg, splits, hidden=512, depth=3, dropout=0.35
    )
    print(f"  GPU L1 MLP (UniMol2 only)      : MA-RAE={_ma_rae(y_reg, oof_mlp_pure, REGRESSION_TARGETS):.4f}", flush=True)
    print(f"  GPU L1 MLP (UniMol2 + RDKit2D) : MA-RAE={_ma_rae(y_reg, oof_mlp_2d, REGRESSION_TARGETS):.4f}", flush=True)

    # 2C. LightGBM L1 on PCA-128 UniMol2 + RDKit2D
    oof_lgb_2d, te_lgb_2d = fit_lgbm_oof(tr_both, te_both, tr_2d, te_2d, y_reg, splits, pca_dim=128)
    print(f"  LightGBM L1 (PCA128 + RDKit2D) : MA-RAE={_ma_rae(y_reg, oof_lgb_2d, REGRESSION_TARGETS):.4f}", flush=True)

    # 2D. Nested-CV Simplex Blends: Pure UniMol2 (Ridge+MLP) AND UniMol2+2D (Ridge+MLP+LGBM)
    oof_pure_blend, te_pure_blend, w_pure = nested_simplex_blend(
        [oof_r_pure, oof_mlp_pure], [te_r_pure, te_mlp_pure], y_reg, splits
    )
    oof_2d_blend, te_2d_blend, w_2d = nested_simplex_blend(
        [oof_r_2d, oof_mlp_2d, oof_lgb_2d], [te_r_2d, te_mlp_2d, te_lgb_2d], y_reg, splits
    )

    # Track 2 hERG_Tier nested thresholds
    tier_pure_oof, _tier_pure_te, thr_pure = nested_herg_thresholds(
        oof_pure_blend[:, herg_idx], te_pure_blend[:, herg_idx], y_tier, splits
    )
    tier_2d_oof, tier_2d_te, thr_2d = nested_herg_thresholds(
        oof_2d_blend[:, herg_idx], te_2d_blend[:, herg_idx], y_tier, splits
    )
    logreg_mcc = fit_herg_logreg_oof(np.hstack([tr_both, tr_2d]), y_tier, splits)

    for tag, oof_arr, tier_arr, thr in [
        ("frozen_unimol2_pure", oof_pure_blend, tier_pure_oof, thr_pure),
        ("frozen_unimol2_plus_2d", oof_2d_blend, tier_2d_oof, thr_2d),
    ]:
        oof_df = pd.DataFrame(oof_arr, columns=REGRESSION_TARGETS)
        oof_df["hERG_Tier"] = tier_arr
        mdf, hl = evaluate_oof(y_df, oof_df, splits)
        print(f"\n--- {tag} (nested hERG thr={thr[0]:.1f}/{thr[1]:.1f}) ---")
        print_metrics_summary(mdf)
        results[tag] = {
            **hl,
            "herg_thresholds": [round(thr[0], 2), round(thr[1], 2)],
            "per_target": {
                r["target"]: round(float(r["rae"]), 4)
                for _, r in mdf[(mdf["fold"] == "oof") & (mdf["target"].isin(REGRESSION_TARGETS))].iterrows()
            },
        }

    results["heads_summary"] = {
        "ridge_pure_ma_rae": round(_ma_rae(y_reg, oof_r_pure, REGRESSION_TARGETS), 4),
        "ridge_2d_ma_rae": round(_ma_rae(y_reg, oof_r_2d, REGRESSION_TARGETS), 4),
        "mlp_pure_ma_rae": round(_ma_rae(y_reg, oof_mlp_pure, REGRESSION_TARGETS), 4),
        "mlp_2d_ma_rae": round(_ma_rae(y_reg, oof_mlp_2d, REGRESSION_TARGETS), 4),
        "lgbm_2d_ma_rae": round(_ma_rae(y_reg, oof_lgb_2d, REGRESSION_TARGETS), 4),
        "herg_logreg_2d_mcc": round(logreg_mcc, 4),
        "blend_weights_pure": w_pure,
        "blend_weights_2d": w_2d,
        "runtime_s": round(time.time() - t0, 1),
    }

    (EXP_DIR / "frozen_base_metrics.json").write_text(json.dumps(results, indent=2))
    out_oof = pd.concat(
        [
            train_raw[[ID_COL, SMILES_COL]].reset_index(drop=True),
            pd.DataFrame(oof_2d_blend, columns=REGRESSION_TARGETS),
            pd.Series(tier_2d_oof, name="hERG_Tier"),
        ],
        axis=1,
    )
    out_te = pd.concat(
        [
            test_raw[[ID_COL, SMILES_COL]].reset_index(drop=True),
            pd.DataFrame(te_2d_blend, columns=REGRESSION_TARGETS),
            pd.Series(tier_2d_te, name="hERG_Tier"),
        ],
        axis=1,
    )
    out_oof.to_csv(EXP_DIR / "frozen_base_oof.csv", index=False)
    out_te.to_csv(EXP_DIR / "frozen_base_test.csv", index=False)
    print(f"\nSaved frozen base results -> {EXP_DIR / 'frozen_base_metrics.json'} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
