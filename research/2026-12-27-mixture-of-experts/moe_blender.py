"""Explicit Weight-Vector Mixture of Experts (MoE) Blender.

Supports:
  - 5-weight layout: [HLM, MDCK, PPB, RPTEC, hERG]
  - 7-weight layout: [HLM, MDCK, PPB, RPTEC, hERG_C0, hERG_C1, hERG_C2]
  - General models (multiple active weights) and 1-weight Expert models (exactly 1 active weight, 0 elsewhere).
  - Four weighting strategies, all strictly nested inside the 7-fold pure-novel Butina CV (zero outer-val peeking):
      1. `ckpt3_control`: Restored Checkpoint #3 blender (control).
      2. `static`: Positive simplex weights summing to 1, with inner-CV L2 shrinkage.
      3. `diversity`: Positive simplex weights + automatic twin-model correlation penalty `w^T R_+ w` (inner-CV).
      4. `router`: Molecule-conditioned routing using 5 basic molecule traits (size, LogP, TPSA, train similarity, disagreement).
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, matthews_corrcoef

EXP_DIR = Path(__file__).resolve().parent
AUTORESEARCH_DIR = EXP_DIR.parent / "2026-12-22-autoresearch"
CB37_DIR = EXP_DIR.parent / "2026-12-25-coadd-chembl37"

if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

from eval_leaderboard import (  # noqa: E402
    _norm_probs,
    _tl1p_transform,
    bayes_expected_mcc_decode,
    build_family_balanced_probs,
    fit_sparse_ll_probs,
    fit_sparse_pertarget_ensemble,
)
from eval_utils import (  # noqa: E402
    ALL_REG_TARGETS,
    ASSAY_BOUNDS,
    TRACK1_TARGETS,
    evaluate_novel_oof,
    load_canonical_data,
)
from src.config import FEATURES_DIR  # noqa: E402

warnings.filterwarnings("ignore")

SLOTS_5 = ("HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG")
SLOTS_7 = ("HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_C0", "hERG_C1", "hERG_C2")


@dataclass
class MoEModel:
    """One model or 1-weight expert with explicit 5-slot and 7-slot activity masks."""

    name: str
    oof_reg: np.ndarray | None  # (N_nov, 5) or (N_nov, 4), NaN allowed on inactive slots
    test_reg: np.ndarray | None  # (N_te, 5) or (N_te, 4)
    oof_probs: np.ndarray | None  # (N_nov, 3), NaN allowed on inactive class slots
    test_probs: np.ndarray | None  # (N_te, 3)
    mask_5: np.ndarray  # bool (5,)
    mask_7: np.ndarray  # bool (7,)
    is_expert: bool = False
    source: str = "ckpt3"


def load_npz_as_moe(
    path: Path,
    name: str | None = None,
    active_slots_5: list[int] | None = None,
    active_slots_7: list[int] | None = None,
    source: str = "ckpt3",
) -> MoEModel:
    """Load standard .npz prediction file into a MoEModel with explicit 5-slot & 7-slot masks."""
    d = np.load(path)
    nm = name or path.stem
    oof_reg = d["oof_novel"].astype(np.float64) if "oof_novel" in d else None
    test_reg = d["test_pred"].astype(np.float64) if "test_pred" in d else None
    oof_probs = d["herg_probs_novel"].astype(np.float64) if "herg_probs_novel" in d else None
    test_probs = d["herg_probs_test"].astype(np.float64) if "herg_probs_test" in d else None

    has_reg = oof_reg is not None and test_reg is not None
    has_prob = oof_probs is not None and test_probs is not None

    if active_slots_5 is None:
        m5 = np.zeros(5, dtype=bool)
        if has_reg:
            for j in range(4):
                if np.isfinite(oof_reg[:, j]).all():
                    m5[j] = True
        if has_prob and np.isfinite(oof_probs).all():
            m5[4] = True
    else:
        m5 = np.zeros(5, dtype=bool)
        m5[active_slots_5] = True

    if active_slots_7 is None:
        m7 = np.zeros(7, dtype=bool)
        m7[:4] = m5[:4]
        if m5[4]:
            m7[4:7] = True
    else:
        m7 = np.zeros(7, dtype=bool)
        m7[active_slots_7] = True

    is_exp = int(m5.sum()) == 1 or int(m7.sum()) == 1
    return MoEModel(
        name=nm,
        oof_reg=oof_reg,
        test_reg=test_reg,
        oof_probs=oof_probs,
        test_probs=test_probs,
        mask_5=m5,
        mask_7=m7,
        is_expert=is_exp,
        source=source,
    )


def make_single_slot_expert(
    base: MoEModel,
    slot_name: str,
    expert_name: str | None = None,
) -> MoEModel:
    """Lock an existing model to exactly 1 active weight (0 everywhere else)."""
    nm = expert_name or f"{base.name}__{slot_name}"
    m5 = np.zeros(5, dtype=bool)
    m7 = np.zeros(7, dtype=bool)
    if slot_name in TRACK1_TARGETS:
        j = TRACK1_TARGETS.index(slot_name)
        m5[j] = True
        m7[j] = True
    elif slot_name == "hERG":
        m5[4] = True
        m7[4:7] = True
    elif slot_name in ("hERG_C0", "hERG_C1", "hERG_C2"):
        c = int(slot_name[-1])
        m7[4 + c] = True
    else:
        raise ValueError(f"Unknown slot_name: {slot_name}")
    return MoEModel(
        name=nm,
        oof_reg=base.oof_reg,
        test_reg=base.test_reg,
        oof_probs=base.oof_probs,
        test_probs=base.test_probs,
        mask_5=m5,
        mask_7=m7,
        is_expert=True,
        source=base.source,
    )


def load_ckpt3_pool() -> list[MoEModel]:
    """Load the 16 Restored Checkpoint #3 models (verified 0.66 / 0.44 public LB baseline)."""
    pdir = AUTORESEARCH_DIR / "preds"
    files = sorted(p for p in pdir.glob("*.npz") if not p.name.startswith("ablate_"))
    models = [load_npz_as_moe(p, source="ckpt3") for p in files]
    assert len(models) == 16, f"Expected 16 Checkpoint #3 models, got {len(models)}"
    return models


def load_option_a_pool() -> list[MoEModel]:
    """Load the 16 CO-ADD + ChEMBL-37 cf85 Option A models (zero nov35)."""
    cb_map = {
        "causilo_mega_v3": "causilo_mega_v3_cb37",
        "graphgps_cofold_ft": "graphgps_cofold_ft_cb37",
        "kumo_mega_v3": "kumo_mega_v3_cb37",
        "l2_causilo_adme_v2": "l2_causilo_adme_v2_cb37",
        "l2_kumo_adme_v2": "l2_kumo_adme_v2_cb37",
    }
    pdir = AUTORESEARCH_DIR / "preds"
    cb_dir = CB37_DIR / "preds"
    models = []
    for p in sorted(pdir.glob("*.npz")):
        if p.name.startswith("ablate_"):
            continue
        if p.stem in cb_map:
            models.append(load_npz_as_moe(cb_dir / f"{cb_map[p.stem]}.npz", name=p.stem, source="cb37_cf85"))
        else:
            models.append(load_npz_as_moe(p, source="ckpt3"))
    assert len(models) == 16
    return models


# ---------------------------------------------------------------------------
# Basic 5 Molecule Traits for Optional Molecule Router (100% leak-free)
# ---------------------------------------------------------------------------
def compute_molecule_traits(data: dict) -> dict[str, np.ndarray]:
    """Load static traits (MolWt, MolLogP, TPSA) and binary ECFP4 for fold-pure train similarity."""
    all_ids = data["all_ids"]
    n_tr = len(data["train_ids"])
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, len(all_ids), dtype=np.int64)

    df2d = pq.read_table(
        FEATURES_DIR / "rdkit" / "2d-descriptors.parquet",
        columns=["ligand_id", "MolWt", "MolLogP", "TPSA"],
    ).to_pandas().set_index("ligand_id").loc[all_ids]
    static_all = df2d[["MolWt", "MolLogP", "TPSA"]].to_numpy(dtype=np.float64)
    tr_med = np.nanmedian(static_all[:n_tr], axis=0)
    static_all = np.where(np.isfinite(static_all), static_all, tr_med)

    # Binary ECFP4 for exact fold-pure max Tanimoto similarity to fold training set
    tfp = pq.read_table(FEATURES_DIR / "rdkit" / "fingerprints.parquet", columns=["ligand_id", "ecfp4"])
    fp_ids = tfp["ligand_id"].to_pylist()
    pos = {lid: i for i, lid in enumerate(fp_ids)}
    comb = tfp["ecfp4"].combine_chunks()
    flat = comb.values.to_numpy(zero_copy_only=False)
    fp_raw = flat.reshape(len(comb), comb.type.list_size)
    idx_map = np.array([pos[lid] for lid in all_ids], dtype=np.int64)
    fp_bin = (fp_raw[idx_map] > 0).astype(np.float32)

    # Precompute fold-pure max Tanimoto for nov_824 (against fold's train_idx!) and test (against all train!)
    n_nov = len(nov_idx)
    n_te = len(te_idx)
    max_tc_nov = np.zeros(n_nov, dtype=np.float64)
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_pos = {int(r): i for i, r in enumerate(nov_idx)}

    fp_norms = fp_bin.sum(axis=1)
    for k in range(n_folds):
        tr_k = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_k = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        X_va = fp_bin[va_k]
        X_tr = fp_bin[tr_k]
        inter = X_va @ X_tr.T
        union = fp_norms[va_k, None] + fp_norms[None, tr_k] - inter
        tc = inter / np.maximum(union, 1e-6)
        mtc = tc.max(axis=1)
        for row_i, val in zip(va_k, mtc, strict=True):
            max_tc_nov[nov_pos[int(row_i)]] = float(val)

    # Test similarity against all 6,509 training rows
    X_te = fp_bin[te_idx]
    X_tr_all = fp_bin[:n_tr]
    inter_te = X_te @ X_tr_all.T
    union_te = fp_norms[te_idx, None] + fp_norms[None, :n_tr] - inter_te
    max_tc_te = (inter_te / np.maximum(union_te, 1e-6)).max(axis=1).astype(np.float64)

    return {
        "static_nov": static_all[nov_idx],  # (824, 3): MolWt, MolLogP, TPSA
        "static_te": static_all[te_idx],    # (2789, 3)
        "max_tc_nov": max_tc_nov,           # (824,)
        "max_tc_te": max_tc_te,             # (2789,)
    }


# ---------------------------------------------------------------------------
# Core Simplex Optimizers (Static, Diversity Penalty, Molecule Router)
# ---------------------------------------------------------------------------
def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _pred_corr_penalty_matrix(X: np.ndarray) -> np.ndarray:
    """Compute unsupervised twin-model correlation penalty matrix R_+ = max(corr, 0)^2 on training rows."""
    n_m = X.shape[1]
    if n_m <= 1:
        return np.ones((n_m, n_m), dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=0, keepdims=True)
    Xn = Xc / np.maximum(norms, 1e-12)
    R = np.clip(Xn.T @ Xn, -1.0, 1.0)
    R = np.where(np.isfinite(R), R, 0.0)
    np.fill_diagonal(R, 1.0)
    R_pos = np.maximum(R, 0.0) ** 2
    return R_pos


def _prob_corr_penalty_matrix(prob_list: list[np.ndarray]) -> np.ndarray:
    """Unsupervised pairwise correlation matrix for probability models (flattened N*C vectors)."""
    X = np.column_stack([p.reshape(-1) for p in prob_list])
    return _pred_corr_penalty_matrix(X)


def _fit_reg_simplex(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 0.0,
    div_lam: float = 0.0,
    R_pos: np.ndarray | None = None,
) -> np.ndarray:
    """Fit positive simplex weights summing to 1 minimizing smooth-L1/MAE + L2/diversity penalty (analytical grad)."""
    n_m = X.shape[1]
    if n_m == 1:
        return np.ones(1, dtype=np.float64)
    scale = max(float(np.mean(np.abs(y - np.mean(y)))), 1e-6)
    eps = 1e-4 * scale

    def obj_and_grad(logits: np.ndarray) -> tuple[float, np.ndarray]:
        w = _softmax(logits)
        r = X @ w - y
        abs_s = np.sqrt(r * r + eps * eps)
        loss = float(np.mean(abs_s) / scale)
        g_w = (X.T @ (r / abs_s)) / (len(y) * scale)
        if l2 > 0.0:
            diff = w - 1.0 / n_m
            loss += l2 * float(np.sum(diff * diff))
            g_w = g_w + 2.0 * l2 * diff
        if div_lam > 0.0 and R_pos is not None:
            Rw = R_pos @ w
            loss += div_lam * float(w @ Rw)
            g_w = g_w + 2.0 * div_lam * Rw
        g_logits = w * (g_w - float(np.dot(w, g_w)))
        return loss, g_logits

    res = minimize(obj_and_grad, np.zeros(n_m), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return _softmax(res.x)


def _fit_reg_router(
    X: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    w_base: np.ndarray,
    gamma: float = 5.0,
) -> np.ndarray:
    """Fit regularized linear molecule router with exact analytical gradient."""
    n_m = X.shape[1]
    d_z = Z.shape[1]
    if n_m == 1 or not np.isfinite(gamma):
        return np.zeros((d_z, n_m), dtype=np.float64)
    n = len(y)
    scale = max(float(np.mean(np.abs(y - np.mean(y)))), 1e-6)
    eps = 1e-4 * scale
    base_logits = np.log(np.clip(w_base, 1e-4, 1.0))

    def obj_and_grad(theta_flat: np.ndarray) -> tuple[float, np.ndarray]:
        Th = theta_flat.reshape(d_z, n_m)
        S = Z @ Th
        T = np.tanh(S)
        W = _softmax(base_logits[None, :] + 0.5 * T)
        pred = np.sum(W * X, axis=1)
        r = pred - y
        abs_s = np.sqrt(r * r + eps * eps)
        loss = float(np.mean(abs_s) / scale + gamma * np.mean(Th * Th))
        g_pred = (r / abs_s) / (n * scale)
        g_logits = g_pred[:, None] * W * (X - pred[:, None])
        g_S = g_logits * 0.5 * (1.0 - T * T)
        g_Th = Z.T @ g_S + (2.0 * gamma / (d_z * n_m)) * Th
        return loss, g_Th.ravel()

    res = minimize(obj_and_grad, np.zeros(d_z * n_m), jac=True, method="L-BFGS-B", options={"maxiter": 120})
    return res.x.reshape(d_z, n_m)


def _apply_reg_router(X: np.ndarray, Z: np.ndarray, w_base: np.ndarray, Th: np.ndarray) -> np.ndarray:
    base_logits = np.log(np.clip(w_base, 1e-4, 1.0))
    W = _softmax(base_logits[None, :] + 0.5 * np.tanh(Z @ Th))
    return np.sum(W * X, axis=1)


def _fit_herg_5w_simplex(
    prob_list: list[np.ndarray],
    y: np.ndarray,
    l2: float = 0.0,
    div_lam: float = 0.0,
    R_pos: np.ndarray | None = None,
) -> np.ndarray:
    """Fit 1 shared hERG weight per model minimizing 3-class LogLoss + L2/diversity penalty (analytical grad)."""
    n_m = len(prob_list)
    if n_m == 1:
        return np.ones(1, dtype=np.float64)
    n = len(y)
    P_stack = np.stack([_norm_probs(p) for p in prob_list], axis=0)
    P_y = P_stack[:, np.arange(n), y]

    def obj_and_grad(logits: np.ndarray) -> tuple[float, np.ndarray]:
        w = _softmax(logits)
        py = np.clip(w @ P_y, 1e-9, 1.0)
        loss = float(-np.mean(np.log(py)))
        g_w = -(P_y @ (1.0 / py)) / n
        if l2 > 0.0:
            diff = w - 1.0 / n_m
            loss += l2 * float(np.sum(diff * diff))
            g_w = g_w + 2.0 * l2 * diff
        if div_lam > 0.0 and R_pos is not None:
            Rw = R_pos @ w
            loss += div_lam * float(w @ Rw)
            g_w = g_w + 2.0 * div_lam * Rw
        g_logits = w * (g_w - float(np.dot(w, g_w)))
        return loss, g_logits

    res = minimize(obj_and_grad, np.zeros(n_m), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return _softmax(res.x)


def _fit_herg_5w_router(
    prob_list: list[np.ndarray],
    Z: np.ndarray,
    y: np.ndarray,
    w_base: np.ndarray,
    gamma: float = 5.0,
) -> np.ndarray:
    """Fit molecule-conditioned router for 5-weight hERG blending (analytical grad)."""
    n_m = len(prob_list)
    d_z = Z.shape[1]
    if n_m == 1 or not np.isfinite(gamma):
        return np.zeros((d_z, n_m), dtype=np.float64)
    n = len(y)
    P_stack = np.stack([_norm_probs(p) for p in prob_list], axis=1)
    P_y = P_stack[np.arange(n), :, y]
    base_logits = np.log(np.clip(w_base, 1e-4, 1.0))

    def obj_and_grad(theta_flat: np.ndarray) -> tuple[float, np.ndarray]:
        Th = theta_flat.reshape(d_z, n_m)
        T = np.tanh(Z @ Th)
        W = _softmax(base_logits[None, :] + 0.5 * T)
        py = np.clip(np.sum(W * P_y, axis=1), 1e-9, 1.0)
        loss = float(-np.mean(np.log(py)) + gamma * np.mean(Th * Th))
        g_py = -1.0 / (n * py)
        g_logits = g_py[:, None] * W * (P_y - py[:, None])
        g_S = g_logits * 0.5 * (1.0 - T * T)
        g_Th = Z.T @ g_S + (2.0 * gamma / (d_z * n_m)) * Th
        return loss, g_Th.ravel()

    res = minimize(obj_and_grad, np.zeros(d_z * n_m), jac=True, method="L-BFGS-B", options={"maxiter": 120})
    return res.x.reshape(d_z, n_m)


def _apply_herg_5w_router(prob_list: list[np.ndarray], Z: np.ndarray, w_base: np.ndarray, Th: np.ndarray) -> np.ndarray:
    P_stack = np.stack([_norm_probs(p) for p in prob_list], axis=1)
    base_logits = np.log(np.clip(w_base, 1e-4, 1.0))
    W = _softmax(base_logits[None, :] + 0.5 * np.tanh(Z @ Th))
    p = np.einsum("nm,nmc->nc", W, P_stack)
    return _norm_probs(p)


def _fit_herg_7w_ovr(
    class_probs_list: list[list[np.ndarray]],
    y: np.ndarray,
    l2: float = 0.0,
    div_lam: float = 0.0,
    R_list: list[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Fit 3 independent per-class simplex weight vectors via binary cross-entropy (OvR, analytical grad)."""
    n = len(y)
    ws: list[np.ndarray] = []
    for c in range(3):
        P_c = np.column_stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in class_probs_list[c]])
        n_m = P_c.shape[1]
        if n_m == 1:
            ws.append(np.ones(1, dtype=np.float64))
            continue
        yc = (y == c).astype(np.float64)
        Rc = R_list[c] if R_list is not None else None

        def obj_and_grad(logits: np.ndarray) -> tuple[float, np.ndarray]:
            w = _softmax(logits)
            pc = np.clip(P_c @ w, 1e-7, 1.0 - 1e-7)
            loss = -float(np.mean(yc * np.log(pc) + (1.0 - yc) * np.log(1.0 - pc)))
            g_pc = -(yc / pc - (1.0 - yc) / (1.0 - pc)) / n
            g_w = P_c.T @ g_pc
            if l2 > 0.0:
                diff = w - 1.0 / n_m
                loss += l2 * float(np.sum(diff * diff))
                g_w = g_w + 2.0 * l2 * diff
            if div_lam > 0.0 and Rc is not None:
                Rw = Rc @ w
                loss += div_lam * float(w @ Rw)
                g_w = g_w + 2.0 * div_lam * Rw
            return loss, w * (g_w - float(np.dot(w, g_w)))

        res = minimize(obj_and_grad, np.zeros(n_m), jac=True, method="L-BFGS-B", options={"maxiter": 200})
        ws.append(_softmax(res.x))
    return ws


def _fit_herg_7w_joint(
    class_probs_list: list[list[np.ndarray]],
    y: np.ndarray,
    l2: float = 0.0,
    div_lam: float = 0.0,
    R_list: list[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Fit 3 per-class simplex weight vectors jointly minimizing 3-class LogLoss (analytical grad)."""
    n = len(y)
    P_mats = [np.column_stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in class_probs_list[c]]) for c in range(3)]
    dims = [m.shape[1] for m in P_mats]
    offsets = np.cumsum([0] + dims)
    Y_oh = np.eye(3, dtype=np.float64)[y]

    def unpack(x: np.ndarray) -> list[np.ndarray]:
        out = []
        for c in range(3):
            if dims[c] == 1:
                out.append(np.ones(1, dtype=np.float64))
            else:
                out.append(_softmax(x[offsets[c] : offsets[c + 1]]))
        return out

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        ws = unpack(x)
        q_cols = [np.clip(P_mats[c] @ ws[c], 1e-7, 1.0) for c in range(3)]
        Q = np.column_stack(q_cols)
        S = Q.sum(axis=1)
        P = Q / S[:, None]
        loss = float(-np.mean(np.log(np.clip(P[np.arange(n), y], 1e-9, 1.0))))
        g_Q = (1.0 / S[:, None] - Y_oh / Q) / n
        grads = []
        for c in range(3):
            w = ws[c]
            g_w = P_mats[c].T @ g_Q[:, c]
            if l2 > 0.0:
                diff = w - 1.0 / dims[c]
                loss += (l2 / 3.0) * float(np.sum(diff * diff))
                g_w = g_w + (2.0 * l2 / 3.0) * diff
            if div_lam > 0.0 and R_list is not None:
                Rw = R_list[c] @ w
                loss += (div_lam / 3.0) * float(w @ Rw)
                g_w = g_w + (2.0 * div_lam / 3.0) * Rw
            if dims[c] == 1:
                grads.append(np.zeros(1, dtype=np.float64))
            else:
                grads.append(w * (g_w - float(np.dot(w, g_w))))
        return loss, np.concatenate(grads)

    res = minimize(obj_and_grad, np.zeros(sum(dims)), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return unpack(res.x)


def _apply_herg_7w(class_probs_list: list[list[np.ndarray]], ws: list[np.ndarray]) -> np.ndarray:
    p_cols = []
    for c in range(3):
        P_c = np.column_stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in class_probs_list[c]])
        p_cols.append(P_c @ ws[c])
    return _norm_probs(np.column_stack(p_cols))


def _fit_herg_7w_router(
    class_probs_list: list[list[np.ndarray]],
    Z: np.ndarray,
    y: np.ndarray,
    ws_base: list[np.ndarray],
    gamma: float = 5.0,
) -> list[np.ndarray]:
    """Fit molecule-conditioned router for 7-weight joint per-class hERG blending (analytical grad)."""
    n = len(y)
    P_mats = [np.column_stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in class_probs_list[c]]) for c in range(3)]
    dims = [m.shape[1] for m in P_mats]
    d_z = Z.shape[1]
    if not np.isfinite(gamma):
        return [np.zeros((d_z, d), dtype=np.float64) for d in dims]
    base_logits = [np.log(np.clip(w, 1e-4, 1.0)) for w in ws_base]
    sizes = [d_z * d for d in dims]
    offsets = np.cumsum([0] + sizes)
    Y_oh = np.eye(3, dtype=np.float64)[y]

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        Ws, Ts, Ths, q_cols = [], [], [], []
        reg = 0.0
        for c in range(3):
            Th = x[offsets[c] : offsets[c + 1]].reshape(d_z, dims[c])
            T = np.tanh(Z @ Th)
            W = _softmax(base_logits[c][None, :] + 0.5 * T)
            q = np.clip(np.sum(W * P_mats[c], axis=1), 1e-7, 1.0)
            Ths.append(Th)
            Ts.append(T)
            Ws.append(W)
            q_cols.append(q)
            reg += float(np.mean(Th * Th))
        Q = np.column_stack(q_cols)
        S = Q.sum(axis=1)
        P = Q / S[:, None]
        loss = float(-np.mean(np.log(np.clip(P[np.arange(n), y], 1e-9, 1.0))) + (gamma / 3.0) * reg)
        g_Q = (1.0 / S[:, None] - Y_oh / Q) / n
        grads = []
        for c in range(3):
            g_logits = g_Q[:, c : c + 1] * Ws[c] * (P_mats[c] - q_cols[c][:, None])
            g_S = g_logits * 0.5 * (1.0 - Ts[c] * Ts[c])
            g_Th = Z.T @ g_S + (2.0 * gamma / (3.0 * d_z * dims[c])) * Ths[c]
            grads.append(g_Th.ravel())
        return loss, np.concatenate(grads)

    res = minimize(obj_and_grad, np.zeros(sum(sizes)), jac=True, method="L-BFGS-B", options={"maxiter": 120})
    return [res.x[offsets[c] : offsets[c + 1]].reshape(d_z, dims[c]) for c in range(3)]


def _apply_herg_7w_router(
    class_probs_list: list[list[np.ndarray]],
    Z: np.ndarray,
    ws_base: list[np.ndarray],
    Thetas: list[np.ndarray],
) -> np.ndarray:
    p_cols = []
    for c in range(3):
        P_c = np.column_stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in class_probs_list[c]])
        base_logits = np.log(np.clip(ws_base[c], 1e-4, 1.0))
        W = _softmax(base_logits[None, :] + 0.5 * np.tanh(Z @ Thetas[c]))
        p_cols.append(np.sum(W * P_c, axis=1))
    return _norm_probs(np.column_stack(p_cols))


def _probs_to_direct_votes(p: np.ndarray, eps: float = 0.08) -> np.ndarray:
    """Convert model's 3-class probabilities to smoothed hard class votes using zero-param BayesMCC."""
    pred = bayes_expected_mcc_decode(p)
    V = np.full((len(pred), 3), eps / 2.0, dtype=np.float64)
    V[np.arange(len(pred)), pred] = 1.0 - eps
    return V


def _binary_prob_to_vote(p_col: np.ndarray, base_rate: float, eps: float = 0.08) -> np.ndarray:
    """Convert a 1-weight binary class expert's probability to a smoothed binary vote."""
    pred = (p_col >= max(base_rate, 0.25)).astype(np.float64)
    return np.where(pred > 0.5, 1.0 - eps, eps / 2.0)


# ---------------------------------------------------------------------------
# Continuous hERG Bridge Builder (Strictly Inside-Fold)
# ---------------------------------------------------------------------------
def build_nested_herg_bridge(
    models: list[MoEModel],
    data: dict,
    strategy: str = "diversity",
) -> MoEModel:
    """Build a 1-weight hERG expert from continuous hERG_Inhibition regression predictions (strictly nested)."""
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    ht_nov = data["herg_tier"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_nov = len(nov_idx)
    n_te = len(data["test_ids"])

    # Use ONLY models allowed in the hERG slot (mask_5[4]) that have finite continuous hERG_Inhibition (column 4)
    reg_models = [
        m for m in models
        if m.mask_5[4] and m.oof_reg is not None and m.test_reg is not None
        and m.oof_reg.shape[1] >= 5
        and np.isfinite(m.oof_reg[:, 4]).all()
    ]
    X_nov = np.column_stack([m.oof_reg[:, 4] for m in reg_models])
    X_te = np.column_stack([m.test_reg[:, 4] for m in reg_models])

    # Strictly nested continuous hERG blend
    h_oof = np.zeros(n_nov, dtype=np.float64)
    h_te = np.zeros(n_te, dtype=np.float64)
    for k in range(n_folds):
        tr_m = (fold_ids != k) & np.isfinite(y_nov[:, 4])
        va_m = fold_ids == k
        R_pos = _pred_corr_penalty_matrix(X_nov[tr_m])
        w = _fit_reg_simplex(
            X_nov[tr_m], y_nov[tr_m, 4],
            l2=0.02 if strategy == "static" else 0.0,
            div_lam=0.05 if strategy != "static" else 0.0,
            R_pos=R_pos,
        )
        h_oof[va_m] = X_nov[va_m] @ w
        h_te += (X_te @ w) / n_folds

    # Strictly nested logistic calibration from continuous hERG -> 3-class probabilities
    mh = np.isfinite(ht_nov)
    br_oof = np.zeros((n_nov, 3), dtype=np.float64)
    br_te = np.zeros((n_te, 3), dtype=np.float64)
    for k in range(n_folds):
        tr = (fold_ids != k) & mh
        va = fold_ids == k
        lr = LogisticRegression(C=1.0, max_iter=500)
        lr.fit(h_oof[tr, None], ht_nov[tr].astype(int))
        br_oof[va] = lr.predict_proba(h_oof[va, None])
        br_te += lr.predict_proba(h_te[:, None]) / n_folds

    m5 = np.array([False, False, False, False, True], dtype=bool)
    m7 = np.array([False, False, False, False, True, True, True], dtype=bool)
    return MoEModel(
        name="herg_reg_bridge",
        oof_reg=None,
        test_reg=None,
        oof_probs=_norm_probs(br_oof),
        test_probs=_norm_probs(br_te),
        mask_5=m5,
        mask_7=m7,
        is_expert=True,
        source="bridge",
    )


def fit_bridge_inside_fold(
    models: list[MoEModel],
    y_nov: np.ndarray,
    ht_nov: np.ndarray,
    fold_ids: np.ndarray,
    outer_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit continuous hERG_Inhibition -> 3-class logistic bridge STRICTLY inside outer fold `outer_k` (zero second-order leak!).

    Returns (bridge_tr_probs, bridge_va_probs, bridge_te_probs) aligned to:
      - tr_m = (fold_ids != outer_k) & np.isfinite(ht_nov)
      - va_m = (fold_ids == outer_k)
      - full test set
    """
    mh = np.isfinite(ht_nov)
    tr_m = (fold_ids != outer_k) & mh
    va_m = fold_ids == outer_k

    # Strictly respect mask_5[4] so non-hERG 1-weight experts never leak indirectly into the hERG bridge
    reg_models = [
        m for m in models
        if m.mask_5[4] and m.oof_reg is not None and m.test_reg is not None
        and m.oof_reg.shape[1] >= 5
        and np.isfinite(m.oof_reg[:, 4]).all()
    ]
    X_nov = np.column_stack([m.oof_reg[:, 4] for m in reg_models])
    X_te = np.column_stack([m.test_reg[:, 4] for m in reg_models])

    # Build inner-OOF continuous hERG strictly within outer fold k's 6 training folds
    inner_folds = np.unique(fold_ids[fold_ids != outer_k])
    h_in_oof = np.zeros(len(ht_nov), dtype=np.float64)
    for kf in inner_folds:
        im_tr = (fold_ids != outer_k) & (fold_ids != kf) & np.isfinite(y_nov[:, 4])
        im_va = fold_ids == kf
        w_in = _fit_reg_simplex(X_nov[im_tr], y_nov[im_tr, 4], div_lam=0.05, R_pos=_pred_corr_penalty_matrix(X_nov[im_tr]))
        h_in_oof[im_va] = X_nov[im_va] @ w_in

    # Full outer-train regression weights for va_m and test
    tr_reg = (fold_ids != outer_k) & np.isfinite(y_nov[:, 4])
    w_full = _fit_reg_simplex(X_nov[tr_reg], y_nov[tr_reg, 4], div_lam=0.05, R_pos=_pred_corr_penalty_matrix(X_nov[tr_reg]))
    h_va = X_nov[va_m] @ w_full
    h_te = X_te @ w_full

    # Build inner-OOF bridge probs on tr_m strictly within outer fold k's 6 training folds
    br_tr = np.zeros((int(tr_m.sum()), 3), dtype=np.float64)
    tr_idx_pos = np.flatnonzero(tr_m)
    tr_f_sub = fold_ids[tr_m]
    for kf in inner_folds:
        im_tr_sub = tr_f_sub != kf
        im_va_sub = tr_f_sub == kf
        lr_in = LogisticRegression(C=1.0, max_iter=500)
        lr_in.fit(h_in_oof[tr_idx_pos[im_tr_sub], None], ht_nov[tr_idx_pos[im_tr_sub]].astype(int))
        br_tr[im_va_sub] = lr_in.predict_proba(h_in_oof[tr_idx_pos[im_va_sub], None])

    # Fit logistic bridge on all of tr_m for outer validation fold k and test
    lr_full = LogisticRegression(C=1.0, max_iter=500)
    lr_full.fit(h_in_oof[tr_m, None], ht_nov[tr_m].astype(int))
    br_va = lr_full.predict_proba(h_va[:, None])
    br_te = lr_full.predict_proba(h_te[:, None])
    return _norm_probs(br_tr), _norm_probs(br_va), _norm_probs(br_te)


# ---------------------------------------------------------------------------
# Unified Strictly Nested MoE Evaluation Engine
# ---------------------------------------------------------------------------
def evaluate_ckpt3_control(models: list[MoEModel], data: dict, n_boot: int = 500) -> dict:
    """Run exact Restored Checkpoint #3 blender as the control."""
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    ht_nov = data["herg_tier"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]

    pool_dict = {
        m.name: {
            "oof": m.oof_reg,
            "test": m.test_reg,
            "probs": m.oof_probs,
            "probs_te": m.test_probs,
        }
        for m in models
    }
    names = sorted(pool_dict.keys())
    oof_raw = np.stack([pool_dict[n]["oof"] for n in names], axis=1)
    te_raw = np.stack([pool_dict[n]["test"] for n in names], axis=1)
    ens_oof, ens_te, w_acc = fit_sparse_pertarget_ensemble(oof_raw, y_nov, fold_ids, n_folds, te_raw=te_raw)
    m_t1 = evaluate_novel_oof(ens_oof, data, n_boot=n_boot)

    prob_names = [n for n in names if pool_dict[n]["probs"] is not None]
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)
    _, _, bridge_oof, bridge_te, _ = build_family_balanced_probs(
        pool_dict, names, ens_oof, ht_nov, fold_ids, n_folds, ens_te=ens_te
    )
    all_p_oof = [pool_dict[n]["probs"] for n in prob_names] + [bridge_oof]
    all_p_te = [pool_dict[n]["probs_te"] for n in prob_names] + [bridge_te]

    p_sh_oof, p_sh_te = fit_sparse_ll_probs(
        all_p_oof, ht_nov, fold_ids, n_folds, prob_list_te=all_p_te, max_ll_gap=0.028, l2=0.04
    )
    p_ll_oof, p_ll_te = fit_sparse_ll_probs(
        all_p_oof, ht_nov, fold_ids, n_folds, prob_list_te=all_p_te, max_ll_gap=1.0, l2=0.0
    )

    out = {}
    for key, po, pt in (("ckpt3_sparse_sh", p_sh_oof, p_sh_te), ("ckpt3_full_ll", p_ll_oof, p_ll_te)):
        sel_oof = bayes_expected_mcc_decode(po)
        sel_te = bayes_expected_mcc_decode(pt)
        ll = float(log_loss(yt, _norm_probs(po[mh])))
        ev = evaluate_novel_oof(ens_oof, data, herg_tier_pred=sel_oof, n_boot=n_boot)
        out[key] = {
            "MA_RAE": m_t1["MA_RAE"],
            "MA_RAE_se": m_t1["MA_RAE_boot_se"],
            "HLM": m_t1["HLM_CLint"],
            "MDCK": m_t1["MDCK-MDR1_Papp"],
            "PPB": m_t1["PPB_fu"],
            "RPTEC": m_t1["RPTEC_Cytotoxicity"],
            "LL": ll,
            "MCC": ev["hERG_MCC"],
            "MCC_se": ev["hERG_MCC_boot_se"],
            "Argmax_MCC": float(matthews_corrcoef(yt, po[mh].argmax(1))),
            "MacroF1": float(f1_score(yt, sel_oof[mh], average="macro")),
            "ens_oof": ens_oof[:, :4],
            "ens_te": ens_te[:, :4],
            "probs_oof": po,
            "probs_te": pt,
            "sel_oof": sel_oof,
            "sel_te": sel_te,
        }
    return out


def fit_moe_regression(
    models: list[MoEModel],
    data: dict,
    strategy: str = "diversity",  # "static" | "diversity" | "router" | "router_forced"
    traits: dict | None = None,
    use_tl1p_hlm: bool = True,
    prune_rel_gap: float | None = None,
    n_boot: int = 500,
) -> dict:
    """Strictly nested 7-fold MoE regression across the 4 Track-1 targets with explicit weight vectors."""
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_nov = len(nov_idx)
    n_te = len(data["test_ids"])
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]

    ens_oof = np.zeros((n_nov, 5), dtype=np.float64)
    ens_te = np.zeros((n_te, 5), dtype=np.float64)
    weights_mat = np.zeros((len(models), 4), dtype=np.float64)
    chosen_reg: dict[str, list[float]] = {col: [] for col in TRACK1_TARGETS}

    l2_grid = (0.0, 0.01, 0.03, 0.08, 0.20)
    div_grid = (0.0, 0.01, 0.03, 0.08, 0.18, 0.35)
    gamma_grid = (1.0, 3.0, 10.0, 30.0, float("inf")) if strategy == "router" else (0.3, 1.0, 3.0, 10.0)

    for j, col in enumerate(TRACK1_TARGETS):
        active_idx = [i for i, m in enumerate(models) if m.mask_5[j] and m.oof_reg is not None]
        assert len(active_idx) >= 1, f"No active models for {col}"
        n_a = len(active_idx)
        X_nov_raw = np.column_stack([models[i].oof_reg[:, j] for i in active_idx])
        X_te_raw = np.column_stack([models[i].test_reg[:, j] for i in active_idx])

        for k in range(n_folds):
            tr_m = (fold_ids != k) & np.isfinite(y_nov[:, j])
            va_m = fold_ids == k
            tr_folds = fold_ids[tr_m]

            # Strictly inside-fold TL-1p calibration on HLM_CLint
            if j == 0 and use_tl1p_hlm:
                X_tr = np.zeros((int(tr_m.sum()), n_a), dtype=np.float64)
                X_va = np.zeros((int(va_m.sum()), n_a), dtype=np.float64)
                X_te_k = np.zeros((n_te, n_a), dtype=np.float64)
                for mi in range(n_a):
                    res = minimize_scalar(
                        lambda b: float(np.mean(np.abs(y_nov[tr_m, 0] - _tl1p_transform(X_nov_raw[tr_m, mi], b, lo_hlm, hi_hlm)))),
                        bounds=(0.05, 2.5),
                        method="bounded",
                    )
                    bk = float(res.x)
                    X_tr[:, mi] = _tl1p_transform(X_nov_raw[tr_m, mi], bk, lo_hlm, hi_hlm)
                    X_va[:, mi] = _tl1p_transform(X_nov_raw[va_m, mi], bk, lo_hlm, hi_hlm)
                    X_te_k[:, mi] = _tl1p_transform(X_te_raw[:, mi], bk, lo_hlm, hi_hlm)
            else:
                X_tr = X_nov_raw[tr_m]
                X_va = X_nov_raw[va_m]
                X_te_k = X_te_raw

            y_tr = y_nov[tr_m, j]
            if prune_rel_gap is not None and n_a > 5:
                maes_k = np.mean(np.abs(X_tr - y_tr[:, None]), axis=0)
                order_k = np.argsort(maes_k)
                keep_loc = np.sort(order_k[maes_k[order_k] <= maes_k[order_k[0]] * (1.0 + prune_rel_gap)])
                if len(keep_loc) < min(6, n_a):
                    keep_loc = np.sort(order_k[: min(6, n_a)])
            else:
                keep_loc = np.arange(n_a, dtype=np.int64)

            X_tr_s = X_tr[:, keep_loc]
            X_va_s = X_va[:, keep_loc]
            X_te_s = X_te_k[:, keep_loc]
            R_pos = _pred_corr_penalty_matrix(X_tr_s)

            # Inner nested CV strictly inside outer fold k's 6 training folds (ZERO outer-val peeking!)
            inner_folds = np.unique(tr_folds)
            if strategy == "auto":
                # Strictly inside-fold selection over BOTH static L2 and diversity penalty (zero outer peeking!)
                best_cfg: tuple[str, float] = ("static", 0.0)
                best_sc = np.inf
                for cand in l2_grid:
                    in_pred = np.zeros_like(y_tr)
                    for kf in inner_folds:
                        im_tr = tr_folds != kf
                        im_va = tr_folds == kf
                        w_in = _fit_reg_simplex(X_tr_s[im_tr], y_tr[im_tr], l2=cand)
                        in_pred[im_va] = X_tr_s[im_va] @ w_in
                    sc = float(np.mean(np.abs(y_tr - in_pred)))
                    if sc < best_sc:
                        best_sc, best_cfg = sc, ("static", cand)
                for cand in div_grid[1:]:
                    in_pred = np.zeros_like(y_tr)
                    for kf in inner_folds:
                        im_tr = tr_folds != kf
                        im_va = tr_folds == kf
                        R_in = _pred_corr_penalty_matrix(X_tr_s[im_tr])
                        w_in = _fit_reg_simplex(X_tr_s[im_tr], y_tr[im_tr], div_lam=cand, R_pos=R_in)
                        in_pred[im_va] = X_tr_s[im_va] @ w_in
                    sc = float(np.mean(np.abs(y_tr - in_pred)))
                    if sc < best_sc:
                        best_sc, best_cfg = sc, ("diversity", cand)
                if best_cfg[0] == "static":
                    w_k = _fit_reg_simplex(X_tr_s, y_tr, l2=best_cfg[1])
                else:
                    w_k = _fit_reg_simplex(X_tr_s, y_tr, div_lam=best_cfg[1], R_pos=R_pos)
                chosen_reg[col].append(best_cfg[1] if best_cfg[0] == "diversity" else -best_cfg[1])
                pred_va = X_va_s @ w_k
                pred_te = X_te_s @ w_k
            elif strategy == "static":
                best_l2, best_sc = 0.0, np.inf
                for cand in l2_grid:
                    in_pred = np.zeros_like(y_tr)
                    for kf in inner_folds:
                        im_tr = tr_folds != kf
                        im_va = tr_folds == kf
                        w_in = _fit_reg_simplex(X_tr_s[im_tr], y_tr[im_tr], l2=cand)
                        in_pred[im_va] = X_tr_s[im_va] @ w_in
                    sc = float(np.mean(np.abs(y_tr - in_pred)))
                    if sc < best_sc:
                        best_sc, best_l2 = sc, cand
                w_k = _fit_reg_simplex(X_tr_s, y_tr, l2=best_l2)
                chosen_reg[col].append(best_l2)
                pred_va = X_va_s @ w_k
                pred_te = X_te_s @ w_k
            else:
                # Fit diversity-penalized base weights via inner CV
                best_lam, best_sc = 0.0, np.inf
                for cand in div_grid:
                    in_pred = np.zeros_like(y_tr)
                    for kf in inner_folds:
                        im_tr = tr_folds != kf
                        im_va = tr_folds == kf
                        R_in = _pred_corr_penalty_matrix(X_tr_s[im_tr])
                        w_in = _fit_reg_simplex(X_tr_s[im_tr], y_tr[im_tr], div_lam=cand, R_pos=R_in)
                        in_pred[im_va] = X_tr_s[im_va] @ w_in
                    sc = float(np.mean(np.abs(y_tr - in_pred)))
                    if sc < best_sc:
                        best_sc, best_lam = sc, cand
                w_k = _fit_reg_simplex(X_tr_s, y_tr, div_lam=best_lam, R_pos=R_pos)

                if strategy in ("router", "router_forced"):
                    assert traits is not None
                    Z_tr_raw = np.column_stack([
                        traits["static_nov"][tr_m],
                        traits["max_tc_nov"][tr_m],
                        X_tr_s.std(axis=1),
                    ])
                    Z_va_raw = np.column_stack([
                        traits["static_nov"][va_m],
                        traits["max_tc_nov"][va_m],
                        X_va_s.std(axis=1),
                    ])
                    Z_te_raw = np.column_stack([
                        traits["static_te"],
                        traits["max_tc_te"],
                        X_te_s.std(axis=1),
                    ])
                    z_mu = Z_tr_raw.mean(axis=0, keepdims=True)
                    z_sd = np.maximum(Z_tr_raw.std(axis=0, keepdims=True), 1e-6)
                    Z_tr = np.clip((Z_tr_raw - z_mu) / z_sd, -3.0, 3.0)
                    Z_va = np.clip((Z_va_raw - z_mu) / z_sd, -3.0, 3.0)
                    Z_te = np.clip((Z_te_raw - z_mu) / z_sd, -3.0, 3.0)

                    best_g, best_gsc = gamma_grid[-1], np.inf
                    for g in gamma_grid:
                        in_pred = np.zeros_like(y_tr)
                        for kf in inner_folds:
                            im_tr = tr_folds != kf
                            im_va = tr_folds == kf
                            R_in = _pred_corr_penalty_matrix(X_tr_s[im_tr])
                            w_in = _fit_reg_simplex(X_tr_s[im_tr], y_tr[im_tr], div_lam=best_lam, R_pos=R_in)
                            Th_in = _fit_reg_router(X_tr_s[im_tr], Z_tr[im_tr], y_tr[im_tr], w_in, gamma=g)
                            in_pred[im_va] = _apply_reg_router(X_tr_s[im_va], Z_tr[im_va], w_in, Th_in)
                        sc = float(np.mean(np.abs(y_tr - in_pred)))
                        if sc < best_gsc:
                            best_gsc, best_g = sc, g
                    Th_k = _fit_reg_router(X_tr_s, Z_tr, y_tr, w_k, gamma=best_g)
                    chosen_reg[col].append(best_g)
                    pred_va = _apply_reg_router(X_va_s, Z_va, w_k, Th_k)
                    pred_te = _apply_reg_router(X_te_s, Z_te, w_k, Th_k)
                else:
                    chosen_reg[col].append(best_lam)
                    pred_va = X_va_s @ w_k
                    pred_te = X_te_s @ w_k

            if j == 3:
                pred_va = np.clip(pred_va, 0.0, 99.0)
                pred_te = np.clip(pred_te, 0.0, 99.0)
            ens_oof[va_m, j] = pred_va
            ens_te[:, j] += pred_te / n_folds
            for pos_s, loc_i in enumerate(keep_loc):
                weights_mat[active_idx[loc_i], j] += w_k[pos_s] / n_folds

    m = evaluate_novel_oof(ens_oof, data, n_boot=n_boot)
    return {
        "MA_RAE": m["MA_RAE"],
        "MA_RAE_se": m["MA_RAE_boot_se"],
        "HLM": m["HLM_CLint"],
        "MDCK": m["MDCK-MDR1_Papp"],
        "PPB": m["PPB_fu"],
        "RPTEC": m["RPTEC_Cytotoxicity"],
        "ens_oof": ens_oof,
        "ens_te": ens_te,
        "weights": weights_mat,
        "chosen_reg": chosen_reg,
    }


def fit_moe_herg(
    models: list[MoEModel],
    data: dict,
    layout: str = "5w",          # "5w" | "7w_joint" | "7w_ovr" | "7w_vote"
    strategy: str = "diversity", # "static" | "diversity" | "router" | "router_forced"
    traits: dict | None = None,
    include_bridge: bool = True,
    n_boot: int = 500,
) -> dict:
    """Strictly nested 7-fold MoE hERG classification for 5-weight and 7-weight layouts."""
    nov_idx = data["novel_idx"]
    ht_nov = data["herg_tier"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_nov = len(nov_idx)
    n_te = len(data["test_ids"])
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)

    all_models = list(models)
    if include_bridge and not any(m.name == "herg_reg_bridge" for m in all_models):
        bridge = build_nested_herg_bridge(all_models, data, strategy=("static" if strategy == "static" else "diversity"))
        all_models.append(bridge)

    l2_grid = (0.0, 0.02, 0.06, 0.15, 0.35)
    div_grid = (0.0, 0.02, 0.06, 0.15, 0.30, 0.60)
    gamma_grid = (2.0, 6.0, 20.0, 60.0, float("inf")) if strategy == "router" else (0.5, 2.0, 6.0, 20.0)

    probs_oof = np.zeros((n_nov, 3), dtype=np.float64)
    probs_te = np.zeros((n_te, 3), dtype=np.float64)
    chosen_reg: list[float] = []

    if layout == "5w":
        active_idx = [i for i, m in enumerate(all_models) if m.mask_5[4] and m.oof_probs is not None]
        weights_out = np.zeros((len(all_models), 1), dtype=np.float64)
        p_oof_list = [_norm_probs(all_models[i].oof_probs) for i in active_idx]
        p_te_list = [_norm_probs(all_models[i].test_probs) for i in active_idx]

        # Disagreement trait = mean std across active models' predicted class probabilities
        P_all_nov = np.stack(p_oof_list, axis=0)  # (M, N, 3)
        P_all_te = np.stack(p_te_list, axis=0)
        dis_nov = P_all_nov.std(axis=0).mean(axis=1)
        dis_te = P_all_te.std(axis=0).mean(axis=1)

        for k in range(n_folds):
            tr_m = (fold_ids != k) & mh
            va_m = fold_ids == k
            y_tr = ht_nov[tr_m].astype(int)
            tr_folds = fold_ids[tr_m]
            inner_folds = np.unique(tr_folds)
            p_tr_l = [p[tr_m] for p in p_oof_list]
            p_va_l = [p[va_m] for p in p_oof_list]
            R_pos = _prob_corr_penalty_matrix(p_tr_l)

            if strategy == "static":
                best_l2, best_ll = 0.0, np.inf
                for cand in l2_grid:
                    in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                    for kf in inner_folds:
                        im_tr = tr_folds != kf
                        im_va = tr_folds == kf
                        w_in = _fit_herg_5w_simplex([p[im_tr] for p in p_tr_l], y_tr[im_tr], l2=cand)
                        in_p[im_va] = _norm_probs(sum(wi * pi[im_va] for wi, pi in zip(w_in, p_tr_l, strict=True)))
                    ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                    if ll_c < best_ll:
                        best_ll, best_l2 = ll_c, cand
                w_k = _fit_herg_5w_simplex(p_tr_l, y_tr, l2=best_l2)
                chosen_reg.append(best_l2)
                probs_oof[va_m] = _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_va_l, strict=True)))
                probs_te += _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_te_list, strict=True))) / n_folds
            else:
                best_lam, best_ll = 0.0, np.inf
                for cand in div_grid:
                    in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                    for kf in inner_folds:
                        im_tr = tr_folds != kf
                        im_va = tr_folds == kf
                        R_in = _prob_corr_penalty_matrix([p[im_tr] for p in p_tr_l])
                        w_in = _fit_herg_5w_simplex([p[im_tr] for p in p_tr_l], y_tr[im_tr], div_lam=cand, R_pos=R_in)
                        in_p[im_va] = _norm_probs(sum(wi * pi[im_va] for wi, pi in zip(w_in, p_tr_l, strict=True)))
                    ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                    if ll_c < best_ll:
                        best_ll, best_lam = ll_c, cand
                w_k = _fit_herg_5w_simplex(p_tr_l, y_tr, div_lam=best_lam, R_pos=R_pos)

                if strategy in ("router", "router_forced"):
                    assert traits is not None
                    Z_tr_raw = np.column_stack([traits["static_nov"][tr_m], traits["max_tc_nov"][tr_m], dis_nov[tr_m]])
                    Z_va_raw = np.column_stack([traits["static_nov"][va_m], traits["max_tc_nov"][va_m], dis_nov[va_m]])
                    Z_te_raw = np.column_stack([traits["static_te"], traits["max_tc_te"], dis_te])
                    z_mu = Z_tr_raw.mean(axis=0, keepdims=True)
                    z_sd = np.maximum(Z_tr_raw.std(axis=0, keepdims=True), 1e-6)
                    Z_tr = np.clip((Z_tr_raw - z_mu) / z_sd, -3.0, 3.0)
                    Z_va = np.clip((Z_va_raw - z_mu) / z_sd, -3.0, 3.0)
                    Z_te = np.clip((Z_te_raw - z_mu) / z_sd, -3.0, 3.0)

                    best_g, best_gll = gamma_grid[-1], np.inf
                    for g in gamma_grid:
                        in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                        for kf in inner_folds:
                            im_tr = tr_folds != kf
                            im_va = tr_folds == kf
                            R_in = _prob_corr_penalty_matrix([p[im_tr] for p in p_tr_l])
                            w_in = _fit_herg_5w_simplex([p[im_tr] for p in p_tr_l], y_tr[im_tr], div_lam=best_lam, R_pos=R_in)
                            Th_in = _fit_herg_5w_router([p[im_tr] for p in p_tr_l], Z_tr[im_tr], y_tr[im_tr], w_in, gamma=g)
                            in_p[im_va] = _apply_herg_5w_router([p[im_va] for p in p_tr_l], Z_tr[im_va], w_in, Th_in)
                        ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                        if ll_c < best_gll:
                            best_gll, best_g = ll_c, g
                    Th_k = _fit_herg_5w_router(p_tr_l, Z_tr, y_tr, w_k, gamma=best_g)
                    chosen_reg.append(best_g)
                    probs_oof[va_m] = _apply_herg_5w_router(p_va_l, Z_va, w_k, Th_k)
                    probs_te += _apply_herg_5w_router(p_te_list, Z_te, w_k, Th_k) / n_folds
                else:
                    chosen_reg.append(best_lam)
                    probs_oof[va_m] = _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_va_l, strict=True)))
                    probs_te += _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_te_list, strict=True))) / n_folds

            for loc_i, glob_i in enumerate(active_idx):
                weights_out[glob_i, 0] += w_k[loc_i] / n_folds
    else:
        # 7-weight layout: slots 4, 5, 6 correspond to hERG_C0, hERG_C1, hERG_C2
        active_by_c = [
            [i for i, m in enumerate(all_models) if m.mask_7[4 + c] and m.oof_probs is not None]
            for c in range(3)
        ]
        weights_out = np.zeros((len(all_models), 3), dtype=np.float64)
        is_vote = layout == "7w_vote"
        is_ovr = layout == "7w_ovr"

        # Precompute per-class probability or direct-vote columns for each active model
        class_oof: list[list[np.ndarray]] = [[], [], []]
        class_te: list[list[np.ndarray]] = [[], [], []]
        for c in range(3):
            for i in active_by_c[c]:
                m = all_models[i]
                if not is_vote:
                    if int(m.mask_7[4:7].sum()) == 3:
                        po = _norm_probs(m.oof_probs)[:, c]
                        pt = _norm_probs(m.test_probs)[:, c]
                    else:
                        po = np.clip(m.oof_probs[:, c], 1e-6, 1.0 - 1e-6)
                        pt = np.clip(m.test_probs[:, c], 1e-6, 1.0 - 1e-6)
                else:
                    if int(m.mask_7[4:7].sum()) == 3:
                        po = _probs_to_direct_votes(m.oof_probs)[:, c]
                        pt = _probs_to_direct_votes(m.test_probs)[:, c]
                    else:
                        # Fixed 0.33 threshold for 1-weight binary vote (zero outer label access!)
                        po = _binary_prob_to_vote(m.oof_probs[:, c], 0.33)
                        pt = _binary_prob_to_vote(m.test_probs[:, c], 0.33)
                class_oof[c].append(po)
                class_te[c].append(pt)

        # Disagreement trait across active per-class columns
        dis_nov = np.mean([np.stack(class_oof[c], axis=0).std(axis=0) for c in range(3)], axis=0)
        dis_te = np.mean([np.stack(class_te[c], axis=0).std(axis=0) for c in range(3)], axis=0)
        fit_fn = _fit_herg_7w_ovr if is_ovr else _fit_herg_7w_joint

        for k in range(n_folds):
            tr_m = (fold_ids != k) & mh
            va_m = fold_ids == k
            y_tr = ht_nov[tr_m].astype(int)
            tr_folds = fold_ids[tr_m]
            inner_folds = np.unique(tr_folds)

            c_tr = [[p[tr_m] for p in class_oof[c]] for c in range(3)]
            c_va = [[p[va_m] for p in class_oof[c]] for c in range(3)]
            R_list = [_pred_corr_penalty_matrix(np.column_stack(c_tr[c])) for c in range(3)]

            if strategy == "static":
                best_l2, best_ll = 0.0, np.inf
                for cand in l2_grid:
                    in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                    for kf in inner_folds:
                        im_tr = tr_folds != kf
                        im_va = tr_folds == kf
                        ws_in = fit_fn([[p[im_tr] for p in c_tr[c]] for c in range(3)], y_tr[im_tr], l2=cand)
                        in_p[im_va] = _apply_herg_7w([[p[im_va] for p in c_tr[c]] for c in range(3)], ws_in)
                    ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                    if ll_c < best_ll:
                        best_ll, best_l2 = ll_c, cand
                ws_k = fit_fn(c_tr, y_tr, l2=best_l2)
                chosen_reg.append(best_l2)
                probs_oof[va_m] = _apply_herg_7w(c_va, ws_k)
                probs_te += _apply_herg_7w(class_te, ws_k) / n_folds
            else:
                best_lam, best_ll = 0.0, np.inf
                for cand in div_grid:
                    in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                    for kf in inner_folds:
                        im_tr = tr_folds != kf
                        im_va = tr_folds == kf
                        R_in = [_pred_corr_penalty_matrix(np.column_stack([p[im_tr] for p in c_tr[c]])) for c in range(3)]
                        ws_in = fit_fn(
                            [[p[im_tr] for p in c_tr[c]] for c in range(3)],
                            y_tr[im_tr], div_lam=cand, R_list=R_in,
                        )
                        in_p[im_va] = _apply_herg_7w([[p[im_va] for p in c_tr[c]] for c in range(3)], ws_in)
                    ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                    if ll_c < best_ll:
                        best_ll, best_lam = ll_c, cand
                ws_k = fit_fn(c_tr, y_tr, div_lam=best_lam, R_list=R_list)

                if strategy in ("router", "router_forced"):
                    assert traits is not None
                    Z_tr_raw = np.column_stack([traits["static_nov"][tr_m], traits["max_tc_nov"][tr_m], dis_nov[tr_m]])
                    Z_va_raw = np.column_stack([traits["static_nov"][va_m], traits["max_tc_nov"][va_m], dis_nov[va_m]])
                    Z_te_raw = np.column_stack([traits["static_te"], traits["max_tc_te"], dis_te])
                    z_mu = Z_tr_raw.mean(axis=0, keepdims=True)
                    z_sd = np.maximum(Z_tr_raw.std(axis=0, keepdims=True), 1e-6)
                    Z_tr = np.clip((Z_tr_raw - z_mu) / z_sd, -3.0, 3.0)
                    Z_va = np.clip((Z_va_raw - z_mu) / z_sd, -3.0, 3.0)
                    Z_te = np.clip((Z_te_raw - z_mu) / z_sd, -3.0, 3.0)

                    best_g, best_gll = gamma_grid[-1], np.inf
                    for g in gamma_grid:
                        in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                        for kf in inner_folds:
                            im_tr = tr_folds != kf
                            im_va = tr_folds == kf
                            R_in = [_pred_corr_penalty_matrix(np.column_stack([p[im_tr] for p in c_tr[c]])) for c in range(3)]
                            ws_in = fit_fn(
                                [[p[im_tr] for p in c_tr[c]] for c in range(3)],
                                y_tr[im_tr], div_lam=best_lam, R_list=R_in,
                            )
                            Th_in = _fit_herg_7w_router(
                                [[p[im_tr] for p in c_tr[c]] for c in range(3)],
                                Z_tr[im_tr], y_tr[im_tr], ws_in, gamma=g,
                            )
                            in_p[im_va] = _apply_herg_7w_router(
                                [[p[im_va] for p in c_tr[c]] for c in range(3)],
                                Z_tr[im_va], ws_in, Th_in,
                            )
                        ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                        if ll_c < best_gll:
                            best_gll, best_g = ll_c, g
                    Th_k = _fit_herg_7w_router(c_tr, Z_tr, y_tr, ws_k, gamma=best_g)
                    chosen_reg.append(best_g)
                    probs_oof[va_m] = _apply_herg_7w_router(c_va, Z_va, ws_k, Th_k)
                    probs_te += _apply_herg_7w_router(class_te, Z_te, ws_k, Th_k) / n_folds
                else:
                    chosen_reg.append(best_lam)
                    probs_oof[va_m] = _apply_herg_7w(c_va, ws_k)
                    probs_te += _apply_herg_7w(class_te, ws_k) / n_folds

            for c in range(3):
                for loc_i, glob_i in enumerate(active_by_c[c]):
                    weights_out[glob_i, c] += ws_k[c][loc_i] / n_folds

    probs_oof = _norm_probs(probs_oof)
    probs_te = _norm_probs(probs_te)
    sel_oof = bayes_expected_mcc_decode(probs_oof)
    sel_te = bayes_expected_mcc_decode(probs_te)
    arg_oof = probs_oof.argmax(axis=1)

    dummy_reg = np.zeros((n_nov, 5), dtype=np.float64)
    ev = evaluate_novel_oof(dummy_reg, data, herg_tier_pred=sel_oof, n_boot=n_boot)
    ll = float(log_loss(yt, probs_oof[mh], labels=[0, 1, 2]))
    f1 = float(f1_score(yt, sel_oof[mh], average="macro"))
    arg_mcc = float(matthews_corrcoef(yt, arg_oof[mh]))

    return {
        "LL": ll,
        "MCC": ev["hERG_MCC"],
        "MCC_se": ev["hERG_MCC_boot_se"],
        "Argmax_MCC": arg_mcc,
        "MacroF1": f1,
        "probs_oof": probs_oof,
        "probs_te": probs_te,
        "sel_oof": sel_oof,
        "sel_te": sel_te,
        "weights": weights_out,
        "model_names": [m.name for m in all_models],
        "chosen_reg": chosen_reg,
    }


def format_weight_table(models: list[MoEModel], reg_w: np.ndarray, herg_res: dict, layout: str) -> str:
    """Format explicit 5-weight or 7-weight matrix for every model in the pool."""
    h_names = herg_res["model_names"]
    h_w = herg_res["weights"]
    h_map = {nm: h_w[i] for i, nm in enumerate(h_names)}

    if layout == "5w":
        header = f"{'Model':34s} | {'Type':6s} | {'HLM':>5s} {'MDCK':>5s} {'PPB':>5s} {'RPTEC':>5s} | {'hERG':>5s}"
    else:
        header = f"{'Model':34s} | {'Type':6s} | {'HLM':>5s} {'MDCK':>5s} {'PPB':>5s} {'RPTEC':>5s} | {'C0':>5s} {'C1':>5s} {'C2':>5s}"
    lines = [header, "-" * len(header)]

    seen = set()
    for i, m in enumerate(models):
        seen.add(m.name)
        tag = "1w-EXP" if m.is_expert else "GEN"
        rw = reg_w[i]
        hw = h_map.get(m.name, np.zeros(1 if layout == "5w" else 3))
        if layout == "5w":
            lines.append(
                f"{m.name:34s} | {tag:6s} | {rw[0]:5.2f} {rw[1]:5.2f} {rw[2]:5.2f} {rw[3]:5.2f} | {hw[0]:5.2f}"
            )
        else:
            lines.append(
                f"{m.name:34s} | {tag:6s} | {rw[0]:5.2f} {rw[1]:5.2f} {rw[2]:5.2f} {rw[3]:5.2f} | "
                f"{hw[0]:5.2f} {hw[1]:5.2f} {hw[2]:5.2f}"
            )
    for nm, hw in h_map.items():
        if nm in seen:
            continue
        if layout == "5w":
            lines.append(f"{nm:34s} | {'1w-EXP':6s} |  0.00  0.00  0.00  0.00 | {hw[0]:5.2f}")
        else:
            lines.append(
                f"{nm:34s} | {'1w-EXP':6s} |  0.00  0.00  0.00  0.00 | {hw[0]:5.2f} {hw[1]:5.2f} {hw[2]:5.2f}"
            )
    return "\n".join(lines)
