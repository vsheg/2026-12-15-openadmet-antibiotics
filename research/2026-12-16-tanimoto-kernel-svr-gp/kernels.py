import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import matthews_corrcoef, pairwise_distances
from sklearn.preprocessing import StandardScaler, normalize

from src.metrics import derive_herg_tier

FP_KERNEL_NAMES = ["morgan_bin", "morgan_bin_maccs", "morgan_cnt", "fp_combo"]
LINEAR_FP_TYPES = ["morgan_bin_maccs", "morgan_cnt_log1p_maccs"]


def tanimoto_binary(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Jaccard/Tanimoto similarity kernel for binary fingerprint matrices."""
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    dot = a32 @ b32.T
    sa = a32.sum(axis=1)[:, None]
    sb = b32.sum(axis=1)[None, :]
    denom = sa + sb - dot + 1e-12
    return np.clip(dot / denom, 0.0, 1.0).astype(np.float32)


def tanimoto_continuous(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact continuous Tanimoto PSD kernel for non-negative count fingerprints."""
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    dot = a32 @ b32.T
    na = (a32 * a32).sum(axis=1)[:, None]
    nb = (b32 * b32).sum(axis=1)[None, :]
    denom = na + nb - dot + 1e-12
    return np.clip(dot / denom, 0.0, 1.0).astype(np.float32)


def build_fp_kernels(
    feats: dict[str, np.ndarray],
    left_prefix: str = "train",
    right_prefix: str = "train",
) -> dict[str, np.ndarray]:
    """Precompute exact Tanimoto kernel matrices between left and right feature sets."""
    l_mb = feats[f"{left_prefix}_morgan_bin"]
    r_mb = feats[f"{right_prefix}_morgan_bin"]
    l_mc = feats[f"{left_prefix}_morgan_cnt"]
    r_mc = feats[f"{right_prefix}_morgan_cnt"]
    l_ma = feats[f"{left_prefix}_maccs"]
    r_ma = feats[f"{right_prefix}_maccs"]

    k_mb = tanimoto_binary(l_mb, r_mb)
    k_mb_ma = tanimoto_binary(np.hstack([l_mb, l_ma]), np.hstack([r_mb, r_ma]))
    k_mc = tanimoto_continuous(l_mc, r_mc)
    k_combo = (0.5 * k_mb_ma + 0.5 * k_mc).astype(np.float32)
    return {
        "morgan_bin": k_mb,
        "morgan_bin_maccs": k_mb_ma,
        "morgan_cnt": k_mc,
        "fp_combo": k_combo,
    }


def fit_scale_rdkit2d(
    x_tr: np.ndarray, x_ev: np.ndarray | None = None, clip_val: float = 10.0
) -> tuple[StandardScaler, np.ndarray, np.ndarray | None]:
    """Fit StandardScaler strictly on fold training RDKit 2D descriptors and clip outliers."""
    scaler = StandardScaler()
    z_tr = np.clip(scaler.fit_transform(x_tr), -clip_val, clip_val).astype(np.float32)
    z_ev = (
        np.clip(scaler.transform(x_ev), -clip_val, clip_val).astype(np.float32)
        if x_ev is not None
        else None
    )
    return scaler, z_tr, z_ev


def sqeuclidean_blocks(z_tr: np.ndarray, z_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precompute squared Euclidean distance blocks for fast RBF kernel evaluation."""
    d_tr = pairwise_distances(z_tr, metric="sqeuclidean").astype(np.float32)
    d_ev = pairwise_distances(z_ev, z_tr, metric="sqeuclidean").astype(np.float32)
    return d_tr, d_ev


def combined_kernel(
    k_tan: np.ndarray,
    d_sq_2d: np.ndarray,
    n_2d: int,
    w: float,
    gamma_scale: float,
) -> np.ndarray:
    """Convex combination w * K_tanimoto + (1 - w) * K_rbf_2d in float64 for sklearn."""
    if w >= 0.9999:
        return np.asarray(k_tan, dtype=np.float64)
    gamma = gamma_scale / float(n_2d)
    k_rbf = np.exp(-gamma * d_sq_2d.astype(np.float64))
    return (w * k_tan.astype(np.float64) + (1.0 - w) * k_rbf).astype(np.float64)


def get_linear_fp_block(feats: dict[str, np.ndarray], prefix: str, fp_type: str) -> np.ndarray:
    """L2-normalized fingerprint block for Ridge / Huber / LogisticRegression."""
    maccs = feats[f"{prefix}_maccs"]
    if fp_type == "morgan_bin_maccs":
        fp = np.hstack([feats[f"{prefix}_morgan_bin"], maccs]).astype(np.float32)
    elif fp_type == "morgan_cnt_log1p_maccs":
        fp = np.hstack([np.log1p(feats[f"{prefix}_morgan_cnt"]), maccs]).astype(np.float32)
    else:
        raise ValueError(f"Unknown fp_type: {fp_type}")
    return normalize(fp, norm="l2").astype(np.float32)


def assemble_linear_features(fp_l2: np.ndarray, z_2d: np.ndarray, w_fp: float) -> np.ndarray:
    """Combine L2-normalized FP block and L2-normalized standardized RDKit 2D block."""
    z_l2 = normalize(z_2d, norm="l2").astype(np.float32)
    return np.hstack([np.sqrt(w_fp) * fp_l2, np.sqrt(1.0 - w_fp) * z_l2]).astype(np.float32)


def rae_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.abs(y_true - y_pred).sum() / np.abs(y_true - y_true.mean()).sum())


def optimize_herg_thresholds(
    y_true_tier: np.ndarray, y_pred_inh: np.ndarray
) -> tuple[float, float]:
    """Grid + fine search for (t1, t2) thresholds maximizing hERG_Tier MCC."""
    best_mcc = -2.0
    best_pair = (30.0, 70.0)
    t1_grid = np.linspace(15.0, 48.0, 34)
    t2_grid = np.linspace(45.0, 88.0, 44)
    for t1 in t1_grid:
        for t2 in t2_grid:
            if t2 <= t1 + 5.0:
                continue
            pred = derive_herg_tier(y_pred_inh, float(t1), float(t2))
            score = float(matthews_corrcoef(y_true_tier, pred))
            if score > best_mcc:
                best_mcc = score
                best_pair = (float(t1), float(t2))

    # Fine refinement around coarse optimum
    c1, c2 = best_pair
    for t1 in np.linspace(c1 - 3.0, c1 + 3.0, 25):
        for t2 in np.linspace(c2 - 3.0, c2 + 3.0, 25):
            if t2 <= t1 + 3.0:
                continue
            pred = derive_herg_tier(y_pred_inh, float(t1), float(t2))
            score = float(matthews_corrcoef(y_true_tier, pred))
            if score > best_mcc:
                best_mcc = score
                best_pair = (float(t1), float(t2))
    return best_pair


def optimize_proba_multipliers(y_true_tier: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Tune class-1 and class-2 probability multipliers [1.0, m1, m2] to maximize MCC."""
    best_mcc = -2.0
    best_m = (1.0, 1.0)
    grid = np.geomspace(0.4, 2.5, 25)
    for m1 in grid:
        for m2 in grid:
            scaled = proba * np.array([1.0, m1, m2])
            pred = np.argmax(scaled, axis=1)
            score = float(matthews_corrcoef(y_true_tier, pred))
            if score > best_mcc:
                best_mcc = score
                best_m = (float(m1), float(m2))
    # Fine refinement
    c1, c2 = best_m
    for m1 in np.linspace(max(0.2, c1 * 0.8), c1 * 1.2, 17):
        for m2 in np.linspace(max(0.2, c2 * 0.8), c2 * 1.2, 17):
            scaled = proba * np.array([1.0, m1, m2])
            pred = np.argmax(scaled, axis=1)
            score = float(matthews_corrcoef(y_true_tier, pred))
            if score > best_mcc:
                best_mcc = score
                best_m = (float(m1), float(m2))
    return best_m


def fit_convex_rae_weights(y_true: np.ndarray, preds_matrix: np.ndarray) -> np.ndarray:
    """Fit non-negative simplex weights minimizing MAE/RAE via Powell + softmax projection."""
    m = preds_matrix.shape[1]
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    def _loss(logits: np.ndarray) -> float:
        e = np.exp(logits - np.max(logits))
        w = e / e.sum()
        pred = preds_matrix @ w
        return float(np.abs(y_true - pred).mean())

    best_w = np.ones(m, dtype=np.float64) / m
    best_val = float(np.abs(y_true - preds_matrix @ best_w).mean())
    starts = [np.zeros(m)] + [np.eye(m)[i] * 3.0 for i in range(m)]
    for x0 in starts:
        res = minimize(_loss, x0, method="Nelder-Mead", options={"maxiter": 600})
        if res.fun < best_val:
            best_val = float(res.fun)
            e = np.exp(res.x - np.max(res.x))
            best_w = e / e.sum()
    return best_w
