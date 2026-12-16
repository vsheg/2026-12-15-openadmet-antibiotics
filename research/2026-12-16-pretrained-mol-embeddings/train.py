import gc
import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

from src.config import (
    ID_COL,
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.features import load_or_build_features
from src.metrics import (
    derive_herg_tier,
    evaluate_oof,
    herg_tier_metrics,
    print_metrics_summary,
    regression_metrics,
)
from src.resources import wait_for_resources
from src.splits import load_splits

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(4)

EXP_DIR = Path(__file__).resolve().parent
MODEL_OUT_DIR = MODELS_DIR / "pretrained_mol_embeddings"
FOUNDATION_DIR = MODELS_DIR / "foundation"
EMBEDDINGS_PATH = MODEL_OUT_DIR / "embeddings.npz"
N_JOBS = 4
N_TRIALS = 10
SEED = 42


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_resources(stage: str, need_gpu: bool = False) -> dict[str, float]:
    r = wait_for_resources(need_gpu=need_gpu, max_vram_pct=80.0, max_ram_pct=80.0)
    print(
        f"[{_ts()}] [{stage}] CPU={r['cpu_pct']:.1f}% | RAM={r['ram_pct']:.1f}% "
        f"({r['ram_avail_gb']:.1f}GB free) | VRAM={r['gpu_vram_used_gb']:.2f}/"
        f"{r['gpu_vram_total_gb']:.1f}GB ({r['gpu_vram_pct']:.1f}%) Util={r['gpu_util_pct']:.0f}%",
        flush=True,
    )
    return r


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_encoder_embeddings(
    model_dir: Path,
    smiles_list: list[str],
    batch_size: int = 128,
    trust_remote_code: bool = False,
    deterministic_eval: bool = False,
) -> np.ndarray:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    load_kwargs: dict = {
        "trust_remote_code": trust_remote_code,
        "local_files_only": True,
    }
    if deterministic_eval:
        load_kwargs["deterministic_eval"] = True
    model = AutoModel.from_pretrained(str(model_dir), **load_kwargs).to(device).eval()

    def _run(use_bf16: bool, tok=tokenizer, mod=model) -> np.ndarray:
        chunks: list[np.ndarray] = []
        for start in range(0, len(smiles_list), batch_size):
            batch_smiles = smiles_list[start : start + batch_size]
            enc = tok(
                batch_smiles,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                if use_bf16 and device.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        hidden = mod(**enc).last_hidden_state
                else:
                    hidden = mod(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            chunks.append(pooled.cpu().numpy().astype(np.float32))
        return np.vstack(chunks)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    embs = _run(use_bf16=use_bf16)
    if not np.isfinite(embs).all():
        print(f"  [warn] Non-finite embeddings in bf16 for {model_dir.name}; retrying in fp32.")
        embs = _run(use_bf16=False)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embs


def extract_or_load_embeddings(
    train_smiles: list[str],
    test_smiles: list[str],
    recompute: bool = False,
) -> dict[str, np.ndarray]:
    if EMBEDDINGS_PATH.exists() and not recompute:
        data = np.load(EMBEDDINGS_PATH)
        out = {k: data[k] for k in data.files}
        print(
            f"[{_ts()}] Loaded cached embeddings from {EMBEDDINGS_PATH}: "
            + ", ".join(f"{k}={v.shape}" for k, v in out.items()),
            flush=True,
        )
        return out

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_resources("embedding_extraction_start", need_gpu=True)
    all_smiles = train_smiles + test_smiles
    n_train = len(train_smiles)
    payload: dict[str, np.ndarray] = {}

    t0 = time.monotonic()
    cb_all = _extract_encoder_embeddings(
        FOUNDATION_DIR / "chemberta-77m-mtr",
        all_smiles,
        batch_size=128,
        trust_remote_code=False,
        deterministic_eval=False,
    )
    payload["train_chemberta"] = cb_all[:n_train]
    payload["test_chemberta"] = cb_all[n_train:]
    print(
        f"[{_ts()}] Extracted ChemBERTa-77M-MTR embeddings {cb_all.shape} "
        f"in {time.monotonic() - t0:.1f}s (finite={np.isfinite(cb_all).all()})",
        flush=True,
    )

    molformer_dir = FOUNDATION_DIR / "molformer-xl"
    if molformer_dir.exists():
        t1 = time.monotonic()
        try:
            mf_all = _extract_encoder_embeddings(
                molformer_dir,
                all_smiles,
                batch_size=128,
                trust_remote_code=True,
                deterministic_eval=True,
            )
            if not np.isfinite(mf_all).all():
                raise RuntimeError("MoLFormer-XL returned non-finite embeddings")
            payload["train_molformer"] = mf_all[:n_train]
            payload["test_molformer"] = mf_all[n_train:]
            print(
                f"[{_ts()}] Extracted MoLFormer-XL embeddings {mf_all.shape} "
                f"(deterministic_eval=True) in {time.monotonic() - t1:.1f}s",
                flush=True,
            )
        except (RuntimeError, ValueError, TypeError, OSError, AttributeError, ImportError) as exc:
            print(
                f"[{_ts()}] [warn] MoLFormer-XL extraction failed ({exc!r}); "
                "continuing with ChemBERTa-77M-MTR only.",
                flush=True,
            )

    np.savez_compressed(EMBEDDINGS_PATH, **payload)
    log_resources("embedding_extraction_done", need_gpu=False)
    return payload


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return (np.sign(x) * np.log1p(np.abs(x))).astype(np.float32)


def build_feature_matrix(
    embs: dict[str, np.ndarray],
    rdkit2d: np.ndarray,
    emb_source: str,
    use_rdkit2d: bool,
    split: str = "train",
) -> np.ndarray:
    has_mf = f"{split}_molformer" in embs
    parts: list[np.ndarray] = []
    if emb_source == "chemberta" or not has_mf:
        parts.append(embs[f"{split}_chemberta"])
    elif emb_source == "molformer":
        parts.append(embs[f"{split}_molformer"])
    elif emb_source == "both":
        parts.append(embs[f"{split}_chemberta"])
        parts.append(embs[f"{split}_molformer"])
    else:
        raise ValueError(f"Unknown emb_source: {emb_source}")
    if use_rdkit2d:
        parts.append(signed_log1p(rdkit2d))
    return np.hstack(parts).astype(np.float32)


def scale_fold(
    x_fit: np.ndarray,
    *x_others: np.ndarray,
    clip_val: float | None = 10.0,
) -> tuple[StandardScaler, list[np.ndarray]]:
    scaler = StandardScaler()
    x_fit_s = scaler.fit_transform(x_fit).astype(np.float32)
    out = [x_fit_s]
    for arr in x_others:
        out.append(scaler.transform(arr).astype(np.float32))
    if clip_val is not None:
        out = [np.clip(a, -clip_val, clip_val) for a in out]
    return scaler, out


def load_targets_df() -> pd.DataFrame:
    df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    out = df[[ID_COL, SMILES_COL, *REGRESSION_TARGETS, "hERG_Tier"]].copy()
    for col in LOG10_TARGETS:
        out[col] = np.log10(out[col].astype(float))
    return out


def compute_ma_rae(
    y_df: pd.DataFrame, oof_preds: dict[str, np.ndarray]
) -> tuple[float, dict[str, float]]:
    per_target: dict[str, float] = {}
    for col in SUBMISSION_REGRESSION_TARGETS:
        yt = y_df[col].to_numpy()
        yp = oof_preds[col]
        mask = np.isfinite(yt) & np.isfinite(yp)
        per_target[col] = regression_metrics(yt[mask], yp[mask], col)["rae"]
    return float(np.mean(list(per_target.values()))), per_target


# ---------------------------------------------------------------------------
# PyTorch MLP architectures (Multitask Regression + Direct Multiclass hERG)
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class MultitaskMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        out_dim: int = 5,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [ResBlock(hidden_dim, dropout) for _ in range(max(0, num_layers - 1))]
        )
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class MulticlassMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [ResBlock(hidden_dim, dropout) for _ in range(max(0, num_layers - 1))]
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


# ---------------------------------------------------------------------------
# Stage 2: Embedding Source Ablation (Ridge baseline)
# ---------------------------------------------------------------------------
def run_embedding_ablation(
    embs: dict[str, np.ndarray],
    rdkit2d: np.ndarray,
    y_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> pd.DataFrame:
    has_mf = "train_molformer" in embs
    configs = [("chemberta", False), ("chemberta", True)]
    if has_mf:
        configs.extend(
            [
                ("molformer", False),
                ("molformer", True),
                ("both", False),
                ("both", True),
            ]
        )

    rows: list[dict] = []
    for emb_source, use_rdkit2d in configs:
        x_all = build_feature_matrix(embs, rdkit2d, emb_source, use_rdkit2d, "train")
        oof_preds, _ = run_linear_cv(
            x_all, y_df, splits, model_type="ridge", alpha=100.0, epsilon=1.35, save_models=False
        )
        ma_rae, per_t = compute_ma_rae(y_df, oof_preds)
        yt_herg = y_df["hERG_Tier"].to_numpy()
        mask = np.isfinite(yt_herg)
        mcc_def = matthews_corrcoef(
            yt_herg[mask].astype(int), derive_herg_tier(oof_preds["hERG_Inhibition"][mask])
        )
        row = {
            "emb_source": emb_source,
            "use_rdkit2d": use_rdkit2d,
            "n_features": x_all.shape[1],
            "oof_ma_rae": ma_rae,
            "herg_mcc_default30_70": float(mcc_def),
            **{f"rae_{k}": v for k, v in per_t.items()},
        }
        rows.append(row)
        print(
            f"  [ablation] emb={emb_source:9s} rdkit2d={use_rdkit2d!s:5s} "
            f"dim={x_all.shape[1]:4d} | MA-RAE={ma_rae:.4f} | hERG MCC(30/70)={mcc_def:.4f}",
            flush=True,
        )
    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(EXP_DIR / "embedding_ablation.csv", index=False)
    return ablation_df


# ---------------------------------------------------------------------------
# Head Family A: Ridge / Huber
# ---------------------------------------------------------------------------
def run_linear_cv(
    x_all: np.ndarray,
    y_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
    model_type: str,
    alpha: float,
    epsilon: float = 1.35,
    targets: list[str] | None = None,
    save_models: bool = False,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    targets = targets or list(REGRESSION_TARGETS)
    n = len(y_df)
    oof = {t: np.full(n, np.nan, dtype=np.float64) for t in targets}
    saved_folds: list[dict] = []

    for fold_idx, split in enumerate(splits):
        fit_idx = np.asarray(split["train"] + split["val"], dtype=int)
        test_idx = np.asarray(split["test"], dtype=int)
        scaler, (x_fit_s, x_test_s) = scale_fold(x_all[fit_idx], x_all[test_idx], clip_val=10.0)
        fold_models: dict = {}

        for col in targets:
            y_fit = y_df[col].to_numpy()[fit_idx]
            valid = np.isfinite(y_fit)
            if model_type == "ridge":
                model = Ridge(alpha=alpha)
            elif model_type == "huber":
                model = HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=500)
            else:
                raise ValueError(f"Unknown linear model_type: {model_type}")
            model.fit(x_fit_s[valid], y_fit[valid])
            oof[col][test_idx] = model.predict(x_test_s)
            if save_models:
                fold_models[col] = model

        if save_models:
            saved_folds.append({"fold": fold_idx, "scaler": scaler, "models": fold_models})
    return oof, saved_folds


def run_linear_hpo(
    embs: dict[str, np.ndarray],
    rdkit2d: np.ndarray,
    y_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> tuple[dict, dict[str, np.ndarray], list[dict]]:
    print(f"\n[{_ts()}] === Head A: Ridge / Huber HPO ({N_TRIALS} trials) ===", flush=True)
    emb_choices = (
        ["chemberta", "molformer", "both"] if "train_molformer" in embs else ["chemberta"]
    )
    hpo_rows: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        model_type = trial.suggest_categorical("model_type", ["ridge", "huber"])
        emb_source = trial.suggest_categorical("emb_source", emb_choices)
        use_rdkit2d = trial.suggest_categorical("use_rdkit2d", [False, True])
        alpha = trial.suggest_float("alpha", 1.0, 1e4, log=True)
        epsilon = trial.suggest_float("epsilon", 1.1, 2.0) if model_type == "huber" else 1.35
        x_all = build_feature_matrix(embs, rdkit2d, emb_source, use_rdkit2d, "train")
        oof, _ = run_linear_cv(
            x_all,
            y_df,
            splits,
            model_type=model_type,
            alpha=alpha,
            epsilon=epsilon,
            targets=list(SUBMISSION_REGRESSION_TARGETS),
            save_models=False,
        )
        ma_rae, per_t = compute_ma_rae(y_df, oof)
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "family": "linear",
                "trial": trial.number,
                "metric_name": "oof_ma_rae",
                "metric_value": ma_rae,
                "params": json.dumps(trial.params),
                **{f"rae_{k}": v for k, v in per_t.items()},
            }
        )
        print(
            f"  [linear trial {trial.number:02d}] MA-RAE={ma_rae:.4f} | {trial.params}",
            flush=True,
        )
        return ma_rae

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.enqueue_trial(
        {
            "model_type": "huber",
            "emb_source": emb_choices[-1],
            "use_rdkit2d": True,
            "alpha": 100.0,
            "epsilon": 1.35,
        }
    )
    study.enqueue_trial(
        {
            "model_type": "ridge",
            "emb_source": emb_choices[-1],
            "use_rdkit2d": True,
            "alpha": 300.0,
        }
    )
    study.optimize(objective, n_trials=N_TRIALS)
    best_params = dict(study.best_params)
    best_params.setdefault("epsilon", 1.35)
    print(
        f"[{_ts()}] Best linear: MA-RAE={study.best_value:.4f} | params={best_params}",
        flush=True,
    )

    x_best = build_feature_matrix(
        embs, rdkit2d, best_params["emb_source"], best_params["use_rdkit2d"], "train"
    )
    oof_full, saved_folds = run_linear_cv(
        x_best,
        y_df,
        splits,
        model_type=best_params["model_type"],
        alpha=best_params["alpha"],
        epsilon=best_params["epsilon"],
        targets=list(REGRESSION_TARGETS),
        save_models=True,
    )
    joblib.dump(
        {"params": best_params, "folds": saved_folds, "targets": list(REGRESSION_TARGETS)},
        MODEL_OUT_DIR / "linear_models.joblib",
    )
    return best_params, oof_full, hpo_rows


# ---------------------------------------------------------------------------
# Head Family B: Multitask PyTorch MLP (L1/MAE loss on GPU)
# ---------------------------------------------------------------------------
def _train_single_mlp_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    seed: int,
    max_epochs: int = 120,
    patience: int = 15,
    batch_size: int = 256,
) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fit target center (mean) and scale (MAD) strictly on fold train split -> RAE-aligned L1
    n_targets = y_tr.shape[1]
    t_mean = np.zeros(n_targets, dtype=np.float32)
    t_mad = np.ones(n_targets, dtype=np.float32)
    for j in range(n_targets):
        v = y_tr[:, j]
        valid = np.isfinite(v)
        mu = float(np.mean(v[valid]))
        mad = float(np.mean(np.abs(v[valid] - mu)))
        t_mean[j] = mu
        t_mad[j] = max(mad, 1e-6)

    y_tr_mask = np.isfinite(y_tr).astype(np.float32)
    y_tr_norm = np.where(np.isfinite(y_tr), (y_tr - t_mean) / t_mad, 0.0).astype(np.float32)

    ds = TensorDataset(
        torch.from_numpy(x_tr),
        torch.from_numpy(y_tr_norm),
        torch.from_numpy(y_tr_mask),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = MultitaskMLP(
        in_dim=x_tr.shape[1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        out_dim=n_targets,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=lr * 0.02
    )

    x_va_t = torch.from_numpy(x_va).to(device)
    x_te_t = torch.from_numpy(x_te).to(device)
    sub_indices = [REGRESSION_TARGETS.index(c) for c in SUBMISSION_REGRESSION_TARGETS]

    best_val = float("inf")
    best_state: dict | None = None
    no_improve = 0

    for _epoch in range(max_epochs):
        model.train()
        for xb, yb, mb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            mb = mb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            abs_err = torch.abs(pred - yb) * mb
            counts = mb.sum(dim=0)
            present = counts > 0
            loss = (abs_err.sum(dim=0)[present] / counts[present]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(x_va_t).cpu().numpy() * t_mad + t_mean
        raes = []
        for j in sub_indices:
            yt = y_va[:, j]
            m = np.isfinite(yt)
            if m.sum() > 0:
                denom = np.abs(yt[m] - yt[m].mean()).sum()
                raes.append(float(np.abs(yt[m] - va_pred[m, j]).sum() / max(denom, 1e-9)))
        val_score = float(np.mean(raes))
        if val_score < best_val - 1e-5:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        te_pred = model(x_te_t).cpu().numpy() * t_mad + t_mean
    return te_pred, best_state, t_mean, t_mad


def run_mlp_cv(
    x_all: np.ndarray,
    y_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    seeds: list[int] | None = None,
    save_models: bool = False,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    seeds = seeds or [SEED]
    y_mat = y_df[REGRESSION_TARGETS].to_numpy(dtype=np.float32)
    oof_mat = np.full_like(y_mat, np.nan, dtype=np.float64)
    saved_folds: list[dict] = []

    for fold_idx, split in enumerate(splits):
        tr_idx = np.asarray(split["train"], dtype=int)
        va_idx = np.asarray(split["val"], dtype=int)
        te_idx = np.asarray(split["test"], dtype=int)
        scaler, (x_tr_s, x_va_s, x_te_s) = scale_fold(
            x_all[tr_idx], x_all[va_idx], x_all[te_idx], clip_val=10.0
        )

        fold_preds = np.zeros((len(te_idx), len(REGRESSION_TARGETS)), dtype=np.float64)
        seed_states: list[dict] = []
        for s in seeds:
            te_pred, state, t_mean, t_mad = _train_single_mlp_fold(
                x_tr_s,
                y_mat[tr_idx],
                x_va_s,
                y_mat[va_idx],
                x_te_s,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                seed=s + fold_idx * 100,
            )
            fold_preds += te_pred / len(seeds)
            if save_models:
                seed_states.append(
                    {"seed": s, "state_dict": state, "t_mean": t_mean, "t_mad": t_mad}
                )
        oof_mat[te_idx] = fold_preds
        if save_models:
            saved_folds.append(
                {
                    "fold": fold_idx,
                    "scaler_mean": scaler.mean_.astype(np.float32),
                    "scaler_scale": scaler.scale_.astype(np.float32),
                    "models": seed_states,
                }
            )

    oof = {col: oof_mat[:, j] for j, col in enumerate(REGRESSION_TARGETS)}
    return oof, saved_folds


def run_mlp_hpo(
    embs: dict[str, np.ndarray],
    rdkit2d: np.ndarray,
    y_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> tuple[dict, dict[str, np.ndarray], list[dict]]:
    log_resources("mlp_hpo_start", need_gpu=True)
    print(
        f"\n[{_ts()}] === Head B: Multitask GPU MLP (L1 loss) HPO ({N_TRIALS} trials) ===",
        flush=True,
    )
    emb_choices = (
        ["chemberta", "molformer", "both"] if "train_molformer" in embs else ["chemberta"]
    )
    hpo_rows: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        emb_source = trial.suggest_categorical("emb_source", emb_choices)
        use_rdkit2d = trial.suggest_categorical("use_rdkit2d", [False, True])
        hidden_dim = trial.suggest_categorical("hidden_dim", [256, 384, 512, 768])
        num_layers = trial.suggest_int("num_layers", 2, 4)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)

        x_all = build_feature_matrix(embs, rdkit2d, emb_source, use_rdkit2d, "train")
        oof, _ = run_mlp_cv(
            x_all,
            y_df,
            splits,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            seeds=[SEED],
            save_models=False,
        )
        ma_rae, per_t = compute_ma_rae(y_df, oof)
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "family": "mlp",
                "trial": trial.number,
                "metric_name": "oof_ma_rae",
                "metric_value": ma_rae,
                "params": json.dumps(trial.params),
                **{f"rae_{k}": v for k, v in per_t.items()},
            }
        )
        print(
            f"  [mlp trial {trial.number:02d}] MA-RAE={ma_rae:.4f} | {trial.params}",
            flush=True,
        )
        return ma_rae

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.enqueue_trial(
        {
            "emb_source": emb_choices[-1],
            "use_rdkit2d": True,
            "hidden_dim": 512,
            "num_layers": 3,
            "dropout": 0.3,
            "lr": 1e-3,
            "weight_decay": 1e-3,
        }
    )
    study.enqueue_trial(
        {
            "emb_source": emb_choices[-1],
            "use_rdkit2d": False,
            "hidden_dim": 512,
            "num_layers": 2,
            "dropout": 0.35,
            "lr": 1e-3,
            "weight_decay": 5e-4,
        }
    )
    study.optimize(objective, n_trials=N_TRIALS)
    best_params = dict(study.best_params)
    print(
        f"[{_ts()}] Best MLP (single-seed): MA-RAE={study.best_value:.4f} | params={best_params}",
        flush=True,
    )

    # Final refit with 3 seeds per fold for stability & variance reduction
    x_best = build_feature_matrix(
        embs, rdkit2d, best_params["emb_source"], best_params["use_rdkit2d"], "train"
    )
    oof_bag, saved_folds = run_mlp_cv(
        x_best,
        y_df,
        splits,
        hidden_dim=best_params["hidden_dim"],
        num_layers=best_params["num_layers"],
        dropout=best_params["dropout"],
        lr=best_params["lr"],
        weight_decay=best_params["weight_decay"],
        seeds=[42, 43, 44],
        save_models=True,
    )
    ma_rae_bag, _ = compute_ma_rae(y_df, oof_bag)
    print(f"[{_ts()}] Best MLP (3-seed bag): MA-RAE={ma_rae_bag:.4f}", flush=True)

    torch.save(
        {
            "params": best_params,
            "in_dim": x_best.shape[1],
            "targets": list(REGRESSION_TARGETS),
            "folds": saved_folds,
        },
        MODEL_OUT_DIR / "mlp_models.pt",
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log_resources("mlp_hpo_done", need_gpu=False)
    return best_params, oof_bag, hpo_rows


# ---------------------------------------------------------------------------
# Head Family C: LightGBM (L1 loss, n_jobs=4) on embeddings + RDKit 2D
# ---------------------------------------------------------------------------
def run_lgbm_cv(
    x_all: np.ndarray,
    y_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
    params: dict,
    targets: list[str] | None = None,
    save_models: bool = False,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    targets = targets or list(REGRESSION_TARGETS)
    n = len(y_df)
    oof = {t: np.full(n, np.nan, dtype=np.float64) for t in targets}
    saved_folds: list[dict] = []

    for fold_idx, split in enumerate(splits):
        tr_idx = np.asarray(split["train"], dtype=int)
        va_idx = np.asarray(split["val"], dtype=int)
        te_idx = np.asarray(split["test"], dtype=int)
        scaler, (x_tr_s, x_va_s, x_te_s) = scale_fold(
            x_all[tr_idx], x_all[va_idx], x_all[te_idx], clip_val=None
        )
        fold_models: dict = {}

        for col in targets:
            y_tr = y_df[col].to_numpy()[tr_idx]
            y_va = y_df[col].to_numpy()[va_idx]
            tr_m = np.isfinite(y_tr)
            va_m = np.isfinite(y_va)
            model = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=1500,
                learning_rate=params["learning_rate"],
                num_leaves=params["num_leaves"],
                min_child_samples=params["min_child_samples"],
                colsample_bytree=params["colsample_bytree"],
                subsample=params["subsample"],
                subsample_freq=1,
                reg_alpha=params["reg_alpha"],
                reg_lambda=params["reg_lambda"],
                max_bin=127,
                n_jobs=N_JOBS,
                random_state=SEED + fold_idx,
                verbose=-1,
            )
            model.fit(
                x_tr_s[tr_m],
                y_tr[tr_m],
                eval_set=[(x_va_s[va_m], y_va[va_m])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof[col][te_idx] = model.predict(x_te_s)
            if save_models:
                fold_models[col] = model

        if save_models:
            saved_folds.append({"fold": fold_idx, "scaler": scaler, "models": fold_models})
    return oof, saved_folds


def run_lgbm_hpo(
    embs: dict[str, np.ndarray],
    rdkit2d: np.ndarray,
    y_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> tuple[dict, dict[str, np.ndarray], list[dict]]:
    log_resources("lgbm_hpo_start", need_gpu=False)
    print(
        f"\n[{_ts()}] === Head C: LightGBM (L1 loss, emb+RDKit2D) HPO ({N_TRIALS} trials) ===",
        flush=True,
    )
    emb_choices = (
        ["both", "molformer", "chemberta"] if "train_molformer" in embs else ["chemberta"]
    )
    hpo_rows: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        emb_source = trial.suggest_categorical("emb_source", emb_choices)
        params = {
            "emb_source": emb_source,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.08, 0.35),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
        x_all = build_feature_matrix(embs, rdkit2d, emb_source, use_rdkit2d=True, split="train")
        oof, _ = run_lgbm_cv(
            x_all,
            y_df,
            splits,
            params=params,
            targets=list(SUBMISSION_REGRESSION_TARGETS),
            save_models=False,
        )
        ma_rae, per_t = compute_ma_rae(y_df, oof)
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "family": "lgbm",
                "trial": trial.number,
                "metric_name": "oof_ma_rae",
                "metric_value": ma_rae,
                "params": json.dumps(params),
                **{f"rae_{k}": v for k, v in per_t.items()},
            }
        )
        print(
            f"  [lgbm trial {trial.number:02d}] MA-RAE={ma_rae:.4f} | emb={emb_source} "
            f"lr={params['learning_rate']:.3f} leaves={params['num_leaves']} "
            f"col={params['colsample_bytree']:.2f}",
            flush=True,
        )
        return ma_rae

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.enqueue_trial(
        {
            "emb_source": emb_choices[0],
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "colsample_bytree": 0.15,
            "subsample": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
        }
    )
    study.optimize(objective, n_trials=N_TRIALS)
    best_params = dict(study.best_params)
    print(
        f"[{_ts()}] Best LightGBM: MA-RAE={study.best_value:.4f} | params={best_params}",
        flush=True,
    )

    x_best = build_feature_matrix(
        embs, rdkit2d, best_params["emb_source"], use_rdkit2d=True, split="train"
    )
    oof_full, saved_folds = run_lgbm_cv(
        x_best,
        y_df,
        splits,
        params=best_params,
        targets=list(REGRESSION_TARGETS),
        save_models=True,
    )
    joblib.dump(
        {"params": best_params, "folds": saved_folds, "targets": list(REGRESSION_TARGETS)},
        MODEL_OUT_DIR / "lgbm_models.joblib",
    )
    return best_params, oof_full, hpo_rows


# ---------------------------------------------------------------------------
# Direct Multiclass hERG_Tier Heads (LogReg, GPU MLP, LightGBM)
# ---------------------------------------------------------------------------
def run_herg_logreg_cv(
    x_all: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
    c_val: float,
    class_weight: str | None,
    save_models: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    oof_probs = np.full((len(y_tier), 3), np.nan, dtype=np.float64)
    saved_folds: list[dict] = []
    for fold_idx, split in enumerate(splits):
        fit_idx = np.asarray(split["train"] + split["val"], dtype=int)
        te_idx = np.asarray(split["test"], dtype=int)
        scaler, (x_fit_s, x_te_s) = scale_fold(x_all[fit_idx], x_all[te_idx], clip_val=10.0)
        y_fit = y_tier[fit_idx]
        valid = np.isfinite(y_fit)
        clf = LogisticRegression(
            C=c_val,
            class_weight=class_weight,
            max_iter=1000,
            random_state=SEED + fold_idx,
        )
        clf.fit(x_fit_s[valid], y_fit[valid].astype(int))
        oof_probs[te_idx] = clf.predict_proba(x_te_s)
        if save_models:
            saved_folds.append({"fold": fold_idx, "scaler": scaler, "model": clf})
    return oof_probs, saved_folds


def run_herg_logreg_hpo(
    embs: dict[str, np.ndarray],
    rdkit2d: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[dict, np.ndarray, list[dict]]:
    print(
        f"\n[{_ts()}] === Track 2 Direct Multiclass LogReg HPO ({N_TRIALS} trials) ===", flush=True
    )
    emb_choices = (
        ["chemberta", "molformer", "both"] if "train_molformer" in embs else ["chemberta"]
    )
    valid_all = np.isfinite(y_tier)
    hpo_rows: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        emb_source = trial.suggest_categorical("emb_source", emb_choices)
        use_rdkit2d = trial.suggest_categorical("use_rdkit2d", [False, True])
        c_val = trial.suggest_float("C", 1e-3, 10.0, log=True)
        cw = trial.suggest_categorical("class_weight", ["none", "balanced"])
        x_all = build_feature_matrix(embs, rdkit2d, emb_source, use_rdkit2d, "train")
        probs, _ = run_herg_logreg_cv(
            x_all, y_tier, splits, c_val=c_val, class_weight=None if cw == "none" else "balanced"
        )
        mcc = float(matthews_corrcoef(y_tier[valid_all].astype(int), probs[valid_all].argmax(1)))
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "family": "herg_logreg",
                "trial": trial.number,
                "metric_name": "oof_herg_mcc",
                "metric_value": mcc,
                "params": json.dumps(trial.params),
            }
        )
        print(
            f"  [herg_logreg trial {trial.number:02d}] MCC={mcc:.4f} | {trial.params}", flush=True
        )
        return mcc

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.enqueue_trial(
        {
            "emb_source": emb_choices[-1],
            "use_rdkit2d": True,
            "C": 0.05,
            "class_weight": "balanced",
        }
    )
    study.enqueue_trial(
        {
            "emb_source": emb_choices[-1],
            "use_rdkit2d": True,
            "C": 0.05,
            "class_weight": "none",
        }
    )
    study.optimize(objective, n_trials=N_TRIALS)
    best_params = dict(study.best_params)
    print(f"[{_ts()}] Best herg_logreg: MCC={study.best_value:.4f} | {best_params}", flush=True)

    x_best = build_feature_matrix(
        embs, rdkit2d, best_params["emb_source"], best_params["use_rdkit2d"], "train"
    )
    probs, saved_folds = run_herg_logreg_cv(
        x_best,
        y_tier,
        splits,
        c_val=best_params["C"],
        class_weight=None if best_params["class_weight"] == "none" else "balanced",
        save_models=True,
    )
    joblib.dump(
        {"params": best_params, "folds": saved_folds},
        MODEL_OUT_DIR / "herg_logreg_models.joblib",
    )
    return best_params, probs, hpo_rows


def _train_single_herg_mlp_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    class_weight_mode: str,
    seed: int,
    max_epochs: int = 100,
    patience: int = 15,
    batch_size: int = 256,
) -> tuple[np.ndarray, dict]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_m = np.isfinite(y_tr)
    va_m = np.isfinite(y_va)
    y_tr_int = y_tr[tr_m].astype(np.int64)
    y_va_int = y_va[va_m].astype(np.int64)

    counts = np.bincount(y_tr_int, minlength=3).astype(np.float32)
    if class_weight_mode == "balanced":
        cw = counts.sum() / (3.0 * np.maximum(counts, 1.0))
    elif class_weight_mode == "sqrt_inv":
        cw = np.sqrt(counts.sum() / (3.0 * np.maximum(counts, 1.0)))
    else:
        cw = np.ones(3, dtype=np.float32)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))

    ds = TensorDataset(torch.from_numpy(x_tr[tr_m]), torch.from_numpy(y_tr_int))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = MulticlassMLP(
        in_dim=x_tr.shape[1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        num_classes=3,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=lr * 0.02
    )

    x_va_t = torch.from_numpy(x_va[va_m]).to(device)
    x_te_t = torch.from_numpy(x_te).to(device)

    best_val_loss = float("inf")
    best_state: dict | None = None
    no_improve = 0

    for _epoch in range(max_epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.softmax(model(x_va_t), dim=1).cpu().numpy()
        val_ll = float(log_loss(y_va_int, np.clip(va_probs, 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))
        if val_ll < best_val_loss - 1e-5:
            best_val_loss = val_ll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        te_probs = torch.softmax(model(x_te_t), dim=1).cpu().numpy()
    return te_probs, best_state


def run_herg_mlp_cv(
    x_all: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    class_weight_mode: str,
    seeds: list[int] | None = None,
    save_models: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    seeds = seeds or [SEED]
    oof_probs = np.full((len(y_tier), 3), np.nan, dtype=np.float64)
    saved_folds: list[dict] = []

    for fold_idx, split in enumerate(splits):
        tr_idx = np.asarray(split["train"], dtype=int)
        va_idx = np.asarray(split["val"], dtype=int)
        te_idx = np.asarray(split["test"], dtype=int)
        scaler, (x_tr_s, x_va_s, x_te_s) = scale_fold(
            x_all[tr_idx], x_all[va_idx], x_all[te_idx], clip_val=10.0
        )
        fold_probs = np.zeros((len(te_idx), 3), dtype=np.float64)
        seed_states: list[dict] = []
        for s in seeds:
            probs, state = _train_single_herg_mlp_fold(
                x_tr_s,
                y_tier[tr_idx],
                x_va_s,
                y_tier[va_idx],
                x_te_s,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                class_weight_mode=class_weight_mode,
                seed=s + fold_idx * 100,
            )
            fold_probs += probs / len(seeds)
            if save_models:
                seed_states.append({"seed": s, "state_dict": state})
        oof_probs[te_idx] = fold_probs
        if save_models:
            saved_folds.append(
                {
                    "fold": fold_idx,
                    "scaler_mean": scaler.mean_.astype(np.float32),
                    "scaler_scale": scaler.scale_.astype(np.float32),
                    "models": seed_states,
                }
            )
    return oof_probs, saved_folds


def run_herg_mlp_hpo(
    embs: dict[str, np.ndarray],
    rdkit2d: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[dict, np.ndarray, list[dict]]:
    log_resources("herg_mlp_hpo_start", need_gpu=True)
    print(
        f"\n[{_ts()}] === Track 2 Direct Multiclass GPU MLP HPO ({N_TRIALS} trials) ===",
        flush=True,
    )
    emb_choices = (
        ["chemberta", "molformer", "both"] if "train_molformer" in embs else ["chemberta"]
    )
    valid_all = np.isfinite(y_tier)
    hpo_rows: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        emb_source = trial.suggest_categorical("emb_source", emb_choices)
        use_rdkit2d = trial.suggest_categorical("use_rdkit2d", [False, True])
        hidden_dim = trial.suggest_categorical("hidden_dim", [256, 384, 512])
        num_layers = trial.suggest_int("num_layers", 2, 3)
        dropout = trial.suggest_float("dropout", 0.15, 0.5)
        lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        cw_mode = trial.suggest_categorical("class_weight_mode", ["none", "sqrt_inv", "balanced"])

        x_all = build_feature_matrix(embs, rdkit2d, emb_source, use_rdkit2d, "train")
        probs, _ = run_herg_mlp_cv(
            x_all,
            y_tier,
            splits,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            class_weight_mode=cw_mode,
            seeds=[SEED],
            save_models=False,
        )
        mcc = float(matthews_corrcoef(y_tier[valid_all].astype(int), probs[valid_all].argmax(1)))
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "family": "herg_mlp",
                "trial": trial.number,
                "metric_name": "oof_herg_mcc",
                "metric_value": mcc,
                "params": json.dumps(trial.params),
            }
        )
        print(f"  [herg_mlp trial {trial.number:02d}] MCC={mcc:.4f} | {trial.params}", flush=True)
        return mcc

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.enqueue_trial(
        {
            "emb_source": emb_choices[-1],
            "use_rdkit2d": True,
            "hidden_dim": 384,
            "num_layers": 2,
            "dropout": 0.35,
            "lr": 1e-3,
            "weight_decay": 1e-3,
            "class_weight_mode": "sqrt_inv",
        }
    )
    study.optimize(objective, n_trials=N_TRIALS)
    best_params = dict(study.best_params)
    print(
        f"[{_ts()}] Best herg_mlp (1-seed): MCC={study.best_value:.4f} | {best_params}", flush=True
    )

    x_best = build_feature_matrix(
        embs, rdkit2d, best_params["emb_source"], best_params["use_rdkit2d"], "train"
    )
    probs_bag, saved_folds = run_herg_mlp_cv(
        x_best,
        y_tier,
        splits,
        hidden_dim=best_params["hidden_dim"],
        num_layers=best_params["num_layers"],
        dropout=best_params["dropout"],
        lr=best_params["lr"],
        weight_decay=best_params["weight_decay"],
        class_weight_mode=best_params["class_weight_mode"],
        seeds=[42, 43, 44],
        save_models=True,
    )
    mcc_bag = float(
        matthews_corrcoef(y_tier[valid_all].astype(int), probs_bag[valid_all].argmax(1))
    )
    print(f"[{_ts()}] Best herg_mlp (3-seed bag): MCC={mcc_bag:.4f}", flush=True)
    torch.save(
        {"params": best_params, "in_dim": x_best.shape[1], "folds": saved_folds},
        MODEL_OUT_DIR / "herg_mlp_models.pt",
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_params, probs_bag, hpo_rows


def run_herg_lgbm_cv(
    x_all: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
    params: dict,
    save_models: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    oof_probs = np.full((len(y_tier), 3), np.nan, dtype=np.float64)
    saved_folds: list[dict] = []
    for fold_idx, split in enumerate(splits):
        tr_idx = np.asarray(split["train"], dtype=int)
        va_idx = np.asarray(split["val"], dtype=int)
        te_idx = np.asarray(split["test"], dtype=int)
        scaler, (x_tr_s, x_va_s, x_te_s) = scale_fold(
            x_all[tr_idx], x_all[va_idx], x_all[te_idx], clip_val=None
        )
        y_tr = y_tier[tr_idx]
        y_va = y_tier[va_idx]
        tr_m = np.isfinite(y_tr)
        va_m = np.isfinite(y_va)
        cw = None if params["class_weight"] == "none" else "balanced"
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            class_weight=cw,
            n_estimators=1500,
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"],
            colsample_bytree=params["colsample_bytree"],
            subsample=params["subsample"],
            subsample_freq=1,
            reg_alpha=params["reg_alpha"],
            reg_lambda=params["reg_lambda"],
            max_bin=127,
            n_jobs=N_JOBS,
            random_state=SEED + fold_idx,
            verbose=-1,
        )
        clf.fit(
            x_tr_s[tr_m],
            y_tr[tr_m].astype(int),
            eval_set=[(x_va_s[va_m], y_va[va_m].astype(int))],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_probs[te_idx] = clf.predict_proba(x_te_s)
        if save_models:
            saved_folds.append({"fold": fold_idx, "scaler": scaler, "model": clf})
    return oof_probs, saved_folds


def run_herg_lgbm_hpo(
    embs: dict[str, np.ndarray],
    rdkit2d: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[dict, np.ndarray, list[dict]]:
    print(
        f"\n[{_ts()}] === Track 2 Direct Multiclass LightGBM HPO ({N_TRIALS} trials) ===",
        flush=True,
    )
    emb_choices = (
        ["both", "molformer", "chemberta"] if "train_molformer" in embs else ["chemberta"]
    )
    valid_all = np.isfinite(y_tier)
    hpo_rows: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        emb_source = trial.suggest_categorical("emb_source", emb_choices)
        params = {
            "emb_source": emb_source,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.08, 0.35),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", ["none", "balanced"]),
        }
        x_all = build_feature_matrix(embs, rdkit2d, emb_source, use_rdkit2d=True, split="train")
        probs, _ = run_herg_lgbm_cv(x_all, y_tier, splits, params=params, save_models=False)
        mcc = float(matthews_corrcoef(y_tier[valid_all].astype(int), probs[valid_all].argmax(1)))
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "family": "herg_lgbm",
                "trial": trial.number,
                "metric_name": "oof_herg_mcc",
                "metric_value": mcc,
                "params": json.dumps(params),
            }
        )
        print(
            f"  [herg_lgbm trial {trial.number:02d}] MCC={mcc:.4f} | emb={emb_source} "
            f"cw={params['class_weight']} leaves={params['num_leaves']}",
            flush=True,
        )
        return mcc

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.enqueue_trial(
        {
            "emb_source": emb_choices[0],
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "colsample_bytree": 0.15,
            "subsample": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "class_weight": "balanced",
        }
    )
    study.optimize(objective, n_trials=N_TRIALS)
    best_params = dict(study.best_params)
    print(f"[{_ts()}] Best herg_lgbm: MCC={study.best_value:.4f} | {best_params}", flush=True)

    x_best = build_feature_matrix(
        embs, rdkit2d, best_params["emb_source"], use_rdkit2d=True, split="train"
    )
    probs, saved_folds = run_herg_lgbm_cv(
        x_best, y_tier, splits, params=best_params, save_models=True
    )
    joblib.dump(
        {"params": best_params, "folds": saved_folds},
        MODEL_OUT_DIR / "herg_lgbm_models.joblib",
    )
    return best_params, probs, hpo_rows


# ---------------------------------------------------------------------------
# Nested-CV Blending & Threshold / Multiplier Tuning (Zero Leakage)
# ---------------------------------------------------------------------------
def _fit_simplex_l1_weights(preds_list: list[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    m = len(preds_list)
    mat = np.column_stack(preds_list)

    def _loss(w: np.ndarray) -> float:
        return float(np.abs(y_true - mat @ w).mean())

    # Coarse grid search over 3-simplex + SLSQP refinement
    best_w = np.ones(m, dtype=np.float64) / m
    best_val = _loss(best_w)
    if m == 3:
        grid = np.linspace(0.0, 1.0, 21)
        for w0 in grid:
            for w1 in grid:
                w2 = 1.0 - w0 - w1
                if w2 < -1e-9:
                    continue
                w = np.array([w0, w1, max(0.0, w2)])
                val = _loss(w)
                if val < best_val:
                    best_val = val
                    best_w = w
    res = minimize(
        _loss,
        best_w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    if res.success and np.isfinite(res.fun) and res.fun <= best_val:
        w = np.clip(res.x, 0.0, 1.0)
        return w / w.sum()
    return best_w


def nested_cv_regression_blend(
    head_oofs: dict[str, dict[str, np.ndarray]],
    y_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    head_names = list(head_oofs.keys())
    n = len(y_df)
    nested_oof = {t: np.full(n, np.nan, dtype=np.float64) for t in REGRESSION_TARGETS}
    deploy_weights: dict[str, dict[str, float]] = {}

    for col in REGRESSION_TARGETS:
        y_col = y_df[col].to_numpy()
        fold_ws: list[np.ndarray] = []
        for split in splits:
            te_idx = np.asarray(split["test"], dtype=int)
            other_mask = np.ones(n, dtype=bool)
            other_mask[te_idx] = False
            fit_mask = other_mask & np.isfinite(y_col)
            w = _fit_simplex_l1_weights(
                [head_oofs[h][col][fit_mask] for h in head_names], y_col[fit_mask]
            )
            fold_ws.append(w)
            te_mat = np.column_stack([head_oofs[h][col][te_idx] for h in head_names])
            nested_oof[col][te_idx] = te_mat @ w

        mean_w = np.mean(fold_ws, axis=0)
        mean_w = mean_w / mean_w.sum()
        deploy_weights[col] = {h: float(mean_w[i]) for i, h in enumerate(head_names)}

    return nested_oof, deploy_weights


def _fit_herg_thresholds(scores: np.ndarray, y_true_int: np.ndarray) -> tuple[float, float]:
    q_lo, q_hi = np.percentile(scores, [10, 95])
    t1_grid = np.linspace(q_lo, np.percentile(scores, 80), 40)
    t2_grid = np.linspace(np.percentile(scores, 40), q_hi, 40)
    best_mcc = -2.0
    best_pair = (float(np.percentile(scores, 65)), float(np.percentile(scores, 85)))
    for t1 in t1_grid:
        for t2 in t2_grid:
            if t2 <= t1:
                continue
            pred = derive_herg_tier(scores, float(t1), float(t2))
            mcc = float(matthews_corrcoef(y_true_int, pred))
            if mcc > best_mcc:
                best_mcc = mcc
                best_pair = (float(t1), float(t2))
    # Fine refinement around best_pair
    step1 = (t1_grid[1] - t1_grid[0]) if len(t1_grid) > 1 else 1.0
    step2 = (t2_grid[1] - t2_grid[0]) if len(t2_grid) > 1 else 1.0
    for t1 in np.linspace(best_pair[0] - step1, best_pair[0] + step1, 15):
        for t2 in np.linspace(best_pair[1] - step2, best_pair[1] + step2, 15):
            if t2 <= t1:
                continue
            pred = derive_herg_tier(scores, float(t1), float(t2))
            mcc = float(matthews_corrcoef(y_true_int, pred))
            if mcc > best_mcc:
                best_mcc = mcc
                best_pair = (float(t1), float(t2))
    return best_pair


def nested_cv_threshold_tuning(
    scores: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, tuple[float, float], list[tuple[float, float]]]:
    n = len(y_tier)
    oof_tiers = np.zeros(n, dtype=int)
    fold_thresholds: list[tuple[float, float]] = []
    for split in splits:
        te_idx = np.asarray(split["test"], dtype=int)
        other_mask = np.ones(n, dtype=bool)
        other_mask[te_idx] = False
        fit_mask = other_mask & np.isfinite(y_tier) & np.isfinite(scores)
        t1, t2 = _fit_herg_thresholds(scores[fit_mask], y_tier[fit_mask].astype(int))
        fold_thresholds.append((t1, t2))
        oof_tiers[te_idx] = derive_herg_tier(scores[te_idx], t1, t2)
    mean_t1 = float(np.mean([p[0] for p in fold_thresholds]))
    mean_t2 = float(np.mean([p[1] for p in fold_thresholds]))
    return oof_tiers, (mean_t1, mean_t2), fold_thresholds


def _fit_prob_multipliers(probs: np.ndarray, y_true_int: np.ndarray) -> tuple[float, float, float]:
    best_mcc = -2.0
    best_w = (1.0, 1.0, 1.0)
    grid = np.linspace(0.4, 2.2, 19)
    for w1 in grid:
        for w2 in grid:
            pred = (probs * np.array([1.0, w1, w2])).argmax(axis=1)
            mcc = float(matthews_corrcoef(y_true_int, pred))
            if mcc > best_mcc:
                best_mcc = mcc
                best_w = (1.0, float(w1), float(w2))
    # Fine grid
    for w1 in np.linspace(max(0.1, best_w[1] - 0.15), best_w[1] + 0.15, 11):
        for w2 in np.linspace(max(0.1, best_w[2] - 0.15), best_w[2] + 0.15, 11):
            pred = (probs * np.array([1.0, w1, w2])).argmax(axis=1)
            mcc = float(matthews_corrcoef(y_true_int, pred))
            if mcc > best_mcc:
                best_mcc = mcc
                best_w = (1.0, float(w1), float(w2))
    return best_w


def nested_cv_prob_multipliers(
    probs: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, list[float]]:
    n = len(y_tier)
    oof_tiers = np.zeros(n, dtype=int)
    fold_ws: list[tuple[float, float, float]] = []
    for split in splits:
        te_idx = np.asarray(split["test"], dtype=int)
        other_mask = np.ones(n, dtype=bool)
        other_mask[te_idx] = False
        fit_mask = other_mask & np.isfinite(y_tier)
        w = _fit_prob_multipliers(probs[fit_mask], y_tier[fit_mask].astype(int))
        fold_ws.append(w)
        oof_tiers[te_idx] = (probs[te_idx] * np.array(w)).argmax(axis=1)
    mean_w = [float(np.mean([fw[i] for fw in fold_ws])) for i in range(3)]
    return oof_tiers, mean_w


def nested_cv_prob_blend(
    prob_dict: dict[str, np.ndarray],
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, dict[str, float]]:
    names = list(prob_dict.keys())
    n = len(y_tier)
    nested_probs = np.zeros((n, 3), dtype=np.float64)
    fold_ws: list[np.ndarray] = []

    for split in splits:
        te_idx = np.asarray(split["test"], dtype=int)
        other_mask = np.ones(n, dtype=bool)
        other_mask[te_idx] = False
        fit_mask = other_mask & np.isfinite(y_tier)
        y_fit = y_tier[fit_mask].astype(int)

        fit_probs = [prob_dict[name][fit_mask] for name in names]

        def _ll(w: np.ndarray, fp=fit_probs, yf=y_fit) -> float:
            p = sum(w[i] * fp[i] for i in range(len(fp)))
            return float(log_loss(yf, np.clip(p, 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))

        init = np.ones(len(names), dtype=np.float64) / len(names)
        res = minimize(
            _ll,
            init,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(names),
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        )
        w = np.clip(res.x, 0.0, 1.0) if res.success else init
        w = w / w.sum()
        fold_ws.append(w)
        nested_probs[te_idx] = sum(w[i] * prob_dict[names[i]][te_idx] for i in range(len(names)))

    mean_w = np.mean(fold_ws, axis=0)
    mean_w = mean_w / mean_w.sum()
    return nested_probs, {names[i]: float(mean_w[i]) for i in range(len(names))}


def nested_cv_hybrid_herg(
    reg_inhib: np.ndarray,
    mc_probs: np.ndarray,
    y_tier: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, dict]:
    """Combine continuous regressed hERG_Inhibition + expected multiclass tier inside nested CV."""
    n = len(y_tier)
    exp_tier = mc_probs[:, 1] + 2.0 * mc_probs[:, 2]
    oof_tiers = np.zeros(n, dtype=int)
    gammas: list[float] = []
    thresholds: list[tuple[float, float]] = []
    norm_stats: list[tuple[float, float, float, float]] = []

    for split in splits:
        te_idx = np.asarray(split["test"], dtype=int)
        other_mask = np.ones(n, dtype=bool)
        other_mask[te_idx] = False
        fit_mask = other_mask & np.isfinite(y_tier)

        r_mu, r_sd = float(reg_inhib[fit_mask].mean()), float(reg_inhib[fit_mask].std() + 1e-6)
        e_mu, e_sd = float(exp_tier[fit_mask].mean()), float(exp_tier[fit_mask].std() + 1e-6)
        r_fit_z = (reg_inhib[fit_mask] - r_mu) / r_sd
        e_fit_z = (exp_tier[fit_mask] - e_mu) / e_sd
        y_fit_int = y_tier[fit_mask].astype(int)

        best_mcc = -2.0
        best_g = 0.5
        best_th = (0.0, 1.0)
        for g in np.linspace(0.0, 1.0, 11):
            s_fit = g * r_fit_z + (1.0 - g) * e_fit_z
            t1, t2 = _fit_herg_thresholds(s_fit, y_fit_int)
            mcc = float(matthews_corrcoef(y_fit_int, derive_herg_tier(s_fit, t1, t2)))
            if mcc > best_mcc:
                best_mcc = mcc
                best_g = float(g)
                best_th = (t1, t2)

        r_te_z = (reg_inhib[te_idx] - r_mu) / r_sd
        e_te_z = (exp_tier[te_idx] - e_mu) / e_sd
        s_te = best_g * r_te_z + (1.0 - best_g) * e_te_z
        oof_tiers[te_idx] = derive_herg_tier(s_te, best_th[0], best_th[1])
        gammas.append(best_g)
        thresholds.append(best_th)
        norm_stats.append((r_mu, r_sd, e_mu, e_sd))

    meta = {
        "gamma": float(np.mean(gammas)),
        "t1": float(np.mean([t[0] for t in thresholds])),
        "t2": float(np.mean([t[1] for t in thresholds])),
        "reg_mean": float(np.mean([s[0] for s in norm_stats])),
        "reg_std": float(np.mean([s[1] for s in norm_stats])),
        "exp_mean": float(np.mean([s[2] for s in norm_stats])),
        "exp_std": float(np.mean([s[3] for s in norm_stats])),
    }
    return oof_tiers, meta


def main() -> None:
    t_start = time.monotonic()
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_resources("train_start", need_gpu=False)

    train_raw = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    test_raw = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
    y_df = load_targets_df()
    splits = load_splits()
    rdkit_feats = load_or_build_features()
    tr_rdkit2d = rdkit_feats["train_rdkit2d"]

    embs = extract_or_load_embeddings(
        train_raw[SMILES_COL].tolist(),
        test_raw[SMILES_COL].tolist(),
        recompute=False,
    )

    # Embedding source ablation (Ridge diagnostic)
    print(f"\n[{_ts()}] === Embedding Source Ablation (Ridge alpha=100) ===", flush=True)
    run_embedding_ablation(embs, tr_rdkit2d, y_df, splits)

    all_hpo_rows: list[dict] = []

    # Regression Heads (Track 1 + hERG_Inhibition)
    lin_params, lin_oof, lin_hpo = run_linear_hpo(embs, tr_rdkit2d, y_df, splits)
    all_hpo_rows.extend(lin_hpo)

    mlp_params, mlp_oof, mlp_hpo = run_mlp_hpo(embs, tr_rdkit2d, y_df, splits)
    all_hpo_rows.extend(mlp_hpo)

    lgb_params, lgb_oof, lgb_hpo = run_lgbm_hpo(embs, tr_rdkit2d, y_df, splits)
    all_hpo_rows.extend(lgb_hpo)

    # Direct Multiclass hERG_Tier Heads (Track 2)
    y_tier = y_df["hERG_Tier"].to_numpy()
    h_lr_params, h_lr_probs, h_lr_hpo = run_herg_logreg_hpo(embs, tr_rdkit2d, y_tier, splits)
    all_hpo_rows.extend(h_lr_hpo)

    h_mlp_params, h_mlp_probs, h_mlp_hpo = run_herg_mlp_hpo(embs, tr_rdkit2d, y_tier, splits)
    all_hpo_rows.extend(h_mlp_hpo)

    h_lgb_params, h_lgb_probs, h_lgb_hpo = run_herg_lgbm_hpo(embs, tr_rdkit2d, y_tier, splits)
    all_hpo_rows.extend(h_lgb_hpo)

    pd.DataFrame(all_hpo_rows).to_csv(EXP_DIR / "hpo_results.csv", index=False)

    # -----------------------------------------------------------------------
    # Track 1 comparison: Single heads vs Equal Blend vs Nested-CV Simplex Blend
    # -----------------------------------------------------------------------
    head_oofs = {"linear": lin_oof, "mlp": mlp_oof, "lgbm": lgb_oof}
    equal_oof = {
        col: (lin_oof[col] + mlp_oof[col] + lgb_oof[col]) / 3.0 for col in REGRESSION_TARGETS
    }
    nested_blend_oof, deploy_reg_weights = nested_cv_regression_blend(head_oofs, y_df, splits)

    track1_candidates = {
        "linear": lin_oof,
        "mlp": mlp_oof,
        "lgbm": lgb_oof,
        "equal_blend": equal_oof,
        "nested_simplex_blend": nested_blend_oof,
    }
    comp_rows: list[dict] = []
    print(f"\n[{_ts()}] === Track 1 (ADME & RPTEC) Head Comparison ===", flush=True)
    best_t1_name = ""
    best_t1_score = float("inf")
    for name, oof_d in track1_candidates.items():
        ma_rae, per_t = compute_ma_rae(y_df, oof_d)
        comp_rows.append({"track": "track1", "method": name, "ma_rae": ma_rae, **per_t})
        print(
            f"  {name:22s} | MA-RAE={ma_rae:.4f} | "
            + " ".join(f"{k}={v:.4f}" for k, v in per_t.items()),
            flush=True,
        )
        if ma_rae < best_t1_score:
            best_t1_score = ma_rae
            best_t1_name = name

    print(f"  -> Selected Track 1 method: {best_t1_name} (OOF MA-RAE={best_t1_score:.4f})")
    print(f"  -> Nested-CV regression blend weights: {json.dumps(deploy_reg_weights, indent=2)}")

    # -----------------------------------------------------------------------
    # Track 2 comparison: Regressed (default vs nested-CV thresholds) vs Direct Multiclass vs Hybrid
    # -----------------------------------------------------------------------
    valid_tier = np.isfinite(y_tier)
    y_tier_int = y_tier[valid_tier].astype(int)
    track2_evals: dict[str, tuple[np.ndarray, dict]] = {}

    for hname, h_oof in [
        ("reg_linear", lin_oof["hERG_Inhibition"]),
        ("reg_mlp", mlp_oof["hERG_Inhibition"]),
        ("reg_lgbm", lgb_oof["hERG_Inhibition"]),
        ("reg_blend", nested_blend_oof["hERG_Inhibition"]),
    ]:
        # Default 30/70
        pred_def = derive_herg_tier(h_oof, 30.0, 70.0)
        track2_evals[f"{hname}_default30_70"] = (
            pred_def,
            {"mode": "regression_threshold", "source": hname, "t1": 30.0, "t2": 70.0},
        )
        # Nested-CV thresholds
        pred_nt, (m_t1, m_t2), _ = nested_cv_threshold_tuning(h_oof, y_tier, splits)
        track2_evals[f"{hname}_nested_thresh"] = (
            pred_nt,
            {"mode": "regression_threshold", "source": hname, "t1": m_t1, "t2": m_t2},
        )

    mc_prob_dict = {"herg_logreg": h_lr_probs, "herg_mlp": h_mlp_probs, "herg_lgbm": h_lgb_probs}
    mc_blend_probs, deploy_mc_weights = nested_cv_prob_blend(mc_prob_dict, y_tier, splits)

    for mname, probs in [*mc_prob_dict.items(), ("mc_blend", mc_blend_probs)]:
        pred_raw = probs.argmax(axis=1)
        track2_evals[f"{mname}_argmax"] = (
            pred_raw,
            {"mode": "multiclass_prob", "source": mname, "multipliers": [1.0, 1.0, 1.0]},
        )
        pred_mul, mean_mul = nested_cv_prob_multipliers(probs, y_tier, splits)
        track2_evals[f"{mname}_nested_mult"] = (
            pred_mul,
            {"mode": "multiclass_prob", "source": mname, "multipliers": mean_mul},
        )

    hybrid_pred, hybrid_meta = nested_cv_hybrid_herg(
        nested_blend_oof["hERG_Inhibition"], mc_blend_probs, y_tier, splits
    )
    track2_evals["hybrid_reg_plus_mc_nested"] = (
        hybrid_pred,
        {"mode": "hybrid_reg_mc", **hybrid_meta},
    )

    print(f"\n[{_ts()}] === Track 2 (hERG_Tier) Method Comparison ===", flush=True)
    best_t2_name = ""
    best_t2_mcc = -2.0
    for name, (pred_tiers, _cfg) in track2_evals.items():
        m = herg_tier_metrics(y_tier_int, pred_tiers[valid_tier])
        comp_rows.append(
            {
                "track": "track2",
                "method": name,
                "mcc": m["mcc"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
            }
        )
        print(
            f"  {name:30s} | MCC={m['mcc']:.4f} | Acc={m['accuracy']:.4f} | F1={m['macro_f1']:.4f}",
            flush=True,
        )
        if m["mcc"] > best_t2_mcc:
            best_t2_mcc = m["mcc"]
            best_t2_name = name

    print(f"  -> Selected Track 2 method: {best_t2_name} (OOF MCC={best_t2_mcc:.4f})", flush=True)
    pd.DataFrame(comp_rows).to_csv(EXP_DIR / "head_comparison.csv", index=False)

    # Save blend & inference config for predict.py
    best_t1_oof = track1_candidates[best_t1_name]
    best_t2_oof, best_t2_cfg = track2_evals[best_t2_name]
    blend_config = {
        "track1_method": best_t1_name,
        "reg_weights": (
            deploy_reg_weights
            if best_t1_name == "nested_simplex_blend"
            else (
                {c: {"linear": 1 / 3, "mlp": 1 / 3, "lgbm": 1 / 3} for c in REGRESSION_TARGETS}
                if best_t1_name == "equal_blend"
                else {
                    c: {h: (1.0 if h == best_t1_name else 0.0) for h in head_oofs}
                    for c in REGRESSION_TARGETS
                }
            )
        ),
        "reg_blend_weights_nested": deploy_reg_weights,
        "mc_prob_weights": deploy_mc_weights,
        "track2_method": best_t2_name,
        "track2_config": best_t2_cfg,
        "best_params": {
            "linear": lin_params,
            "mlp": mlp_params,
            "lgbm": lgb_params,
            "herg_logreg": h_lr_params,
            "herg_mlp": h_mlp_params,
            "herg_lgbm": h_lgb_params,
        },
    }
    (MODEL_OUT_DIR / "blend_config.json").write_text(json.dumps(blend_config, indent=2))

    # Build and save final OOF dataframe + official evaluate_oof metrics
    oof_df = pd.DataFrame({ID_COL: y_df[ID_COL], SMILES_COL: y_df[SMILES_COL]})
    for col in REGRESSION_TARGETS:
        oof_df[col] = best_t1_oof[col]
    oof_df["hERG_Tier"] = best_t2_oof.astype(int)
    # Also retain individual head predictions for downstream cross-experiment ensembling
    for hname, h_oof in head_oofs.items():
        for col in REGRESSION_TARGETS:
            oof_df[f"{hname}_{col}"] = h_oof[col]
    for c_idx in range(3):
        oof_df[f"mc_blend_p{c_idx}"] = mc_blend_probs[:, c_idx]
    oof_df.to_csv(EXP_DIR / "oof_predictions.csv", index=False)

    metrics_df, headline = evaluate_oof(y_df, oof_df, splits=splits)
    metrics_df.to_csv(EXP_DIR / "metrics.csv", index=False)
    print_metrics_summary(metrics_df)
    print(
        f"\n[{_ts()}] Training complete in {time.monotonic() - t_start:.1f}s | "
        f"OOF MA-RAE={headline['oof_ma_rae']:.4f} | OOF hERG MCC={headline['oof_herg_mcc']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
