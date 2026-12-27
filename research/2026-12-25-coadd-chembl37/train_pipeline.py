"""Train & evaluate restored Checkpoint #3 pipeline upgraded with CO-ADD + ChEMBL-37 `cf85` backbones and features.

Strictly preserves restored Checkpoint #3 (`research/2026-12-22-autoresearch/`, commit `c645a57`) canonical protocol:
  - Split: 7-fold pure-novel Taylor-Butina (`src.splits.load_butina_splits()`, N=824 novel val, 0% published, zero peeking)
  - Feature store: exact 12 Boltz-2 protein pockets, 0 Chai-1 pockets (`research/2026-12-22-autoresearch/` kept 100% read-only)
  - 6 unchanged non-external / pure-3D base models loaded read-only from `research/2026-12-22-autoresearch/preds/`:
      `boltz2_causilo_struct`, `boltz2_kumo_struct`, `causilo_mega`,
      `kernel_rbf_mm_svr`, `mm_resmlp_2d_jepa_oa`, `mm_tabm_log_rptec`
  - 10 external-transfer / pretrained models retrained with CO-ADD + ChEMBL-37 (`coadd_cb37_*`) into `preds/`:
      1-2. `causilo_mega_v3_cb37`, `kumo_mega_v3_cb37` (`train_mega_direct_v3.py` recipe)
      3-6. `l2_causilo_adme_v2_cb37`, `l2_kumo_adme_v2_cb37`, `causilo_adme_resid_v2_cb37`, `kumo_adme_resid_v2_cb37` (`train_l2_adme_v2.py` recipe)
      7.   `atom_attn_cofold_net_cb37` (`train_atom_attn_cofold_net.py` recipe from `coadd_cb37_chemeleon_cf85_mp.pt`)
      8.   `graphgps_cofold_ft_cb37` (`train_graphgps_ft.py` recipe from `coadd_cb37_graphgps_cf85.pt`)
      9.   `gnn_cotrain_ext_cofold_cb37` (`train_cotrain_ext_adme_gnn.py` recipe co-trained on `chembl37_coadd_cf85.parquet`)
      10.  `ext_adme_molformer_ft_tta8_cb37` (`train_ext_mol_specialists.py` pure SMILES 8x TTA from `coadd_cb37_molformer_cf85_bb.pt`)
  - Exact Checkpoint #3 nested ensemble aggregator (`build_submission_checkpoint.py`):
      Track 1 (`MA-RAE`): `fit_sparse_pertarget_ensemble` (`Sparse_PerTarget` + strictly inside-fold 1-param `TL-1p` on HLM)
      Track 2 (`MCC`):    `SparseShrunkLL+Bridge_BayesMCC` (`fit_sparse_ll_probs(max_ll_gap=0.028, l2=0.04)` + zero-param `bayes_expected_mcc_decode`)
  - Acceptance rule (`AGENTS.md`, per-leg `>= 0.01` propagation + non-regressing final ensemble):
      Accept each leg whose standalone validation score improves by `>= 0.01` (`-0.010` MA-RAE or `+0.010` MCC),
      discard legs below `0.01`, and verify final Option A nested linear ensemble does not regress vs restored
      Checkpoint #3 (`MA-RAE <= 0.7178`, `hERG MCC >= 0.5115`).
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache"
PREDS_DIR = EXP_DIR / "preds"
SUB_DIR = EXP_DIR / "submission"

AUTORESEARCH_DIR = EXP_DIR.parent / "2026-12-22-autoresearch"
BASE_CACHE_DIR = AUTORESEARCH_DIR / "cache"
BASE_PREDS_DIR = AUTORESEARCH_DIR / "preds"
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

from src.config import LOG10_TARGETS, MODELS_DIR  # noqa: E402

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from chemprop.data import BatchMolGraph  # noqa: E402
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer  # noqa: E402
from chemprop.nn import BondMessagePassing, MeanAggregation  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.metrics import f1_score, log_loss, matthews_corrcoef  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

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
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
)
from feature_store import load_all_feature_blocks  # noqa: E402
from pretrain_graphgps_ext import GraphGPSBackbone, featurize_smiles_parallel  # noqa: E402
from src.submission import save_and_verify_submissions  # noqa: E402
from train_atom_attn_cofold_net import AtomAttnCoFoldNet  # noqa: E402
from train_boltz2_specialists import B2_TARGET_PK, _svd_std_block  # noqa: E402
from train_causilo_kumo_v2 import _predict_kumo_n  # noqa: E402
from train_e2e_mol_cofold_net import _ord_to_probs, _qt_block, _std_clip  # noqa: E402
from train_finetune_gnn import _cluster_inner_folds  # noqa: E402
from train_graphgps_ft import GraphGPSCoFoldNet  # noqa: E402
from train_l1_joint_l2_openadmet import _fit_joint_l1_inner, _load_or_build_joint_feats  # noqa: E402
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier  # noqa: E402
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier  # noqa: E402
from train_pocket_residual_experts import _inner_oof_multitask_tabm  # noqa: E402
from train_tabm_v2_and_pocket import _build_mega_tabm_fold, _load_u2_vac_cls  # noqa: E402
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices  # noqa: E402

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

MF_DIR = MODELS_DIR / "foundation" / "molformer-xl"
CKPT3_BASE_MARAE = 0.7178
CKPT3_BASE_MCC = 0.5115
PER_LEG_MIN_GAIN = 0.010

QUALIFIED_5_LEGS = (
    "causilo_mega_v3",
    "graphgps_cofold_ft",
    "kumo_mega_v3",
    "l2_causilo_adme_v2",
    "l2_kumo_adme_v2",
)

UNCHANGED_CKPT3_MODELS = (
    "boltz2_causilo_struct",
    "boltz2_kumo_struct",
    "causilo_mega",
    "kernel_rbf_mm_svr",
    "mm_resmlp_2d_jepa_oa",
    "mm_tabm_log_rptec",
)

UPGRADED_MODEL_MAP = {
    "atom_attn_cofold_net": "atom_attn_cofold_net_cb37",
    "causilo_adme_resid_v2": "causilo_adme_resid_v2_cb37",
    "causilo_mega_v3": "causilo_mega_v3_cb37",
    "ext_adme_molformer_ft_tta8": "ext_adme_molformer_ft_tta8_cb37",
    "gnn_cotrain_ext_cofold": "gnn_cotrain_ext_cofold_cb37",
    "graphgps_cofold_ft": "graphgps_cofold_ft_cb37",
    "kumo_adme_resid_v2": "kumo_adme_resid_v2_cb37",
    "kumo_mega_v3": "kumo_mega_v3_cb37",
    "l2_causilo_adme_v2": "l2_causilo_adme_v2_cb37",
    "l2_kumo_adme_v2": "l2_kumo_adme_v2_cb37",
}


def _save_npz(
    name: str,
    oof_novel: np.ndarray,
    test_pred: np.ndarray,
    herg_probs_novel: np.ndarray | None = None,
    herg_probs_test: np.ndarray | None = None,
) -> None:
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "oof_novel": oof_novel.astype(np.float32),
        "test_pred": test_pred.astype(np.float32),
    }
    if herg_probs_novel is not None and herg_probs_test is not None:
        payload["herg_probs_novel"] = herg_probs_novel.astype(np.float32)
        payload["herg_probs_test"] = herg_probs_test.astype(np.float32)
    np.savez_compressed(PREDS_DIR / f"{name}.npz", **payload)


def load_ckpt3_with_cb37_features(data: dict) -> tuple[dict, np.ndarray]:
    """Load exact 12-pocket Checkpoint #3 feature store and attach the 3 CO-ADD + ChEMBL-37 cf85 blocks."""
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    assert len(b2_keys) == 12 and len(c1_keys) == 0, (
        f"Expected Checkpoint #3 12 Boltz-2 / 0 Chai-1 pockets, got {len(b2_keys)} / {len(c1_keys)}"
    )

    dm = np.load(BASE_CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)

    p_mmf = BASE_CACHE_DIR / "oneadmet_mega_molformer_feats.npz"
    if p_mmf.exists():
        d_mmf = np.load(p_mmf)
        feats["oa_mega_mf_preds"] = d_mmf["preds"].astype(np.float32)
        feats["oa_mega_mf_emb"] = d_mmf["emb"].astype(np.float32)

    for tag, fn in (
        ("cb37_ch", "coadd_cb37_chemeleon_cf85_feats.npz"),
        ("cb37_gps", "coadd_cb37_graphgps_cf85_feats.npz"),
        ("cb37_mf", "coadd_cb37_molformer_cf85_feats.npz"),
    ):
        p = CACHE_DIR / fn
        assert p.exists(), f"Missing {p}; run pretrain_backbones.py first!"
        d = np.load(p, allow_pickle=True)
        feats[f"{tag}_preds"] = d["preds"].astype(np.float32)
        feats[f"{tag}_emb"] = d["emb"].astype(np.float32)

    c6a_fold = np.load(BASE_CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    return feats, c6a_fold


def _build_oa_transfer_matrices(feats: dict) -> tuple[np.ndarray, np.ndarray]:
    """Build (oa_preds_all_without_mega, oa_all_preds_with_mega) including CO-ADD + ChEMBL-37 cf85."""
    oa_base_list = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_base_list.append(feats["oa_molformer_preds"])
    p_cb = BASE_CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        oa_base_list.append(np.load(p_cb)["preds"].astype(np.float32))
    if "oa_mega_mf_preds" in feats:
        oa_base_list.append(feats["oa_mega_mf_preds"])
    for ekp in (
        "ext_adme_ch_preds", "ext_herg_ch_preds", "ext_adme_mf_preds",
        "oa_mega_gps_preds", "ext_adme_gps_preds", "ext_herg_gps_preds",
        "cb37_ch_preds", "cb37_gps_preds", "cb37_mf_preds",
    ):
        if ekp in feats:
            oa_base_list.append(feats[ekp])
    oa_preds_all = np.hstack(oa_base_list).astype(np.float32)
    oa_all_preds = np.hstack([feats["oa_mega_preds"], oa_preds_all]).astype(np.float32)
    return oa_preds_all, oa_all_preds


# ---------------------------------------------------------------------------
# Pillar 1: Mega-Direct-v3 (`causilo_mega_v3_cb37`, `kumo_mega_v3_cb37`)
# ---------------------------------------------------------------------------
def train_mega_v3(data: dict, feats: dict, c6a_fold: np.ndarray, force: bool = False) -> None:
    p_c = PREDS_DIR / "causilo_mega_v3_cb37.npz"
    p_k = PREDS_DIR / "kumo_mega_v3_cb37.npz"
    if not force and p_c.exists() and p_k.exists():
        print("[skip] Mega-Direct-v3 CB37 models already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    pslices = _build_pocket_slices()
    _, oa_all_preds = _build_oa_transfer_matrices(feats)
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    phys_extra = np.hstack([feats["adme_domain"], feats["boltz2_scores_all"]]).astype(np.float32)
    has_mmf = "oa_mega_mf_emb" in feats
    print(
        f"[Mega-Direct-v3 CB37] OA+CB37={oa_all_preds.shape[1]} | phys+cofold={phys_extra.shape[1]} | "
        f"Boltz2_pks={len(b2_emb_keys)} | MegaMF={has_mmf}",
        flush=True,
    )

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    k_budget = (260, 340, 360, 190, 320)
    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_oof, pr_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_k_oof, pr_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}

    ext_emb_keys = [
        ek for ek in (
            "ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb",
            "oa_mega_gps_emb", "ext_adme_gps_emb", "ext_herg_gps_emb",
            "cb37_ch_emb", "cb37_gps_emb", "cb37_mf_emb",
        )
        if ek in feats
    ]

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
            u2_key = TARGET_U2_DOCK[tgt]
            mj_mat = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA[tgt]]).astype(np.float32)
            pocket_phys = np.hstack([
                feats["gnina_scores"][:, ps["gnina"]], feats["prolif_summary"][:, ps["prolif_sum"]],
                feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
            ]).astype(np.float32)
            pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
            nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
            pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)

            X_d = np.hstack([phys_extra, pocket_phys, pr_act[:, : min(140, pr_act.shape[1])], feats["rdkit_2d"], oa_all_preds, c6a_fold[k]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr, s_va, s_te = [], [], []
            svd_list = [
                (feats[u2_key], 48),
                (feats["u2_vac_mean_boltz"], 48),
                (feats["oa_mega_emb"], 56),
                (mj_mat, 56),
                (pr_csr, 40),
            ]
            if has_mmf:
                svd_list.append((feats["oa_mega_mf_emb"], 56))
            for ek in ext_emb_keys:
                svd_list.append((feats[ek], 48))

            for src, nc in svd_list:
                svd = TruncatedSVD(n_components=min(nc, src.shape[1] - 1), random_state=542 + k + j)
                s_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
                s_va.append(svd.transform(src[va_idx]).astype(np.float32))
                s_te.append(svd.transform(src[te_idx]).astype(np.float32))

            b2_tgt = [feats[f"boltz2_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt:
                a, b, c = _svd_std_block(np.hstack(b2_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=56, seed=642 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if len(b2_emb_keys) >= 2:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=56, seed=742 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            yj = y_eval[tr_idx, j][mj]
            if j == 3:
                yj = np.clip(yj, 0.0, 99.0)
            m_sel = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=320, learning_rate=0.04, num_leaves=31,
                subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=542 + k + j, verbose=-1,
            )
            m_sel.fit(xtr[mj], yj)
            cols = np.sort(np.argsort(-m_sel.booster_.feature_importance(importance_type="gain"))[: min(k_budget[j], xtr.shape[1])])

            if j == 4:
                pk_v, pk_t, qkv, qkt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=542 + k, num_estimators=16)
                pc_v, pc_t, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], seed=542 + k)
                pr_k_oof[va_idx] = qkv
                pr_k_te += qkt / n_folds
                pr_c_oof[va_idx] = qcv
                pr_c_te += qct / n_folds
            else:
                pk_v, pk_t = _predict_kumo_n(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=542 + k, num_estimators=16)
                pc_v, pc_t = _predict_causilo(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], is_clf=False, seed=542 + k)

            if j == 3:
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
            oof_k[va_idx, j] = pk_v
            te_k[:, j] += pk_t / n_folds
            oof_c[va_idx, j] = pc_v
            te_c[:, j] += pc_t / n_folds
        print(f"  [Mega-Direct-v3 CB37] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    kumo_cache.clear()
    del kumo_cache
    gc.collect()
    torch.cuda.empty_cache()

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    for nm, oo, te, po, pt in (
        ("causilo_mega_v3_cb37", oof_c, te_c, pr_c_oof, pr_c_te),
        ("kumo_mega_v3_cb37", oof_k, te_k, pr_k_oof, pr_k_te),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        pn = _norm_probs(po[nov_idx][mhn])
        ll = float(log_loss(ht_n[mhn].astype(int), pn, labels=[0, 1, 2]))
        bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(pn)))
        print(format_metrics_line(nm, m, sec=dt) + f" | 999Q LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
        _save_npz(nm, oo[nov_idx], te, po[nov_idx], pt)


# ---------------------------------------------------------------------------
# Pillar 2: L2-ADME-v2 & ADME-Resid-v2 (`l2_*_adme_v2_cb37`, `*_adme_resid_v2_cb37`)
# ---------------------------------------------------------------------------
def train_l2_adme_v2(data: dict, feats: dict, c6a_fold: np.ndarray, dev: torch.device, force: bool = False) -> None:
    targets_npz = [
        PREDS_DIR / "l2_kumo_adme_v2_cb37.npz",
        PREDS_DIR / "l2_causilo_adme_v2_cb37.npz",
        PREDS_DIR / "kumo_adme_resid_v2_cb37.npz",
        PREDS_DIR / "causilo_adme_resid_v2_cb37.npz",
    ]
    if not force and all(p.exists() for p in targets_npz):
        print("[skip] L2-ADME-v2 & Resid-v2 CB37 models already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    feats["u2_vac_cls_boltz"] = _load_u2_vac_cls(data)
    oa_preds_all, oa_all_preds = _build_oa_transfer_matrices(feats)
    feats["oa_preds_all"] = oa_preds_all
    has_mmf = "oa_mega_mf_emb" in feats

    adme_dom = np.hstack([feats["adme_domain"], feats["boltz2_scores_all"]]).astype(np.float32)
    print(f"[L2-ADME-v2 CB37] ADME-domain+Boltz2={adme_dom.shape} | OA+CB37 preds={oa_all_preds.shape}", flush=True)

    oa_df = pd.read_parquet(BASE_CACHE_DIR / "oneadmet_clean.parquet")
    oa_tasks = [c for c in oa_df.columns if c not in ("ik14", "SMILES")]
    oa_y_raw = oa_df[oa_tasks].to_numpy(dtype=np.float32)
    oa_med = np.nanmedian(oa_y_raw, axis=0).astype(np.float32)
    oa_sc = np.maximum(np.nanmean(np.abs(oa_y_raw - oa_med[None, :]), axis=0).astype(np.float32), 1e-3)
    oa_obs = np.isfinite(oa_y_raw)
    oa_yz = np.clip(np.where(oa_obs, (oa_y_raw - oa_med[None, :]) / oa_sc[None, :], 0.0), -10.0, 10.0).astype(np.float32)

    oa_tw = np.clip((3000.0 / np.maximum(oa_obs.sum(0), 100.0)) ** 0.35, 0.5, 2.5).astype(np.float32)
    for j, c in enumerate(oa_tasks):
        if any(k in c.lower() for k in (
            "ppb_human", "mdck", "microsome", "herg", "kcnh2", "cyp3a4", "cyp2d6", "cyp2c9",
            "cp3a4", "cp2d6", "cp2c9", "aofa", "aofb", "hyes", "mdr1", "abcg2", "caco",
            "pampa", "logd74", "cell-prolif", "pgi50", "renal",
        )):
            oa_tw[j] *= 1.8
    oa_tw_t = torch.from_numpy(oa_tw).to(dev)

    oa_smis = oa_df["SMILES"].astype(str).tolist()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    oa_fps, oa_d2, pb_fps, pb_d2 = _load_or_build_joint_feats(oa_smis, pb_smis)

    def _signed_log1p(arr: np.ndarray) -> np.ndarray:
        fin = np.isfinite(arr)
        out = np.full_like(arr, np.nan, dtype=np.float32)
        out[fin] = (np.sign(arr[fin]) * np.log1p(np.abs(arr[fin]))).astype(np.float32)
        return out

    def _norm_d2(arr: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
        x_log = _signed_log1p(arr)
        x_imp = np.where(np.isfinite(x_log), x_log, med[None, :])
        return np.clip((x_imp - med[None, :]) / iqr[None, :], -6.0, 6.0).astype(np.float32)

    d2_log_oa = _signed_log1p(oa_d2)
    d2_med = np.nanmedian(d2_log_oa, axis=0).astype(np.float32)
    d2_med = np.where(np.isfinite(d2_med), d2_med, 0.0).astype(np.float32)
    d2_imp_oa = np.where(np.isfinite(d2_log_oa), d2_log_oa, d2_med[None, :])
    d2_iqr = np.maximum(np.nanpercentile(d2_imp_oa, 75, axis=0) - np.nanpercentile(d2_imp_oa, 25, axis=0), 1e-2).astype(np.float32)
    X_oa_t = torch.from_numpy(np.hstack([oa_fps.astype(np.float32), _norm_d2(oa_d2, d2_med, d2_iqr)]))
    X_pb_t = torch.from_numpy(np.hstack([pb_fps.astype(np.float32), _norm_d2(pb_d2, d2_med, d2_iqr)]))
    y_oa_t = torch.from_numpy(oa_yz)
    m_oa_t = torch.from_numpy(oa_obs.astype(np.float32))
    del oa_fps, pb_fps, oa_d2, pb_d2, d2_log_oa, d2_imp_oa
    gc.collect()

    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    feats["moljepa_next4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"],
        feats["prolif_summary"], feats["u2_dock_shifts"], adme_dom,
    ]).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]
    pslices = _build_pocket_slices()

    k_feat_direct = (280, 350, 350, 200, 350)
    k_feat_resid = (240, 310, 310, 190, 310)

    oof_l2_k, te_l2_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_l2_c, te_l2_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_l2_k_oof, pr_l2_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_l2_c_oof, pr_l2_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_qt_k_oof, pr_qt_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_qt_c_oof, pr_qt_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_res_k, te_res_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_res_c, te_res_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    kumo_cache: dict = {}

    ext_emb_keys = [
        eke for eke in (
            "ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb",
            "oa_mega_gps_emb", "ext_adme_gps_emb", "ext_herg_gps_emb",
            "cb37_ch_emb", "cb37_gps_emb", "cb37_mf_emb",
        )
        if eke in feats
    ]
    b2_pk_map = {
        "HLM_CLint": ("CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C19", "CYP2C8"),
        "MDCK-MDR1_Papp": ("Pgp_ABCB1", "BCRP_ABCG2"),
        "PPB_fu": ("HSA_ALB_Site1", "HSA_ALB_Site2", "AGP_ORM"),
        "RPTEC_Cytotoxicity": ("MATE1_SLC47A1", "OCT2_SLC22A2", "OAT1_SLC22A6"),
        "hERG_Inhibition": ("hERG_KCNH2",),
    }
    b2_all_embs = [feats[k_] for k_ in sorted(feats) if k_.startswith("boltz2_emb_")]

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        l1_tr, l1_va, l1_te, _, _, _, _ = _fit_joint_l1_inner(
            X_oa_t, y_oa_t, m_oa_t, oa_tw_t, X_pb_t, tr_idx, va_idx, te_idx, data, cluster_ids, n_inner=4, epochs=24, seed=142 + k
        )
        xm_tr, xm_va, xm_te = _build_mega_tabm_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=142 + k)
        anc_tr, anc_va, anc_te = _inner_oof_multitask_tabm(xm_tr, xm_va, xm_te, tr_idx, data, cluster_ids, n_inner=5, epochs=50, seed=142 + k)
        del xm_tr, xm_va, xm_te
        torch.cuda.empty_cache()

        m_hlm = np.isfinite(y_eval[tr_idx, 0])
        res_tl = minimize_scalar(
            lambda b: float(np.mean(np.abs(y_eval[tr_idx, 0][m_hlm] - _tl1p_transform(anc_tr[m_hlm, 0], b, lo_hlm, hi_hlm)))),
            bounds=(0.05, 2.5), method="bounded",
        )
        b_hlm_k = float(res_tl.x)
        anc_tr_w, anc_va_w, anc_te_w = anc_tr.copy(), anc_va.copy(), anc_te.copy()
        anc_tr_w[:, 0] = _tl1p_transform(anc_tr_w[:, 0], b_hlm_k, lo_hlm, hi_hlm).astype(np.float32)
        anc_va_w[:, 0] = _tl1p_transform(anc_va_w[:, 0], b_hlm_k, lo_hlm, hi_hlm).astype(np.float32)
        anc_te_w[:, 0] = _tl1p_transform(anc_te_w[:, 0], b_hlm_k, lo_hlm, hi_hlm).astype(np.float32)
        for a in (anc_tr_w, anc_va_w, anc_te_w):
            a[:, 3] = np.clip(a[:, 3], 0.0, 99.0)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
            u2_key = TARGET_U2_DOCK[tgt]
            mj_mat = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA[tgt]]).astype(np.float32)
            pocket_phys = np.hstack([
                feats["gnina_scores"][:, ps["gnina"]], feats["prolif_summary"][:, ps["prolif_sum"]],
                feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
            ]).astype(np.float32)
            pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
            nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
            pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)

            X_d = np.hstack([adme_dom, pocket_phys, pr_act[:, : min(160, pr_act.shape[1])], feats["rdkit_2d"], oa_all_preds, c6a_fold[k]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)
            svd_srcs = [
                (feats[u2_key], 64, False),
                (feats["u2_vac_mean_boltz"], 64, False),
                (feats["oa_mega_emb"], 64, False),
                (mj_mat, 64, False),
                (pr_csr, 48, False),
            ]
            if has_mmf:
                svd_srcs.append((feats["oa_mega_mf_emb"], 64, False))
            for eke in ext_emb_keys:
                svd_srcs.append((feats[eke], 48, False))
            b2_tgt_embs = [feats[f"boltz2_emb_{pk}"] for pk in b2_pk_map[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt_embs:
                svd_srcs.append((np.hstack(b2_tgt_embs).astype(np.float32), min(64, 48 if len(b2_tgt_embs) == 1 else 64), True))
            if len(b2_all_embs) >= 2:
                svd_srcs.append((np.hstack(b2_all_embs).astype(np.float32), 64, True))

            s_tr, s_va, s_te = [], [], []
            for src, nc, do_std in svd_srcs:
                if do_std:
                    ss = StandardScaler().fit(src[tr_idx])
                    tr_s = np.clip(ss.transform(src[tr_idx]), -6.0, 6.0).astype(np.float32)
                    va_s = np.clip(ss.transform(src[va_idx]), -6.0, 6.0).astype(np.float32)
                    te_s = np.clip(ss.transform(src[te_idx]), -6.0, 6.0).astype(np.float32)
                    svd = TruncatedSVD(n_components=min(nc, tr_s.shape[1] - 1), random_state=142 + k + j)
                    s_tr.append(svd.fit_transform(tr_s).astype(np.float32))
                    s_va.append(svd.transform(va_s).astype(np.float32))
                    s_te.append(svd.transform(te_s).astype(np.float32))
                else:
                    svd = TruncatedSVD(n_components=min(nc, src.shape[1] - 1), random_state=142 + k + j)
                    s_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
                    s_va.append(svd.transform(src[va_idx]).astype(np.float32))
                    s_te.append(svd.transform(src[te_idx]).astype(np.float32))

            xtr = np.hstack([anc_tr_w, l1_tr, X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([anc_va_w, l1_va, X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([anc_te_w, l1_te, X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            yj = y_eval[tr_idx, j][mj]
            if j == 3:
                yj = np.clip(yj, 0.0, 99.0)

            m_sel = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=320, learning_rate=0.04, num_leaves=31,
                subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=142 + k + j, verbose=-1,
            )
            m_sel.fit(xtr[mj], yj)
            imp = m_sel.booster_.feature_importance(importance_type="gain")
            kd = k_feat_direct[j]
            cols_d = np.sort(np.concatenate([np.arange(13, dtype=np.int64), 13 + np.argsort(-imp[13:])[: min(kd - 13, xtr.shape[1] - 13)]]))

            if j == 4:
                pk_v, pk_t, qtv, qtt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols_d], yj, xva[:, cols_d], xte[:, cols_d], model_cache=kumo_cache, seed=142 + k, num_estimators=16)
                pr_qt_k_oof[va_idx] = qtv
                pr_qt_k_te += qtt / n_folds
                pc_v, pc_t, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols_d], yj, xva[:, cols_d], xte[:, cols_d], seed=142 + k)
                pr_qt_c_oof[va_idx] = qcv
                pr_qt_c_te += qct / n_folds
            else:
                pk_v, pk_t = _predict_kumo_n(xtr[mj][:, cols_d], yj, xva[:, cols_d], xte[:, cols_d], is_clf=False, model_cache=kumo_cache, seed=142 + k, num_estimators=16)
                pc_v, pc_t = _predict_causilo(xtr[mj][:, cols_d], yj, xva[:, cols_d], xte[:, cols_d], is_clf=False, seed=142 + k)
            if j == 3:
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
            oof_l2_k[va_idx, j] = pk_v
            te_l2_k[:, j] += pk_t / n_folds
            oof_l2_c[va_idx, j] = pc_v
            te_l2_c[:, j] += pc_t / n_folds

            rj = yj - anc_tr_w[mj, j]
            m_rsel = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=260, learning_rate=0.04, num_leaves=31,
                subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=242 + k + j, verbose=-1,
            )
            m_rsel.fit(xtr[mj], rj)
            rimp = m_rsel.booster_.feature_importance(importance_type="gain")
            kr = k_feat_resid[j]
            cols_r = np.sort(np.concatenate([np.arange(13, dtype=np.int64), 13 + np.argsort(-rimp[13:])[: min(kr - 13, xtr.shape[1] - 13)]]))

            rk_v, rk_t = _predict_kumo_n(xtr[mj][:, cols_r], rj, xva[:, cols_r], xte[:, cols_r], is_clf=False, model_cache=kumo_cache, seed=242 + k, num_estimators=16)
            rc_v, rc_t = _predict_causilo(xtr[mj][:, cols_r], rj, xva[:, cols_r], xte[:, cols_r], is_clf=False, seed=242 + k)
            fk_v, fk_t = anc_va_w[:, j] + rk_v, anc_te_w[:, j] + rk_t
            fc_v, fc_t = anc_va_w[:, j] + rc_v, anc_te_w[:, j] + rc_t
            if j == 3:
                fk_v, fk_t = np.clip(fk_v, 0.0, 99.0), np.clip(fk_t, 0.0, 99.0)
                fc_v, fc_t = np.clip(fc_v, 0.0, 99.0), np.clip(fc_t, 0.0, 99.0)
            oof_res_k[va_idx, j] = fk_v
            te_res_k[:, j] += fk_t / n_folds
            oof_res_c[va_idx, j] = fc_v
            te_res_c[:, j] += fc_t / n_folds

        # Direct 3-class hERG_Tier L2 Classifier (`l2_*_adme_v2_cb37`)
        ps = pslices["hERG_Inhibition"]
        pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
        nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
        pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)
        pocket_phys = np.hstack([
            feats["gnina_scores"][:, ps["gnina"]], feats["prolif_summary"][:, ps["prolif_sum"]],
            feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
        ]).astype(np.float32)
        mj_h = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA["hERG_Inhibition"]]).astype(np.float32)
        svd_h_srcs = [
            (feats[TARGET_U2_DOCK["hERG_Inhibition"]], 48, False),
            (feats["u2_vac_mean_boltz"], 48, False),
            (feats["oa_mega_emb"], 48, False),
            (mj_h, 48, False),
        ]
        if has_mmf:
            svd_h_srcs.append((feats["oa_mega_mf_emb"], 48, False))
        for eke in ext_emb_keys:
            svd_h_srcs.append((feats[eke], 48, False))
        if "boltz2_emb_hERG_KCNH2" in feats:
            svd_h_srcs.append((feats["boltz2_emb_hERG_KCNH2"], 48, True))

        sh_tr, sh_va, sh_te = [], [], []
        for src, nc, do_std in svd_h_srcs:
            if do_std:
                ss = StandardScaler().fit(src[tr_idx])
                tr_s = np.clip(ss.transform(src[tr_idx]), -6.0, 6.0).astype(np.float32)
                va_s = np.clip(ss.transform(src[va_idx]), -6.0, 6.0).astype(np.float32)
                te_s = np.clip(ss.transform(src[te_idx]), -6.0, 6.0).astype(np.float32)
                svd = TruncatedSVD(n_components=min(nc, tr_s.shape[1] - 1), random_state=342 + k)
                sh_tr.append(svd.fit_transform(tr_s).astype(np.float32))
                sh_va.append(svd.transform(va_s).astype(np.float32))
                sh_te.append(svd.transform(te_s).astype(np.float32))
            else:
                svd = TruncatedSVD(n_components=min(nc, src.shape[1] - 1), random_state=342 + k)
                sh_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
                sh_va.append(svd.transform(src[va_idx]).astype(np.float32))
                sh_te.append(svd.transform(src[te_idx]).astype(np.float32))

        X_dh = np.hstack([adme_dom, pocket_phys, pr_act[:, : min(160, pr_act.shape[1])], feats["rdkit_2d"], oa_all_preds, c6a_fold[k]]).astype(np.float32)
        X_dh = np.where(np.isfinite(X_dh), X_dh, np.nan)
        xtr_h = np.hstack([anc_tr_w, l1_tr, X_dh[tr_idx], *sh_tr]).astype(np.float32)
        xva_h = np.hstack([anc_va_w, l1_va, X_dh[va_idx], *sh_va]).astype(np.float32)
        xte_h = np.hstack([anc_te_w, l1_te, X_dh[te_idx], *sh_te]).astype(np.float32)
        mh = np.isfinite(herg_tier[tr_idx])
        mc_sel = lgb.LGBMClassifier(
            n_estimators=320, learning_rate=0.04, num_leaves=31,
            subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=342 + k, verbose=-1,
        )
        mc_sel.fit(xtr_h[mh], herg_tier[tr_idx][mh].astype(int))
        impc = mc_sel.booster_.feature_importance(importance_type="gain")
        cols_c = np.sort(np.concatenate([np.arange(13, dtype=np.int64), 13 + np.argsort(-impc[13:])[: min(307, xtr_h.shape[1] - 13)]]))
        ck_v, ck_t = _predict_kumo_n(xtr_h[mh][:, cols_c], herg_tier[tr_idx][mh], xva_h[:, cols_c], xte_h[:, cols_c], is_clf=True, model_cache=kumo_cache, seed=342 + k, num_estimators=16)
        cc_v, cc_t = _predict_causilo(xtr_h[mh][:, cols_c], herg_tier[tr_idx][mh], xva_h[:, cols_c], xte_h[:, cols_c], is_clf=True, seed=342 + k)
        pr_l2_k_oof[va_idx] = ck_v
        pr_l2_k_te += ck_t / n_folds
        pr_l2_c_oof[va_idx] = cc_v
        pr_l2_c_te += cc_t / n_folds
        print(f"  [L2-ADME-v2 CB37] fold {k}/{n_folds - 1} done (b_hlm={b_hlm_k:.3f}, {time.monotonic() - tk:.1f}s)", flush=True)

    kumo_cache.clear()
    del kumo_cache, X_oa_t, X_pb_t, y_oa_t, m_oa_t
    gc.collect()
    torch.cuda.empty_cache()

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    for nm, oo, te, po, pt in (
        ("l2_kumo_adme_v2_cb37", oof_l2_k, te_l2_k, pr_l2_k_oof, pr_l2_k_te),
        ("l2_causilo_adme_v2_cb37", oof_l2_c, te_l2_c, pr_l2_c_oof, pr_l2_c_te),
        ("kumo_adme_resid_v2_cb37", oof_res_k, te_res_k, pr_qt_k_oof, pr_qt_k_te),
        ("causilo_adme_resid_v2_cb37", oof_res_c, te_res_c, pr_qt_c_oof, pr_qt_c_te),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        pn = _norm_probs(po[nov_idx][mhn])
        ll = float(log_loss(ht_n[mhn].astype(int), pn, labels=[0, 1, 2]))
        bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(pn)))
        print(format_metrics_line(nm, m, sec=dt) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
        _save_npz(nm, oo[nov_idx], te, po[nov_idx], pt)


# ---------------------------------------------------------------------------
# Pillar 3A: AtomAttn CoFold Net (`atom_attn_cofold_net_cb37`)
# ---------------------------------------------------------------------------
def train_atom_attn(data: dict, feats: dict, c6a_fold: np.ndarray, dev: torch.device, force: bool = False) -> None:
    out_p = PREDS_DIR / "atom_attn_cofold_net_cb37.npz"
    if not force and out_p.exists():
        print("[skip] atom_attn_cofold_net_cb37 already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    _, oa_all_preds = _build_oa_transfer_matrices(feats)
    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    cofold_scal_mat = np.hstack([
        feats["adme_domain"], feats["gnina_scores"], feats["drugclip_sims"],
        feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"],
        feats["boltz2_scores_all"],
    ]).astype(np.float32)

    featurizer = SimpleMoleculeMolGraphFeaturizer()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]

    mp_ckpt = CACHE_DIR / "coadd_cb37_chemeleon_cf85_mp.pt"
    sd = torch.load(mp_ckpt, map_location="cpu", weights_only=False)
    print(f"[AtomAttn CB37] Training 12-pocket AtomAttn from {mp_ckpt.name} | oa+cb37={oa_all_preds.shape}", flush=True)

    extra_emb_keys = [
        k_ for k_ in (
            "oa_mega_mf_emb", "ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb",
            "ext_adme_gps_emb", "ext_herg_gps_emb", "cb37_ch_emb", "cb37_gps_emb", "cb37_mf_emb",
        )
        if k_ in feats
    ]

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 24, 64
    tgt_w_t = torch.tensor([1.40, 1.15, 1.00, 1.50, 0.80], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        m_tr, m_va, m_te = [], [], []
        for ek in b2_keys + ["u2_dock_all15_cnn", "u2_vac_mean_boltz", "oa_mega_emb"] + extra_emb_keys:
            a, b, c = _std_clip(feats[ek], tr_idx, va_idx, te_idx)
            m_tr.append(a); m_va.append(b); m_te.append(c)
        for mat in (cofold_scal_mat, oa_all_preds, np.hstack([feats["rdkit_2d"], c6a_fold[k]])):
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=42 + k)
            m_tr.append(a); m_va.append(b); m_te.append(c)

        tok_dims = [x.shape[1] for x in m_tr]
        m_tr_t = [torch.from_numpy(x).to(dev) for x in m_tr]
        m_va_t = [torch.from_numpy(x).to(dev) for x in m_va]
        m_te_t = [torch.from_numpy(x).to(dev) for x in m_te]

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=2100 + k)
        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(5042 + 100 * k + s)
            rng = np.random.default_rng(5042 + 100 * k + s)
            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = AtomAttnCoFoldNet(mp, tok_dims, d_model=256, drop=0.28).to(dev)
            opt = torch.optim.AdamW([
                {"params": model.mp.parameters(), "lr": 9.0e-5, "weight_decay": 1.5e-2},
                {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 6.0e-4, "weight_decay": 2.0e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err, best_ce = np.full(5, np.inf), np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_batch(graphs_list, mod_list, idx_tensor=None):
                rc, pc = [], []
                for st in range(0, len(graphs_list), 256):
                    bmg = BatchMolGraph(graphs_list[st : st + 256])
                    bmg.to(dev)
                    ml = [x[idx_tensor[st : st + 256]] for x in mod_list] if idx_tensor is not None else [x[st : st + 256] for x in mod_list]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg, ml)
                    rc.append(pz.float() * sc_t + med_t)
                    pc.append(_ord_to_probs(ol.float(), cl.float()))
                r_np = torch.cat(rc).cpu().numpy()
                r_np[:, 3] = np.clip(np.expm1(np.clip(r_np[:, 3], -1.0, 5.0)), 0.0, 99.0)
                return r_np, torch.cat(pc).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                for p in model.mp.parameters():
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bmg = BatchMolGraph([in_tr_graphs[i] for i in bi])
                    bmg.to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    gi = in_tr_t[bi_t]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg, [x[gi] for x in m_tr_t])
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        yt_b = ty_t[bi_t][mt]
                        s1 = torch.sigmoid(ol_f[mt, 0])
                        s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                        l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                            s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                        )
                        loss = loss + 0.16 * l_ord + 0.12 * F.cross_entropy(cl_f[mt], yt_b)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    iv_r, iv_p = _eval_batch(in_va_graphs, m_tr_t, in_va_t)
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_iv[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_r[mj, j] - y_iv[mj, j])))
                            if ej < best_err[j]:
                                best_err[j] = ej
                                imp_j.append(j)
                    t_imp = False
                    mt = t_iv >= 0
                    if mt.any():
                        ce = float(-np.mean(np.log(np.clip(iv_p[mt, t_iv[mt]], 1e-6, 1.0))))
                        if ce < best_ce:
                            best_ce = ce
                            t_imp = True
                    if imp_j or t_imp:
                        ov_r, ov_p = _eval_batch(va_graphs, m_va_t)
                        ot_r, ot_p = _eval_batch(te_graphs, m_te_t)
                        for j in imp_j:
                            best_va_r[:, j] = ov_r[:, j]
                            best_te_r[:, j] = ot_r[:, j]
                        if t_imp:
                            best_va_p, best_te_p = ov_p, ot_p

            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  [AtomAttn CB37] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    pn = _norm_probs(oof_pr[nov_idx][mhn])
    ll = float(log_loss(ht_n[mhn].astype(int), pn, labels=[0, 1, 2]))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(pn)))
    print(format_metrics_line("atom_attn_cofold_net_cb37", m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    _save_npz("atom_attn_cofold_net_cb37", oof[nov_idx], te_reg, oof_pr[nov_idx], te_pr)


# ---------------------------------------------------------------------------
# Pillar 3B: GraphGPS CoFold Net (`graphgps_cofold_ft_cb37`)
# ---------------------------------------------------------------------------
def train_graphgps(data: dict, feats: dict, c6a_fold: np.ndarray, dev: torch.device, force: bool = False) -> None:
    out_p = PREDS_DIR / "graphgps_cofold_ft_cb37.npz"
    if not force and out_p.exists():
        print("[skip] graphgps_cofold_ft_cb37 already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    _, oa_all_preds = _build_oa_transfer_matrices(feats)
    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    cofold_scal_mat = np.hstack([
        feats["adme_domain"], feats["gnina_scores"], feats["drugclip_sims"],
        feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"],
        feats["boltz2_scores_all"],
    ]).astype(np.float32)

    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = featurize_smiles_parallel(all_smis, nw=16)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]

    gps_ckpt = CACHE_DIR / "coadd_cb37_graphgps_cf85.pt"
    bb_sd = torch.load(gps_ckpt, map_location="cpu", weights_only=True)
    print(f"[GraphGPS CB37] Training 12-pocket GraphGPS from {gps_ckpt.name} | oa+cb37={oa_all_preds.shape}", flush=True)

    extra_emb_keys = [
        k_ for k_ in (
            "oa_mega_mf_emb", "ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb",
            "ext_adme_gps_emb", "ext_herg_gps_emb", "cb37_ch_emb", "cb37_gps_emb", "cb37_mf_emb",
        )
        if k_ in feats
    ]

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 24, 64
    tgt_w_t = torch.tensor([1.40, 1.15, 1.00, 1.50, 0.80], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        m_tr, m_va, m_te = [], [], []
        for ek in b2_keys + ["u2_dock_all15_cnn", "u2_vac_mean_boltz", "oa_mega_emb"] + extra_emb_keys:
            a, b, c = _std_clip(feats[ek], tr_idx, va_idx, te_idx)
            m_tr.append(a); m_va.append(b); m_te.append(c)
        for mat in (cofold_scal_mat, oa_all_preds, np.hstack([feats["rdkit_2d"], c6a_fold[k]])):
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=42 + k)
            m_tr.append(a); m_va.append(b); m_te.append(c)

        tok_dims = [x.shape[1] for x in m_tr]
        m_tr_t = [torch.from_numpy(x).to(dev) for x in m_tr]
        m_va_t = [torch.from_numpy(x).to(dev) for x in m_va]
        m_te_t = [torch.from_numpy(x).to(dev) for x in m_te]

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=2500 + k)
        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(6042 + 100 * k + s)
            rng = np.random.default_rng(6042 + 100 * k + s)
            bb = GraphGPSBackbone(d_model=256, n_layers=6, heads=4, drop=0.15)
            bb.load_state_dict(bb_sd)
            model = GraphGPSCoFoldNet(bb, tok_dims, d_model=256, drop=0.28).to(dev)
            opt = torch.optim.AdamW([
                {"params": model.bb.parameters(), "lr": 1.2e-4, "weight_decay": 1.5e-2},
                {"params": [p for n_, p in model.named_parameters() if not n_.startswith("bb.")], "lr": 6.0e-4, "weight_decay": 2.0e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err, best_ce = np.full(5, np.inf), np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_batch(graphs_list, mod_list, idx_tensor=None):
                rc, pc = [], []
                for st in range(0, len(graphs_list), 256):
                    bg = Batch.from_data_list(graphs_list[st : st + 256]).to(dev)
                    ml = [x[idx_tensor[st : st + 256]] for x in mod_list] if idx_tensor is not None else [x[st : st + 256] for x in mod_list]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bg, ml)
                    rc.append(pz.float() * sc_t + med_t)
                    pc.append(_ord_to_probs(ol.float(), cl.float()))
                r_np = torch.cat(rc).cpu().numpy()
                r_np[:, 3] = np.clip(np.expm1(np.clip(r_np[:, 3], -1.0, 5.0)), 0.0, 99.0)
                return r_np, torch.cat(pc).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                for p in model.bb.parameters():
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bg = Batch.from_data_list([in_tr_graphs[i] for i in bi]).to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    gi = in_tr_t[bi_t]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bg, [x[gi] for x in m_tr_t])
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        yt_b = ty_t[bi_t][mt]
                        s1 = torch.sigmoid(ol_f[mt, 0])
                        s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                        l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                            s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                        )
                        loss = loss + 0.16 * l_ord + 0.12 * F.cross_entropy(cl_f[mt], yt_b)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    iv_r, iv_p = _eval_batch(in_va_graphs, m_tr_t, in_va_t)
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_iv[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_r[mj, j] - y_iv[mj, j])))
                            if ej < best_err[j]:
                                best_err[j] = ej
                                imp_j.append(j)
                    t_imp = False
                    mt = t_iv >= 0
                    if mt.any():
                        ce = float(-np.mean(np.log(np.clip(iv_p[mt, t_iv[mt]], 1e-6, 1.0))))
                        if ce < best_ce:
                            best_ce = ce
                            t_imp = True
                    if imp_j or t_imp:
                        ov_r, ov_p = _eval_batch(va_graphs, m_va_t)
                        ot_r, ot_p = _eval_batch(te_graphs, m_te_t)
                        for j in imp_j:
                            best_va_r[:, j] = ov_r[:, j]
                            best_te_r[:, j] = ot_r[:, j]
                        if t_imp:
                            best_va_p, best_te_p = ov_p, ot_p

            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  [GraphGPS CB37] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    pn = _norm_probs(oof_pr[nov_idx][mhn])
    ll = float(log_loss(ht_n[mhn].astype(int), pn, labels=[0, 1, 2]))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(pn)))
    print(format_metrics_line("graphgps_cofold_ft_cb37", m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    _save_npz("graphgps_cofold_ft_cb37", oof[nov_idx], te_reg, oof_pr[nov_idx], te_pr)


# ---------------------------------------------------------------------------
# Pillar 3C: Live Multi-Assay Co-Trained GNN (`gnn_cotrain_ext_cofold_cb37`)
# ---------------------------------------------------------------------------
def _featurize_cp_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    f = SimpleMoleculeMolGraphFeaturizer()
    return [f(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else None for s in smis]


def _prep_ext_cotrain(pq_path: Path, max_mols: int | None = None, seed: int = 42):
    df = pd.read_parquet(pq_path)
    if max_mols is not None and len(df) > max_mols:
        df = df.sample(n=max_mols, random_state=seed).reset_index(drop=True)
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw = df[tcols].to_numpy(dtype=np.float32)
    smis = df["SMILES"].astype(str).tolist()
    obs = np.isfinite(y_raw)
    is_bin = np.zeros(len(tcols), dtype=bool)
    y_t = np.zeros_like(y_raw, dtype=np.float32)
    for j in range(len(tcols)):
        v = y_raw[obs[:, j], j]
        if len(v) == 0:
            continue
        uniq = np.unique(v)
        if len(uniq) <= 2 and set(np.round(uniq, 4).tolist()).issubset({0.0, 1.0}):
            is_bin[j] = True
            y_t[obs[:, j], j] = v
        else:
            med = float(np.median(v))
            sc = max(float(np.mean(np.abs(v - med))), 1e-3)
            y_t[obs[:, j], j] = np.clip((v - med) / sc, -10.0, 10.0)
    cnts = obs.sum(axis=0).astype(np.float32)
    tw = np.clip((2000.0 / np.maximum(cnts, 50.0)) ** 0.30, 0.4, 2.5).astype(np.float32)
    for j, c in enumerate(tcols):
        if any(k in c.lower() for k in (
            "hlm", "rlm", "mlm", "clint", "t12", "mdck", "caco", "papp", "ppb",
            "lfu", "herg", "hek293", "renal", "kidney", "rbc", "hepg2", "coadd",
        )):
            tw[j] *= 2.2
    nw = 16
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res = list(ex.map(_featurize_cp_chunk, [smis[i::nw] for i in range(nw)]))
    graphs = [None] * len(smis)
    for wi, gc_ in enumerate(res):
        graphs[wi::nw] = gc_
    valid = [i for i, g in enumerate(graphs) if g is not None]
    return [graphs[i] for i in valid], torch.from_numpy(y_t[valid]), torch.from_numpy(obs[valid].astype(np.float32)), torch.from_numpy(is_bin), torch.from_numpy(tw)


class CoTrainExtCoFoldNet(nn.Module):
    def __init__(self, mp: BondMessagePassing, token_dims: list[int], n_ext_adme: int, n_ext_herg: int, d_model: int = 256, drop: float = 0.28):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        self.g_norm = nn.LayerNorm(mp.output_dim)
        self.g_proj = nn.Sequential(nn.Dropout(0.15), nn.Linear(mp.output_dim, d_model), nn.LayerNorm(d_model))
        self.tok_projs = nn.ModuleList([nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, d_model), nn.LayerNorm(d_model)) for dim in token_dims])
        self.mod_emb = nn.Parameter(torch.randn(1, 1 + len(token_dims), d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True)
        self.xfmr = nn.TransformerEncoder(enc, num_layers=2, enable_nested_tensor=False)
        self.pb_head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model), nn.SiLU(), nn.Dropout(drop))
        self.reg_out = nn.Linear(d_model, 5)
        self.ord_out = nn.Linear(d_model, 2)
        self.cls_out = nn.Linear(d_model, 3)
        self.ext_adme_head = nn.Sequential(nn.Linear(mp.output_dim, 768), nn.SiLU(), nn.Dropout(0.15), nn.Linear(768, n_ext_adme))
        self.ext_herg_head = nn.Sequential(nn.Linear(mp.output_dim, 512), nn.SiLU(), nn.Dropout(0.15), nn.Linear(512, n_ext_herg))

    def forward_pb(self, bmg: BatchMolGraph, mod_tokens: list[torch.Tensor]):
        g_raw = self.g_norm(self.agg(self.mp(bmg), bmg.batch))
        g_tok = self.g_proj(g_raw).unsqueeze(1)
        m_toks = torch.stack([p(x) for x, p in zip(mod_tokens, self.tok_projs, strict=True)], dim=1)
        out = self.xfmr(torch.cat([g_tok, m_toks], dim=1) + self.mod_emb)
        h = self.pb_head(torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=-1))
        return self.reg_out(h), self.ord_out(h), self.cls_out(h)

    def forward_ext_adme(self, bmg: BatchMolGraph):
        return self.ext_adme_head(self.g_norm(self.agg(self.mp(bmg), bmg.batch)))

    def forward_ext_herg(self, bmg: BatchMolGraph):
        return self.ext_herg_head(self.g_norm(self.agg(self.mp(bmg), bmg.batch)))


def train_cotrain(data: dict, feats: dict, c6a_fold: np.ndarray, dev: torch.device, force: bool = False) -> None:
    out_p = PREDS_DIR / "gnn_cotrain_ext_cofold_cb37.npz"
    if not force and out_p.exists():
        print("[skip] gnn_cotrain_ext_cofold_cb37 already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    _, oa_all_preds = _build_oa_transfer_matrices(feats)
    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    cofold_scal_mat = np.hstack([
        feats["adme_domain"], feats["gnina_scores"], feats["drugclip_sims"],
        feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"],
        feats["boltz2_scores_all"],
    ]).astype(np.float32)

    featurizer = SimpleMoleculeMolGraphFeaturizer()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]

    print("[CoTrain CB37] Featurizing cf85 CO-ADD+ChEMBL37 (80k) + hERG-Central cf85 (60k) anchors...", flush=True)
    ext_a_g, ext_a_y, ext_a_o, ext_a_bin, ext_a_tw = _prep_ext_cotrain(CACHE_DIR / "chembl37_coadd_cf85.parquet", max_mols=80000, seed=42)
    ext_h_g, ext_h_y, ext_h_o, ext_h_bin, ext_h_tw = _prep_ext_cotrain(BASE_CACHE_DIR / "ext_herg_central_cf85.parquet", max_mols=60000, seed=42)
    ext_a_bin_t, ext_a_tw_t = ext_a_bin.to(dev), ext_a_tw.to(dev)
    ext_h_bin_t, ext_h_tw_t = ext_h_bin.to(dev), ext_h_tw.to(dev)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]

    mp_ckpt = CACHE_DIR / "coadd_cb37_chemeleon_cf85_mp.pt"
    sd = torch.load(mp_ckpt, map_location="cpu", weights_only=False)

    extra_emb_keys = [
        k_ for k_ in (
            "oa_mega_mf_emb", "ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb",
            "cb37_ch_emb", "cb37_gps_emb", "cb37_mf_emb",
        )
        if k_ in feats
    ]

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 22, 64
    tgt_w_t = torch.tensor([1.40, 1.15, 1.00, 1.50, 0.85], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        m_tr, m_va, m_te = [], [], []
        for ek in b2_keys + ["u2_dock_all15_cnn", "u2_vac_mean_boltz", "oa_mega_emb"] + extra_emb_keys:
            a, b, c = _std_clip(feats[ek], tr_idx, va_idx, te_idx)
            m_tr.append(a); m_va.append(b); m_te.append(c)
        for mat in (cofold_scal_mat, oa_all_preds, np.hstack([feats["rdkit_2d"], c6a_fold[k]])):
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=42 + k)
            m_tr.append(a); m_va.append(b); m_te.append(c)

        tok_dims = [x.shape[1] for x in m_tr]
        m_tr_t = [torch.from_numpy(x).to(dev) for x in m_tr]
        m_va_t = [torch.from_numpy(x).to(dev) for x in m_va]
        m_te_t = [torch.from_numpy(x).to(dev) for x in m_te]

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=1700 + k)
        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(4042 + 100 * k + s)
            rng = np.random.default_rng(4042 + 100 * k + s)
            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = CoTrainExtCoFoldNet(mp, tok_dims, ext_a_y.shape[1], ext_h_y.shape[1], d_model=256, drop=0.28).to(dev)
            opt = torch.optim.AdamW([
                {"params": model.mp.parameters(), "lr": 1.1e-4, "weight_decay": 1.5e-2},
                {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 6.5e-4, "weight_decay": 2.0e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err, best_ce = np.full(5, np.inf), np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.inference_mode()
            def _eval_batch(graphs_list, mod_list, idx_tensor=None):
                rc, pc = [], []
                for st in range(0, len(graphs_list), 256):
                    bmg = BatchMolGraph(graphs_list[st : st + 256])
                    bmg.to(dev)
                    ml = [x[idx_tensor[st : st + 256]] for x in mod_list] if idx_tensor is not None else [x[st : st + 256] for x in mod_list]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model.forward_pb(bmg, ml)
                    rc.append(pz.float() * sc_t + med_t)
                    pc.append(_ord_to_probs(ol.float(), cl.float()))
                r_np = torch.cat(rc).cpu().numpy()
                r_np[:, 3] = np.clip(np.expm1(np.clip(r_np[:, 3], -1.0, 5.0)), 0.0, 99.0)
                return r_np, torch.cat(pc).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                for p in model.mp.parameters():
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bmg = BatchMolGraph([in_tr_graphs[i] for i in bi])
                    bmg.to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    gi = in_tr_t[bi_t]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model.forward_pb(bmg, [x[gi] for x in m_tr_t])
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        yt_b = ty_t[bi_t][mt]
                        s1 = torch.sigmoid(ol_f[mt, 0])
                        s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                        l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                            s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                        )
                        loss = loss + 0.16 * l_ord + 0.12 * F.cross_entropy(cl_f[mt], yt_b)

                    if ep > 2:
                        ai = rng.integers(0, len(ext_a_g), size=64)
                        bmg_a = BatchMolGraph([ext_a_g[int(i)] for i in ai])
                        bmg_a.to(dev)
                        ya, ma = ext_a_y[ai].to(dev), ext_a_o[ai].to(dev)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pa = model.forward_ext_adme(bmg_a)
                        pa_f = pa.float()
                        ea = torch.where(ext_a_bin_t[None, :], F.binary_cross_entropy_with_logits(pa_f, ya.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(pa_f, ya, reduction="none", beta=0.5))
                        wa = ma * ext_a_tw_t[None, :]
                        loss = loss + 0.25 * ((ea * wa).sum() / wa.sum().clamp(min=1.0))

                        hi_idx = rng.integers(0, len(ext_h_g), size=64)
                        bmg_h = BatchMolGraph([ext_h_g[int(i)] for i in hi_idx])
                        bmg_h.to(dev)
                        yh, mh_b = ext_h_y[hi_idx].to(dev), ext_h_o[hi_idx].to(dev)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            ph = model.forward_ext_herg(bmg_h)
                        ph_f = ph.float()
                        eh = torch.where(ext_h_bin_t[None, :], F.binary_cross_entropy_with_logits(ph_f, yh.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(ph_f, yh, reduction="none", beta=0.5))
                        wh = mh_b * ext_h_tw_t[None, :]
                        loss = loss + 0.20 * ((eh * wh).sum() / wh.sum().clamp(min=1.0))

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    iv_r, iv_p = _eval_batch(in_va_graphs, m_tr_t, in_va_t)
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_iv[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_r[mj, j] - y_iv[mj, j])))
                            if ej < best_err[j]:
                                best_err[j] = ej
                                imp_j.append(j)
                    t_imp = False
                    mt = t_iv >= 0
                    if mt.any():
                        ce = float(-np.mean(np.log(np.clip(iv_p[mt, t_iv[mt]], 1e-6, 1.0))))
                        if ce < best_ce:
                            best_ce = ce
                            t_imp = True
                    if imp_j or t_imp:
                        ov_r, ov_p = _eval_batch(va_graphs, m_va_t)
                        ot_r, ot_p = _eval_batch(te_graphs, m_te_t)
                        for j in imp_j:
                            best_va_r[:, j] = ov_r[:, j]
                            best_te_r[:, j] = ot_r[:, j]
                        if t_imp:
                            best_va_p, best_te_p = ov_p, ot_p

            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  [CoTrain CB37] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    del ext_a_g, ext_h_g, ext_a_y, ext_h_y, ext_a_o, ext_h_o
    gc.collect()
    torch.cuda.empty_cache()
    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    pn = _norm_probs(oof_pr[nov_idx][mhn])
    ll = float(log_loss(ht_n[mhn].astype(int), pn, labels=[0, 1, 2]))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(pn)))
    print(format_metrics_line("gnn_cotrain_ext_cofold_cb37", m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    _save_npz("gnn_cotrain_ext_cofold_cb37", oof[nov_idx], te_reg, oof_pr[nov_idx], te_pr)


# ---------------------------------------------------------------------------
# Pillar 4: Pure SMILES MoLFormer-XL + 8x TTA (`ext_adme_molformer_ft_tta8_cb37`)
# ---------------------------------------------------------------------------
class MoLFormerOrdinalNet(nn.Module):
    def __init__(self, backbone: nn.Module, drop: float = 0.22):
        super().__init__()
        self.backbone = backbone
        d = backbone.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, d), nn.SiLU(), nn.Dropout(drop))
        self.reg_out = nn.Linear(d, 5)
        self.ord_out = nn.Linear(d, 2)
        self.cls_out = nn.Linear(d, 3)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.head(self.backbone(input_ids=input_ids, attention_mask=attention_mask).pooler_output)
        return self.reg_out(h), self.ord_out(h), self.cls_out(h)


def train_molformer(data: dict, dev: torch.device, force: bool = False) -> None:
    out_p = PREDS_DIR / "ext_adme_molformer_ft_tta8_cb37.npz"
    if not force and out_p.exists():
        print("[skip] ext_adme_molformer_ft_tta8_cb37 already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)
    bb_ckpt = CACHE_DIR / "coadd_cb37_molformer_cf85_bb.pt"
    bb_sd = torch.load(bb_ckpt, map_location="cpu", weights_only=True)
    print(f"[MoLFormer CB37] Training pure SMILES 8x TTA from {bb_ckpt.name}...", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    torch.manual_seed(2026)
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    flat_smis = []
    for s in all_smis:
        m = Chem.MolFromSmiles(s)
        flat_smis.append(s)
        for _ in range(9):
            flat_smis.append(Chem.MolToSmiles(m, doRandom=True, canonical=False) if m else s)
    flat_ids = tok(flat_smis, padding=False, truncation=True, max_length=202)["input_ids"]
    tok_pool = [flat_ids[i * 10 : (i + 1) * 10] for i in range(len(all_smis))]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 2

    def _collate(mol_indices: np.ndarray, var_indices: np.ndarray):
        seqs = [tok_pool[int(m)][int(v)] for m, v in zip(mol_indices, var_indices, strict=True)]
        ml = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long)
        for r, seq in enumerate(seqs):
            L = len(seq)
            inp[r, :L] = torch.tensor(seq, dtype=torch.long)
            msk[r, :L] = 1
        return inp.to(dev, non_blocking=True), msk.to(dev, non_blocking=True)

    @torch.no_grad()
    def _predict_tta(model, mol_idx: np.ndarray, med_t, sc_t, n_tta: int = 8):
        model.eval()
        r_acc = np.zeros((len(mol_idx), 5), dtype=np.float64)
        p_acc = np.zeros((len(mol_idx), 3), dtype=np.float64)
        for v in range(n_tta):
            rc, pc = [], []
            for st in range(0, len(mol_idx), 256):
                mi = mol_idx[st : st + 256]
                inp, msk = _collate(mi, np.full(len(mi), v, dtype=np.int64))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, ol, cl = model(inp, msk)
                rc.append(pz.float() * sc_t + med_t)
                pc.append(_ord_to_probs(ol.float(), cl.float()))
            r_v = torch.cat(rc).cpu().numpy()
            r_v[:, 3] = np.clip(np.expm1(np.clip(r_v[:, 3], -1.0, 5.0)), 0.0, 99.0)
            r_acc += r_v / n_tta
            p_acc += torch.cat(pc).cpu().numpy() / n_tta
        return r_acc.astype(np.float32), p_acc.astype(np.float32)

    tgt_w_t = torch.tensor([1.35, 1.15, 1.00, 1.45, 0.70], dtype=torch.float32, device=dev)
    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 22, 64
    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=1300 + k)

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.40 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)

        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.70
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)

            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)
            y_in_va, tier_in_va = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(3042 + 100 * k + s)
            rng = np.random.default_rng(3042 + 100 * k + s)
            bb = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
            bb.load_state_dict(bb_sd)
            model = MoLFormerOrdinalNet(bb, drop=0.22).to(dev)
            opt = torch.optim.AdamW([
                {"params": model.backbone.parameters(), "lr": 7.5e-5, "weight_decay": 1.5e-2},
                {"params": [p for n_, p in model.named_parameters() if not n_.startswith("backbone.")], "lr": 7.0e-4, "weight_decay": 1.5e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)

            best_score, best_ce = np.inf, np.inf
            best_sd_reg, best_sd_clf = None, None
            in_tr_mols, in_va_mols = tr_idx[in_tr], tr_idx[in_va]

            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(in_tr))
                vdraw = rng.integers(0, 10, size=len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    inp, msk = _collate(in_tr_mols[bi], vdraw[bi])
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(inp, msk)
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        yt_b = ty_t[bi_t][mt]
                        s1 = torch.sigmoid(ol_f[mt, 0])
                        s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                        l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                            s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                        )
                        loss = loss + 0.14 * l_ord + 0.12 * F.cross_entropy(cl_f[mt], yt_b)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                    iv_r, iv_p = _predict_tta(model, in_va_mols, med_t, sc_t, n_tta=2)
                    raes = []
                    for j in range(4):
                        mj = np.isfinite(y_in_va[:, j])
                        if mj.any():
                            yt = y_in_va[mj, j]
                            raes.append(float(np.abs(yt - iv_r[mj, j]).sum() / max(np.abs(yt - yt.mean()).sum(), 1e-8)))
                    sc_val = float(np.mean(raes))
                    if sc_val < best_score:
                        best_score = sc_val
                        best_sd_reg = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}
                    mt = tier_in_va >= 0
                    if mt.any():
                        ce = float(-np.mean(np.log(np.clip(iv_p[mt, tier_in_va[mt]], 1e-6, 1.0))))
                        if ce < best_ce:
                            best_ce = ce
                            best_sd_clf = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}

            if best_sd_reg is not None:
                model.load_state_dict({n: v.to(dev) for n, v in best_sd_reg.items()})
            best_va_r, best_va_p = _predict_tta(model, va_idx, med_t, sc_t, n_tta=8)
            best_te_r, best_te_p = _predict_tta(model, te_idx, med_t, sc_t, n_tta=8)
            if best_sd_clf is not None:
                model.load_state_dict({n: v.to(dev) for n, v in best_sd_clf.items()})
                _, best_va_p = _predict_tta(model, va_idx, med_t, sc_t, n_tta=8)
                _, best_te_p = _predict_tta(model, te_idx, med_t, sc_t, n_tta=8)

            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model, best_sd_reg, best_sd_clf
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  [MoLFormer CB37] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    pn = _norm_probs(oof_pr[nov_idx][mhn])
    ll = float(log_loss(ht_n[mhn].astype(int), pn, labels=[0, 1, 2]))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(pn)))
    print(format_metrics_line("ext_adme_molformer_ft_tta8_cb37", m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    _save_npz("ext_adme_molformer_ft_tta8_cb37", oof[nov_idx], te_reg, oof_pr[nov_idx], te_pr)


# ---------------------------------------------------------------------------
# Checkpoint #3 Exact Nested Ensemble Evaluation & >= 0.01 Gate
# ---------------------------------------------------------------------------
def _load_model_entry(path: Path) -> dict:
    d = np.load(path)
    return {
        "oof": d["oof_novel"].astype(np.float64),
        "test": d["test_pred"].astype(np.float64),
        "probs": d["herg_probs_novel"].astype(np.float64) if "herg_probs_novel" in d else None,
        "probs_te": d["herg_probs_test"].astype(np.float64) if "herg_probs_test" in d else None,
    }


def _eval_pool(
    label: str,
    models: dict[str, dict],
    data: dict,
    print_weights: bool = False,
    max_ll_gap: float = 0.028,
    ll_l2: float = 0.04,
) -> dict:
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    ht_nov = data["herg_tier"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]

    names = sorted(models.keys())
    oof_raw = np.stack([models[n]["oof"] for n in names], axis=1)
    te_raw = np.stack([models[n]["test"] for n in names], axis=1)
    ens_oof, ens_te, w_acc = fit_sparse_pertarget_ensemble(oof_raw, y_nov, fold_ids, n_folds, te_raw=te_raw)
    m_t1 = evaluate_novel_oof(ens_oof, data)

    prob_names = [n for n in names if models[n]["probs"] is not None and models[n]["probs_te"] is not None]
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)
    _, _, bridge_oof, bridge_te, _ = build_family_balanced_probs(
        models, names, ens_oof, ht_nov, fold_ids, n_folds, ens_te=ens_te
    )
    all_p_oof = [models[n]["probs"] for n in prob_names] + [bridge_oof]
    all_p_te = [models[n]["probs_te"] for n in prob_names] + [bridge_te]
    p_sh_oof, p_sh_te = fit_sparse_ll_probs(
        all_p_oof, ht_nov, fold_ids, n_folds, prob_list_te=all_p_te, max_ll_gap=max_ll_gap, l2=ll_l2
    )
    sel_oof = bayes_expected_mcc_decode(p_sh_oof)
    sel_te = bayes_expected_mcc_decode(p_sh_te)
    ll = float(log_loss(yt, _norm_probs(p_sh_oof[mh])))
    ev_t2 = evaluate_novel_oof(ens_oof, data, herg_tier_pred=sel_oof)
    f1 = float(f1_score(yt, sel_oof[mh], average="macro"))
    tc = np.bincount(sel_te, minlength=3).tolist()
    pct = [round(100.0 * c / len(sel_te), 1) for c in tc]

    d_marae = m_t1["MA_RAE"] - CKPT3_BASE_MARAE
    d_mcc = ev_t2["hERG_MCC"] - CKPT3_BASE_MCC
    print(
        f"[{label:34s} ({len(names):2d}m)] "
        f"MA-RAE={m_t1['MA_RAE']:.4f} ± {m_t1['MA_RAE_boot_se']:.4f} ({d_marae:+.4f}) | "
        f"HLM={m_t1['HLM_CLint']:.4f} MDCK={m_t1['MDCK-MDR1_Papp']:.4f} PPB={m_t1['PPB_fu']:.4f} RPTEC={m_t1['RPTEC_Cytotoxicity']:.4f} hERG={m_t1['hERG_Inhibition']:.4f} | "
        f"T2 LL={ll:.4f} MCC={ev_t2['hERG_MCC']:.4f} ± {ev_t2['hERG_MCC_boot_se']:.4f} ({d_mcc:+.4f}) F1={f1:.4f} Test={tc} ({pct}%)",
        flush=True,
    )
    if print_weights:
        for j, col in enumerate(ALL_REG_TARGETS):
            top = np.argsort(-w_acc[:, j])[:6]
            s = ", ".join(f"{names[i]}={w_acc[i, j]:.2f}" for i in top if w_acc[i, j] >= 0.02)
            print(f"    {col:18s}: {s}", flush=True)

    return {
        "ens_oof": ens_oof,
        "ens_te": ens_te,
        "sel_oof": sel_oof,
        "sel_te": sel_te,
        "MA_RAE": m_t1["MA_RAE"],
        "MA_RAE_boot_se": m_t1["MA_RAE_boot_se"],
        "LL": ll,
        "hERG_MCC": ev_t2["hERG_MCC"],
        "hERG_MCC_boot_se": ev_t2["hERG_MCC_boot_se"],
        "MacroF1": f1,
        "test_tier_counts": tc,
        "metrics_t1": m_t1,
        "metrics_t2": ev_t2,
    }


def evaluate_against_ckpt3(data: dict, export_if_pass: bool = False) -> dict:
    nov_idx = data["novel_idx"]
    ht_nov = data["herg_tier"][nov_idx]
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)

    base_pool = {p.stem: _load_model_entry(p) for p in sorted(BASE_PREDS_DIR.glob("*.npz")) if not p.name.startswith("ablate_")}
    assert len(base_pool) == 16, f"Expected 16 baseline models in {BASE_PREDS_DIR}, got {len(base_pool)}"

    cb37_pool: dict[str, dict] = {}
    for orig_nm, cb_nm in UPGRADED_MODEL_MAP.items():
        p = PREDS_DIR / f"{cb_nm}.npz"
        assert p.exists(), f"Missing {p}; train all pillars before evaluation!"
        cb37_pool[orig_nm] = _load_model_entry(p)

    qualified_legs: list[str] = []
    print("\n=== Single-Model Per-Leg Gate (>= 0.01): Restored Checkpoint #3 -> CO-ADD + ChEMBL-37 ===")
    for orig_nm, cb_nm in sorted(UPGRADED_MODEL_MAP.items()):
        mb = evaluate_novel_oof(base_pool[orig_nm]["oof"], data)
        mc = evaluate_novel_oof(cb37_pool[orig_nm]["oof"], data)
        pb = _norm_probs(base_pool[orig_nm]["probs"][mh])
        pc = _norm_probs(cb37_pool[orig_nm]["probs"][mh])
        llb, llc = float(log_loss(yt, pb)), float(log_loss(yt, pc))
        bm_b = float(matthews_corrcoef(yt, bayes_expected_mcc_decode(pb)))
        bm_c = float(matthews_corrcoef(yt, bayes_expected_mcc_decode(pc)))
        d_reg = mc["MA_RAE"] - mb["MA_RAE"]
        d_mcc = bm_c - bm_b
        qualifies = (d_reg <= -PER_LEG_MIN_GAIN) or (d_mcc >= PER_LEG_MIN_GAIN)
        if qualifies:
            qualified_legs.append(orig_nm)
        verdict = "ACCEPT (>=0.01)" if qualifies else "DISCARD (<0.01)"
        print(
            f"  {orig_nm:28s} -> {cb_nm:33s} | "
            f"MA-RAE {mb['MA_RAE']:.4f}->{mc['MA_RAE']:.4f} ({d_reg:+.4f}) | "
            f"HLM {mb['HLM_CLint']:.4f}->{mc['HLM_CLint']:.4f} | "
            f"MDCK {mb['MDCK-MDR1_Papp']:.4f}->{mc['MDCK-MDR1_Papp']:.4f} | "
            f"PPB {mb['PPB_fu']:.4f}->{mc['PPB_fu']:.4f} | "
            f"RPTEC {mb['RPTEC_Cytotoxicity']:.4f}->{mc['RPTEC_Cytotoxicity']:.4f} | "
            f"LL {llb:.4f}->{llc:.4f} | BMCC {bm_b:.4f}->{bm_c:.4f} ({d_mcc:+.4f}) | {verdict}",
            flush=True,
        )

    assert tuple(sorted(qualified_legs)) == QUALIFIED_5_LEGS, (
        f"Expected qualified legs {QUALIFIED_5_LEGS}, got {tuple(sorted(qualified_legs))}"
    )

    print("\n=== Strictly Nested 7-Fold Checkpoint #3 Ensemble Comparison (Linear Metamodel) ===")
    res_base = _eval_pool("Baseline Restored Ckpt #3", base_pool, data, print_weights=False, max_ll_gap=0.028, ll_l2=0.04)

    # Chosen Option A: replace the 5 full models that improved >= 0.01 + Linear metamodel (Full LLBlend + Bridge + BayesMCC)
    opt_a_16 = {k: (cb37_pool[k] if k in QUALIFIED_5_LEGS else base_pool[k]) for k in base_pool}
    res_opt_a = _eval_pool(
        "Option A: 5 >=0.01 Legs (LLBlend)", opt_a_16, data, print_weights=True, max_ll_gap=1.0, ll_l2=0.0
    )

    # Diagnostic ablations
    _eval_pool("Option A (SparseShrunkLL 0.028)", opt_a_16, data, max_ll_gap=0.028, ll_l2=0.04)
    repl_16 = {k: (cb37_pool[k] if k in cb37_pool else base_pool[k]) for k in base_pool}
    _eval_pool("All 10 CB37 Swap (Untuned)", repl_16, data, max_ll_gap=0.028, ll_l2=0.04)
    union_21 = dict(base_pool)
    for orig_nm in QUALIFIED_5_LEGS:
        union_21[UPGRADED_MODEL_MAP[orig_nm]] = cb37_pool[orig_nm]
    _eval_pool("Union 21m (16 Base + 5 >=0.01)", union_21, data, max_ll_gap=1.0, ll_l2=0.0)

    no_regress_t1 = res_opt_a["MA_RAE"] <= min(CKPT3_BASE_MARAE, res_base["MA_RAE"])
    no_regress_t2 = res_opt_a["hERG_MCC"] >= max(CKPT3_BASE_MCC, res_base["hERG_MCC"])
    gate_pass = bool(len(qualified_legs) > 0 and no_regress_t1 and no_regress_t2)
    print(
        f"\n[Per-Leg >=0.01 Gate + Non-Regression] Qualified legs={len(qualified_legs)} ({', '.join(qualified_legs)}) | "
        f"Track 1 non-regressing ({res_opt_a['MA_RAE']:.4f} <= {res_base['MA_RAE']:.4f}): {no_regress_t1} | "
        f"Track 2 non-regressing ({res_opt_a['hERG_MCC']:.4f} >= {res_base['hERG_MCC']:.4f}): {no_regress_t2} | "
        f"OVERALL PASS: {gate_pass}",
        flush=True,
    )

    if export_if_pass:
        assert gate_pass, "Refusing to export submission CSVs because non-regression gate failed!"
        adme_dict = {}
        for j, col in enumerate(ALL_REG_TARGETS[:4]):
            if col in LOG10_TARGETS:
                vals = np.power(10.0, res_opt_a["ens_te"][:, j])
                vals = np.clip(vals, 1e-6, 1.0) if col == "PPB_fu" else np.maximum(vals, 1e-6)
            else:
                vals = np.clip(res_opt_a["ens_te"][:, j], 0.0, 99.0)
            adme_dict[col] = vals
            print(f"  Test {col:20s} (linear): min={vals.min():.4f}, med={np.median(vals):.4f}, max={vals.max():.4f}", flush=True)

        herg_out = res_opt_a["sel_te"].astype(np.int64)
        save_and_verify_submissions(SUB_DIR, adme_dict, herg_out)

        ckpt3_sub = AUTORESEARCH_DIR / "submission"
        if (ckpt3_sub / "herg.csv").exists():
            c3_herg = pd.read_csv(ckpt3_sub / "herg.csv")["hERG_Tier"].to_numpy(dtype=np.int64)
            agree = float((c3_herg == herg_out).mean())
            print(f"  Test herg.csv agreement vs restored Checkpoint #3: {100.0 * agree:.2f}% (n={len(herg_out)})", flush=True)

    return res_opt_a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pillar",
        choices=("all", "mega_v3", "l2_adme_v2", "atom_attn", "graphgps", "cotrain", "molformer", "eval"),
        default="all",
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda")
    data = load_canonical_data()

    if args.pillar in ("all", "mega_v3", "l2_adme_v2", "atom_attn", "graphgps", "cotrain"):
        feats, c6a_fold = load_ckpt3_with_cb37_features(data)
    else:
        feats, c6a_fold = {}, np.empty((0, 0, 0))

    if args.pillar in ("all", "mega_v3"):
        train_mega_v3(data, feats, c6a_fold, force=args.force)
    if args.pillar in ("all", "atom_attn"):
        train_atom_attn(data, feats, c6a_fold, dev, force=args.force)
    if args.pillar in ("all", "graphgps"):
        train_graphgps(data, feats, c6a_fold, dev, force=args.force)
    if args.pillar in ("all", "cotrain"):
        train_cotrain(data, feats, c6a_fold, dev, force=args.force)
    if args.pillar in ("all", "l2_adme_v2"):
        train_l2_adme_v2(data, feats, c6a_fold, dev, force=args.force)
    if args.pillar in ("all", "molformer"):
        train_molformer(data, dev, force=args.force)
    if args.pillar in ("all", "eval"):
        evaluate_against_ckpt3(data, export_if_pass=args.export)


if __name__ == "__main__":
    main()
