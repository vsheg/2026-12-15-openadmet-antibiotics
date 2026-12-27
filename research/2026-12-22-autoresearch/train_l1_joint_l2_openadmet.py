"""Two-Level L1 (Joint OneADMET + OpenADMET) -> L2 (OpenADMET-Specific TFM/TabM) Pipeline (ZERO Leakage).

Architecture (strictly nested inside each outer fold k in 0..6, ZERO outer-val access):
- L1 Joint Model (trained on 111,031 clean OneADMET mols x 84 tasks + OpenADMET PhareBio tr_idx_k x 5 C2 tasks = 89 tasks):
    Uses a fast, strong GPU FP+RDKit2D ResMLP (`ECFP4 2048 + FCFP4 1024 + MACCS 167 + RDKit2D 210` = 3,449-d,
    strictly identical featurization for all 111,031 OneADMET + 9,298 PhareBio molecules!).
    Strictly inside each outer fold k:
      - Runs 4-fold cluster-disjoint inner CV where each inner model trains jointly on ALL 111,031 clean OneADMET
        molecules (0 InChIKey-14 overlaps, max(std_tc, raw_tc) < 0.35 from nov_824!) + 75% of tr_idx_k (up-sampled
        so every mini-batch mixes 50% PhareBio C2 + 50% OneADMET 84-task gradient!).
      - Produces 100% honest out-of-fold 89-task L1 predictions + 512-d shared embedding for tr_idx_k, plus averaged
        89-task predictions + embeddings for outer va_idx_k and test_2789!
- L2 OpenADMET-Specific Models (trained ONLY on OpenADMET targets using honest L1 joint outputs + pockets + embeddings):
    1. `l1_joint_fp_mlp`        : Direct L1 joint model predictions (5 OpenADMET heads)
    2. `l2_kumo_on_joint_l1`    : NVIDIA Kumo-Tabular Large (q500 exact L1 median, num_estimators=16) consuming
                                  honest 89-task L1 outputs + target-specific protein pockets + RDKit2D + C6a + Mega OA!
    3. `l2_causilo_on_joint_l1` : Causilo 1.5 (output_type="median") consuming the exact same honest L1 + pocket view!
"""

from __future__ import annotations

import gc
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.config import MODELS_DIR

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_utils import (
    ALL_REG_TARGETS,
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from train_causilo_kumo_v2 import _predict_kumo_n
from train_new_tfms import _predict_causilo
from train_tabm_v2_and_pocket import _cluster_inner_folds
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

DESC_FNS = [fn for _, fn in Descriptors._descList]
FP_CACHE = CACHE_DIR / "joint_l1_fp_rdkit_cache.npz"


def _featurize_chunk(smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
    RDLogger.DisableLog("rdApp.*")
    ecfp_g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fcfp_g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())
    n = len(smis)
    fps = np.zeros((n, 2048 + 1024 + 167), dtype=np.uint8)
    d2 = np.zeros((n, len(DESC_FNS)), dtype=np.float64)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        fps[i, :2048] = ecfp_g.GetFingerprintAsNumPy(m)
        fps[i, 2048:3072] = fcfp_g.GetFingerprintAsNumPy(m)
        fps[i, 3072:] = np.asarray(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
        for j, fn in enumerate(DESC_FNS):
            try:
                v = float(fn(m))
                d2[i, j] = v if np.isfinite(v) else np.nan
            except Exception:
                d2[i, j] = np.nan
    d2 = np.clip(d2, -1e6, 1e6).astype(np.float32)
    return fps, d2


def _load_or_build_joint_feats(oa_smis: list[str], pb_smis: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if FP_CACHE.exists():
        z = np.load(FP_CACHE)
        if len(z["oa_d2"]) == len(oa_smis) and len(z["pb_d2"]) == len(pb_smis):
            return z["oa_fps"], z["oa_d2"], z["pb_fps"], z["pb_d2"]

    t0 = time.monotonic()
    all_s = oa_smis + pb_smis
    n_w = 16
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        res = list(ex.map(_featurize_chunk, [all_s[i::n_w] for i in range(n_w)]))
    fps_all = np.zeros((len(all_s), 3239), dtype=np.uint8)
    d2_all = np.zeros((len(all_s), len(DESC_FNS)), dtype=np.float32)
    for wi, (fc, dc) in enumerate(res):
        fps_all[wi::n_w] = fc
        d2_all[wi::n_w] = dc
    n_oa = len(oa_smis)
    oa_fps, pb_fps = fps_all[:n_oa], fps_all[n_oa:]
    oa_d2, pb_d2 = d2_all[:n_oa], d2_all[n_oa:]
    np.savez(FP_CACHE, oa_fps=oa_fps, oa_d2=oa_d2, pb_fps=pb_fps, pb_d2=pb_d2)
    print(f"Built & cached joint L1 FP+RDKit2D ({n_oa:,} OA + {len(pb_smis):,} PB) in {time.monotonic()-t0:.1f}s", flush=True)
    return oa_fps, oa_d2, pb_fps, pb_d2


class JointL1ResMLP(nn.Module):
    def __init__(self, in_dim: int, n_oa: int, d_hid: int = 768, drop: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop))
        self.b1 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_hid, d_hid))
        self.n1 = nn.LayerNorm(d_hid)
        self.b2 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_hid, d_hid))
        self.n2 = nn.LayerNorm(d_hid)
        self.emb = nn.Sequential(nn.Linear(d_hid, 512), nn.LayerNorm(512), nn.SiLU())
        self.oa_head = nn.Linear(512, n_oa)
        self.pb_reg = nn.Linear(512, 5)
        self.pb_tier = nn.Linear(512, 3)

    def forward(self, x: torch.Tensor):
        h = self.in_proj(x)
        h = self.n1(h + self.b1(h))
        h = self.n2(h + self.b2(h))
        e = self.emb(h)
        return self.pb_reg(e), self.pb_tier(e), self.oa_head(e), e


def _fit_joint_l1_inner(
    X_oa_t: torch.Tensor, y_oa_t: torch.Tensor, m_oa_t: torch.Tensor, oa_tw_t: torch.Tensor,
    X_pb_t: torch.Tensor, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray,
    data: dict, cluster_ids: np.ndarray, n_inner: int = 4, epochs: int = 24, seed: int = 42,
):
    """Train 4-fold cluster-disjoint inner Joint L1 (111k OneADMET + 75% tr_idx_k) -> honest 89-task outputs!"""
    dev = torch.device("cuda")
    n_oa_tasks = y_oa_t.shape[1]
    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=seed)

    lo_all = data["L"][tr_idx].copy()
    hi_all = data["U"][tr_idx].copy()
    w_all = data["W"][tr_idx].copy()
    y_ev_all = data["y_eval"][tr_idx].copy()
    y_ev_orig = data["y_eval"][tr_idx]
    for arr in (lo_all, hi_all, y_ev_all):
        fin = np.isfinite(arr[:, 3])
        arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))
    tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

    pb_tr_oof = np.zeros((len(tr_idx), 5), dtype=np.float32)
    oa_tr_oof = np.zeros((len(tr_idx), n_oa_tasks), dtype=np.float32)
    pr_tr_oof = np.zeros((len(tr_idx), 3), dtype=np.float32)

    pb_va_bag = np.zeros((len(va_idx), 5), dtype=np.float64)
    oa_va_bag = np.zeros((len(va_idx), n_oa_tasks), dtype=np.float64)
    pr_va_bag = np.zeros((len(va_idx), 3), dtype=np.float64)

    pb_te_bag = np.zeros((len(te_idx), 5), dtype=np.float64)
    oa_te_bag = np.zeros((len(te_idx), n_oa_tasks), dtype=np.float64)
    pr_te_bag = np.zeros((len(te_idx), 3), dtype=np.float64)

    x_va_gpu = X_pb_t[va_idx].to(dev)
    x_te_gpu = X_pb_t[te_idx].to(dev)
    n_oa_rows = len(X_oa_t)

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

        x_in_tr = X_pb_t[tr_idx[in_tr]].to(dev)
        x_in_va = X_pb_t[tr_idx[in_va]].to(dev)
        y_iv_orig = y_ev_orig[in_va]

        torch.manual_seed(seed * 53 + s)
        rng = np.random.default_rng(seed * 53 + s)
        model = JointL1ResMLP(X_pb_t.shape[1], n_oa=n_oa_tasks, d_hid=768, drop=0.28).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

        best_score = np.inf
        best_pack = None

        # Pre-shuffle OneADMET steps: 200 mini-batches/epoch of 256 OA + 64 PB = 51k OA + full PB pass each epoch!
        n_steps_ep = max(len(in_tr) // 64, 1) * 3
        for ep in range(1, epochs + 1):
            model.train()
            pb_perm = np.concatenate([rng.permutation(len(in_tr)) for _ in range(4)])
            oa_idx = rng.integers(0, n_oa_rows, size=n_steps_ep * 256)
            for st in range(n_steps_ep):
                bi = pb_perm[st * 64 : (st + 1) * 64]
                if len(bi) < 8:
                    break
                oi = oa_idx[st * 256 : (st + 1) * 256]
                bi_t = torch.from_numpy(bi).to(dev)
                x_oa_b = X_oa_t[oi].to(dev, non_blocking=True)
                y_oa_b = y_oa_t[oi].to(dev, non_blocking=True)
                m_oa_b = m_oa_t[oi].to(dev, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, tl, _, _ = model(x_in_tr[bi_t])
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz), torch.zeros_like(pz)) + torch.where(
                        hh_t[bi_t], F.relu(pz - hi_z[bi_t]), torch.zeros_like(pz)
                    )
                    obs = (wt_t[bi_t] > 0).sum(dim=0).clamp(min=1).float()
                    loss_pb = ((wt_t[bi_t] * err).sum(dim=0) / obs).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        loss_pb = loss_pb + 0.15 * F.cross_entropy(tl[mt], ty_t[bi_t][mt])

                    _, _, oa_p, _ = model(x_oa_b)
                    oa_err = F.smooth_l1_loss(oa_p, y_oa_b, reduction="none", beta=0.5)
                    wm = m_oa_b * oa_tw_t[None, :]
                    loss_oa = (oa_err * wm).sum() / wm.sum().clamp(min=1.0)

                    # Joint L1 objective: PhareBio C2 + 2.5 * OneADMET 84-task manifold!
                    loss = loss_pb + 2.5 * loss_oa
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                model.eval()
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_iv, tl_iv, oa_iv, _ = model(x_in_va)
                iv_r = (p_iv.float() * sc_t + med_t).cpu().numpy()
                iv_r[:, 3] = np.expm1(np.clip(iv_r[:, 3], -1.0, 5.0))
                # Track-1 mean normalized MAE on inner val
                raes = []
                for j in range(4):
                    mj = np.isfinite(y_iv_orig[:, j])
                    if mj.any():
                        yt = y_iv_orig[mj, j]
                        raes.append(float(np.abs(yt - iv_r[mj, j]).sum() / max(np.abs(yt - yt.mean()).sum(), 1e-8)))
                sc_val = float(np.mean(raes))
                if sc_val < best_score:
                    best_score = sc_val
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        p_ov, tl_ov, oa_ov, _ = model(x_va_gpu)
                        p_ot, tl_ot, oa_ot, _ = model(x_te_gpu)
                    ov_r = (p_ov.float() * sc_t + med_t).cpu().numpy()
                    ot_r = (p_ot.float() * sc_t + med_t).cpu().numpy()
                    ov_r[:, 3] = np.expm1(np.clip(ov_r[:, 3], -1.0, 5.0))
                    ot_r[:, 3] = np.expm1(np.clip(ot_r[:, 3], -1.0, 5.0))
                    best_pack = (
                        iv_r, oa_iv.float().cpu().numpy(), F.softmax(tl_iv.float(), dim=-1).cpu().numpy(),
                        ov_r, oa_ov.float().cpu().numpy(), F.softmax(tl_ov.float(), dim=-1).cpu().numpy(),
                        ot_r, oa_ot.float().cpu().numpy(), F.softmax(tl_ot.float(), dim=-1).cpu().numpy(),
                    )

        iv_r, oa_iv, pr_iv, ov_r, oa_ov, pr_ov, ot_r, oa_ot, pr_ot = best_pack
        pb_tr_oof[in_va] = iv_r
        oa_tr_oof[in_va] = oa_iv
        pr_tr_oof[in_va] = pr_iv
        pb_va_bag += ov_r / n_inner
        oa_va_bag += oa_ov / n_inner
        pr_va_bag += pr_ov / n_inner
        pb_te_bag += ot_r / n_inner
        oa_te_bag += oa_ot / n_inner
        pr_te_bag += pr_ot / n_inner
        del model
        torch.cuda.empty_cache()

    return (
        np.hstack([pb_tr_oof, pr_tr_oof, oa_tr_oof]).astype(np.float32),
        np.hstack([pb_va_bag, pr_va_bag, oa_va_bag]).astype(np.float32),
        np.hstack([pb_te_bag, pr_te_bag, oa_te_bag]).astype(np.float32),
        pb_va_bag.astype(np.float32),
        pb_te_bag.astype(np.float32),
        pr_va_bag.astype(np.float32),
        pr_te_bag.astype(np.float32),
    )


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]

    # Load upgraded 111k x 84 clean OneADMET (0 InChIKey-14 hits, max(std_tc, raw_tc) < 0.35 from nov_824!)
    oa_df = pd.read_parquet(CACHE_DIR / "oneadmet_clean.parquet")
    oa_tasks = [c for c in oa_df.columns if c not in ("ik14", "SMILES")]
    oa_y_raw = oa_df[oa_tasks].to_numpy(dtype=np.float32)
    oa_med = np.nanmedian(oa_y_raw, axis=0).astype(np.float32)
    oa_sc = np.maximum(np.nanmean(np.abs(oa_y_raw - oa_med[None, :]), axis=0).astype(np.float32), 1e-3)
    oa_obs = np.isfinite(oa_y_raw)
    oa_yz = np.clip(np.where(oa_obs, (oa_y_raw - oa_med[None, :]) / oa_sc[None, :], 0.0), -10.0, 10.0).astype(np.float32)

    oa_tw = np.clip((3000.0 / np.maximum(oa_obs.sum(0), 100.0)) ** 0.35, 0.5, 2.5).astype(np.float32)
    for j, c in enumerate(oa_tasks):
        if any(k in c.lower() for k in ("ppb_human", "mdck", "microsome", "herg", "kcnh2", "cyp3a4", "cyp2d6", "cyp2c9", "cp3a4", "cp2d6", "cp2c9", "aofa", "aofb", "hyes", "mdr1", "abcg2", "caco", "pampa", "logd74", "cell-prolif", "pgi50", "renal")):
            oa_tw[j] *= 1.8
    oa_tw_t = torch.from_numpy(oa_tw).to(dev)

    oa_smis = oa_df["SMILES"].astype(str).tolist()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    oa_fps, oa_d2, pb_fps, pb_d2 = _load_or_build_joint_feats(oa_smis, pb_smis)

    # Standardize RDKit2D cleanly using OneADMET + robust scaling (unsigned log1p signed)
    def _norm_d2(arr: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
        x = np.where(np.isfinite(arr), arr, med[None, :])
        x = np.sign(x) * np.log1p(np.abs(x))
        return np.clip((x - med[None, :]) / iqr[None, :], -6.0, 6.0).astype(np.float32)

    d2_log_oa = np.sign(np.where(np.isfinite(oa_d2), oa_d2, 0.0)) * np.log1p(np.abs(np.where(np.isfinite(oa_d2), oa_d2, 0.0)))
    d2_med = np.nanmedian(d2_log_oa, axis=0).astype(np.float32)
    d2_iqr = np.maximum(np.nanpercentile(d2_log_oa, 75, axis=0) - np.nanpercentile(d2_log_oa, 25, axis=0), 1e-2).astype(np.float32)
    X_oa_t = torch.from_numpy(np.hstack([oa_fps.astype(np.float32), _norm_d2(oa_d2, d2_med, d2_iqr)]))
    X_pb_t = torch.from_numpy(np.hstack([pb_fps.astype(np.float32), _norm_d2(pb_d2, d2_med, d2_iqr)]))
    y_oa_t = torch.from_numpy(oa_yz)
    m_oa_t = torch.from_numpy(oa_obs.astype(np.float32))
    del oa_fps, pb_fps, oa_d2, pb_d2, d2_log_oa
    gc.collect()

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]
    pslices = _build_pocket_slices()

    oof_l1, te_l1 = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_l1_oof, pr_l1_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_kumo, te_kumo = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_kumo_oof, pr_kumo_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_caus, te_caus = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_caus_oof, pr_caus_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        # Level 1: Joint OneADMET (111k x 84) + OpenADMET PhareBio tr_idx_k (5 tasks) -> honest 92-d L1 outputs!
        l1_tr, l1_va, l1_te, p1_va, p1_te, c1_va, c1_te = _fit_joint_l1_inner(
            X_oa_t, y_oa_t, m_oa_t, oa_tw_t, X_pb_t, tr_idx, va_idx, te_idx, data, cluster_ids, n_inner=4, epochs=24, seed=42 + k
        )
        oof_l1[va_idx] = p1_va
        te_l1 += p1_te / n_folds
        pr_l1_oof[va_idx] = c1_va
        pr_l1_te += c1_te / n_folds

        # Level 2: OpenADMET-specific Kumo & Causilo consuming honest 92-d L1 joint outputs + matched pockets + Mega OA!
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

            X_d = np.hstack([pocket_phys, pr_act[:, : min(180, pr_act.shape[1])], feats["rdkit_2d"], feats["oa_mega_preds"], c6a_fold[k]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)
            s_tr, s_va, s_te = [], [], []
            for src, nc in ((feats[u2_key], 64), (feats["u2_vac_mean_boltz"], 64), (feats["oa_mega_emb"], 64), (mj_mat, 64), (pr_csr, 48)):
                svd = TruncatedSVD(n_components=min(nc, src.shape[1] - 1), random_state=42 + k + j)
                s_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
                s_va.append(svd.transform(src[va_idx]).astype(np.float32))
                s_te.append(svd.transform(src[te_idx]).astype(np.float32))

            xtr = np.hstack([l1_tr, X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([l1_va, X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([l1_te, X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            yj = y_eval[tr_idx, j][mj]
            if j == 3:
                yj = np.log1p(np.clip(yj, 0.0, None))
            m_sel = lgb.LGBMRegressor(objective="regression_l1", n_estimators=300, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=42 + k + j, verbose=-1)
            m_sel.fit(xtr[mj], yj)
            imp = m_sel.booster_.feature_importance(importance_type="gain")
            # Force-keep first 8 joint-L1 OpenADMET cols (5 reg + 3 tier probs) + top 312 remaining features
            rest = 8 + np.argsort(-imp[8:])[: min(312, xtr.shape[1] - 8)]
            cols_j = np.sort(np.concatenate([np.arange(8, dtype=np.int64), rest]))

            pk_v, pk_t = _predict_kumo_n(xtr[mj][:, cols_j], yj, xva[:, cols_j], xte[:, cols_j], is_clf=False, model_cache=kumo_cache, seed=42 + k, num_estimators=16)
            pc_v, pc_t = _predict_causilo(xtr[mj][:, cols_j], yj, xva[:, cols_j], xte[:, cols_j], is_clf=False, seed=42 + k)
            if j == 3:
                pk_v, pk_t = np.expm1(np.clip(pk_v, -1.0, 5.0)), np.expm1(np.clip(pk_t, -1.0, 5.0))
                pc_v, pc_t = np.expm1(np.clip(pc_v, -1.0, 5.0)), np.expm1(np.clip(pc_t, -1.0, 5.0))
            oof_kumo[va_idx, j] = pk_v
            te_kumo[:, j] += pk_t / n_folds
            oof_caus[va_idx, j] = pc_v
            te_caus[:, j] += pc_t / n_folds

        # Level 2 hERG_Tier classifier (using hERG pocket + honest L1 outputs!)
        ps = pslices["hERG_Inhibition"]
        pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
        nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
        pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)
        pocket_phys = np.hstack([
            feats["gnina_scores"][:, ps["gnina"]], feats["prolif_summary"][:, ps["prolif_sum"]],
            feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
        ]).astype(np.float32)
        X_dh = np.hstack([pocket_phys, pr_act[:, : min(180, pr_act.shape[1])], feats["rdkit_2d"], feats["oa_mega_preds"], c6a_fold[k]]).astype(np.float32)
        X_dh = np.where(np.isfinite(X_dh), X_dh, np.nan)
        xtr_h, xva_h, xte_h = np.hstack([l1_tr, X_dh[tr_idx]]), np.hstack([l1_va, X_dh[va_idx]]), np.hstack([l1_te, X_dh[te_idx]])
        mh = np.isfinite(herg_tier[tr_idx])
        mc_sel = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=142 + k, verbose=-1)
        mc_sel.fit(xtr_h[mh], herg_tier[tr_idx][mh].astype(int))
        impc = mc_sel.booster_.feature_importance(importance_type="gain")
        cols_c = np.sort(np.concatenate([np.arange(8, dtype=np.int64), 8 + np.argsort(-impc[8:])[: min(272, xtr_h.shape[1] - 8)]]))
        ck_v, ck_t = _predict_kumo_n(xtr_h[mh][:, cols_c], herg_tier[tr_idx][mh], xva_h[:, cols_c], xte_h[:, cols_c], is_clf=True, model_cache=kumo_cache, seed=142 + k, num_estimators=16)
        cc_v, cc_t = _predict_causilo(xtr_h[mh][:, cols_c], herg_tier[tr_idx][mh], xva_h[:, cols_c], xte_h[:, cols_c], is_clf=True, seed=142 + k)
        pr_kumo_oof[va_idx] = ck_v
        pr_kumo_te += ck_t / n_folds
        pr_caus_oof[va_idx] = cc_v
        pr_caus_te += cc_t / n_folds
        print(f"  Joint L1->L2 fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    rows = []
    for nm, oo, te, po, pt in (
        ("l1_joint_oa_pb_fpmlp", oof_l1, te_l1, pr_l1_oof, pr_l1_te),
        ("l2_kumo_on_joint_l1", oof_kumo, te_kumo, pr_kumo_oof, pr_kumo_te),
        ("l2_causilo_on_joint_l1", oof_caus, te_caus, pr_caus_oof, pr_caus_te),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(po[nov_idx][mhn], 1e-6, 1.0)))
        mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), po[nov_idx][mhn].argmax(1)))
        print(format_metrics_line(nm, m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
        save_model_preds(nm, oo[nov_idx], te.astype(np.float32), herg_probs_novel=po[nov_idx], herg_probs_test=pt.astype(np.float32))
        rows.append({"model": nm, **m, "clf_logloss": ll, "clf_mcc_argmax": mcca})
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_l1_l2_joint.csv", index=False)


if __name__ == "__main__":
    main()
