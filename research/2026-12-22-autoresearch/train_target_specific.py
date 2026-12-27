"""Target-specific protein-pocket specialist models on canonical 7-fold pure-novel Butina splits.

Each endpoint gets its EXACT mechanistically matched protein pockets (docs/proteins.md), undiluted
pocket-specific ProLIF residue-level 3D interaction fingerprints, pocket-specific GNINA/DrugCLIP/SAND
features, pocket-specific docked Uni-Mol2 atom_mean, and endpoint-relevant OneADMET predictions:

  - HLM_CLint          -> 6 CYP pockets (CYP3A4, CYP2D6, CYP2C9, CYP1A2, CYP2C8, CYP2C19)
  - MDCK-MDR1_Papp     -> 2 Efflux pockets (Pgp_ABCB1, BCRP_ABCG2)
  - PPB_fu             -> 3 Plasma protein pockets (HSA_ALB_Site1, HSA_ALB_Site2, AGP_ORM)
  - RPTEC_Cytotoxicity -> 3 Renal transporter pockets (OCT2_SLC22A2, OAT1_SLC22A6, MATE1_SLC47A1)
  - hERG_Inhibition/Tier -> Cardiac hERG_KCNH2 pore (8ZYP/8ZYQ/8ZYO)

Trains 3 distinct target-specific model families (ZERO outer validation peeking):
  1. ts_pocket_resmlp   : Single-target C2_Bounded_MAE_w025 Modality-Balanced ResMLP (inner 5-fold cluster-bagged)
  2. ts_pocket_rbf_svr  : Single-target BLAS-precomputed RBF Kernel SVR on L2-balanced pocket+ligand blocks
  3. ts_pocket_gbdt     : Single-target LightGBM-L1 + CatBoost-L1 (plus hERG-pore 3-class log_loss classifiers!)
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import QuantileTransformer, RobustScaler
from sklearn.svm import SVR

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
from src.config import FEATURES_DIR

TARGET_POCKETS = {
    "HLM_CLint": ["CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C8", "CYP2C19"],
    "MDCK-MDR1_Papp": ["Pgp_ABCB1", "BCRP_ABCG2"],
    "PPB_fu": ["HSA_ALB_Site1", "HSA_ALB_Site2", "AGP_ORM"],
    "RPTEC_Cytotoxicity": ["OCT2_SLC22A2", "OAT1_SLC22A6", "MATE1_SLC47A1"],
    "hERG_Inhibition": ["hERG_KCNH2"],
}
TARGET_U2_DOCK = {
    "HLM_CLint": "u2_dock_cyp6",
    "MDCK-MDR1_Papp": "u2_dock_efflux2",
    "PPB_fu": "u2_dock_ppb3",
    "RPTEC_Cytotoxicity": "u2_dock_renal3",
    "hERG_Inhibition": "u2_dock_herg",
}
TARGET_MOLJEPA = {
    "HLM_CLint": ("ecfp", "cls", "bioxmol", "graph"),
    "MDCK-MDR1_Papp": ("ecfp", "cls", "graph", "moe"),
    "PPB_fu": ("cls", "ecfp", "pcba_targets", "tdc_targets"),
    "RPTEC_Cytotoxicity": ("bioxmol", "ecfp", "uma", "cls"),
    "hERG_Inhibition": ("cls", "bioxmol", "pcba_targets", "uma", "moe", "tdc_targets"),
}


def _cluster_inner_folds(tr_idx: np.ndarray, cluster_ids: np.ndarray, n_sub: int = 5, seed: int = 42) -> np.ndarray:
    by_cl: dict[int, list[int]] = defaultdict(list)
    for pos, row_i in enumerate(tr_idx):
        by_cl[int(cluster_ids[row_i])].append(pos)
    rng = np.random.default_rng(seed)
    groups = list(by_cl.values())
    order = sorted(range(len(groups)), key=lambda i: (-len(groups[i]), float(rng.random())))
    sizes = [0] * n_sub
    sub = np.zeros(len(tr_idx), dtype=np.int64)
    for gi in order:
        b = int(np.argmin(sizes))
        for p in groups[gi]:
            sub[p] = b
        sizes[b] += len(groups[gi])
    return sub


def _build_pocket_slices() -> dict[str, dict]:
    """Identify column indices belonging to each endpoint's matched pockets across GNINA, ProLIF, DrugCLIP, SAND, shifts."""
    gnina_names = np.load(CACHE_DIR / "gnina_scores.npz")["names"].tolist()
    prolif_cols = np.load(CACHE_DIR / "prolif_summary.npz")["col_names"].tolist()

    # DrugCLIP / SAND pocket order
    pk_tbl = pq.read_table(FEATURES_DIR / "drugclip" / "pockets.parquet")
    pk_pids = pk_tbl["pocket_id"].to_pylist()
    priority = [
        "hERG_KCNH2", "CYP3A4", "HSA_ALB_Site1", "Pgp_ABCB1", "OAT1_SLC22A6",
        "CYP2D6", "HSA_ALB_Site2", "AGP_ORM", "BCRP_ABCG2", "OCT2_SLC22A2",
        "CYP2C9", "MATE1_SLC47A1", "CYP1A2", "CYP2C8", "CYP2C19",
    ]
    p_to_i = {p: i for i, p in enumerate(priority)}

    out = {}
    for tgt, plist in TARGET_POCKETS.items():
        pset = set(plist)
        g_idx = [i for i, nm in enumerate(gnina_names) if any(f"_{p}_" in nm for p in plist) or "_all_" in nm]
        pr_csr_idx = [i for i, nm in enumerate(prolif_cols) if nm.split("|", 1)[0] in pset]

        # ProLIF summary: [0:165] weighted (15*11), [165:330] top1 (15*11)
        pr_sum_idx = []
        for p in plist:
            pi = p_to_i[p]
            pr_sum_idx.extend(range(pi * 11, (pi + 1) * 11))
            pr_sum_idx.extend(range(165 + pi * 11, 165 + (pi + 1) * 11))

        # DrugCLIP layout: prim (45=15*3), all44_wmean (44), all44_max (44), delta (15), vac_boltz (44), vac_max (44)
        pk_is = [i for i, p in enumerate(pk_pids) if p in pset]
        dc_idx = []
        for p in plist:
            pi = p_to_i[p]
            dc_idx.extend([pi * 3, pi * 3 + 1, pi * 3 + 2, 45 + 44 + 44 + pi])
        for k in pk_is:
            dc_idx.extend([45 + k, 45 + 44 + k, 45 + 44 + 44 + 15 + k, 45 + 44 + 44 + 15 + 44 + k])

        # SAND layout: sim44 (44), pmax (15), pmean (15)
        sand_idx = list(pk_is)
        for p in plist:
            pi = p_to_i[p]
            sand_idx.extend([44 + pi, 44 + 15 + pi])

        # u2_dock_shifts: 15 * 3
        sh_idx = []
        for p in plist:
            pi = p_to_i[p]
            sh_idx.extend([3 * pi, 3 * pi + 1, 3 * pi + 2])

        out[tgt] = {
            "gnina": np.array(g_idx, dtype=np.int64),
            "prolif_csr": np.array(pr_csr_idx, dtype=np.int64),
            "prolif_sum": np.array(pr_sum_idx, dtype=np.int64),
            "dclip": np.array(dc_idx, dtype=np.int64),
            "sand": np.array(sand_idx, dtype=np.int64),
            "shifts": np.array(sh_idx, dtype=np.int64),
        }
    return out


def _qt_scale(x_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray, seed: int):
    tr64, va64, te64 = x_tr.astype(np.float64), x_va.astype(np.float64), x_te.astype(np.float64)
    med = np.nanmedian(tr64, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr64 = np.where(np.isfinite(tr64), tr64, med)
    va64 = np.where(np.isfinite(va64), va64, med)
    te64 = np.where(np.isfinite(te64), te64, med)
    keep = np.ptp(tr64, axis=0) > 1e-12
    qt = QuantileTransformer(n_quantiles=min(512, len(tr64)), output_distribution="normal", random_state=seed)
    return (
        np.clip(qt.fit_transform(tr64[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(va64[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(te64[:, keep]), -5.0, 5.0).astype(np.float32),
    )


def _rob_scale(x_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray):
    sc = RobustScaler()
    a = np.nan_to_num(x_tr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    b = np.nan_to_num(x_va.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    c = np.nan_to_num(x_te.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (
        np.clip(sc.fit_transform(a), -8.0, 8.0).astype(np.float32),
        np.clip(sc.transform(b), -8.0, 8.0).astype(np.float32),
        np.clip(sc.transform(c), -8.0, 8.0).astype(np.float32),
    )


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def _rbf_gram(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    na = np.sum(A * A, axis=1, keepdims=True)
    nb = np.sum(B * B, axis=1, keepdims=True).T
    return np.exp(-gamma * np.maximum(na + nb - 2.0 * (A @ B.T), 0.0)).astype(np.float64)


class ResBlock(nn.Module):
    def __init__(self, d: int, drop: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d, d), nn.LayerNorm(d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class TargetSpecificPocketNet(nn.Module):
    """Single-target pocket-focused Modality-Balanced ResMLP with pocket-residue IFP encoder."""

    def __init__(self, block_dims: list[int], d_tok: int = 160, d_hid: int = 512, drop: float = 0.40, is_herg: bool = False):
        super().__init__()
        self.is_herg = is_herg
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.10), nn.Linear(d, d_tok), nn.LayerNorm(d_tok), nn.SiLU(), nn.Dropout(drop * 0.5))
            for d in block_dims
        ])
        self.in_proj = nn.Sequential(nn.Linear(d_tok * len(block_dims), d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop))
        self.blocks = nn.Sequential(ResBlock(d_hid, drop), ResBlock(d_hid, drop), ResBlock(d_hid, drop))
        self.reg_out = nn.Linear(d_hid, 1)
        self.tier_out = nn.Linear(d_hid, 3) if is_herg else None

    def forward(self, xs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        toks = [enc(x) for enc, x in zip(self.encoders, xs, strict=True)]
        h = self.blocks(self.in_proj(torch.cat(toks, dim=-1)))
        return self.reg_out(h).squeeze(-1), (self.tier_out(h) if self.tier_out is not None else None)


def _prepare_target_blocks(
    tgt: str, pslice: dict, feats: dict, c6a_k: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray, seed: int
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Build pocket-focused scaled blocks for neural/kernel models + clean tabular matrix for GBDTs."""
    u2_dock_key = TARGET_U2_DOCK[tgt]
    mj_mat = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA[tgt]]).astype(np.float32)

    # Pocket-specific physical docking + ProLIF summary + DrugCLIP + SAND + shifts
    pocket_phys = np.hstack([
        feats["gnina_scores"][:, pslice["gnina"]],
        feats["prolif_summary"][:, pslice["prolif_sum"]],
        feats["drugclip_sims"][:, pslice["dclip"]],
        feats["sand_sims"][:, pslice["sand"]],
        feats["u2_dock_shifts"][:, pslice["shifts"]],
    ]).astype(np.float32)

    # Undiluted pocket-specific sparse ProLIF residue contacts -> dense active columns + fold-fit SVD
    pr_csr = feats["prolif_res_csr"][:, pslice["prolif_csr"]]
    nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
    active_cols = nnz_tr >= 15  # residues contacted by >=15 training ligands in THIS pocket!
    pr_active = pr_csr[:, active_cols].toarray().astype(np.float32)
    n_svd = min(128, max(16, pr_active.shape[1] - 1))
    svd_pr = TruncatedSVD(n_components=n_svd, random_state=seed)
    pr_tr_s = svd_pr.fit_transform(pr_csr[tr_idx]).astype(np.float32)
    pr_va_s = svd_pr.transform(pr_csr[va_idx]).astype(np.float32)
    pr_te_s = svd_pr.transform(pr_csr[te_idx]).astype(np.float32)

    # Build modality blocks for Neural & Kernel
    xs_tr, xs_va, xs_te = [], [], []
    # 1. Embeddings
    for mat in (
        feats["chemeleon"],
        feats["oa_chemeleon_emb"],
        feats["oa_fp_mlp_emb"],
        *( [feats["oa_molformer_emb"]] if "oa_molformer_emb" in feats else [] ),
        feats["u2_vac_mean_boltz"],
        feats[u2_dock_key],
        mj_mat,
    ):
        a, b, c = _rob_scale(mat[tr_idx], mat[va_idx], mat[te_idx])
        xs_tr.append(a); xs_va.append(b); xs_te.append(c)

    # 2. Pocket-specific ProLIF residue contacts (direct active contacts + SVD!)
    a, b, c = _rob_scale(np.hstack([pr_active[tr_idx], pr_tr_s]), np.hstack([pr_active[va_idx], pr_va_s]), np.hstack([pr_active[te_idx], pr_te_s]))
    xs_tr.append(a); xs_va.append(b); xs_te.append(c)

    # 3. Pocket-specific GNINA/DrugCLIP/SAND/ProLIF-summary physics + RDKit2D + OneADMET preds + C6a
    for mat in (pocket_phys, feats["rdkit_2d"], feats["oa_preds_all"], c6a_k):
        a, b, c = _qt_scale(mat[tr_idx], mat[va_idx], mat[te_idx], seed=seed)
        xs_tr.append(a); xs_va.append(b); xs_te.append(c)

    # Build GBDT tabular matrix (raw pocket physics + top active ProLIF residues + RDKit2D + OneADMET preds + C6a + compact SVDs)
    gbdt_raw = np.hstack([
        pocket_phys,
        pr_active[:, : min(250, pr_active.shape[1])],
        feats["rdkit_2d"],
        feats["oa_preds_all"],
        feats["fp_maccs"],
        c6a_k,
    ]).astype(np.float32)
    gbdt_raw = np.where(np.isfinite(gbdt_raw), gbdt_raw, np.nan)

    g_svd_tr, g_svd_va, g_svd_te = [pr_tr_s[:, :64]], [pr_va_s[:, :64]], [pr_te_s[:, :64]]
    for src, nc in (
        (feats["chemeleon"], 64),
        (feats["oa_chemeleon_emb"], 64),
        (feats["u2_vac_mean_boltz"], 64),
        (feats[u2_dock_key], 64),
        (mj_mat, 64),
        (feats["oa_fp_mlp_emb"], 48),
    ):
        svd = TruncatedSVD(n_components=nc, random_state=seed)
        g_svd_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
        g_svd_va.append(svd.transform(src[va_idx]).astype(np.float32))
        g_svd_te.append(svd.transform(src[te_idx]).astype(np.float32))

    tab_tr = np.hstack([gbdt_raw[tr_idx], *g_svd_tr])
    tab_va = np.hstack([gbdt_raw[va_idx], *g_svd_va])
    tab_te = np.hstack([gbdt_raw[te_idx], *g_svd_te])

    return xs_tr, xs_va, xs_te, tab_tr, tab_va, tab_te


def _fit_target_resmlp(
    j: int,
    xs_tr: list[np.ndarray],
    xs_va: list[np.ndarray],
    xs_te: list[np.ndarray],
    tr_idx: np.ndarray,
    data: dict,
    cluster_ids: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_herg = j == 4
    n_inner = 5
    epochs = 55
    bs = 128

    lo_all, hi_all, w_all = data["L"][tr_idx, j], data["U"][tr_idx, j], data["W"][tr_idx, j]
    y_ev_all = data["y_eval"][tr_idx, j]
    tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)
    obs_any = w_all > 0

    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=seed)
    xs_va_t = [torch.from_numpy(x).to(dev) for x in xs_va]
    xs_te_t = [torch.from_numpy(x).to(dev) for x in xs_te]
    block_dims = [x.shape[1] for x in xs_tr]

    va_bag = np.zeros(len(xs_va[0]), dtype=np.float64)
    te_bag = np.zeros(len(xs_te[0]), dtype=np.float64)
    va_pr_bag = np.zeros((len(xs_va[0]), 3), dtype=np.float64) if is_herg else None
    te_pr_bag = np.zeros((len(xs_te[0]), 3), dtype=np.float64) if is_herg else None

    for s in range(n_inner):
        in_tr = np.flatnonzero((sub != s) & obs_any)
        in_va = np.flatnonzero((sub == s) & np.isfinite(y_ev_all))

        yv = y_ev_all[in_tr]
        yv = yv[np.isfinite(yv)]
        med = float(np.median(yv))
        sc = max(float(np.mean(np.abs(yv - np.mean(yv)))), 1e-4)

        lo_t = torch.from_numpy(lo_all[in_tr]).to(dev)
        hi_t = torch.from_numpy(hi_all[in_tr]).to(dev)
        wt_t = torch.from_numpy(w_all[in_tr]).to(dev)
        hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
        lo_z = torch.where(hl_t, (lo_t - med) / sc, torch.zeros_like(lo_t))
        hi_z = torch.where(hh_t, (hi_t - med) / sc, torch.zeros_like(hi_t))
        ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

        xs_in_tr = [torch.from_numpy(x[in_tr]).to(dev) for x in xs_tr]
        xs_in_va = [torch.from_numpy(x[in_va]).to(dev) for x in xs_tr]
        y_in_va = y_ev_all[in_va]
        tier_in_va = tier_all[in_va]

        torch.manual_seed(seed * 13 + s)
        model = TargetSpecificPocketNet(block_dims, d_tok=160, d_hid=512, drop=0.40, is_herg=is_herg).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        best_e = np.inf
        best_ce = np.inf
        best_va = np.zeros(len(xs_va[0]), dtype=np.float32)
        best_te = np.zeros(len(xs_te[0]), dtype=np.float32)
        best_vp = np.full((len(xs_va[0]), 3), 1.0 / 3.0, dtype=np.float32) if is_herg else None
        best_tp = np.full((len(xs_te[0]), 3), 1.0 / 3.0, dtype=np.float32) if is_herg else None

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(in_tr), device=dev)
            for start in range(0, len(in_tr), bs):
                bi = perm[start : start + bs]
                opt.zero_grad(set_to_none=True)
                pz, tl = model([x[bi] for x in xs_in_tr])
                err = torch.where(hl_t[bi], F.relu(lo_z[bi] - pz), torch.zeros_like(pz)) + torch.where(
                    hh_t[bi], F.relu(pz - hi_z[bi]), torch.zeros_like(pz)
                )
                loss = (wt_t[bi] * err).sum() / (wt_t[bi] > 0).sum().clamp(min=1).float()
                if is_herg and tl is not None:
                    mt = ty_t[bi] >= 0
                    if mt.any():
                        loss = loss + 0.15 * F.cross_entropy(tl[mt], ty_t[bi][mt])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                model.eval()
                with torch.inference_mode():
                    iv_p, iv_tl = model(xs_in_va)
                    iv_real = (iv_p * sc + med).cpu().numpy()
                    ej = float(np.mean(np.abs(iv_real - y_in_va)))
                    r_imp = ej < best_e
                    t_imp = False
                    if is_herg and iv_tl is not None:
                        mt = tier_in_va >= 0
                        if mt.any():
                            ce = float(F.cross_entropy(iv_tl[mt], torch.from_numpy(tier_in_va[mt]).to(dev)).item())
                            if ce < best_ce:
                                best_ce = ce
                                t_imp = True
                    if r_imp or t_imp:
                        ov, ov_tl = model(xs_va_t)
                        ot, ot_tl = model(xs_te_t)
                        if r_imp:
                            best_e = ej
                            best_va = (ov * sc + med).cpu().numpy()
                            best_te = (ot * sc + med).cpu().numpy()
                        if t_imp and ov_tl is not None:
                            best_vp = F.softmax(ov_tl, dim=-1).cpu().numpy()
                            best_tp = F.softmax(ot_tl, dim=-1).cpu().numpy()

        va_bag += best_va / n_inner
        te_bag += best_te / n_inner
        if is_herg and va_pr_bag is not None:
            va_pr_bag += best_vp / n_inner
            te_pr_bag += best_tp / n_inner
        del model
        torch.cuda.empty_cache()

    return (
        va_bag.astype(np.float32),
        te_bag.astype(np.float32),
        va_pr_bag.astype(np.float32) if va_pr_bag is not None else None,
        te_pr_bag.astype(np.float32) if te_pr_bag is not None else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", type=str, default="resmlp,rbf_svr,lgbm,catboost")
    args = ap.parse_args()
    fams = set(x.strip() for x in args.families.split(",") if x.strip())

    t0 = time.monotonic()
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    oa_parts = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_parts.append(feats["oa_molformer_preds"])
    feats["oa_preds_all"] = np.hstack(oa_parts).astype(np.float32)

    pslices = _build_pocket_slices()
    for tgt, ps in pslices.items():
        print(f"  Pocket slice {tgt:19s}: gnina={len(ps['gnina'])}, prolif_res={len(ps['prolif_csr'])}, dclip={len(ps['dclip'])}, sand={len(ps['sand'])}", flush=True)

    n_tr = len(data["train_ids"])
    n_te = len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval = data["y_eval"]
    herg_tier = data["herg_tier"]

    oof_map = {f: np.full((n_tr, 5), np.nan, dtype=np.float32) for f in fams}
    te_map = {f: np.zeros((n_te, 5), dtype=np.float64) for f in fams}
    prob_oof = {f: np.full((n_tr, 3), np.nan, dtype=np.float32) for f in fams if f != "rbf_svr"}
    prob_te = {f: np.zeros((n_te, 3), dtype=np.float64) for f in fams if f != "rbf_svr"}

    for j, tgt in enumerate(ALL_REG_TARGETS):
        tj = time.monotonic()
        print(f"\n--- Target-Specific Pocket Specialists for {tgt} ({TARGET_POCKETS[tgt]}) ---", flush=True)
        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            xs_tr, xs_va, xs_te, tab_tr, tab_va, tab_te = _prepare_target_blocks(
                tgt, pslices[tgt], feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k
            )
            y_j = y_eval[tr_idx, j]
            m = np.isfinite(y_j)

            if "resmlp" in fams:
                va_r, te_r, va_p, te_p = _fit_target_resmlp(j, xs_tr, xs_va, xs_te, tr_idx, data, cluster_ids, seed=500 + 10 * k + j)
                oof_map["resmlp"][va_idx, j] = va_r
                te_map["resmlp"][:, j] += te_r / n_folds
                if j == 4 and va_p is not None:
                    prob_oof["resmlp"][va_idx] = va_p
                    prob_te["resmlp"] += te_p / n_folds

            if "rbf_svr" in fams:
                ktr = np.hstack([_l2_norm(b) for b in xs_tr]).astype(np.float32)
                kva = np.hstack([_l2_norm(b) for b in xs_va]).astype(np.float32)
                kte = np.hstack([_l2_norm(b) for b in xs_te]).astype(np.float32)
                gamma = float(1.0 / max(ktr.shape[1] * float(ktr.var()), 1e-8))
                Ktr = _rbf_gram(ktr[m], ktr[m], gamma)
                Kva = _rbf_gram(kva, ktr[m], gamma)
                Kte = _rbf_gram(kte, ktr[m], gamma)
                med = float(np.median(y_j[m]))
                sc = max(float(np.mean(np.abs(y_j[m] - np.mean(y_j[m])))), 1e-4)
                yz = (y_j[m] - med) / sc

                # Strictly inner cluster-disjoint CV to select optimal C per target (fixes RPTEC under-reg!)
                tr_obs_idx = tr_idx[m]
                in_sub = _cluster_inner_folds(tr_obs_idx, cluster_ids, n_sub=4, seed=42 + k + j)
                best_c, best_ce = 1.0, np.inf
                for c_try in (0.15, 0.35, 0.75, 1.5, 3.0):
                    oof_in = np.zeros(len(yz), dtype=np.float64)
                    for s_i in range(4):
                        im_tr = in_sub != s_i
                        im_va = in_sub == s_i
                        sv_i = SVR(kernel="precomputed", C=c_try, epsilon=0.05, cache_size=1000)
                        sv_i.fit(Ktr[np.ix_(im_tr, im_tr)], yz[im_tr])
                        oof_in[im_va] = sv_i.predict(Ktr[np.ix_(im_va, im_tr)])
                    err_c = float(np.mean(np.abs(oof_in - yz)))
                    if err_c < best_ce:
                        best_ce, best_c = err_c, c_try

                svr = SVR(kernel="precomputed", C=best_c, epsilon=0.05, cache_size=1000)
                svr.fit(Ktr, yz)
                oof_map["rbf_svr"][va_idx, j] = svr.predict(Kva) * sc + med
                te_map["rbf_svr"][:, j] += (svr.predict(Kte) * sc + med) / n_folds

            if "lgbm" in fams:
                # Inner 5-fold cluster-disjoint early stopping (ZERO outer val peeking, fixes RPTEC over-boosting!)
                tr_obs_idx = tr_idx[m]
                in_sub = _cluster_inner_folds(tr_obs_idx, cluster_ids, n_sub=5, seed=77 + k + j)
                x_obs, y_obs = tab_tr[m], y_j[m]
                va_b, te_b = np.zeros(len(va_idx)), np.zeros(n_te)
                for s_i in range(5):
                    im_tr, im_va = in_sub != s_i, in_sub == s_i
                    reg = lgb.LGBMRegressor(
                        objective="regression_l1", n_estimators=2000, learning_rate=0.025,
                        num_leaves=31, min_child_samples=25, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.35, reg_alpha=2.0, reg_lambda=8.0,
                        n_jobs=16, random_state=42 + 10 * k + s_i, verbose=-1,
                    )
                    reg.fit(
                        x_obs[im_tr], y_obs[im_tr],
                        eval_set=[(x_obs[im_va], y_obs[im_va])],
                        callbacks=[lgb.early_stopping(80, verbose=False)],
                    )
                    va_b += reg.predict(tab_va) / 5.0
                    te_b += reg.predict(tab_te) / 5.0
                oof_map["lgbm"][va_idx, j] = va_b
                te_map["lgbm"][:, j] += te_b / n_folds
                if j == 4:
                    mh = np.isfinite(herg_tier[tr_idx])
                    tr_h_idx = tr_idx[mh]
                    in_sub_h = _cluster_inner_folds(tr_h_idx, cluster_ids, n_sub=5, seed=88 + k)
                    xh, yh = tab_tr[mh], herg_tier[tr_idx][mh].astype(int)
                    vp_b, tp_b = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))
                    for s_i in range(5):
                        im_tr, im_va = in_sub_h != s_i, in_sub_h == s_i
                        clf = lgb.LGBMClassifier(
                            objective="multiclass", num_class=3, n_estimators=1500, learning_rate=0.025,
                            num_leaves=31, min_child_samples=25, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.35, reg_alpha=2.0, reg_lambda=8.0,
                            n_jobs=16, random_state=42 + 10 * k + s_i, verbose=-1,
                        )
                        clf.fit(
                            xh[im_tr], yh[im_tr],
                            eval_set=[(xh[im_va], yh[im_va])],
                            callbacks=[lgb.early_stopping(80, verbose=False)],
                        )
                        vp_b += clf.predict_proba(tab_va) / 5.0
                        tp_b += clf.predict_proba(tab_te) / 5.0
                    prob_oof["lgbm"][va_idx] = vp_b.astype(np.float32)
                    prob_te["lgbm"] += tp_b / n_folds

            if "catboost" in fams:
                tr_obs_idx = tr_idx[m]
                in_sub = _cluster_inner_folds(tr_obs_idx, cluster_ids, n_sub=3, seed=99 + k + j)
                x_obs, y_obs = tab_tr[m], y_j[m]
                va_b, te_b = np.zeros(len(va_idx)), np.zeros(n_te)
                for s_i in range(3):
                    im_tr, im_va = in_sub != s_i, in_sub == s_i
                    reg = CatBoostRegressor(
                        loss_function="MAE", eval_metric="MAE", iterations=2500, learning_rate=0.03, depth=6,
                        l2_leaf_reg=8.0, rsm=0.35, subsample=0.8,
                        random_seed=42 + 10 * k + s_i, thread_count=16, verbose=0,
                    )
                    reg.fit(x_obs[im_tr], y_obs[im_tr], eval_set=(x_obs[im_va], y_obs[im_va]), early_stopping_rounds=100)
                    va_b += reg.predict(tab_va) / 3.0
                    te_b += reg.predict(tab_te) / 3.0
                oof_map["catboost"][va_idx, j] = va_b
                te_map["catboost"][:, j] += te_b / n_folds
                if j == 4:
                    mh = np.isfinite(herg_tier[tr_idx])
                    tr_h_idx = tr_idx[mh]
                    in_sub_h = _cluster_inner_folds(tr_h_idx, cluster_ids, n_sub=3, seed=111 + k)
                    xh, yh = tab_tr[mh], herg_tier[tr_idx][mh].astype(int)
                    vp_b, tp_b = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))
                    for s_i in range(3):
                        im_tr, im_va = in_sub_h != s_i, in_sub_h == s_i
                        clf = CatBoostClassifier(
                            loss_function="MultiClass", iterations=2000, learning_rate=0.03, depth=6,
                            l2_leaf_reg=8.0, rsm=0.35, random_seed=42 + 10 * k + s_i, thread_count=16, verbose=0,
                        )
                        clf.fit(xh[im_tr], yh[im_tr], eval_set=(xh[im_va], yh[im_va]), early_stopping_rounds=100)
                        vp_b += clf.predict_proba(tab_va) / 3.0
                        tp_b += clf.predict_proba(tab_te) / 3.0
                    prob_oof["catboost"][va_idx] = vp_b.astype(np.float32)
                    prob_te["catboost"] += tp_b / n_folds

        print(f"  {tgt} complete ({time.monotonic()-tj:.1f}s)", flush=True)

    rows = []
    for f in sorted(fams):
        m = evaluate_novel_oof(oof_map[f][nov_idx], data)
        mname = f"ts_pocket_{f}"
        extra = ""
        if f in prob_oof:
            ht_n = herg_tier[nov_idx]
            mhn = np.isfinite(ht_n)
            ll = float(log_loss(ht_n[mhn].astype(int), np.clip(prob_oof[f][nov_idx][mhn], 1e-6, 1.0)))
            mcc_a = float(matthews_corrcoef(ht_n[mhn].astype(int), prob_oof[f][nov_idx][mhn].argmax(1)))
            extra = f" | Clf LL={ll:.4f} MCC_arg={mcc_a:.4f}"
        print(format_metrics_line(mname, m, sec=time.monotonic() - t0) + extra, flush=True)
        save_model_preds(
            mname,
            oof_map[f][nov_idx],
            te_map[f].astype(np.float32),
            herg_probs_novel=prob_oof[f][nov_idx] if f in prob_oof else None,
            herg_probs_test=prob_te[f].astype(np.float32) if f in prob_te else None,
        )
        rows.append({"model": mname, **m})
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_target_specific.csv", index=False)


if __name__ == "__main__":
    main()
