"""Ablate all newly extracted docked / ProLIF / DrugCLIP / SAND / UniMol2-GNINA blocks on 7-fold pure-novel Butina.

Uses identical fixed TabM (tabm-mini, k=32, 3x512, drop=0.2, 45 epochs, zero val peeking)
and official OpenADMET mean-denominator MA-RAE & MCC via eval_utils.py.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import QuantileTransformer

from eval_utils import (
    ALL_REG_TARGETS,
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    prior_matched_cutpoints,
    save_model_preds,
    tier_from_cutpoints,
)


def _qt_fold(x_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(x_tr.astype(np.float64), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr64 = np.where(np.isfinite(x_tr), x_tr.astype(np.float64), med)
    va64 = np.where(np.isfinite(x_va), x_va.astype(np.float64), med)
    te64 = np.where(np.isfinite(x_te), x_te.astype(np.float64), med)
    keep = np.ptp(tr64, axis=0) > 1e-12
    qt = QuantileTransformer(n_quantiles=min(512, len(tr64)), output_distribution="normal", random_state=42)
    return (
        np.clip(qt.fit_transform(tr64[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(va64[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(te64[:, keep]), -5.0, 5.0).astype(np.float32),
    )


def _fit_tabm(
    x_tr_np: np.ndarray,
    x_va_np: np.ndarray,
    x_te_np: np.ndarray,
    lo_tr: np.ndarray,
    hi_tr: np.ndarray,
    w_tr: np.ndarray,
    scale_t: np.ndarray,
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 2e-3,
    wd: float = 3e-4,
    k_heads: int = 32,
    d_block: int = 512,
    n_blocks: int = 3,
    dropout: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_tr, d_in = x_tr_np.shape
    n_t = lo_tr.shape[1]

    med_np = np.zeros(n_t, dtype=np.float32)
    for j in range(n_t):
        m_eq = (w_tr[:, j] == 1.0) & np.isfinite(lo_tr[:, j])
        med_np[j] = float(np.median(lo_tr[m_eq, j])) if m_eq.any() else 0.0
    med_t = torch.from_numpy(med_np).to(dev)
    sc_t = torch.from_numpy(np.maximum(scale_t, 1e-6).astype(np.float32)).to(dev)

    x_tr = torch.from_numpy(x_tr_np).to(dev)
    x_va = torch.from_numpy(x_va_np).to(dev)
    x_te = torch.from_numpy(x_te_np).to(dev)
    lo = torch.from_numpy(lo_tr).to(dev)
    hi = torch.from_numpy(hi_tr).to(dev)
    wt = torch.from_numpy(w_tr).to(dev)
    has_lo = torch.isfinite(lo)
    has_hi = torch.isfinite(hi)
    lo_z = torch.where(has_lo, (lo - med_t) / sc_t, torch.zeros_like(lo))
    hi_z = torch.where(has_hi, (hi - med_t) / sc_t, torch.zeros_like(hi))

    model = TabMModel(
        n_num_features=d_in,
        cat_cardinalities=[],
        n_classes=n_t,
        backbone={"type": "MLP", "n_blocks": n_blocks, "d_block": d_block, "dropout": dropout},
        bins=None,
        num_embeddings=None,
        arch_type="tabm-mini",
        k=k_heads,
        share_training_batches=True,
    ).to(dev)

    opt = torch.optim.AdamW(make_parameter_groups(model), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=dev)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            pred_z = model(x_tr[idx], None)
            lz, hz = lo_z[idx].unsqueeze(1), hi_z[idx].unsqueeze(1)
            hl, hh = has_lo[idx].unsqueeze(1), has_hi[idx].unsqueeze(1)
            wb = wt[idx].unsqueeze(1)
            err = torch.where(hl, F.relu(lz - pred_z), torch.zeros_like(pred_z)) + torch.where(
                hh, F.relu(pred_z - hz), torch.zeros_like(pred_z)
            )
            obs = (wb > 0).sum(dim=0).clamp(min=1).float()
            loss = ((wb * err).sum(dim=0) / obs).mean(dim=0).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        tr_pred = (torch.cat([model(x_tr[i : i + 512], None).mean(1) for i in range(0, n_tr, 512)]) * sc_t + med_t).cpu().numpy()
        va_pred = (torch.cat([model(x_va[i : i + 512], None).mean(1) for i in range(0, len(x_va), 512)]) * sc_t + med_t).cpu().numpy()
        te_pred = (torch.cat([model(x_te[i : i + 512], None).mean(1) for i in range(0, len(x_te), 512)]) * sc_t + med_t).cpu().numpy()
    del model, x_tr, x_va, x_te
    return tr_pred, va_pred, te_pred


def eval_block(name: str, mode: str, x_all, data: dict) -> dict:
    t0 = time.monotonic()
    n_tr = len(data["train_ids"])
    n_te = len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    oof_tier_pm = np.full(n_tr, -1, dtype=np.int64)
    te_preds = np.zeros((n_te, 5), dtype=np.float64)

    for k in range(n_folds):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

        if mode == "qt":
            x_tr, x_va, x_te = _qt_fold(x_all[tr_idx], x_all[va_idx], x_all[te_idx])
        elif mode == "raw":
            x_tr = np.nan_to_num(x_all[tr_idx].astype(np.float32), nan=0.0)
            x_va = np.nan_to_num(x_all[va_idx].astype(np.float32), nan=0.0)
            x_te = np.nan_to_num(x_all[te_idx].astype(np.float32), nan=0.0)
        elif mode.startswith("svd_"):
            n_comp = int(mode.split("_")[1])
            svd = TruncatedSVD(n_components=n_comp, random_state=42 + k)
            tr_s = svd.fit_transform(x_all[tr_idx]).astype(np.float32)
            va_s = svd.transform(x_all[va_idx]).astype(np.float32)
            te_s = svd.transform(x_all[te_idx]).astype(np.float32)
            x_tr, x_va, x_te = _qt_fold(tr_s, va_s, te_s)
        else:
            raise ValueError(mode)

        y_ev_tr = data["y_eval"][tr_idx]
        scale_t = np.array(
            [float(np.nanmean(np.abs(y_ev_tr[:, j] - np.nanmean(y_ev_tr[:, j])))) for j in range(5)],
            dtype=np.float32,
        )
        tr_p, va_p, te_p = _fit_tabm(
            x_tr, x_va, x_te,
            data["L"][tr_idx], data["U"][tr_idx], data["W"][tr_idx],
            scale_t, seed=42 + k,
        )
        oof[va_idx] = va_p
        t1, t2 = prior_matched_cutpoints(tr_p[:, 4], data["herg_tier"][tr_idx])
        oof_tier_pm[va_idx] = tier_from_cutpoints(va_p[:, 4], t1, t2)
        te_preds += te_p / n_folds

    oof_nov = oof[nov_idx]
    m = evaluate_novel_oof(oof_nov, data, herg_tier_pred=None)
    m_pm = evaluate_novel_oof(oof_nov, data, herg_tier_pred=oof_tier_pm[nov_idx])
    m["hERG_MCC_pm"] = m_pm["hERG_MCC"]
    dt = time.monotonic() - t0
    print(format_metrics_line(name, m, sec=dt), flush=True)
    save_model_preds(f"ablate_{name}", oof_nov, te_preds.astype(np.float32), oof_tier_pm=oof_tier_pm[nov_idx])
    torch.cuda.empty_cache()
    return {"block": name, "dim": int(x_all.shape[1]), **m, "sec": round(dt, 1)}


def main() -> None:
    data = load_canonical_data()
    gnina = np.load(CACHE_DIR / "gnina_scores.npz")["X"]
    dc = np.load(CACHE_DIR / "drugclip_sand_sims.npz")
    prolif_sum = np.load(CACHE_DIR / "prolif_summary.npz")["X"]
    prolif_csr = sp.load_npz(CACHE_DIR / "prolif_res_csr.npz").log1p()
    u2g = np.load(CACHE_DIR / "unimol2_gnina.npz")
    oa_ch = np.load(CACHE_DIR / "oneadmet_chemeleon_feats.npz")
    oa_fp = np.load(CACHE_DIR / "oneadmet_fp_mlp_feats.npz")

    dock_phys_all = np.hstack([
        gnina, dc["dclip_sims"], dc["sand_sims"], prolif_sum, u2g["u2_dock_shifts"]
    ]).astype(np.float32)
    oa_preds_all = np.hstack([oa_ch["preds"], oa_fp["preds"]]).astype(np.float32)

    specs = [
        ("oa_chemeleon_preds", "qt", oa_ch["preds"]),
        ("oa_chemeleon_emb", "raw", oa_ch["emb"]),
        ("oa_fp_mlp_preds", "qt", oa_fp["preds"]),
        ("oa_fp_mlp_emb", "raw", oa_fp["emb"]),
        ("oa_preds_combined", "qt", oa_preds_all),
        ("gnina_scores", "qt", gnina),
        ("drugclip_sims_all", "qt", dc["dclip_sims"]),
        ("drugclip_sims_dock", "qt", dc["dclip_dock_only"]),
        ("sand_ref_sims", "qt", dc["sand_sims"]),
        ("prolif_summary", "qt", prolif_sum),
        ("prolif_res_svd128", "svd_128", prolif_csr),
        ("prolif_res_svd256", "svd_256", prolif_csr),
        ("u2_dock_shifts", "qt", u2g["u2_dock_shifts"]),
        ("dock_phys_combined", "qt", dock_phys_all),
        ("u2_dock_all15_cnn", "raw", u2g["u2_dock_all15_cnn"]),
        ("u2_dock_all15_top1", "raw", u2g["u2_dock_all15_top1"]),
        ("u2_dock_herg", "raw", u2g["u2_dock_herg"]),
        ("u2_dock_cyp6", "raw", u2g["u2_dock_cyp6"]),
        ("u2_dock_ppb3", "raw", u2g["u2_dock_ppb3"]),
        ("u2_dock_efflux2", "raw", u2g["u2_dock_efflux2"]),
        ("u2_dock_renal3", "raw", u2g["u2_dock_renal3"]),
    ]

    print(f"Running {len(specs)} docked/ProLIF/similarity TabM ablations (official mean-denom MA-RAE) ...\n", flush=True)
    rows = [eval_block(name, mode, x, data) for name, mode, x in specs]
    df = pd.DataFrame(rows).sort_values("MA_RAE")
    cols = ["block", "dim", "MA_RAE", "MA_RAE_boot_se", "HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_Inhibition", "hERG_MCC_3070", "hERG_MCC_pm"]
    print("\n=== Docked / ProLIF / Similarity Ablation (Official MA-RAE ↓) ===")
    print(df[cols].round(4).to_string(index=False))
    df.to_csv(EXP_DIR / "metrics_docked_ablation.csv", index=False)


if __name__ == "__main__":
    main()
