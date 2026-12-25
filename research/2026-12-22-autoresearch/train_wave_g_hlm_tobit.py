"""Wave-G Exact Tobit-Gauss -> Analytical Truncated-Median HLM Specialist (`wave_g_hlm_tobit_truncmed`).

Directly exploits ALL 5,257 HLM assays (3,629 uncensored `=` + 1,493 left-censored `< LOQ` + 135 right-censored `> ULOQ`,
+45% extra HLM training molecules!) using:
1. Exact Gaussian Tobit NLL (`log_ndtr` in deep tails — numerically exact!) for `=`, `< L`, `> U` simultaneously.
2. Exact Analytical Truncated Conditional Median at inference:
   `Median(Y* | X, L0 < Y* < U0) = mu + sigma * Phi^{-1}((Phi((L0-mu)/sigma) + Phi((U0-mu)/sigma)) / 2)`
   matching the exact truncated evaluation distribution `23.11 < HLM < 1108.8` (`log10` `[1.3638, 3.0449]`)!
3. Uses strictly inside-fold data-driven Top-K selection across ALL ~1,800 `cf85` + `ext_adme_plus` + `Uni-Mol2 3D cf85`
   predictions (fixing the hardcoded keyword bug!) + 15/15 Boltz-2 + 5/5 Chai-1 + `local_sar_7f` + `c6a_upgma7f`.
"""

from __future__ import annotations

import math
import time
import warnings
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups
from scipy.stats import spearmanr

from eval_utils import ASSAY_BOUNDS, CACHE_DIR
from feature_store import load_all_feature_blocks
from train_boltz2_specialists import _svd_std_block
from train_e2e_mol_cofold_net import _qt_block
from train_finetune_gnn import _cluster_inner_folds
from wave_f_utils import PREDS_WAVE_F_DIR, _weighted_rae, load_upgma7f_data

warnings.filterwarnings("ignore")
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _trunc_normal_median(mu: torch.Tensor, sig: torch.Tensor, lo_b: float, hi_b: float) -> torch.Tensor:
    """Exact analytical median of N(mu, sig^2) truncated to [lo_b, hi_b]."""
    fl = torch.special.ndtr((lo_b - mu) / sig)
    fu = torch.special.ndtr((hi_b - mu) / sig)
    p_mid = (0.5 * (fl + fu)).clamp(1e-6, 1.0 - 1e-6)
    return (mu + sig * torch.special.ndtri(p_mid)).clamp(lo_b, hi_b)


def load_all_wave_g_transfer_pool() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load ALL strictly cf85 transfer predictions + embeddings (incl. expanded ToxCast/Octant + UniMol2-3D + GraphGPS!)."""
    files = (
        ("oa_mega", "oneadmet_mega_chemeleon_cf85_feats.npz"),
        ("oa_fp", "oneadmet_fp_mlp_cf85_feats.npz"),
        ("ext_ch", "ext_adme_plus_chemeleon_cf85_feats.npz"),
        ("ext_mf", "ext_adme_plus_molformer_cf85_feats.npz"),
        ("ext_gps", "ext_adme_plus_graphgps_cf85_feats.npz"),
        ("ext_u2", "ext_adme_unimol2_cf85_feats.npz"),
        ("ext_herg", "ext_herg_central_cf85_feats.npz"),
    )
    preds_list = []
    embs = {}
    for tag, fn in files:
        p = CACHE_DIR / fn
        assert p.exists(), f"Missing {p}!"
        d = np.load(p, allow_pickle=True)
        P = d["preds"].astype(np.float32)
        if "task_names" in d:
            tn = [str(x) for x in d["task_names"]]
            keep = [i for i, n in enumerate(tn) if n != "maom_hlm_stab"]
            P = P[:, keep]
        preds_list.append(P)
        embs[f"{tag}_emb"] = d["emb"].astype(np.float32)
    P_all = np.hstack(preds_list).astype(np.float32)
    return P_all, embs


def select_fold_topk_transfer(P_all: np.ndarray, y_tr: np.ndarray, tr_idx: np.ndarray, k_top: int = 260) -> np.ndarray:
    """100% strictly fold-pure inside-tr_idx Spearman rank selection across ALL ~1,800 cf85 transfer predictions!"""
    m = np.isfinite(y_tr)
    X_sub = P_all[tr_idx[m]]
    yt = y_tr[m]
    # Fast vectorized Pearson on rank-transformed arrays == exact Spearman!
    from scipy.stats import rankdata
    ry = rankdata(yt).astype(np.float64)
    ry -= ry.mean()
    ry /= max(np.linalg.norm(ry), 1e-12)
    scores = np.zeros(X_sub.shape[1], dtype=np.float64)
    for c in range(X_sub.shape[1]):
        col = X_sub[:, c]
        fin = np.isfinite(col)
        if fin.sum() < 50 or np.nanstd(col) < 1e-7:
            continue
        rx = rankdata(np.where(fin, col, np.nanmedian(col))).astype(np.float64)
        rx -= rx.mean()
        nrx = np.linalg.norm(rx)
        if nrx > 1e-12:
            scores[c] = abs(float(np.dot(rx / nrx, ry)))
    return np.sort(np.argsort(-scores)[: min(k_top, X_sub.shape[1])])


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_upgma7f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    P_all, embs = load_all_wave_g_transfer_pool()
    print(f"[Wave-G HLM Tobit-TruncMed] Full cf85+Plus transfer pool={P_all.shape}", flush=True)

    c6a_fold = np.load(CACHE_DIR / "c6a_upgma7f.npz")["c6a_fold"]
    lsar_fold = np.load(CACHE_DIR / "local_sar_7f.npz")["local_sar_fold"]
    b2_all_emb = np.hstack([feats[k] for k in sorted(feats) if k.startswith("boltz2_emb_")]).astype(np.float32)
    c1_all_emb = np.hstack([feats[k] for k in sorted(feats) if k.startswith("chai1_emb_")]).astype(np.float32)
    scal_base = np.hstack([
        feats["rdkit_2d"], feats["adme_domain"], feats["boltz2_scores_all"], feats["chai1_scores_all"],
        feats["drugclip_sims"], feats["sand_sims"], feats["u2_dock_shifts"],
    ]).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    lo_b, hi_b = ASSAY_BOUNDS["HLM_CLint"]
    y_ev = data["y_eval"][:, 0]
    eq_m, lt_m, gt_m = data["eq_mask"][:, 0], data["lt_mask"][:, 0], data["gt_mask"][:, 0]
    L_arr, U_arr = data["L"][:, 0], data["U"][:, 0]

    svd_sources = [
        (feats["chemeleon"], 40), (embs["oa_mega_emb"], 56), (embs["ext_ch_emb"], 48),
        (embs["ext_mf_emb"], 36), (embs["ext_gps_emb"], 32), (embs["ext_u2_emb"], 48),
        (feats["u2_vac_mean_boltz"], 40), (feats["u2_dock_cyp6"], 40), (b2_all_emb, 56), (c1_all_emb, 56),
    ]

    oof_hlm = np.full(n_tr, np.nan, dtype=np.float32)
    te_hlm = np.zeros(n_te, dtype=np.float64)
    oof_mu = np.full(n_tr, np.nan, dtype=np.float32)
    te_mu = np.zeros(n_te, dtype=np.float64)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        top_cols = select_fold_topk_transfer(P_all, y_ev[tr_idx], tr_idx, k_top=260)
        scal_k = np.hstack([scal_base, c6a_fold[k], lsar_fold[k]]).astype(np.float32)
        p_tr, p_va, p_te = [], [], []
        for si, mat in enumerate((scal_k, P_all[:, top_cols])):
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=11142 + 17 * si + k)
            p_tr.append(a); p_va.append(b); p_te.append(c)
        for si, (src, nc) in enumerate(svd_sources):
            a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=11342 + 13 * si + k)
            p_tr.append(a); p_va.append(b); p_te.append(c)

        xtr_t = torch.from_numpy(np.hstack(p_tr).astype(np.float32)).to(dev)
        xva_t = torch.from_numpy(np.hstack(p_va).astype(np.float32)).to(dev)
        xte_t = torch.from_numpy(np.hstack(p_te).astype(np.float32)).to(dev)

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)

        eq_k, lt_k, gt_k = eq_m[tr_idx], lt_m[tr_idx], gt_m[tr_idx]
        obs_any = eq_k | lt_k | gt_k
        y_k = np.where(eq_k, y_ev[tr_idx], np.where(lt_k, U_arr[tr_idx], L_arr[tr_idx])).astype(np.float32)
        kind_k = np.where(eq_k, 0, np.where(lt_k, 1, np.where(gt_k, 2, -1))).astype(np.int64)

        n_inner, epochs, bs = 5, 55, 128
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=11600 + k)
        va_bag, te_bag = np.zeros(len(va_idx)), np.zeros(n_te)
        va_m_bag, te_m_bag = np.zeros(len(va_idx)), np.zeros(n_te)

        for s in range(n_inner):
            in_tr = np.flatnonzero((sub != s) & obs_any)
            in_va_eq = np.flatnonzero((sub == s) & eq_k)
            y_iv = y_ev[tr_idx[in_va_eq]]

            in_tr_t = torch.from_numpy(in_tr).to(dev)
            in_va_t = torch.from_numpy(in_va_eq).to(dev)
            y_t = torch.from_numpy(y_k[in_tr]).to(dev)
            kd_t = torch.from_numpy(kind_k[in_tr]).to(dev)
            w_t = torch.from_numpy(cl_w[in_tr]).to(dev)
            mu0 = float(np.nanmedian(y_ev[tr_idx[in_tr][eq_k[in_tr]]]))

            torch.manual_seed(11742 + 100 * k + s)
            rng = np.random.default_rng(11742 + 100 * k + s)
            model = TabMModel(
                n_num_features=xtr_t.shape[1], cat_cardinalities=[], n_classes=2,
                backbone={"type": "MLP", "n_blocks": 3, "d_block": 384, "dropout": 0.28},
                bins=None, num_embeddings=None, arch_type="tabm", k=16, share_training_batches=True,
            ).to(dev)
            opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.2e-3, weight_decay=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

            best_mae = np.inf
            best_va, best_te = np.full(len(va_idx), mu0, dtype=np.float32), np.full(n_te, mu0, dtype=np.float32)
            best_va_m, best_te_m = best_va.copy(), best_te.copy()

            @torch.no_grad()
            def _eval(Xt):
                out = model(Xt, None)  # (N, K, 2)
                mu = out[:, :, 0] + mu0
                sig = F.softplus(out[:, :, 1]) * 0.45 + 0.12
                tmed = _trunc_normal_median(mu, sig, lo_b, hi_b).mean(dim=1)
                return tmed.cpu().numpy(), mu.mean(dim=1).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    out = model(xtr_t[in_tr_t[bi_t]], None)  # (B, K, 2)
                    mu = out[:, :, 0] + mu0
                    sig = F.softplus(out[:, :, 1]) * 0.45 + 0.12
                    yb = y_t[bi_t, None]
                    kb = kd_t[bi_t, None]
                    wb = w_t[bi_t, None]

                    # Exact Gaussian Tobit NLL across =, < L, > U!
                    nll_eq = 0.5 * ((yb - mu) / sig) ** 2 + torch.log(sig) + LOG_SQRT_2PI
                    nll_lt = -torch.special.log_ndtr((yb - mu) / sig)
                    nll_gt = -torch.special.log_ndtr((mu - yb) / sig)
                    nll = torch.where(kb == 0, nll_eq, torch.where(kb == 1, nll_lt, nll_gt))
                    loss = (nll * wb).sum() / (wb.sum() * mu.shape[1]).clamp(min=1e-4)
                    # Mild direct truncated-median L1 anchor on uncensored rows so calibration stays razor-sharp!
                    m_eq_b = kd_t[bi_t] == 0
                    if m_eq_b.any():
                        tmed_b = _trunc_normal_median(mu[m_eq_b], sig[m_eq_b], lo_b, hi_b)
                        loss = loss + 0.50 * (torch.abs(tmed_b - yb[m_eq_b]) * wb[m_eq_b]).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 12 and (ep % 3 == 0 or ep == epochs):
                    model.eval()
                    iv_p, _ = _eval(xtr_t[in_va_t])
                    mae = float(np.mean(np.abs(iv_p - y_iv)))
                    if mae < best_mae:
                        best_mae = mae
                        best_va, best_va_m = _eval(xva_t)
                        best_te, best_te_m = _eval(xte_t)

            va_bag += best_va / n_inner
            te_bag += best_te / n_inner
            va_m_bag += best_va_m / n_inner
            te_m_bag += best_te_m / n_inner
            del model; torch.cuda.empty_cache()

        oof_hlm[va_idx] = va_bag.astype(np.float32)
        te_hlm += te_bag / n_folds
        oof_mu[va_idx] = va_m_bag.astype(np.float32)
        te_mu += te_m_bag / n_folds
        print(f"  [Wave-G HLM Tobit-TruncMed] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    iw = data["test_iw"]
    hi = data["hi_iw_mask"]
    nov = data["novel_idx"]
    r_tw = _weighted_rae(y_ev, oof_hlm, iw)
    r_hi = _weighted_rae(y_ev[hi], oof_hlm[hi], None)
    r_a6 = _weighted_rae(y_ev, oof_hlm, None)
    r_nv = _weighted_rae(y_ev[nov], oof_hlm[nov], None)
    print(f"  wave_g_hlm_tobit_truncmed  | HLM TestIW={r_tw:.4f} | HiIW={r_hi:.4f} | All6509={r_a6:.4f} | Nov824={r_nv:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)
    np.savez_compressed(
        PREDS_WAVE_F_DIR / "wave_g_hlm_tobit_truncmed.npz",
        oof_hlm=oof_hlm.astype(np.float32), test_hlm=te_hlm.astype(np.float32),
        oof_mu=oof_mu.astype(np.float32), test_mu=te_mu.astype(np.float32),
    )


if __name__ == "__main__":
    main()
