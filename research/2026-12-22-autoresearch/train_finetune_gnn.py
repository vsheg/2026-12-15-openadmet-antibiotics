"""End-to-end fine-tuned CheMeleon & OneADMET-Pretrained CheMeleon D-MPNN + upgraded x_d on 7-fold pure-novel Butina.

ZERO outer validation peeking: uses inner cluster-disjoint early stopping strictly inside tr_idx_k.
Trains 2 distinct end-to-end graph neural architectures:
  1. gnn_oa_chemeleon_aux   : initialized from ADMET-pretrained cache/oneadmet_chemeleon_mp.pt + upgraded x_d
  2. gnn_orig_chemeleon_aux : initialized from Mordred-pretrained chemeleon_mp.pt + upgraded x_d
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem, RDLogger
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import QuantileTransformer, RobustScaler

from eval_utils import (
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from src.config import MODELS_DIR

RDLogger.DisableLog("rdApp.*")
ORIG_CKPT = MODELS_DIR / "foundation" / ".chemprop" / "chemeleon_mp.pt"
OA_CKPT = CACHE_DIR / "oneadmet_chemeleon_mp.pt"
MEGA_CKPT = CACHE_DIR / "oneadmet_mega_chemeleon_mp.pt"


def _cluster_inner_folds(tr_idx: np.ndarray, cluster_ids: np.ndarray, n_sub: int = 3, seed: int = 42) -> np.ndarray:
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


class CheMeleonAuxNet(nn.Module):
    def __init__(self, mp: BondMessagePassing, xd_dim: int, d_hid: int = 640, drop: float = 0.25):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        self.g_norm = nn.LayerNorm(mp.output_dim)
        self.g_proj = nn.Sequential(nn.Linear(mp.output_dim, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(drop))
        self.x_proj = nn.Sequential(nn.Dropout(0.10), nn.Linear(xd_dim, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(drop))
        self.head = nn.Sequential(
            nn.Linear(1024, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_hid, d_hid // 2),
            nn.LayerNorm(d_hid // 2),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.reg_out = nn.Linear(d_hid // 2, 5)
        self.tier_out = nn.Linear(d_hid // 2, 3)

    def forward(self, bmg: BatchMolGraph, xd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.g_norm(self.agg(self.mp(bmg), bmg.batch))
        h = self.head(torch.cat([self.g_proj(g), self.x_proj(xd)], dim=-1))
        return self.reg_out(h), self.tier_out(h)


def _build_fold_xd(feats: dict, c6a_k: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray, seed: int):
    parts_tr, parts_va, parts_te = [], [], []
    # 1. QT tabular blocks
    for bname in ("rdkit_2d", "oa_preds_all", "dock_phys_all"):
        arr = feats[bname].astype(np.float64)
        med = np.nanmedian(arr[tr_idx], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        tr64 = np.where(np.isfinite(arr[tr_idx]), arr[tr_idx], med)
        va64 = np.where(np.isfinite(arr[va_idx]), arr[va_idx], med)
        te64 = np.where(np.isfinite(arr[te_idx]), arr[te_idx], med)
        keep = np.ptp(tr64, axis=0) > 1e-12
        qt = QuantileTransformer(n_quantiles=min(512, len(tr64)), output_distribution="normal", random_state=seed)
        parts_tr.append(np.clip(qt.fit_transform(tr64[:, keep]), -5.0, 5.0).astype(np.float32))
        parts_va.append(np.clip(qt.transform(va64[:, keep]), -5.0, 5.0).astype(np.float32))
        parts_te.append(np.clip(qt.transform(te64[:, keep]), -5.0, 5.0).astype(np.float32))

    # 2. C6a (strictly fold-k)
    qt_c = QuantileTransformer(n_quantiles=min(512, len(tr_idx)), output_distribution="normal", random_state=seed)
    parts_tr.append(np.clip(qt_c.fit_transform(c6a_k[tr_idx]), -5.0, 5.0).astype(np.float32))
    parts_va.append(np.clip(qt_c.transform(c6a_k[va_idx]), -5.0, 5.0).astype(np.float32))
    parts_te.append(np.clip(qt_c.transform(c6a_k[te_idx]), -5.0, 5.0).astype(np.float32))

    # 3. Fold-fit SVD on high-dim embeddings (u2_vac, u2_dock, moljepa, oa_fp_mlp, prolif_csr, boltz2)
    svd_items = [
        ("u2_vac_mean_boltz", 192, False),
        ("u2_dock_all15_cnn", 192, False),
        ("moljepa_top4", 192, False),
        ("oa_fp_mlp_emb", 128, False),
        ("prolif_res_csr", 128, False),
    ]
    for bk in sorted(feats):
        if bk.startswith("boltz2_emb_"):
            svd_items.append((bk, 48, True))
    if "oa_mega_mf_emb" in feats:
        svd_items.append(("oa_mega_mf_emb", 96, False))
    for bname, nc, do_std in svd_items:
        xsrc = feats[bname]
        if do_std:
            mu = xsrc[tr_idx].mean(axis=0, keepdims=True)
            sd = np.maximum(xsrc[tr_idx].std(axis=0, keepdims=True), 1e-4)
            xtr_in = np.clip((xsrc[tr_idx] - mu) / sd, -6.0, 6.0)
            xva_in = np.clip((xsrc[va_idx] - mu) / sd, -6.0, 6.0)
            xte_in = np.clip((xsrc[te_idx] - mu) / sd, -6.0, 6.0)
        else:
            xtr_in, xva_in, xte_in = xsrc[tr_idx], xsrc[va_idx], xsrc[te_idx]
        svd = TruncatedSVD(n_components=min(nc, xtr_in.shape[1] - 1), random_state=seed)
        tr_s = svd.fit_transform(xtr_in).astype(np.float32)
        va_s = svd.transform(xva_in).astype(np.float32)
        te_s = svd.transform(xte_in).astype(np.float32)
        sc = RobustScaler()
        parts_tr.append(np.clip(sc.fit_transform(tr_s), -8.0, 8.0).astype(np.float32))
        parts_va.append(np.clip(sc.transform(va_s), -8.0, 8.0).astype(np.float32))
        parts_te.append(np.clip(sc.transform(te_s), -8.0, 8.0).astype(np.float32))

    return np.hstack(parts_tr), np.hstack(parts_va), np.hstack(parts_te)


def run_gnn(name: str, ckpt_path, graphs: list, feats: dict, c6a_fold: np.ndarray, data: dict, epochs: int = 24, n_inner: int = 3) -> dict:
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_tr = len(data["train_ids"])
    n_te = len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_probs = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_probs = np.zeros((n_te, 3), dtype=np.float64)

    te_graphs = [graphs[i] for i in te_idx]

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        xd_tr, xd_va, xd_te = _build_fold_xd(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
        va_graphs = [graphs[i] for i in va_idx]

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=100 + k)
        lo_all = data["L"][tr_idx].copy()
        hi_all = data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy()
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig_all = data["y_eval"][tr_idx]
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        va_reg_bag = np.zeros((len(va_idx), 5), dtype=np.float64)
        te_reg_bag = np.zeros((n_te, 5), dtype=np.float64)
        va_prob_bag = np.zeros((len(va_idx), 3), dtype=np.float64)
        te_prob_bag = np.zeros((n_te, 3), dtype=np.float64)

        xd_va_t = torch.from_numpy(xd_va).to(dev)
        xd_te_t = torch.from_numpy(xd_te).to(dev)

        for s in range(n_inner):
            in_tr = np.flatnonzero(sub != s)
            in_va = np.flatnonzero(sub == s)

            med_np = np.zeros(5, dtype=np.float32)
            sc_np = np.zeros(5, dtype=np.float32)
            for j in range(5):
                yv = y_ev_all[in_tr, j]
                yv = yv[np.isfinite(yv)]
                med_np[j] = float(np.median(yv)) if len(yv) else 0.0
                sc_np[j] = max(float(np.mean(np.abs(yv - np.mean(yv)))), 1e-4) if len(yv) else 1.0
            med_t = torch.from_numpy(med_np).to(dev)
            sc_t = torch.from_numpy(sc_np).to(dev)

            lo_t = torch.from_numpy(lo_all[in_tr]).to(dev)
            hi_t = torch.from_numpy(hi_all[in_tr]).to(dev)
            wt_t = torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t = torch.isfinite(lo_t)
            hh_t = torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [graphs[tr_idx[i]] for i in in_va]
            xd_in_tr = torch.from_numpy(xd_tr[in_tr]).to(dev)
            xd_in_va = torch.from_numpy(xd_tr[in_va]).to(dev)
            y_in_va = y_ev_orig_all[in_va]
            tier_in_va = tier_all[in_va]

            torch.manual_seed(42 + 100 * k + s)
            np.random.seed(42 + 100 * k + s)

            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = CheMeleonAuxNet(mp, xd_dim=xd_tr.shape[1], d_hid=640, drop=0.25).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.mp.parameters(), "lr": 1.2e-4, "weight_decay": 1.5e-2},
                    {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 8e-4, "weight_decay": 1.5e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err = np.full(5, np.inf, dtype=np.float64)
            best_ce = np.inf
            best_va_r = np.zeros((len(va_idx), 5), dtype=np.float32)
            best_te_r = np.zeros((n_te, 5), dtype=np.float32)
            best_va_p = np.full((len(va_idx), 3), 1.0 / 3.0, dtype=np.float32)
            best_te_p = np.full((n_te, 3), 1.0 / 3.0, dtype=np.float32)

            rng = np.random.default_rng(42 + 100 * k + s)
            bs = 64
            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(in_tr))
                for start in range(0, len(in_tr), bs):
                    bi = perm[start : start + bs]
                    bmg = BatchMolGraph([in_tr_graphs[i] for i in bi])
                    bmg.to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pred_z, t_log = model(bmg, xd_in_tr[bi_t])
                        err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pred_z), torch.zeros_like(pred_z)) + torch.where(
                            hh_t[bi_t], F.relu(pred_z - hi_z[bi_t]), torch.zeros_like(pred_z)
                        )
                        obs = (wt_t[bi_t] > 0).sum(dim=0).clamp(min=1).float()
                        loss = ((wt_t[bi_t] * err).sum(dim=0) / obs).sum()
                        mt = ty_t[bi_t] >= 0
                        if mt.any():
                            loss = loss + 0.12 * F.cross_entropy(t_log[mt], ty_t[bi_t][mt])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    with torch.inference_mode():
                        iv_r_c, iv_tl_c = [], []
                        for i in range(0, len(in_va), 256):
                            bmg = BatchMolGraph(in_va_graphs[i : i + 256])
                            bmg.to(dev)
                            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                                p, tl = model(bmg, xd_in_va[i : i + 256])
                            iv_r_c.append(p.float() * sc_t + med_t)
                            iv_tl_c.append(tl.float())
                        iv_r = torch.cat(iv_r_c).cpu().numpy()
                        iv_r[:, 3] = np.expm1(np.clip(iv_r[:, 3], -1.0, 5.0))
                        iv_tl = torch.cat(iv_tl_c)

                        imp_j = []
                        for j in range(5):
                            mj = np.isfinite(y_in_va[:, j])
                            if mj.any():
                                ej = float(np.mean(np.abs(iv_r[mj, j] - y_in_va[mj, j])))
                                if ej < best_err[j]:
                                    best_err[j] = ej
                                    imp_j.append(j)
                        t_imp = False
                        mt = tier_in_va >= 0
                        if mt.any():
                            ce = float(F.cross_entropy(iv_tl[mt], torch.from_numpy(tier_in_va[mt]).to(dev)).item())
                            if ce < best_ce:
                                best_ce = ce
                                t_imp = True

                        if imp_j or t_imp:
                            ov_r_c, ov_p_c = [], []
                            for i in range(0, len(va_idx), 256):
                                bmg = BatchMolGraph(va_graphs[i : i + 256])
                                bmg.to(dev)
                                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                                    p, tl = model(bmg, xd_va_t[i : i + 256])
                                ov_r_c.append(p.float() * sc_t + med_t)
                                ov_p_c.append(F.softmax(tl.float(), dim=-1))
                            ov_r = torch.cat(ov_r_c).cpu().numpy()
                            ov_r[:, 3] = np.expm1(np.clip(ov_r[:, 3], -1.0, 5.0))
                            ov_p = torch.cat(ov_p_c).cpu().numpy()

                            ot_r_c, ot_p_c = [], []
                            for i in range(0, n_te, 256):
                                bmg = BatchMolGraph(te_graphs[i : i + 256])
                                bmg.to(dev)
                                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                                    p, tl = model(bmg, xd_te_t[i : i + 256])
                                ot_r_c.append(p.float() * sc_t + med_t)
                                ot_p_c.append(F.softmax(tl.float(), dim=-1))
                            ot_r = torch.cat(ot_r_c).cpu().numpy()
                            ot_r[:, 3] = np.expm1(np.clip(ot_r[:, 3], -1.0, 5.0))
                            ot_p = torch.cat(ot_p_c).cpu().numpy()

                            for j in imp_j:
                                best_va_r[:, j] = ov_r[:, j]
                                best_te_r[:, j] = ot_r[:, j]
                            if t_imp:
                                best_va_p = ov_p
                                best_te_p = ot_p

            va_reg_bag += best_va_r / n_inner
            te_reg_bag += best_te_r / n_inner
            va_prob_bag += best_va_p / n_inner
            te_prob_bag += best_te_p / n_inner
            del model
            torch.cuda.empty_cache()

        oof[va_idx] = va_reg_bag.astype(np.float32)
        te_reg += te_reg_bag / n_folds
        oof_probs[va_idx] = va_prob_bag.astype(np.float32)
        te_probs += te_prob_bag / n_folds
        print(f"    {name} fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    oof_nov = oof[nov_idx]
    m = evaluate_novel_oof(oof_nov, data)
    dt = time.monotonic() - t0
    print(format_metrics_line(name, m, sec=dt), flush=True)
    save_model_preds(
        name,
        oof_nov,
        te_reg.astype(np.float32),
        herg_probs_novel=oof_probs[nov_idx],
        herg_probs_test=te_probs.astype(np.float32),
    )
    return {"model": name, **m, "sec": round(dt, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="")
    args = ap.parse_args()

    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    oa_pred_parts = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_pred_parts.append(feats["oa_molformer_preds"])
    p_mega = CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz"
    if p_mega.exists():
        oa_pred_parts.append(np.load(p_mega)["preds"].astype(np.float32))
    feats["oa_preds_all"] = np.hstack(oa_pred_parts).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]
    ]).astype(np.float32)

    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
    print(f"Prepared {len(graphs):,} PhareBio molecular graphs for end-to-end GNN fine-tuning", flush=True)

    catalog = {
        "gnn_mega_chemeleon_aux": MEGA_CKPT,
        "gnn_oa_chemeleon_aux": OA_CKPT,
        "gnn_orig_chemeleon_aux": ORIG_CKPT,
    }
    wanted = [x.strip() for x in args.models.split(",") if x.strip()] if args.models else list(catalog.keys())
    rows = [run_gnn(nm, catalog[nm], graphs, feats, c6a_fold, data) for nm in wanted]
    df = pd.DataFrame(rows).sort_values("MA_RAE")
    print("\n=== Fine-Tuned GNN Suite Summary (Official MA-RAE ↓) ===")
    print(df[["model", "MA_RAE", "MA_RAE_boot_se", "HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_Inhibition", "hERG_MCC"]].round(4).to_string(index=False))
    df.to_csv(EXP_DIR / "metrics_finetune_gnn.csv", index=False)


if __name__ == "__main__":
    main()
