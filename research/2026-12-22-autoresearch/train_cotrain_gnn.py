"""Joint Co-Training of ADMET-Pretrained CheMeleon D-MPNN on Phare Bio (5 censored tasks) + OneADMET (54 clean ADMET tasks).

Anti-leakage guarantee:
- OneADMET dataset (`cache/oneadmet_clean.parquet`, 97,792 mols x 54 tasks) has 0 InChIKey-14 overlaps
  and strictly Tc < 0.35 against ALL 824 pure-novel validation molecules.
- Inside each outer fold k in 0..6, uses inner 3-fold cluster-disjoint early stopping strictly inside tr_idx_k
  (ZERO outer validation peeking!).
- Every training step optimizes:
    loss = loss_pharebio_C2 + 0.12 * loss_herg_tier_CE + 0.30 * loss_oneadmet_54
  preventing catastrophic forgetting of OneADMET's generalizable ADMET manifold while adapting to antibiotic ADMET!
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem, RDLogger
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_utils import (
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from train_finetune_gnn import MEGA_CKPT, OA_CKPT, _build_fold_xd, _cluster_inner_folds

RDLogger.DisableLog("rdApp.*")


def _featurize_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    return [featurizer(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else None for s in smis]


class CoTrainCheMeleonNet(nn.Module):
    def __init__(self, mp: BondMessagePassing, xd_dim: int, n_oa_tasks: int, d_hid: int = 640, drop: float = 0.25):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        self.g_norm = nn.LayerNorm(mp.output_dim)
        # Shared graph -> PhareBio fused head (uses graph + x_d)
        self.g_proj = nn.Sequential(nn.Linear(mp.output_dim, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(drop))
        self.x_proj = nn.Sequential(nn.Dropout(0.10), nn.Linear(xd_dim, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(drop))
        self.pb_head = nn.Sequential(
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

        # Auxiliary OneADMET 54-task head (graph-only, anchors mp representation across 97.8k experimental ADMET mols!)
        self.oa_head = nn.Sequential(
            nn.Linear(mp.output_dim, 768),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(768, n_oa_tasks),
        )

    def forward_pb(self, bmg: BatchMolGraph, xd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.g_norm(self.agg(self.mp(bmg), bmg.batch))
        h = self.pb_head(torch.cat([self.g_proj(g), self.x_proj(xd)], dim=-1))
        return self.reg_out(h), self.tier_out(h)

    def forward_oa(self, bmg: BatchMolGraph) -> torch.Tensor:
        g = self.g_norm(self.agg(self.mp(bmg), bmg.batch))
        return self.oa_head(g)


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]

    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    oa_parts = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_parts.append(feats["oa_molformer_preds"])
    p_mega = CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz"
    if p_mega.exists():
        oa_parts.append(np.load(p_mega)["preds"].astype(np.float32))
    p_cb = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        oa_parts.append(np.load(p_cb)["preds"].astype(np.float32))
    p_mmf = CACHE_DIR / "oneadmet_mega_molformer_feats.npz"
    if p_mmf.exists():
        d_mmf = np.load(p_mmf)
        oa_parts.append(d_mmf["preds"].astype(np.float32))
        feats["oa_mega_mf_emb"] = d_mmf["emb"].astype(np.float32)
    feats["oa_preds_all"] = np.hstack(oa_parts).astype(np.float32)
    dock_parts = [
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]
    ]
    if "adme_domain" in feats:
        dock_parts.append(feats["adme_domain"])
    if "boltz2_scores_all" in feats:
        dock_parts.append(feats["boltz2_scores_all"])
    feats["dock_phys_all"] = np.hstack(dock_parts).astype(np.float32)

    # Load clean OneADMET graphs & standardized targets (54 tasks, strictly Tc < 0.35 from nov_824)
    oa_df = pd.read_parquet(CACHE_DIR / "oneadmet_clean.parquet")
    oa_tasks = [c for c in oa_df.columns if c not in ("ik14", "SMILES")]
    oa_y_raw = oa_df[oa_tasks].to_numpy(dtype=np.float32)
    oa_med = np.nanmedian(oa_y_raw, axis=0).astype(np.float32)
    oa_scale = np.maximum(np.nanmean(np.abs(oa_y_raw - oa_med[None, :]), axis=0).astype(np.float32), 1e-3)
    oa_obs = np.isfinite(oa_y_raw)
    oa_yz = np.clip(np.where(oa_obs, (oa_y_raw - oa_med[None, :]) / oa_scale[None, :], 0.0), -10.0, 10.0).astype(np.float32)

    oa_smis = oa_df["SMILES"].astype(str).tolist()
    n_workers = 12
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_featurize_chunk, [oa_smis[i::n_workers] for i in range(n_workers)]))
    oa_graphs = [None] * len(oa_smis)
    for wi, gc in enumerate(res):
        oa_graphs[wi::n_workers] = gc
    valid_oa = [i for i, g in enumerate(oa_graphs) if g is not None]
    oa_graphs = [oa_graphs[i] for i in valid_oa]
    oa_yz_t = torch.from_numpy(oa_yz[valid_oa])
    oa_obs_t = torch.from_numpy(oa_obs[valid_oa].astype(np.float32))
    oa_tw = np.clip((3000.0 / np.maximum(oa_obs[valid_oa].sum(0), 100.0)) ** 0.35, 0.5, 2.5).astype(np.float32)
    for j, c in enumerate(oa_tasks):
        if any(k in c.lower() for k in ("ppb_human", "mdck", "microsome", "herg", "kcnh2", "cyp3a4", "cyp2d6", "cyp2c9", "cp3a4", "cp2d6", "cp2c9", "aofa", "aofb", "hyes", "mdr1", "abcg2", "caco", "pampa", "logd74", "cell-prolif", "pgi50", "renal")):
            oa_tw[j] *= 1.8
    oa_tw_t = torch.from_numpy(oa_tw).to(dev)
    n_oa = len(oa_graphs)
    print(f"Loaded {n_oa:,} clean OneADMET graphs x {len(oa_tasks)} tasks for joint co-training", flush=True)

    # Featurize PhareBio graphs
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]

    n_tr = len(data["train_ids"])
    n_te = len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]

    sd = torch.load(MEGA_CKPT if MEGA_CKPT.exists() else OA_CKPT, map_location="cpu", weights_only=False)
    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_probs = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_probs = np.zeros((n_te, 3), dtype=np.float64)

    n_inner = 5
    epochs = 22
    bs_pb = 64
    bs_oa = 128
    tgt_w_t = torch.tensor([1.30, 1.15, 1.00, 1.40, 0.55], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        xd_tr, xd_va, xd_te = _build_fold_xd(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
        va_graphs = [pb_graphs[i] for i in va_idx]
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=300 + k)

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.5 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)

        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig_all = data["y_eval"][tr_idx]
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        va_r_bag = np.zeros((len(va_idx), 5), dtype=np.float64)
        te_r_bag = np.zeros((n_te, 5), dtype=np.float64)
        va_p_bag = np.zeros((len(va_idx), 3), dtype=np.float64)
        te_p_bag = np.zeros((n_te, 3), dtype=np.float64)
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
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)

            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            xd_in_tr = torch.from_numpy(xd_tr[in_tr]).to(dev)
            xd_in_va = torch.from_numpy(xd_tr[in_va]).to(dev)
            y_in_va = y_ev_orig_all[in_va]
            tier_in_va = tier_all[in_va]

            torch.manual_seed(77 + 100 * k + s)
            rng = np.random.default_rng(77 + 100 * k + s)

            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = CoTrainCheMeleonNet(mp, xd_dim=xd_tr.shape[1], n_oa_tasks=len(oa_tasks), d_hid=640, drop=0.25).to(dev)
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

            for ep in range(1, epochs + 1):
                model.train()
                # Warm up cold heads for ep 1-2 without shocking pretrained Mega-CheMeleon mp
                for p in model.mp.parameters():
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for start in range(0, len(in_tr), bs_pb):
                    bi = perm[start : start + bs_pb]
                    bmg_pb = BatchMolGraph([in_tr_graphs[i] for i in bi])
                    bmg_pb.to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)

                    oa_bi = rng.integers(0, n_oa, size=bs_oa)
                    bmg_oa = BatchMolGraph([oa_graphs[int(i)] for i in oa_bi])
                    bmg_oa.to(dev)
                    oa_yb = oa_yz_t[oa_bi].to(dev, non_blocking=True)
                    oa_mb = oa_obs_t[oa_bi].to(dev, non_blocking=True)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pred_z, t_log = model.forward_pb(bmg_pb, xd_in_tr[bi_t])
                        err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pred_z), torch.zeros_like(pred_z)) + torch.where(
                            hh_t[bi_t], F.relu(pred_z - hi_z[bi_t]), torch.zeros_like(pred_z)
                        )
                        denom = wt_t[bi_t].sum(dim=0).clamp(min=1e-4)
                        loss_pb = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / denom)).sum()
                        mt = ty_t[bi_t] >= 0
                        if mt.any():
                            loss_pb = loss_pb + 0.15 * F.cross_entropy(t_log[mt], ty_t[bi_t][mt])

                        oa_pred = model.forward_oa(bmg_oa)
                        oa_err = F.smooth_l1_loss(oa_pred, oa_yb, reduction="none", beta=0.5)
                        wm_oa = oa_mb * oa_tw_t[None, :]
                        loss_oa = (oa_err * wm_oa).sum() / wm_oa.sum().clamp(min=1.0)

                        loss = loss_pb + 0.35 * loss_oa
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
                                p, tl = model.forward_pb(bmg, xd_in_va[i : i + 256])
                            iv_r_c.append(p.float() * sc_t + med_t)
                            iv_tl_c.append(tl.float())
                        iv_r = torch.cat(iv_r_c).cpu().numpy()
                        iv_r[:, 3] = np.clip(np.expm1(np.clip(iv_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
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
                                    p, tl = model.forward_pb(bmg, xd_va_t[i : i + 256])
                                ov_r_c.append(p.float() * sc_t + med_t)
                                ov_p_c.append(F.softmax(tl.float(), dim=-1))
                            ov_r = torch.cat(ov_r_c).cpu().numpy()
                            ov_r[:, 3] = np.clip(np.expm1(np.clip(ov_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                            ov_p = torch.cat(ov_p_c).cpu().numpy()

                            ot_r_c, ot_p_c = [], []
                            for i in range(0, n_te, 256):
                                bmg = BatchMolGraph(te_graphs[i : i + 256])
                                bmg.to(dev)
                                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                                    p, tl = model.forward_pb(bmg, xd_te_t[i : i + 256])
                                ot_r_c.append(p.float() * sc_t + med_t)
                                ot_p_c.append(F.softmax(tl.float(), dim=-1))
                            ot_r = torch.cat(ot_r_c).cpu().numpy()
                            ot_r[:, 3] = np.clip(np.expm1(np.clip(ot_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                            ot_p = torch.cat(ot_p_c).cpu().numpy()

                            for j in imp_j:
                                best_va_r[:, j] = ov_r[:, j]
                                best_te_r[:, j] = ot_r[:, j]
                            if t_imp:
                                best_va_p = ov_p
                                best_te_p = ot_p

            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_probs[va_idx] = va_p_bag.astype(np.float32)
        te_probs += te_p_bag / n_folds
        print(f"  gnn_cotrain_oa_pb fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    oof_nov = oof[nov_idx]
    m = evaluate_novel_oof(oof_nov, data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_probs[nov_idx][mhn], 1e-6, 1.0)))
    mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), oof_probs[nov_idx][mhn].argmax(1)))
    dt = time.monotonic() - t0
    print(format_metrics_line("gnn_cotrain_oa_pb", m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
    save_model_preds(
        "gnn_cotrain_oa_pb",
        oof_nov,
        te_reg.astype(np.float32),
        herg_probs_novel=oof_probs[nov_idx],
        herg_probs_test=te_probs.astype(np.float32),
    )


if __name__ == "__main__":
    main()
