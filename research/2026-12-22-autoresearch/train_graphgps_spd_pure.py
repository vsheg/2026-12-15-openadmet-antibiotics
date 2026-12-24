"""Pure 2D PyG GraphGPS + Graphormer Shortest-Path Atom Transformer (`graphgps_2d_spd_pure`).

Upgrades our #1 hERG GNN (`GraphGPSBackbone`, pretrained on spotless 506k Mega-OneADMET -> 78k Ext-ADME/HEK293/MMP)
with:
1. ZERO OneADMET/tabular/3D-docking shortcuts -> pure 2D molecular graph representation (macrocycle-safe + low residual r!).
2. **2-Layer Graphormer 2D Shortest-Path Distance Biased Atom Transformer (`DistBiasedAtomLayer`)** stacked directly on
   `GraphGPSBackbone.encode_nodes(batch)` so global atom attention explicitly knows exact topological bond distances (0..16)!
3. AttentiveFP GRU super-node readout + 5 endpoint-specific cross-attention queries over all heavy atoms.
4. Inside-fold decorrelation: stochastic atom dropout (`p=0.12`), heterogeneous 4-bag cluster-disjoint inner folds
   (`log1p` + bounded linear `[0, 99]` RPTEC), fixed `MDCK < 0` upper bound `-0.50`, and monotonic ordinal `hERG_Tier`!
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import log_loss, matthews_corrcoef
from torch_geometric.data import Batch

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from pretrain_graphgps_ext import GraphGPSBackbone, featurize_smiles_parallel
from train_atom_attn_cofold_net import AttentiveSuperNodeReadout
from train_chemprop_atom_xfmr import DistBiasedAtomLayer, PMAReadout, _build_spd_matrices, _collate_spd
from train_e2e_mol_cofold_net import _ord_to_probs
from train_finetune_gnn import _cluster_inner_folds


class GraphGPSPure2DSPDTransformer(nn.Module):
    def __init__(self, bb: GraphGPSBackbone, d_model: int = 256, nhead: int = 8, drop: float = 0.25, node_drop: float = 0.12, readout: str = "pma"):
        super().__init__()
        self.bb = bb
        self.node_drop = node_drop
        self.spd_layers = nn.ModuleList([DistBiasedAtomLayer(d_model=d_model, nhead=nhead, drop=drop) for _ in range(2)])
        self.super_readout = PMAReadout(d_model, nhead=nhead, drop=drop) if readout == "pma" else AttentiveSuperNodeReadout(d_model, n_steps=2, drop=drop)

        self.task_queries = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=nhead, dropout=drop, batch_first=True)
        self.q_norm = nn.LayerNorm(d_model)
        self.q_ffn = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model)
        )

        self.task_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 1))
            for _ in range(5)
        ])
        self.herg_ord_head = nn.Sequential(
            nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 2)
        )
        self.herg_cls_head = nn.Sequential(
            nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 3)
        )

    def forward(self, batch: Batch, spd_batch: torch.Tensor):
        atoms, atom_mask = self.bb.encode_nodes(batch)
        if self.training and self.node_drop > 0.0:
            keep = torch.rand(atom_mask.shape, device=atoms.device) >= self.node_drop
            eff_mask = atom_mask & keep
            empty = ~eff_mask.any(dim=1)
            if empty.any():
                eff_mask[empty] = atom_mask[empty]
        else:
            eff_mask = atom_mask

        for layer in self.spd_layers:
            atoms = layer(atoms, spd_batch, eff_mask)
        super_tok = self.super_readout(atoms, eff_mask)

        B = atoms.shape[0]
        kv = torch.cat([atoms, super_tok.unsqueeze(1)], dim=1)
        pad_mask = torch.cat([~eff_mask, torch.zeros((B, 1), dtype=torch.bool, device=atoms.device)], dim=1)
        q = self.task_queries.expand(B, -1, -1)
        a1, _ = self.cross_attn(self.q_norm(q), kv, kv, key_padding_mask=pad_mask, need_weights=False)
        q = q + a1
        q = q + self.q_ffn(q)

        reg_out = torch.cat([self.task_heads[j](torch.cat([q[:, j], super_tok], dim=-1)) for j in range(5)], dim=-1)
        h_herg = torch.cat([q[:, 4], super_tok], dim=-1)
        return reg_out, self.herg_ord_head(h_herg), self.herg_cls_head(h_herg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", choices=("pma", "gru"), default="pma")
    args = ap.parse_args()
    model_name = f"graphgps_2d_spd_{args.readout}"

    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_canonical_data()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()

    pb_graphs = featurize_smiles_parallel(all_smis, nw=16)
    pb_spds = _build_spd_matrices(all_smis)
    print(f"Pure 2D GraphGPS + Graphormer SPD Atom Transformer: {len(pb_graphs):,} mols ready ({time.monotonic()-t0:.1f}s)", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]
    te_spds = [pb_spds[i] for i in te_idx]

    gps_ckpt = CACHE_DIR / "ext_adme_graphgps.pt"
    bb_sd = torch.load(gps_ckpt, map_location="cpu", weights_only=True)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 24, 64
    tgt_w_t = torch.tensor([1.45, 1.25, 1.00, 1.50, 0.95], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]
        va_spds = [pb_spds[i] for i in va_idx]

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_base, hi_base = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        hi_base[data["lt_mask"][tr_idx, 1], 1] = -0.50

        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_orig = data["y_eval"][tr_idx].copy()
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=9400 + k)
        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            use_lin_rptec = s >= 2
            lo_all, hi_all = lo_base.copy(), hi_base.copy()
            y_ev_all = y_ev_orig.copy()
            for arr in (lo_all, hi_all, y_ev_all):
                fin = np.isfinite(arr[:, 3])
                arr[fin, 3] = np.clip(arr[fin, 3], 0.0, 99.0) if use_lin_rptec else np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))

            in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            lo_r_lin = torch.where(hl_t[:, 3], lo_t[:, 3], torch.zeros_like(lo_t[:, 3]))
            hi_r_lin = torch.where(hh_t[:, 3], hi_t[:, 3], torch.zeros_like(hi_t[:, 3]))
            sc_r_lin = float(sc_np[3])
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_tr_spds = [pb_spds[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_va_spds = [pb_spds[tr_idx[i]] for i in in_va]
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(9542 + 100 * k + s)
            rng = np.random.default_rng(9542 + 100 * k + s)
            bb = GraphGPSBackbone(d_model=256, n_layers=6, heads=4, drop=0.12)
            bb.load_state_dict(bb_sd)
            model = GraphGPSPure2DSPDTransformer(bb, d_model=256, nhead=8, drop=0.22 if s < 2 else 0.28, node_drop=0.12, readout=args.readout).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.bb.parameters(), "lr": 1.5e-4, "weight_decay": 1.5e-2},
                    {"params": [p for n_, p in model.named_parameters() if not n_.startswith("bb.")], "lr": 7.0e-4, "weight_decay": 1.5e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err = np.full(5, np.inf)
            best_ce = np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_batch(graphs_list, spds_list):
                rc, pc = [], []
                for st in range(0, len(graphs_list), 256):
                    bg = Batch.from_data_list(graphs_list[st : st + 256]).to(dev)
                    spdb = _collate_spd(spds_list[st : st + 256], dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bg, spdb)
                    pf = pz.float()
                    out_r = pf * sc_t + med_t
                    if use_lin_rptec:
                        out_r[:, 3] = 99.0 * torch.sigmoid(pf[:, 3] - 2.0)
                    else:
                        out_r[:, 3] = torch.clamp(torch.expm1(torch.clamp(out_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                    rc.append(out_r)
                    pc.append(_ord_to_probs(ol.float(), cl.float()))
                return torch.cat(rc).cpu().numpy(), torch.cat(pc).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                for p in model.bb.parameters():
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bg = Batch.from_data_list([in_tr_graphs[i] for i in bi]).to(dev)
                    spdb = _collate_spd([in_tr_spds[i] for i in bi], dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bg, spdb)
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    if use_lin_rptec:
                        p_r = 99.0 * torch.sigmoid(pz_f[:, 3] - 2.0)
                        viol = torch.where(hl_t[bi_t, 3], F.relu(lo_r_lin[bi_t] - p_r), torch.zeros_like(p_r)) + torch.where(
                            hh_t[bi_t, 3], F.relu(p_r - hi_r_lin[bi_t]), torch.zeros_like(p_r)
                        )
                        err_r = F.smooth_l1_loss(viol, torch.zeros_like(viol), reduction="none", beta=2.0) / sc_r_lin
                        err = torch.cat([err[:, :3], err_r.unsqueeze(1), err[:, 4:5]], dim=1)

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
                    iv_r, iv_p = _eval_batch(in_va_graphs, in_va_spds)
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
                        ov_r, ov_p = _eval_batch(va_graphs, va_spds)
                        ot_r, ot_p = _eval_batch(te_graphs, te_spds)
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
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  {model_name} fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(oof_pr[nov_idx][mhn])))
    print(format_metrics_line(model_name, m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    save_model_preds(
        model_name, oof[nov_idx], te_reg.astype(np.float32),
        herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32),
    )


if __name__ == "__main__":
    main()
