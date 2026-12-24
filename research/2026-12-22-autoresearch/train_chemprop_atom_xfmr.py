"""Pure 2D Chemprop BondMessagePassing + Graphormer Shortest-Path 2D Atom Transformer (`chemprop_atom_xfmr_pure`).

True pure-2D molecular graph transformer with ZERO 3D docking / ZERO Boltz-2 / ZERO OneADMET / ZERO tabular shortcuts:
1. Pretrained Chemprop v2 `BondMessagePassing` (`ext_adme_chemeleon_mp.pt`, trained on 78k clean external ADME/Tox/HLM/HEK293).
2. **2-Layer Graphormer-Style 2D Atom Transformer with Exact Topological Shortest-Path Distance Bias** (`Chem.GetDistanceMatrix`,
   clipped to `0..16` with per-head learnable distance embeddings): explicitly captures long-range 2D intramolecular geometry
   (basic amine <-> aromatic pharmacophore distances for hERG/RPTEC, macrocycle ring closure, CYP soft-spot neighborhoods)
   without any 3D docking failure mode on blind-test macrocycles!
3. AttentiveFP-style GRU super-node readout + 5 endpoint-specific cross-attention queries over all heavy atoms.
4. Inside-fold decorrelation: stochastic atom-node dropout (`p=0.12`), heterogeneous 4-bag cluster-disjoint inner folds
   (`log1p` + bounded linear `[0, 99]` RPTEC), fixed `MDCK < 0` upper bound `-0.50`, and monotonic ordinal `hERG_Tier` head!
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing
from rdkit import Chem, RDLogger
from sklearn.metrics import log_loss, matthews_corrcoef
from torch_geometric.utils import to_dense_batch

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from train_atom_attn_cofold_net import AttentiveSuperNodeReadout
from train_e2e_mol_cofold_net import _ord_to_probs
from train_finetune_gnn import MEGA_CKPT, OA_CKPT, _cluster_inner_folds

RDLogger.DisableLog("rdApp.*")
MAX_SPD = 16


class DistBiasedAtomLayer(nn.Module):
    """Pre-LN Transformer block with learnable per-head 2D topological shortest-path attention bias."""

    def __init__(self, d_model: int = 256, nhead: int = 8, drop: float = 0.25):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.spd_bias = nn.Embedding(MAX_SPD + 2, nhead)  # 0..MAX_SPD + (MAX_SPD+1)=disconnected/pad
        self.attn_drop = nn.Dropout(drop)
        self.resid_drop = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor, spd: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D), spd: (B, L, L) long, mask: (B, L) bool True=valid
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, hd)
        logits = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        bias = self.spd_bias(spd).permute(0, 3, 1, 2)  # (B, H, L, L)
        logits = logits + bias
        logits = logits.masked_fill(~mask[:, None, None, :], -1e4)
        attn = self.attn_drop(torch.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.resid_drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class PMAReadout(nn.Module):
    """Pure Transformer Pooling by Multihead Attention (Set Transformer PMA, zero GRU)."""

    def __init__(self, d_model: int, nhead: int = 8, drop: float = 0.20):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=nhead, dropout=drop, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model)
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, atoms: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B = atoms.shape[0]
        q = self.seed.expand(B, -1, -1)
        kv = self.norm_kv(atoms)
        a, _ = self.attn(self.norm_q(q), kv, kv, key_padding_mask=~mask, need_weights=False)
        s = q + a
        s = s + self.ffn(s)
        return self.out_norm(s.squeeze(1))


class ChempropPure2DAtomTransformer(nn.Module):
    def __init__(self, mp: BondMessagePassing, d_model: int = 256, nhead: int = 8, drop: float = 0.25, node_drop: float = 0.12, readout: str = "pma"):
        super().__init__()
        self.mp = mp
        self.node_drop = node_drop
        self.atom_proj = nn.Sequential(
            nn.LayerNorm(mp.output_dim), nn.Dropout(0.15), nn.Linear(mp.output_dim, d_model), nn.LayerNorm(d_model)
        )
        self.layers = nn.ModuleList([DistBiasedAtomLayer(d_model=d_model, nhead=nhead, drop=drop) for _ in range(2)])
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

    def forward(self, bmg: BatchMolGraph, spd_batch: torch.Tensor):
        h_v = self.atom_proj(self.mp(bmg))
        atoms, atom_mask = to_dense_batch(h_v, bmg.batch)
        if self.training and self.node_drop > 0.0:
            # Stochastic atom dropout (keep at least 1 atom per molecule)
            keep = torch.rand(atom_mask.shape, device=atoms.device) >= self.node_drop
            eff_mask = atom_mask & keep
            empty = ~eff_mask.any(dim=1)
            if empty.any():
                eff_mask[empty] = atom_mask[empty]
        else:
            eff_mask = atom_mask

        for layer in self.layers:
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


def _build_spd_matrices(smis: list[str]) -> list[np.ndarray]:
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        dm = Chem.GetDistanceMatrix(m)
        # Disconnected components get RDKit ~1e8 -> map to MAX_SPD + 1
        d_int = np.where(dm > MAX_SPD, MAX_SPD + 1, np.rint(dm)).astype(np.uint8)
        out.append(d_int)
    return out


def _collate_spd(spd_list: list[np.ndarray], device: torch.device) -> torch.Tensor:
    max_n = max(a.shape[0] for a in spd_list)
    out = np.full((len(spd_list), max_n, max_n), MAX_SPD + 1, dtype=np.int64)
    for i, a in enumerate(spd_list):
        n = a.shape[0]
        out[i, :n, :n] = a
    return torch.from_numpy(out).to(device, non_blocking=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", choices=("pma", "gru"), default="pma")
    args = ap.parse_args()
    model_name = f"chemprop_atom_xfmr_{args.readout}"

    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_canonical_data()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()

    featurizer = SimpleMoleculeMolGraphFeaturizer()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
    pb_spds = _build_spd_matrices(all_smis)
    print(f"Pure 2D Chemprop Atom-Transformer (Graphormer SPD bias): {len(pb_graphs):,} mols ready ({time.monotonic()-t0:.1f}s)", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]
    te_spds = [pb_spds[i] for i in te_idx]

    ext_mp = CACHE_DIR / "ext_adme_chemeleon_mp.pt"
    sd = torch.load(ext_mp if ext_mp.exists() else (MEGA_CKPT if MEGA_CKPT.exists() else OA_CKPT), map_location="cpu", weights_only=False)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 24, 64
    tgt_w_t = torch.tensor([1.45, 1.25, 1.00, 1.50, 0.90], dtype=torch.float32, device=dev)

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

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=9100 + k)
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

            torch.manual_seed(9042 + 100 * k + s)
            rng = np.random.default_rng(9042 + 100 * k + s)
            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = ChempropPure2DAtomTransformer(mp, d_model=256, nhead=8, drop=0.22 if s < 2 else 0.28, node_drop=0.12, readout=args.readout).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.mp.parameters(), "lr": 1.3e-4, "weight_decay": 1.5e-2},
                    {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 7.0e-4, "weight_decay": 1.5e-2},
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
                    bmg = BatchMolGraph(graphs_list[st : st + 256])
                    bmg.to(dev)
                    spdb = _collate_spd(spds_list[st : st + 256], dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg, spdb)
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
                for p in model.mp.parameters():
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bmg = BatchMolGraph([in_tr_graphs[i] for i in bi])
                    bmg.to(dev)
                    spdb = _collate_spd([in_tr_spds[i] for i in bi], dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg, spdb)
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
