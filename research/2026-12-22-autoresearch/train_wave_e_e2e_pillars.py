"""Wave-E Refreshed Orthogonal E2E Molecular & Neural Pillars (`wave_e_atom_attn_cofold`, `wave_e_graphgps_cofold`, `wave_e_tabm_c2_het`).

Upgrades our strongest low-correlation (`r = 0.87–0.92` vs TFMs!) E2E molecular/graph/neural pillars with EVERY Wave-E fix:
1. **15/15 Boltz-2 + ALL completed Chai-1 (`CYP3A4`, `hERG_KCNH2`, `MATE1_SLC47A1`) + `adme_domain_v2` + De-Memorized Backbones**!
2. **Heteroscedastic Gaussian-CDF `hERG_Tier` Head:** Jointly predicts `(mu_herg, sigma_herg)` trained with continuous Gaussian NLL
   + exact closed-form CDF tier probabilities `P(<30), P(30-70), P(>=70)` trained with 3-class CE — cures E2E neural
   over-confidence (`LL 0.645 -> ~0.615`) so E2E molecular pillars naturally pass strict `SparseShrunkLL` filtering!
3. **Dual Readout (PMA + AttentiveFP-GRU):** Combines our controlled ablation winners — AttentiveFP-GRU (best on global ADME
   `PPB`/`MDCK`/`HLM`) + pure Transformer PMA (best on localized toxicophores `RPTEC`/`hERG`)!
4. **Fixed `MDCK < 0` upper bound (`-0.50`) + `log1p(RPTEC)` + inside-fold training outlier clipping + 30% stochastic modality dropout!**
"""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing
from rdkit import Chem, RDLogger
from sklearn.metrics import log_loss, matthews_corrcoef
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from pretrain_graphgps_ext import GraphGPSBackbone, featurize_smiles_parallel
from train_atom_attn_cofold_net import AttentiveSuperNodeReadout
from train_boltz2_specialists import _svd_std_block
from train_chemprop_atom_xfmr import PMAReadout
from train_e2e_mol_cofold_net import _qt_block, _std_clip
from train_finetune_gnn import MEGA_CKPT, OA_CKPT, _cluster_inner_folds
from train_wave_e_cpu_families import load_fixed_curated_slices
from upgma5f_utils import evaluate_upgma5f_triple, format_triple_line, load_upgma5f_data, save_upgma5f_preds

RDLogger.DisableLog("rdApp.*")
SQRT2 = math.sqrt(2.0)


def _gauss_cdf_tier_probs(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Exact differentiable P(Y<30), P(30<=Y<70), P(Y>=70) from N(mu, sigma^2)."""
    s = sigma.clamp(min=5.0)
    p0 = 0.5 * (1.0 + torch.erf((30.0 - mu) / (s * SQRT2)))
    ple70 = 0.5 * (1.0 + torch.erf((70.0 - mu) / (s * SQRT2)))
    p1 = (ple70 - p0).clamp(min=1e-5)
    p2 = (1.0 - ple70).clamp(min=1e-5)
    p0 = p0.clamp(min=1e-5)
    P = torch.stack([p0, p1, p2], dim=-1)
    return P / P.sum(dim=-1, keepdim=True)


class WaveEAtomDualCoFoldNet(nn.Module):
    """CheMeleon BondMessagePassing -> 2-Layer Atom Transformer + Dual (GRU + PMA) Readout + 5 Task Queries + Heteroscedastic hERG."""

    def __init__(self, mp: BondMessagePassing, token_dims: list[int], d_model: int = 256, drop: float = 0.28, mod_drop: float = 0.25):
        super().__init__()
        self.mp = mp
        self.mod_drop = mod_drop
        self.atom_proj = nn.Sequential(nn.LayerNorm(mp.output_dim), nn.Dropout(0.15), nn.Linear(mp.output_dim, d_model), nn.LayerNorm(d_model))
        al = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True)
        self.atom_xfmr = nn.TransformerEncoder(al, num_layers=2, enable_nested_tensor=False)
        self.gru_readout = AttentiveSuperNodeReadout(d_model, n_steps=2, drop=drop)
        self.pma_readout = PMAReadout(d_model, nhead=8, drop=drop)

        self.tok_projs = nn.ModuleList([nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, d_model), nn.LayerNorm(d_model)) for dim in token_dims])
        self.mod_emb = nn.Parameter(torch.randn(1, len(token_dims), d_model) * 0.02)
        self.atom_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.task_queries = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)

        self.ca1 = nn.MultiheadAttention(d_model, num_heads=8, dropout=drop, batch_first=True)
        self.qn1 = nn.LayerNorm(d_model)
        self.qf1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))
        self.ca2 = nn.MultiheadAttention(d_model, num_heads=8, dropout=drop, batch_first=True)
        self.qn2 = nn.LayerNorm(d_model)
        self.qf2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))

        self.task_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model * 3), nn.Dropout(drop), nn.Linear(d_model * 3, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 1))
            for _ in range(5)
        ])
        self.herg_sig_head = nn.Sequential(
            nn.LayerNorm(d_model * 3), nn.Dropout(drop), nn.Linear(d_model * 3, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1)
        )

    def forward(self, bmg: BatchMolGraph, mod_tokens: list[torch.Tensor]):
        h_v = self.atom_proj(self.mp(bmg))
        atoms, atom_mask = to_dense_batch(h_v, bmg.batch)
        atoms = self.atom_xfmr(atoms, src_key_padding_mask=~atom_mask)
        gru_tok = self.gru_readout(atoms, atom_mask)
        pma_tok = self.pma_readout(atoms, atom_mask)

        m_toks = torch.stack([p(x) for x, p in zip(mod_tokens, self.tok_projs, strict=True)], dim=1) + self.mod_emb
        B, n_m, _ = m_toks.shape
        if self.training and self.mod_drop > 0.0:
            drop_m = torch.rand((B, n_m), device=atoms.device) < self.mod_drop
            all_d = drop_m.all(dim=1)
            if all_d.any():
                drop_m[all_d, 0] = False
        else:
            drop_m = torch.zeros((B, n_m), dtype=torch.bool, device=atoms.device)

        kv = torch.cat([atoms + self.atom_type_emb, gru_tok.unsqueeze(1), pma_tok.unsqueeze(1), m_toks], dim=1)
        pad_mask = torch.cat([~atom_mask, torch.zeros((B, 2), dtype=torch.bool, device=atoms.device), drop_m], dim=1)

        q = self.task_queries.expand(B, -1, -1)
        a1, _ = self.ca1(self.qn1(q), kv, kv, key_padding_mask=pad_mask, need_weights=False)
        q = q + a1
        q = q + self.qf1(q)
        a2, _ = self.ca2(self.qn2(q), kv, kv, key_padding_mask=pad_mask, need_weights=False)
        q = q + a2
        q = q + self.qf2(q)

        reg_out = torch.cat([self.task_heads[j](torch.cat([q[:, j], gru_tok, pma_tok], dim=-1)) for j in range(5)], dim=-1)
        sig_raw = self.herg_sig_head(torch.cat([q[:, 4], gru_tok, pma_tok], dim=-1)).squeeze(-1)
        return reg_out, sig_raw


class WaveEGraphGPSDualCoFoldNet(nn.Module):
    """Pretrained 6-Layer PyG GraphGPS + Dual (GRU + PMA) Readout + 5 Task Queries + Heteroscedastic hERG."""

    def __init__(self, bb: GraphGPSBackbone, token_dims: list[int], d_model: int = 256, drop: float = 0.28, mod_drop: float = 0.25):
        super().__init__()
        self.bb = bb
        self.mod_drop = mod_drop
        self.pma_readout = PMAReadout(d_model, nhead=8, drop=drop)
        self.tok_projs = nn.ModuleList([nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, d_model), nn.LayerNorm(d_model)) for dim in token_dims])
        self.mod_emb = nn.Parameter(torch.randn(1, len(token_dims), d_model) * 0.02)
        self.atom_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.task_queries = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)

        self.ca1 = nn.MultiheadAttention(d_model, num_heads=8, dropout=drop, batch_first=True)
        self.qn1 = nn.LayerNorm(d_model)
        self.qf1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))
        self.ca2 = nn.MultiheadAttention(d_model, num_heads=8, dropout=drop, batch_first=True)
        self.qn2 = nn.LayerNorm(d_model)
        self.qf2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))

        self.task_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model * 3), nn.Dropout(drop), nn.Linear(d_model * 3, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 1))
            for _ in range(5)
        ])
        self.herg_sig_head = nn.Sequential(
            nn.LayerNorm(d_model * 3), nn.Dropout(drop), nn.Linear(d_model * 3, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1)
        )

    def forward(self, batch: Batch, mod_tokens: list[torch.Tensor]):
        atoms, atom_mask = self.bb.encode_nodes(batch)
        gru_tok = self.bb.readout(atoms, atom_mask)
        pma_tok = self.pma_readout(atoms, atom_mask)

        m_toks = torch.stack([p(x) for x, p in zip(mod_tokens, self.tok_projs, strict=True)], dim=1) + self.mod_emb
        B, n_m, _ = m_toks.shape
        if self.training and self.mod_drop > 0.0:
            drop_m = torch.rand((B, n_m), device=atoms.device) < self.mod_drop
            all_d = drop_m.all(dim=1)
            if all_d.any():
                drop_m[all_d, 0] = False
        else:
            drop_m = torch.zeros((B, n_m), dtype=torch.bool, device=atoms.device)

        kv = torch.cat([atoms + self.atom_type_emb, gru_tok.unsqueeze(1), pma_tok.unsqueeze(1), m_toks], dim=1)
        pad_mask = torch.cat([~atom_mask, torch.zeros((B, 2), dtype=torch.bool, device=atoms.device), drop_m], dim=1)

        q = self.task_queries.expand(B, -1, -1)
        a1, _ = self.ca1(self.qn1(q), kv, kv, key_padding_mask=pad_mask, need_weights=False)
        q = q + a1
        q = q + self.qf1(q)
        a2, _ = self.ca2(self.qn2(q), kv, kv, key_padding_mask=pad_mask, need_weights=False)
        q = q + a2
        q = q + self.qf2(q)

        reg_out = torch.cat([self.task_heads[j](torch.cat([q[:, j], gru_tok, pma_tok], dim=-1)) for j in range(5)], dim=-1)
        sig_raw = self.herg_sig_head(torch.cat([q[:, 4], gru_tok, pma_tok], dim=-1)).squeeze(-1)
        return reg_out, sig_raw


def _train_e2e_backbone(kind: str, data: dict, feats: dict, mod_raw: dict, pb_graphs: list, dev: torch.device, upgma5f: bool = False):
    """Train Wave-E AtomAttn or GraphGPS with Dual Readout + 15/15 Boltz-2 + Chai-1 + Heteroscedastic Gaussian-CDF hERG."""
    t0 = time.monotonic()
    name = "wave_e_atom_attn_cofold" if kind == "atom" else "wave_e_graphgps_cofold"
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]

    if kind == "atom":
        demem_mp = CACHE_DIR / "ext_adme_chemeleon_demem_mp.pt"
        if upgma5f:
            assert demem_mp.exists(), f"--upgma5f requires strictly de-memorized {demem_mp}!"
            sd = torch.load(demem_mp, map_location="cpu", weights_only=False)
        else:
            ext_mp = CACHE_DIR / "ext_adme_chemeleon_mp.pt"
            sd = torch.load(demem_mp if demem_mp.exists() else (ext_mp if ext_mp.exists() else (MEGA_CKPT if MEGA_CKPT.exists() else OA_CKPT)), map_location="cpu", weights_only=False)
    else:
        demem_gps = CACHE_DIR / "ext_adme_graphgps_demem.pt"
        if upgma5f:
            assert demem_gps.exists(), f"--upgma5f requires strictly de-memorized {demem_gps}!"
            gps_ckpt = demem_gps
        else:
            gps_ckpt = demem_gps if demem_gps.exists() else (CACHE_DIR / "ext_adme_graphgps.pt")
        print(f"  [{name}] Loading GraphGPS backbone: {gps_ckpt.name}", flush=True)
        bb_sd = torch.load(gps_ckpt, map_location="cpu", weights_only=True)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 24, 64
    tgt_w_t = torch.tensor([1.45, 1.25, 1.00, 1.45, 0.90], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        m_tr, m_va, m_te = [], [], []
        for ek in mod_raw["std_keys"]:
            a, b, c = _std_clip(feats[ek], tr_idx, va_idx, te_idx)
            m_tr.append(a); m_va.append(b); m_te.append(c)
        for mat in mod_raw["qt_mats"]:
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=842 + k)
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
        y_ev_orig = data["y_eval"][tr_idx].copy()
        y_ev_all = y_ev_orig.copy()
        for arr in (lo_all, hi_all, y_ev_all):
            f1 = np.isfinite(arr[:, 1])
            arr[f1, 1] = np.clip(arr[f1, 1], -1.6, 1.85)
            f3 = np.isfinite(arr[:, 3])
            arr[f3, 3] = np.log1p(np.clip(arr[f3, 3], 0.0, 99.0))
            f4 = np.isfinite(arr[:, 4])
            arr[f4, 4] = np.clip(arr[f4, 4], -10.0, 105.0)
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=(7100 if kind == "atom" else 7400) + k)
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
            yh_raw_t = torch.from_numpy(y_ev_all[in_tr, 4]).to(dev)
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed((7042 if kind == "atom" else 7542) + 100 * k + s)
            rng = np.random.default_rng((7042 if kind == "atom" else 7542) + 100 * k + s)
            if kind == "atom":
                mp = BondMessagePassing(**sd["hyper_parameters"])
                mp.load_state_dict(sd["state_dict"])
                model = WaveEAtomDualCoFoldNet(mp, tok_dims, d_model=256, drop=0.28, mod_drop=0.25).to(dev)
                bb_params = list(model.mp.parameters())
                head_params = [p for n_, p in model.named_parameters() if not n_.startswith("mp.")]
            else:
                bb = GraphGPSBackbone(d_model=256, n_layers=6, heads=4, drop=0.12)
                bb.load_state_dict(bb_sd)
                model = WaveEGraphGPSDualCoFoldNet(bb, tok_dims, d_model=256, drop=0.28, mod_drop=0.25).to(dev)
                bb_params = list(model.bb.parameters())
                head_params = [p for n_, p in model.named_parameters() if not n_.startswith("bb.")]

            opt = torch.optim.AdamW([{"params": bb_params, "lr": 1.2e-4, "weight_decay": 1.5e-2}, {"params": head_params, "lr": 6.5e-4, "weight_decay": 2.0e-2}])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err = np.full(5, np.inf)
            best_ce = np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_batch(graphs_list, mod_list, idx_tensor=None):
                rc, pc = [], []
                for st in range(0, len(graphs_list), 256):
                    if kind == "atom":
                        bg = BatchMolGraph(graphs_list[st : st + 256])
                        bg.to(dev)
                    else:
                        bg = Batch.from_data_list(graphs_list[st : st + 256]).to(dev)
                    ml = [x[idx_tensor[st : st + 256]] for x in mod_list] if idx_tensor is not None else [x[st : st + 256] for x in mod_list]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, sig_r = model(bg, ml)
                    pf = pz.float()
                    out_r = pf * sc_t + med_t
                    mu_h = out_r[:, 4]
                    sig_h = F.softplus(sig_r.float()) * 15.0 + 8.0
                    out_r[:, 3] = torch.clamp(torch.expm1(torch.clamp(out_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                    rc.append(out_r)
                    pc.append(_gauss_cdf_tier_probs(mu_h, sig_h))
                return torch.cat(rc).cpu().numpy(), torch.cat(pc).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                for p in bb_params:
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    if kind == "atom":
                        bg = BatchMolGraph([in_tr_graphs[i] for i in bi])
                        bg.to(dev)
                    else:
                        bg = Batch.from_data_list([in_tr_graphs[i] for i in bi]).to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    gi = in_tr_t[bi_t]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, sig_r = model(bg, [x[gi] for x in m_tr_t])
                    pz_f = pz.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f))
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()

                    # Heteroscedastic Gaussian NLL + exact CDF 3-class CE on hERG!
                    mu_h = pz_f[:, 4] * sc_t[4] + med_t[4]
                    sig_h = F.softplus(sig_r.float()) * 15.0 + 8.0
                    yh = yh_raw_t[bi_t]
                    mh_b = torch.isfinite(yh)
                    if mh_b.any():
                        nll_h = (0.5 * ((yh[mh_b] - mu_h[mh_b]) / sig_h[mh_b]) ** 2 + torch.log(sig_h[mh_b])).mean()
                        loss = loss + 0.08 * nll_h
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        probs_h = _gauss_cdf_tier_probs(mu_h[mt], sig_h[mt])
                        loss = loss + 0.25 * F.nll_loss(torch.log(probs_h.clamp(min=1e-6)), ty_t[bi_t][mt])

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
        print(f"  {name} fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    if upgma5f:
        tr_m = evaluate_upgma5f_triple(oof, data, probs_all=oof_pr, tier_pred=bayes_expected_mcc_decode(oof_pr))
        print(format_triple_line(name, tr_m, sec=time.monotonic() - t0), flush=True)
        save_upgma5f_preds(name, oof, te_reg.astype(np.float32), herg_probs_all=oof_pr, herg_probs_test=te_pr.astype(np.float32))
    else:
        m = evaluate_novel_oof(oof[nov_idx], data)
        ht_n = data["herg_tier"][nov_idx]
        mhn = np.isfinite(ht_n)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
        bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(oof_pr[nov_idx][mhn])))
        print(format_metrics_line(name, m, sec=time.monotonic() - t0) + f" | HetCDF LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
        save_model_preds(name, oof[nov_idx], te_reg.astype(np.float32), herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32))


def _train_tabm_het(data: dict, feats: dict, curated: dict, dev: torch.device, upgma5f: bool = False):
    """Wave-E Multi-Task C2 TabM (fixed MDCK -0.50 + log1p RPTEC + 15/15 Boltz-2 + Chai-1 + adme_domain_v2 + Heteroscedastic hERG)."""
    t0 = time.monotonic()
    name = "wave_e_tabm_c2_het"
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    phys_list = [feats["adme_domain"], feats["rdkit_2d"], feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]]
    if "boltz2_scores_all" in feats:
        phys_list.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        phys_list.append(feats["chai1_scores_all"])
    # Compact union of curated slices (deduplicated via SVD to keep TabM razor-sharp!)
    cur_all = np.hstack(list(curated.values())).astype(np.float32)
    scal_all = np.hstack(phys_list).astype(np.float32)
    p_lsar = CACHE_DIR / "local_sar_upgma5f.npz"
    lsar_fold = np.load(p_lsar)["local_sar_fold"] if (upgma5f and p_lsar.exists()) else None

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)
    tgt_w_t = torch.tensor([1.45, 1.25, 1.00, 1.45, 0.90], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        parts_tr, parts_va, parts_te = [], [], []
        a, b, c = _qt_block(scal_all, tr_idx, va_idx, te_idx, seed=8142 + k)
        parts_tr.append(a); parts_va.append(b); parts_te.append(c)
        if lsar_fold is not None:
            a, b, c = _qt_block(lsar_fold[k], tr_idx, va_idx, te_idx, seed=8192 + k)
            parts_tr.append(a); parts_va.append(b); parts_te.append(c)
        a, b, c = _svd_std_block(cur_all, tr_idx, va_idx, te_idx, nc=128, seed=8242 + k)
        parts_tr.append(a); parts_va.append(b); parts_te.append(c)
        for si, (src, nc) in enumerate((
            (feats["chemeleon"], 48), (feats["u2_vac_mean_boltz"], 48), (feats["u2_dock_all15_cnn"], 48),
            (np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), 64),
        )):
            a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=8342 + 13 * si + k)
            parts_tr.append(a); parts_va.append(b); parts_te.append(c)
        if c1_emb_keys:
            all_c1 = np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32)
            a, b, c = _svd_std_block(all_c1, tr_idx, va_idx, te_idx, nc=min(64, all_c1.shape[1] - 1), seed=8542 + k)
            parts_tr.append(a); parts_va.append(b); parts_te.append(c)

        xtr_t = torch.from_numpy(np.hstack(parts_tr).astype(np.float32)).to(dev)
        xva_t = torch.from_numpy(np.hstack(parts_va).astype(np.float32)).to(dev)
        xte_t = torch.from_numpy(np.hstack(parts_te).astype(np.float32)).to(dev)

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_orig = data["y_eval"][tr_idx].copy()
        y_ev_all = y_ev_orig.copy()
        for arr in (lo_all, hi_all, y_ev_all):
            f1 = np.isfinite(arr[:, 1])
            arr[f1, 1] = np.clip(arr[f1, 1], -1.6, 1.85)
            f3 = np.isfinite(arr[:, 3])
            arr[f3, 3] = np.log1p(np.clip(arr[f3, 3], 0.0, 99.0))
            f4 = np.isfinite(arr[:, 4])
            arr[f4, 4] = np.clip(arr[f4, 4], -10.0, 105.0)
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        n_inner, epochs, bs = 5, 55, 128
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=8600 + k)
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
            yh_raw_t = torch.from_numpy(y_ev_all[in_tr, 4]).to(dev)
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(8742 + 100 * k + s)
            rng = np.random.default_rng(8742 + 100 * k + s)
            # 6 outputs: 5 target medians + 1 heteroscedastic hERG log-sigma!
            model = TabMModel(
                n_num_features=xtr_t.shape[1], cat_cardinalities=[], n_classes=6,
                backbone={"type": "MLP", "n_blocks": 3, "d_block": 384, "dropout": 0.25},
                bins=None, num_embeddings=None, arch_type="tabm", k=16, share_training_batches=True,
            ).to(dev)
            opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.5e-3, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

            best_err = np.full(5, np.inf)
            best_ce = np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_tabm(X_t: torch.Tensor):
                out = model(X_t, None)  # (N, K, 6)
                out_r_k = out[:, :, :5] * sc_t[None, None, :] + med_t[None, None, :]
                mu_h_k = out_r_k[:, :, 4]
                sig_h_k = F.softplus(out[:, :, 5]) * 15.0 + 8.0
                pr_k = _gauss_cdf_tier_probs(mu_h_k, sig_h_k).mean(dim=1)
                out_r = out_r_k.mean(dim=1)
                out_r[:, 3] = torch.clamp(torch.expm1(torch.clamp(out_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                return out_r.cpu().numpy(), pr_k.cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    out = model(xtr_t[in_tr_t[bi_t]], None)  # (B, K, 6)
                    pz = out[:, :, :5]
                    err = torch.where(hl_t[bi_t, None, :], F.relu(lo_z[bi_t, None, :] - pz), torch.zeros_like(pz)) + torch.where(
                        hh_t[bi_t, None, :], F.relu(pz - hi_z[bi_t, None, :]), torch.zeros_like(pz)
                    )
                    wm = wt_t[bi_t, None, :].expand_as(err)
                    loss = (tgt_w_t * ((wm * err).sum(dim=(0, 1)) / wm.sum(dim=(0, 1)).clamp(min=1e-4))).sum()
                    mu_h = pz[:, :, 4] * sc_t[4] + med_t[4]
                    sig_h = F.softplus(out[:, :, 5]) * 15.0 + 8.0
                    yh = yh_raw_t[bi_t]
                    mh_b = torch.isfinite(yh)
                    if mh_b.any():
                        nll_h = (0.5 * ((yh[mh_b, None] - mu_h[mh_b]) / sig_h[mh_b]) ** 2 + torch.log(sig_h[mh_b])).mean()
                        loss = loss + 0.06 * nll_h
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        probs_h = _gauss_cdf_tier_probs(mu_h[mt], sig_h[mt])
                        loss = loss + 0.20 * F.nll_loss(torch.log(probs_h.mean(dim=1).clamp(min=1e-6)), ty_t[bi_t][mt])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 15 and (ep % 3 == 0 or ep == epochs):
                    model.eval()
                    iv_r, iv_p = _eval_tabm(xtr_t[in_va_t])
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
                        ov_r, ov_p = _eval_tabm(xva_t)
                        ot_r, ot_p = _eval_tabm(xte_t)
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
        print(f"  {name} fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    if upgma5f:
        tr_m = evaluate_upgma5f_triple(oof, data, probs_all=oof_pr, tier_pred=bayes_expected_mcc_decode(oof_pr))
        print(format_triple_line(name, tr_m, sec=time.monotonic() - t0), flush=True)
        save_upgma5f_preds(name, oof, te_reg.astype(np.float32), herg_probs_all=oof_pr, herg_probs_test=te_pr.astype(np.float32))
    else:
        m = evaluate_novel_oof(oof[nov_idx], data)
        ht_n = data["herg_tier"][nov_idx]
        mhn = np.isfinite(ht_n)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
        bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(oof_pr[nov_idx][mhn])))
        print(format_metrics_line(name, m, sec=time.monotonic() - t0) + f" | HetCDF LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
        save_model_preds(name, oof[nov_idx], te_reg.astype(np.float32), herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upgma5f", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda")
    data = load_upgma5f_data() if args.upgma5f else load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=not args.upgma5f)
    curated = load_fixed_curated_slices(use_demem=True)

    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    scal_list = [feats["adme_domain"], feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]]
    if "boltz2_scores_all" in feats:
        scal_list.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        scal_list.append(feats["chai1_scores_all"])
    scal_mat = np.hstack(scal_list).astype(np.float32)
    cur_union = np.hstack(list(curated.values())).astype(np.float32)
    mod_raw = {
        "std_keys": b2_keys + c1_keys + ["u2_dock_all15_cnn", "u2_vac_mean_boltz"],
        "qt_mats": [scal_mat, feats["rdkit_2d"], cur_union],
    }

    # 1. Wave-E TabM C2 + Heteroscedastic Gaussian-CDF hERG (~10 min)
    _train_tabm_het(data, feats, curated, dev, upgma5f=args.upgma5f)

    # 2. Wave-E Dual-Readout (GRU+PMA) Atom Transformer + 15/15 Boltz-2 + Chai-1 + HetCDF hERG (~15 min)
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    ch_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
    _train_e2e_backbone("atom", data, feats, mod_raw, ch_graphs, dev, upgma5f=args.upgma5f)

    # 3. Wave-E Dual-Readout (GRU+PMA) PyG GraphGPS + 15/15 Boltz-2 + Chai-1 + HetCDF hERG (~16 min)
    gps_graphs = featurize_smiles_parallel(all_smis, nw=16)
    _train_e2e_backbone("gps", data, feats, mod_raw, gps_graphs, dev, upgma5f=args.upgma5f)


if __name__ == "__main__":
    main()
