"""Pure 3D SE(3) Uni-Mol2 1.1B Per-Atom Cross-Attention + 2D SPD Atom Transformer (`unimol2_3d_atom_attn`).

Upgrades `unimol2_ext_lora_ft` (which collapsed all 3D heavy atoms into a single `[cls, atom_mean]` vector!) by:
1. Extracting FULL per-atom 3D SE(3) representations `x[:, 1:, :]` (`[B, N_atoms, 1536]`) from our external-ADME
   pretrained `Uni-Mol2 1.1B` (`cache/ext_adme_unimol2_lora.pt`) ONCE in `bf16` (~2.5 min for all 9,298 mols!),
   combining 3D all-atom SE(3) geometry WITH exact 2D shortest-path topological distance bias!
2. Training a deep **2-Layer SPD-Biased 3D Atom Transformer + Attentive GRU SuperNode + 5 Endpoint Cross-Attention Queries**
   with **4-fold cluster-disjoint heterogeneous inner bagging** (`log1p` + bounded linear `[0, 99]` RPTEC, stochastic atom
   dropout `p=0.15`, fixed `MDCK < 0` upper bound `-0.50`, monotonic ordinal `hERG_Tier`) across all 7 outer folds in just ~8 min!

Zero leakage: `ext_adme_unimol2_lora.pt` was trained strictly on clean external corpora (`0` IK14 hits, `max_tc = 0.3494 < 0.35`
from `nov_824`), and ALL 7-fold fine-tuning & inner validation stay strictly inside `tr_idx`!
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import log_loss, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "2026-12-17-unimol2-1b"))

from unimol2_encoder import (  # noqa: E402
    apply_lora_to_unimol2,
    collate_unimol2_batch,
    load_or_build_conformers,
    load_unimol2_1b,
)

from eval_leaderboard import bayes_expected_mcc_decode  # noqa: E402
from eval_utils import (  # noqa: E402
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from train_atom_attn_cofold_net import AttentiveSuperNodeReadout  # noqa: E402
from train_chemprop_atom_xfmr import DistBiasedAtomLayer, PMAReadout, _build_spd_matrices, _collate_spd  # noqa: E402
from train_e2e_mol_cofold_net import _ord_to_probs  # noqa: E402
from train_finetune_gnn import _cluster_inner_folds  # noqa: E402


@torch.no_grad()
def _forward_unimol2_atoms(model, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (cls_repr [B, D], atom_repr [B, L, D], atom_mask [B, L] bool)."""
    pos = batch["src_coord"]
    atom_feat = batch["atom_feat"]
    atom_mask = batch["atom_mask"]
    edge_feat = batch["edge_feat"]
    shortest_path = batch["shortest_path"]
    degree = batch["degree"]
    pair_type = batch["pair_type"]
    attn_bias = batch["attn_bias"]
    src_tokens = batch["src_tokens"]

    n_mol = atom_feat.shape[0]
    dtype = model.dtype
    token_feat = model.embed_tokens(src_tokens)
    x = model.atom_feature({"atom_feat": atom_feat, "degree": degree}, token_feat).to(dtype)

    attn_mask = attn_bias.clone()
    pair = torch.zeros_like(attn_mask)
    attn_mask = attn_mask.unsqueeze(1).repeat(1, model.args.encoder_attention_heads, 1, 1).to(dtype)
    pair = pair.unsqueeze(-1).repeat(1, 1, 1, model.args.pair_embed_dim)
    pair = model.edge_feature({"shortest_path": shortest_path, "edge_feat": edge_feat}, pair)

    atom_mask_cls = torch.cat([torch.ones(n_mol, 1, device=atom_mask.device, dtype=atom_mask.dtype), atom_mask], dim=1).to(dtype)
    pair_mask = atom_mask_cls.unsqueeze(-1) * atom_mask_cls.unsqueeze(-2)
    key_valid = atom_mask_cls.bool().unsqueeze(1).unsqueeze(2)
    attn_mask = torch.where(key_valid, torch.zeros_like(attn_mask), torch.full_like(attn_mask, float("-inf")))

    delta_pos = pos.unsqueeze(1) - pos.unsqueeze(2)
    dist = delta_pos.norm(dim=-1)
    attn_bias_3d = model.se3_invariant_kernel(dist.detach(), pair_type)
    new_attn_bias = pair.clone()
    new_attn_bias[:, 1:, 1:, :] = new_attn_bias[:, 1:, 1:, :] + attn_bias_3d
    new_attn_bias = new_attn_bias.to(dtype)

    x, _ = model.encoder(x, new_attn_bias, atom_mask=atom_mask_cls, pair_mask=pair_mask, attn_mask=attn_mask)
    return x[:, 0, :], x[:, 1:, :], atom_mask.bool()


def _extract_unimol2_per_atom(pb_smis: list[str], dev: torch.device) -> tuple[list[np.ndarray], np.ndarray]:
    """Extract per-atom 3D SE(3) embeddings (fp16 list of [N_i, 1536]) + CLS [9298, 1536] from pretrained ext_adme_unimol2_lora."""
    t0 = time.monotonic()
    feats = load_or_build_conformers(pb_smis)
    ck = torch.load(CACHE_DIR / "ext_adme_unimol2_lora.pt", map_location="cpu", weights_only=True)
    backbone = load_unimol2_1b(device=str(dev), dtype=torch.bfloat16)
    apply_lora_to_unimol2(backbone, r=int(ck.get("lora_r", 16)), alpha=2.0 * int(ck.get("lora_r", 16)), start_layer=int(ck.get("start_layer", 44)))
    backbone.load_state_dict(ck["lora_state_dict"], strict=False)
    backbone.eval()

    n = len(feats)
    atom_list: list[np.ndarray | None] = [None] * n
    cls_arr = np.zeros((n, backbone.args.encoder_embed_dim), dtype=np.float16)
    by_len: dict[int, list[int]] = {}
    for i, f in enumerate(feats):
        by_len.setdefault(len(f["src_tokens"]), []).append(i)

    with torch.no_grad():
        for length in sorted(by_len):
            grp = by_len[length]
            for st in range(0, len(grp), 48):
                loc = grp[st : st + 48]
                batch = collate_unimol2_batch(backbone, [feats[i] for i in loc], device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    c_r, a_r, a_m = _forward_unimol2_atoms(backbone, batch)
                c_np = c_r.float().cpu().numpy().astype(np.float16)
                a_np = a_r.float().cpu().numpy().astype(np.float16)
                m_np = a_m.cpu().numpy()
                for bi, gi in enumerate(loc):
                    cls_arr[gi] = c_np[bi]
                    atom_list[gi] = a_np[bi, m_np[bi]]

    del backbone
    torch.cuda.empty_cache()
    print(f"Extracted 3D Uni-Mol2 per-atom embeddings for {n:,} mols in {time.monotonic()-t0:.1f}s", flush=True)
    return atom_list, cls_arr


class UniMol2AtomTransformerNet(nn.Module):
    def __init__(self, in_dim: int = 1536, d_model: int = 256, nhead: int = 8, drop: float = 0.25, node_drop: float = 0.15, readout: str = "pma"):
        super().__init__()
        self.node_drop = node_drop
        self.atom_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(0.15), nn.Linear(in_dim, d_model), nn.LayerNorm(d_model))
        self.cls_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(0.15), nn.Linear(in_dim, d_model), nn.LayerNorm(d_model))
        self.layers = nn.ModuleList([DistBiasedAtomLayer(d_model=d_model, nhead=nhead, drop=drop) for _ in range(2)])
        self.super_readout = PMAReadout(d_model, nhead=nhead, drop=drop) if readout == "pma" else AttentiveSuperNodeReadout(d_model, n_steps=2, drop=drop)

        self.task_queries = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=nhead, dropout=drop, batch_first=True)
        self.q_norm = nn.LayerNorm(d_model)
        self.q_ffn = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model)
        )

        self.task_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model * 3), nn.Dropout(drop), nn.Linear(d_model * 3, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 1))
            for _ in range(5)
        ])
        self.herg_ord_head = nn.Sequential(
            nn.LayerNorm(d_model * 3), nn.Dropout(drop), nn.Linear(d_model * 3, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 2)
        )
        self.herg_cls_head = nn.Sequential(
            nn.LayerNorm(d_model * 3), nn.Dropout(drop), nn.Linear(d_model * 3, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 3)
        )

    def forward(self, atoms_in: torch.Tensor, cls_in: torch.Tensor, atom_mask: torch.Tensor, spd_batch: torch.Tensor):
        atoms = self.atom_proj(atoms_in)
        cls_tok = self.cls_proj(cls_in)
        if self.training and self.node_drop > 0.0:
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
        kv = torch.cat([atoms, super_tok.unsqueeze(1), cls_tok.unsqueeze(1)], dim=1)
        pad_mask = torch.cat([~eff_mask, torch.zeros((B, 2), dtype=torch.bool, device=atoms.device)], dim=1)
        q = self.task_queries.expand(B, -1, -1)
        a1, _ = self.cross_attn(self.q_norm(q), kv, kv, key_padding_mask=pad_mask, need_weights=False)
        q = q + a1
        q = q + self.q_ffn(q)

        reg_out = torch.cat([self.task_heads[j](torch.cat([q[:, j], super_tok, cls_tok], dim=-1)) for j in range(5)], dim=-1)
        h_herg = torch.cat([q[:, 4], super_tok, cls_tok], dim=-1)
        return reg_out, self.herg_ord_head(h_herg), self.herg_cls_head(h_herg)


def _collate_atoms(atom_list: list[np.ndarray], cls_arr: np.ndarray, spd_list: list[np.ndarray], idxs: np.ndarray, dev: torch.device):
    sub_a = [atom_list[int(i)] for i in idxs]
    sub_s = [spd_list[int(i)] for i in idxs]
    # Note: Uni-Mol2 conformers can occasionally truncate at max_atoms=128; align spd to exact atom count!
    max_n = max(a.shape[0] for a in sub_a)
    d = sub_a[0].shape[1]
    B = len(sub_a)
    a_pad = np.zeros((B, max_n, d), dtype=np.float32)
    m_pad = np.zeros((B, max_n), dtype=bool)
    s_pad = np.full((B, max_n, max_n), 17, dtype=np.int64)
    for bi, (a, s) in enumerate(zip(sub_a, sub_s, strict=True)):
        na = a.shape[0]
        a_pad[bi, :na] = a.astype(np.float32)
        m_pad[bi, :na] = True
        ns = min(na, s.shape[0])
        s_pad[bi, :ns, :ns] = s[:ns, :ns]
    return (
        torch.from_numpy(a_pad).to(dev, non_blocking=True),
        torch.from_numpy(cls_arr[idxs].astype(np.float32)).to(dev, non_blocking=True),
        torch.from_numpy(m_pad).to(dev, non_blocking=True),
        torch.from_numpy(s_pad).to(dev, non_blocking=True),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", choices=("pma", "gru"), default="pma")
    args = ap.parse_args()
    model_name = f"unimol2_3d_atom_{args.readout}"

    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_canonical_data()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()

    atom_list, cls_arr = _extract_unimol2_per_atom(all_smis, dev)
    pb_spds = _build_spd_matrices(all_smis)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 28, 64
    tgt_w_t = torch.tensor([1.45, 1.25, 1.00, 1.50, 0.90], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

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

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=9700 + k)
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

            in_tr_g = tr_idx[in_tr]
            in_va_g = tr_idx[in_va]
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(9842 + 100 * k + s)
            rng = np.random.default_rng(9842 + 100 * k + s)
            model = UniMol2AtomTransformerNet(in_dim=1536, d_model=256, nhead=8, drop=0.25 if s < 2 else 0.30, node_drop=0.15, readout=args.readout).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=6.0e-4, weight_decay=2.0e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err = np.full(5, np.inf)
            best_ce = np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_idx(g_idxs: np.ndarray):
                rc, pc = [], []
                for st in range(0, len(g_idxs), 128):
                    a_b, c_b, m_b, s_b = _collate_atoms(atom_list, cls_arr, pb_spds, g_idxs[st : st + 128], dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(a_b, c_b, m_b, s_b)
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
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    a_b, c_b, m_b, s_b = _collate_atoms(atom_list, cls_arr, pb_spds, in_tr_g[bi], dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(a_b, c_b, m_b, s_b)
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

                if ep >= 8 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    iv_r, iv_p = _eval_idx(in_va_g)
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
                        ov_r, ov_p = _eval_idx(va_idx)
                        ot_r, ot_p = _eval_idx(te_idx)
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
