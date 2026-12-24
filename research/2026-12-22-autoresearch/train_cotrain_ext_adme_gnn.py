"""Joint Multi-Assay Co-Training: 2D Graph (CheMeleon D-MPNN) + Multi-Pocket Boltz-2/Chai-1 Co-Folding +
77.9k x 257 External ADME/HEK293-Kidney/HepG2/MMP/HLM + 282.9k hERG_Central (Zero Leakage, 7-Fold Pure-Novel Butina CV).

Every training step jointly optimizes:
  loss = loss_PhareBio_C2 + 0.18 * loss_Ordinal_hERG_Tier + 0.25 * loss_ExtADME_257 + 0.20 * loss_ExtHERG_Central_5
preventing catastrophic forgetting of the 78k HLM/HEK293-kidney-cytotoxicity/ToxCast + 283k hERG_Central manifold
while adapting end-to-end to PhareBio antibiotic assays + 8+ Boltz-2/Chai-1 protein-ligand co-folding pockets!
"""

from __future__ import annotations

import gc
import time
from collections import Counter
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

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from train_e2e_mol_cofold_net import _ord_to_probs, _qt_block, _std_clip
from train_finetune_gnn import MEGA_CKPT, _cluster_inner_folds

RDLogger.DisableLog("rdApp.*")


def _featurize_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    f = SimpleMoleculeMolGraphFeaturizer()
    return [f(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else None for s in smis]


def _prep_ext_parquet(pq_path, max_mols: int | None = None, seed: int = 42):
    df = pd.read_parquet(pq_path)
    if max_mols is not None and len(df) > max_mols:
        df = df.sample(n=max_mols, random_state=seed).reset_index(drop=True)
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw = df[tcols].to_numpy(dtype=np.float32)
    smis = df["SMILES"].astype(str).tolist()
    obs = np.isfinite(y_raw)
    is_bin = np.zeros(len(tcols), dtype=bool)
    y_t = np.zeros_like(y_raw, dtype=np.float32)
    for j in range(len(tcols)):
        v = y_raw[obs[:, j], j]
        if len(v) == 0:
            continue
        uniq = np.unique(v)
        if len(uniq) <= 2 and set(np.round(uniq, 4).tolist()).issubset({0.0, 1.0}):
            is_bin[j] = True
            y_t[obs[:, j], j] = v
        else:
            med = float(np.median(v))
            sc = max(float(np.mean(np.abs(v - med))), 1e-3)
            y_t[obs[:, j], j] = np.clip((v - med) / sc, -10.0, 10.0)
    cnts = obs.sum(axis=0).astype(np.float32)
    tw = np.clip((2000.0 / np.maximum(cnts, 100.0)) ** 0.30, 0.4, 2.5).astype(np.float32)
    for j, c in enumerate(tcols):
        if any(k in c.lower() for k in ("hlm", "rlm", "mlm", "microsome", "cyp", "mdck", "caco", "pampa", "pgp", "qhts", "hek293", "hepg2", "mmp", "ncats", "maom", "ppb", "pka", "herg", "cytotox", "cellloss", "viab", "mito", "renal")):
            tw[j] *= 2.5
    nw = 16
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res = list(ex.map(_featurize_chunk, [smis[i::nw] for i in range(nw)]))
    graphs = [None] * len(smis)
    for wi, gc_ in enumerate(res):
        graphs[wi::nw] = gc_
    valid = [i for i, g in enumerate(graphs) if g is not None]
    return [graphs[i] for i in valid], torch.from_numpy(y_t[valid]), torch.from_numpy(obs[valid].astype(np.float32)), torch.from_numpy(is_bin), torch.from_numpy(tw)


class CoTrainExtCoFoldNet(nn.Module):
    def __init__(self, mp: BondMessagePassing, token_dims: list[int], n_ext_adme: int, n_ext_herg: int, d_model: int = 256, drop: float = 0.28):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        self.g_norm = nn.LayerNorm(mp.output_dim)
        self.g_proj = nn.Sequential(nn.Dropout(0.15), nn.Linear(mp.output_dim, d_model), nn.LayerNorm(d_model))
        self.tok_projs = nn.ModuleList([nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, d_model), nn.LayerNorm(d_model)) for dim in token_dims])
        self.mod_emb = nn.Parameter(torch.randn(1, 1 + len(token_dims), d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.xfmr = nn.TransformerEncoder(enc, num_layers=2, enable_nested_tensor=False)
        self.pb_head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model), nn.SiLU(), nn.Dropout(drop))
        self.reg_out = nn.Linear(d_model, 5)
        self.ord_out = nn.Linear(d_model, 2)
        self.cls_out = nn.Linear(d_model, 3)

        # Auxiliary graph-only heads anchoring `self.mp` across 78k ADME/Kidney-Cytotox + 283k hERG_Central!
        self.ext_adme_head = nn.Sequential(nn.Linear(mp.output_dim, 768), nn.SiLU(), nn.Dropout(0.15), nn.Linear(768, n_ext_adme))
        self.ext_herg_head = nn.Sequential(nn.Linear(mp.output_dim, 512), nn.SiLU(), nn.Dropout(0.15), nn.Linear(512, n_ext_herg))

    def forward_pb(self, bmg: BatchMolGraph, mod_tokens: list[torch.Tensor]):
        g_raw = self.g_norm(self.agg(self.mp(bmg), bmg.batch))
        g_tok = self.g_proj(g_raw).unsqueeze(1)
        m_toks = torch.stack([p(x) for x, p in zip(mod_tokens, self.tok_projs, strict=True)], dim=1)
        out = self.xfmr(torch.cat([g_tok, m_toks], dim=1) + self.mod_emb)
        h = self.pb_head(torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=-1))
        return self.reg_out(h), self.ord_out(h), self.cls_out(h)

    def forward_ext_adme(self, bmg: BatchMolGraph):
        return self.ext_adme_head(self.g_norm(self.agg(self.mp(bmg), bmg.batch)))

    def forward_ext_herg(self, bmg: BatchMolGraph):
        return self.ext_herg_head(self.g_norm(self.agg(self.mp(bmg), bmg.batch)))


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]

    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    p_mmf = CACHE_DIR / "oneadmet_mega_molformer_feats.npz"
    if p_mmf.exists():
        d_mmf = np.load(p_mmf)
        feats["oa_mega_mf_preds"] = d_mmf["preds"].astype(np.float32)
        feats["oa_mega_mf_emb"] = d_mmf["emb"].astype(np.float32)

    oa_parts = [feats["oa_mega_preds"], feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    for kp in ("oa_molformer_preds", "oa_mega_mf_preds", "ext_adme_ch_preds", "ext_herg_ch_preds", "ext_adme_mf_preds"):
        if kp in feats:
            oa_parts.append(feats[kp])
    p_cb = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        oa_parts.append(np.load(p_cb)["preds"].astype(np.float32))
    oa_all_preds = np.hstack(oa_parts).astype(np.float32)

    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    cofold_scal = [feats["adme_domain"], feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]]
    if "boltz2_scores_all" in feats:
        cofold_scal.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        cofold_scal.append(feats["chai1_scores_all"])
    cofold_scal_mat = np.hstack(cofold_scal).astype(np.float32)

    print("Featurizing PhareBio + External ADME (78k) + External hERG_Central (subsampled 60k/fold-anchor)...", flush=True)
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]

    ext_a_g, ext_a_y, ext_a_o, ext_a_bin, ext_a_tw = _prep_ext_parquet(CACHE_DIR / "ext_adme_core_clean.parquet")
    ext_h_g, ext_h_y, ext_h_o, ext_h_bin, ext_h_tw = _prep_ext_parquet(CACHE_DIR / "ext_herg_central_clean.parquet", max_mols=60000, seed=42)
    ext_a_bin_t, ext_a_tw_t = ext_a_bin.to(dev), ext_a_tw.to(dev)
    ext_h_bin_t, ext_h_tw_t = ext_h_bin.to(dev), ext_h_tw.to(dev)
    print(f"CoTrain ready: PhareBio={len(pb_graphs)} | ExtADME={len(ext_a_g)}x{ext_a_y.shape[1]} | ExtHERG={len(ext_h_g)}x{ext_h_y.shape[1]} | B2={len(b2_keys)} C1={len(c1_keys)}", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]

    ext_mp = CACHE_DIR / "ext_adme_chemeleon_mp.pt"
    sd = torch.load(ext_mp if ext_mp.exists() else MEGA_CKPT, map_location="cpu", weights_only=False)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 22, 64
    tgt_w_t = torch.tensor([1.40, 1.15, 1.00, 1.50, 0.85], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        m_tr, m_va, m_te = [], [], []
        extra_emb_keys = [k_ for k_ in ("oa_mega_mf_emb", "ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb") if k_ in feats]
        for ek in b2_keys + c1_keys + ["u2_dock_all15_cnn", "u2_vac_mean_boltz", "oa_mega_emb"] + extra_emb_keys:
            a, b, c = _std_clip(feats[ek], tr_idx, va_idx, te_idx)
            m_tr.append(a); m_va.append(b); m_te.append(c)
        for mat in (cofold_scal_mat, oa_all_preds, np.hstack([feats["rdkit_2d"], c6a_fold[k]])):
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=42 + k)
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
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=1700 + k)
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
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(4042 + 100 * k + s)
            rng = np.random.default_rng(4042 + 100 * k + s)
            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = CoTrainExtCoFoldNet(mp, tok_dims, ext_a_y.shape[1], ext_h_y.shape[1], d_model=256, drop=0.28).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.mp.parameters(), "lr": 1.1e-4, "weight_decay": 1.5e-2},
                    {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 6.5e-4, "weight_decay": 2.0e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err = np.full(5, np.inf)
            best_ce = np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.inference_mode()
            def _eval_batch(graphs_list, mod_list, idx_tensor=None):
                rc, pc = [], []
                for st in range(0, len(graphs_list), 256):
                    bmg = BatchMolGraph(graphs_list[st : st + 256])
                    bmg.to(dev)
                    ml = [x[idx_tensor[st : st + 256]] for x in mod_list] if idx_tensor is not None else [x[st : st + 256] for x in mod_list]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model.forward_pb(bmg, ml)
                    rc.append(pz.float() * sc_t + med_t)
                    pc.append(_ord_to_probs(ol.float(), cl.float()))
                r_np = torch.cat(rc).cpu().numpy()
                r_np[:, 3] = np.clip(np.expm1(np.clip(r_np[:, 3], -1.0, 5.0)), 0.0, 99.0)
                return r_np, torch.cat(pc).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                for p in model.mp.parameters():
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bmg = BatchMolGraph([in_tr_graphs[i] for i in bi])
                    bmg.to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    gi = in_tr_t[bi_t]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model.forward_pb(bmg, [x[gi] for x in m_tr_t])
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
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

                    # Auxiliary multi-assay co-training anchor (only when backbone is unfrozen!)
                    if ep > 2:
                        ai = rng.integers(0, len(ext_a_g), size=64)
                        bmg_a = BatchMolGraph([ext_a_g[int(i)] for i in ai])
                        bmg_a.to(dev)
                        ya, ma = ext_a_y[ai].to(dev), ext_a_o[ai].to(dev)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pa = model.forward_ext_adme(bmg_a)
                        pa_f = pa.float()
                        ea = torch.where(ext_a_bin_t[None, :], F.binary_cross_entropy_with_logits(pa_f, ya.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(pa_f, ya, reduction="none", beta=0.5))
                        wa = ma * ext_a_tw_t[None, :]
                        loss = loss + 0.25 * ((ea * wa).sum() / wa.sum().clamp(min=1.0))

                        hi_idx = rng.integers(0, len(ext_h_g), size=64)
                        bmg_h = BatchMolGraph([ext_h_g[int(i)] for i in hi_idx])
                        bmg_h.to(dev)
                        yh, mh = ext_h_y[hi_idx].to(dev), ext_h_o[hi_idx].to(dev)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            ph = model.forward_ext_herg(bmg_h)
                        ph_f = ph.float()
                        eh = torch.where(ext_h_bin_t[None, :], F.binary_cross_entropy_with_logits(ph_f, yh.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(ph_f, yh, reduction="none", beta=0.5))
                        wh = mh * ext_h_tw_t[None, :]
                        loss = loss + 0.20 * ((eh * wh).sum() / wh.sum().clamp(min=1.0))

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
        print(f"  gnn_cotrain_ext_cofold fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(oof_pr[nov_idx][mhn])))
    print(format_metrics_line("gnn_cotrain_ext_cofold", m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    save_model_preds(
        "gnn_cotrain_ext_cofold", oof[nov_idx], te_reg.astype(np.float32),
        herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32),
    )


if __name__ == "__main__":
    main()
