"""End-to-End Pure Molecular Foundation Model Specialists (2D Graph + SMILES Transformer) Armed with External Pretraining!

Strictly 7-fold pure-novel Taylor-Butina CV (ZERO outer validation peeking, ZERO tabular dilution):
1. `ext_herg_chemeleon_ft`: Pure 2D Graph D-MPNN initialized from `ext_herg_chemeleon_mp.pt` (283k leak-free
   hERG_Central continuous % inh pretraining; zero-shot r=0.662!), fine-tuned end-to-end on PhareBio with
   C2_Bounded_MAE_w025 + log1p(RPTEC) + Monotonic Ordinal Cumulative-Link BCE + 3-Class CE for hERG_Tier!
2. `ext_adme_molformer_ft_tta8`: Pure SMILES Transformer initialized from `ext_adme_molformer_bb.pt`
   (506k Mega-OneADMET + 70.8k x 211 leak-free Ext-ADME/Biogen-HLM/ExpansionRx/ToxCast/pKa!), fine-tuned
   end-to-end on PhareBio with C2_Bounded_MAE_w025 + log1p(RPTEC) + Ordinal/CE hERG_Tier + 8x randomized SMILES TTA!
"""

from __future__ import annotations

import gc
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem, RDLogger
from sklearn.metrics import log_loss, matthews_corrcoef
from transformers import AutoModel, AutoTokenizer

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from src.config import MODELS_DIR
from train_e2e_mol_cofold_net import _ord_to_probs
from train_finetune_gnn import _cluster_inner_folds

RDLogger.DisableLog("rdApp.*")
MF_DIR = MODELS_DIR / "foundation" / "molformer-xl"


class PureGNNOrdinalNet(nn.Module):
    def __init__(self, mp: BondMessagePassing, drop: float = 0.25):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        d = mp.output_dim
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(drop),
            nn.Linear(d, 512),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.reg_out = nn.Linear(512, 5)
        self.ord_out = nn.Linear(512, 2)
        self.cls_out = nn.Linear(512, 3)

    def forward(self, bmg: BatchMolGraph):
        g = self.agg(self.mp(bmg), bmg.batch)
        h = self.head(g)
        return self.reg_out(h), self.ord_out(h), self.cls_out(h)


class MoLFormerOrdinalNet(nn.Module):
    def __init__(self, backbone: nn.Module, drop: float = 0.22):
        super().__init__()
        self.backbone = backbone
        d = backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(drop),
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.reg_out = nn.Linear(d, 5)
        self.ord_out = nn.Linear(d, 2)
        self.cls_out = nn.Linear(d, 3)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.head(self.backbone(input_ids=input_ids, attention_mask=attention_mask).pooler_output)
        return self.reg_out(h), self.ord_out(h), self.cls_out(h)


def _train_ext_herg_chemeleon(data: dict, dev: torch.device) -> None:
    t0 = time.monotonic()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]

    ckpt = CACHE_DIR / "ext_herg_chemeleon_mp.pt"
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    print(f"Training ext_herg_chemeleon_ft from {ckpt.name}...", flush=True)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 24, 64
    tgt_w_t = torch.tensor([1.00, 1.00, 1.00, 1.00, 2.20], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.40 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.70
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=1100 + k)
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
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(2042 + 100 * k + s)
            rng = np.random.default_rng(2042 + 100 * k + s)
            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = PureGNNOrdinalNet(mp, drop=0.25).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.mp.parameters(), "lr": 1.0e-4, "weight_decay": 1.5e-2},
                    {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 8.0e-4, "weight_decay": 1.5e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err = np.full(5, np.inf)
            best_ce = np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.inference_mode()
            def _eval_g(g_list):
                rc, pc = [], []
                for st in range(0, len(g_list), 256):
                    bmg = BatchMolGraph(g_list[st : st + 256])
                    bmg.to(dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg)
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
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg)
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    denom = wt_t[bi_t].sum(dim=0).clamp(min=1e-4)
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / denom)).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        yt_b = ty_t[bi_t][mt]
                        s1 = torch.sigmoid(ol_f[mt, 0])
                        s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                        l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                            s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                        )
                        l_ce = F.cross_entropy(cl_f[mt], yt_b)
                        loss = loss + 0.30 * l_ord + 0.20 * l_ce
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 5 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    iv_r, iv_p = _eval_g(in_va_graphs)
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
                        ov_r, ov_p = _eval_g(va_graphs)
                        ot_r, ot_p = _eval_g(te_graphs)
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
        print(f"  ext_herg_chemeleon_ft fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(oof_pr[nov_idx][mhn])))
    print(format_metrics_line("ext_herg_chemeleon_ft", m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    save_model_preds(
        "ext_herg_chemeleon_ft", oof[nov_idx], te_reg.astype(np.float32),
        herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32),
    )


def _train_ext_adme_molformer(data: dict, dev: torch.device) -> None:
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)
    bb_ckpt = CACHE_DIR / "ext_adme_molformer_bb.pt"
    bb_sd = torch.load(bb_ckpt, map_location="cpu", weights_only=True)
    print(f"Training ext_adme_molformer_ft_tta8 from {bb_ckpt.name}...", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    flat_smis = []
    for s in all_smis:
        m = Chem.MolFromSmiles(s)
        flat_smis.append(s)
        for _ in range(9):
            flat_smis.append(Chem.MolToSmiles(m, doRandom=True, canonical=False) if m else s)
    flat_ids = tok(flat_smis, padding=False, truncation=True, max_length=202)["input_ids"]
    tok_pool = [flat_ids[i * 10 : (i + 1) * 10] for i in range(len(all_smis))]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 2

    def _collate(mol_indices: np.ndarray, var_indices: np.ndarray):
        seqs = [tok_pool[int(m)][int(v)] for m, v in zip(mol_indices, var_indices, strict=True)]
        ml = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long)
        for r, seq in enumerate(seqs):
            L = len(seq)
            inp[r, :L] = torch.tensor(seq, dtype=torch.long)
            msk[r, :L] = 1
        return inp.to(dev, non_blocking=True), msk.to(dev, non_blocking=True)

    @torch.no_grad()
    def _predict_tta(model, mol_idx: np.ndarray, med_t, sc_t, n_tta: int = 8):
        model.eval()
        r_acc = np.zeros((len(mol_idx), 5), dtype=np.float64)
        p_acc = np.zeros((len(mol_idx), 3), dtype=np.float64)
        for v in range(n_tta):
            rc, pc = [], []
            for st in range(0, len(mol_idx), 256):
                mi = mol_idx[st : st + 256]
                inp, msk = _collate(mi, np.full(len(mi), v, dtype=np.int64))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, ol, cl = model(inp, msk)
                rc.append(pz.float() * sc_t + med_t)
                pc.append(_ord_to_probs(ol.float(), cl.float()))
            r_v = torch.cat(rc).cpu().numpy()
            r_v[:, 3] = np.clip(np.expm1(np.clip(r_v[:, 3], -1.0, 5.0)), 0.0, 99.0)
            r_acc += r_v / n_tta
            p_acc += torch.cat(pc).cpu().numpy() / n_tta
        return r_acc.astype(np.float32), p_acc.astype(np.float32)

    tgt_w_t = torch.tensor([1.35, 1.15, 1.00, 1.45, 0.70], dtype=torch.float32, device=dev)
    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 22, 64
    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=1300 + k)

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.40 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)

        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.70
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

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
            y_in_va, tier_in_va = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(3042 + 100 * k + s)
            rng = np.random.default_rng(3042 + 100 * k + s)
            bb = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
            bb.load_state_dict(bb_sd)
            model = MoLFormerOrdinalNet(bb, drop=0.22).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.backbone.parameters(), "lr": 7.5e-5, "weight_decay": 1.5e-2},
                    {"params": [p for n_, p in model.named_parameters() if not n_.startswith("backbone.")], "lr": 7.0e-4, "weight_decay": 1.5e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)

            best_score, best_ce = np.inf, np.inf
            best_sd_reg, best_sd_clf = None, None
            in_tr_mols, in_va_mols = tr_idx[in_tr], tr_idx[in_va]

            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(in_tr))
                vdraw = rng.integers(0, 10, size=len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    inp, msk = _collate(in_tr_mols[bi], vdraw[bi])
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(inp, msk)
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    denom = wt_t[bi_t].sum(dim=0).clamp(min=1e-4)
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / denom)).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        yt_b = ty_t[bi_t][mt]
                        s1 = torch.sigmoid(ol_f[mt, 0])
                        s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                        l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                            s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                        )
                        l_ce = F.cross_entropy(cl_f[mt], yt_b)
                        loss = loss + 0.14 * l_ord + 0.12 * l_ce
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                    iv_r, iv_p = _predict_tta(model, in_va_mols, med_t, sc_t, n_tta=2)
                    raes = []
                    for j in range(4):
                        mj = np.isfinite(y_in_va[:, j])
                        if mj.any():
                            yt = y_in_va[mj, j]
                            raes.append(float(np.abs(yt - iv_r[mj, j]).sum() / max(np.abs(yt - yt.mean()).sum(), 1e-8)))
                    sc_val = float(np.mean(raes))
                    if sc_val < best_score:
                        best_score = sc_val
                        best_sd_reg = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}
                    mt = tier_in_va >= 0
                    if mt.any():
                        ce = float(-np.mean(np.log(np.clip(iv_p[mt, tier_in_va[mt]], 1e-6, 1.0))))
                        if ce < best_ce:
                            best_ce = ce
                            best_sd_clf = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}

            if best_sd_reg is not None:
                model.load_state_dict({n: v.to(dev) for n, v in best_sd_reg.items()})
            best_va_r, best_va_p = _predict_tta(model, va_idx, med_t, sc_t, n_tta=8)
            best_te_r, best_te_p = _predict_tta(model, te_idx, med_t, sc_t, n_tta=8)
            if best_sd_clf is not None:
                model.load_state_dict({n: v.to(dev) for n, v in best_sd_clf.items()})
                _, best_va_p = _predict_tta(model, va_idx, med_t, sc_t, n_tta=8)
                _, best_te_p = _predict_tta(model, te_idx, med_t, sc_t, n_tta=8)

            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model, best_sd_reg, best_sd_clf
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  ext_adme_molformer_ft_tta8 fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(oof_pr[nov_idx][mhn])))
    print(format_metrics_line("ext_adme_molformer_ft_tta8", m, sec=time.monotonic() - t0) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    save_model_preds(
        "ext_adme_molformer_ft_tta8", oof[nov_idx], te_reg.astype(np.float32),
        herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32),
    )


def main() -> None:
    dev = torch.device("cuda")
    data = load_canonical_data()
    _train_ext_adme_molformer(data, dev)


if __name__ == "__main__":
    main()
