"""Mega-OneADMET (506k mols x 300 tasks) Continually-Pretrained MoLFormer-XL -> PhareBio 7-Fold Fine-Tuning + 8x SMILES TTA!

Our 54-task `molformer_oa_ft_tta` STILL commands 35% ensemble weight on MDCK and 14% on HLM despite being
pretrained on only 97k x 54 tasks before log1p(RPTEC) and Mega-OneADMET!
Upgrades:
1. Stage 1 (Mega-OneADMET Pretraining): Continually pretrains MoLFormer-XL on `cache/oneadmet_mega_clean.parquet`
   (506,066 unique clean molecules x 300 tasks, 0 InChIKey-14 hits & max(std_tc, raw_tc) < 0.35 from nov_824!)
   for 4 full epochs (~16 min on RTX 4090, upweighting human CYPs/CP3A4/CP2D6/CP2C9/MDCK/PPB/hERG/cytotox).
   Saves `cache/oneadmet_mega_molformer_backbone.pt` + `cache/oneadmet_mega_molformer_feats.npz` (4x TTA).
2. Stage 2 (PhareBio 7-Fold Pure-Novel Fine-Tuning, ZERO outer val peeking):
   - Inner 4-fold cluster-disjoint bagging strictly inside tr_idx_k
   - C2_Bounded_MAE_w025 + log1p(RPTEC) + inverse-cluster sample weights (alpha=0.4) + Track-1 target weights
   - 8x randomized SMILES TTA at inference + smooth 3-class hERG_Tier head!
"""

from __future__ import annotations

import gc
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from sklearn.metrics import log_loss, matthews_corrcoef
from transformers import AutoModel, AutoTokenizer

from eval_utils import (
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from src.config import MODELS_DIR
from train_finetune_gnn import _cluster_inner_folds

RDLogger.DisableLog("rdApp.*")
MF_DIR = MODELS_DIR / "foundation" / "molformer-xl"
MEGA_BB_CKPT = CACHE_DIR / "oneadmet_mega_molformer_backbone.pt"
MEGA_FEATS_OUT = CACHE_DIR / "oneadmet_mega_molformer_feats.npz"


class MoLFormerMultiTask(nn.Module):
    def __init__(self, backbone: nn.Module, out_dim: int, with_tier: bool = False, drop: float = 0.20):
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
        self.reg_out = nn.Linear(d, out_dim)
        self.tier_out = nn.Linear(d, 3) if with_tier else None

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return out.pooler_output

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h_raw = self.encode(input_ids, attention_mask)
        h = self.head(h_raw)
        if self.tier_out is not None:
            return self.reg_out(h), self.tier_out(h), h_raw
        return self.reg_out(h), h_raw


def _pretrain_mega_molformer(dev: torch.device, tok) -> dict:
    if MEGA_BB_CKPT.exists() and MEGA_FEATS_OUT.exists():
        print(f"Loaded cached Mega-OneADMET MoLFormer-XL backbone from {MEGA_BB_CKPT}", flush=True)
        return torch.load(MEGA_BB_CKPT, map_location="cpu", weights_only=True)

    t0 = time.monotonic()
    df = pd.read_parquet(CACHE_DIR / "oneadmet_mega_clean.parquet")
    task_cols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw = df[task_cols].to_numpy(dtype=np.float32)
    smis = df["SMILES"].astype(str).tolist()
    n_mols, n_tasks = y_raw.shape

    med = np.nanmedian(y_raw, axis=0).astype(np.float32)
    scale = np.maximum(np.nanmean(np.abs(y_raw - med[None, :]), axis=0).astype(np.float32), 1e-3)
    obs = np.isfinite(y_raw)
    y_z = np.clip(np.where(obs, (y_raw - med[None, :]) / scale[None, :], 0.0), -10.0, 10.0).astype(np.float32)

    task_counts = obs.sum(axis=0).astype(np.float32)
    task_w = np.clip((3000.0 / np.maximum(task_counts, 100.0)) ** 0.30, 0.4, 2.5).astype(np.float32)
    for j, c in enumerate(task_cols):
        cl = c.lower()
        if any(k in cl for k in (
            "ppb_human", "mdck", "microsome", "herg", "kcnh2", "cyp3a4", "cyp2d6", "cyp2c9",
            "cp3a4", "cp2d6", "cp2c9", "aofa", "aofb", "hyes", "mdr1", "abcg2", "caco",
            "pampa", "logd74", "cell-prolif", "pgi50", "renal", "clearance", "half-life", "pld50",
        )):
            task_w[j] *= 2.5
    task_w_t = torch.from_numpy(task_w).to(dev)

    print(f"Tokenizing {n_mols:,} Mega-OneADMET SMILES for MoLFormer-XL...", flush=True)
    ids_list = []
    for st in range(0, n_mols, 50000):
        ids_list.extend(tok(smis[st : st + 50000], padding=False, truncation=True, max_length=202)["input_ids"])
    lens = np.array([len(x) for x in ids_list], dtype=np.int32)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 2

    backbone = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
    model = MoLFormerMultiTask(backbone, out_dim=n_tasks, with_tier=False, drop=0.12).to(dev)

    rng = np.random.default_rng(42)
    perm_all = rng.permutation(n_mols)
    mon_idx, tr_idx = perm_all[:4000], perm_all[4000:]

    epochs = 4
    bs = 256
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 1.0e-4, "weight_decay": 1e-2},
            {"params": list(model.head.parameters()) + list(model.reg_out.parameters()), "lr": 1.0e-3, "weight_decay": 1e-3},
        ]
    )
    total_steps = epochs * ((len(tr_idx) + bs - 1) // bs)
    warmup = max(1, int(total_steps * 0.08))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / warmup
        prog = float(step - warmup) / max(total_steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    y_z_t = torch.from_numpy(y_z)
    obs_t = torch.from_numpy(obs.astype(np.float32))

    def _collate(indices: np.ndarray):
        seqs = [ids_list[int(i)] for i in indices]
        ml = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long)
        for r, seq in enumerate(seqs):
            L = len(seq)
            inp[r, :L] = torch.tensor(seq, dtype=torch.long)
            msk[r, :L] = 1
        return inp.to(dev, non_blocking=True), msk.to(dev, non_blocking=True)

    print(f"Pretraining MoLFormer-XL on {len(tr_idx):,} Mega-OneADMET mols x {n_tasks} tasks ({epochs} ep) ...", flush=True)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        order = tr_idx[np.argsort(lens[tr_idx] + rng.integers(-6, 7, size=len(tr_idx)))]
        batches = [order[i : i + bs] for i in range(0, len(order), bs)]
        rng.shuffle(batches)
        lsum = 0.0
        for bi in batches:
            inp, msk = _collate(bi)
            yb, mb = y_z_t[bi].to(dev, non_blocking=True), obs_t[bi].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = model(inp, msk)
                err = F.smooth_l1_loss(pred, yb, reduction="none", beta=0.5)
                wm = mb * task_w_t[None, :]
                loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            lsum += float(loss.item())

        model.eval()
        me, mc = 0.0, 0.0
        with torch.no_grad():
            for st in range(0, len(mon_idx), 256):
                bi = mon_idx[st : st + 256]
                inp, msk = _collate(bi)
                yb, mb = y_z_t[bi].to(dev), obs_t[bi].to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred, _ = model(inp, msk)
                me += float((torch.abs(pred.float() - yb) * mb).sum().item())
                mc += float(mb.sum().item())
        print(f"  Mega-MoLFormer Ep {ep}/{epochs} | loss={lsum/len(batches):.4f} | mon_zMAE={me/max(mc,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    sd_out = {k: v.cpu() for k, v in model.backbone.state_dict().items()}
    torch.save(sd_out, MEGA_BB_CKPT)

    # Extract 4x TTA Mega-OneADMET predictions & embeddings for all 9,298 PhareBio mols
    data = load_canonical_data()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    preds_acc = np.zeros((len(all_smis), n_tasks), dtype=np.float64)
    embs_acc = np.zeros((len(all_smis), model.backbone.config.hidden_size), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for tta_i in range(4):
            cur = all_smis if tta_i == 0 else [
                Chem.MolToSmiles(Chem.MolFromSmiles(s), doRandom=True, canonical=False) if Chem.MolFromSmiles(s) else s
                for s in all_smis
            ]
            for st in range(0, len(cur), 256):
                be = tok(cur[st : st + 256], padding=True, truncation=True, max_length=202, return_tensors="pt")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, h = model(be["input_ids"].to(dev), be["attention_mask"].to(dev))
                preds_acc[st : st + 256] += (pz.float().cpu().numpy() * scale[None, :] + med[None, :]) / 4.0
                embs_acc[st : st + 256] += h.float().cpu().numpy() / 4.0
    np.savez_compressed(MEGA_FEATS_OUT, preds=preds_acc.astype(np.float32), emb=embs_acc.astype(np.float16), task_names=np.array(task_cols))
    print(f"Saved {MEGA_FEATS_OUT} ({time.monotonic()-t0:.1f}s)", flush=True)
    del model, ids_list, y_z_t, obs_t, df
    gc.collect()
    torch.cuda.empty_cache()
    return sd_out


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)
    mega_sd = _pretrain_mega_molformer(dev, tok)

    data = load_canonical_data()
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    # Pre-build 10 randomized SMILES variants per molecule for training augmentation & 8x TTA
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
                    pz, tl, _ = model(inp, msk)
                rc.append(pz.float() * sc_t + med_t)
                pc.append(F.softmax(tl.float(), dim=-1))
            r_acc += torch.cat(rc).cpu().numpy() / n_tta
            p_acc += torch.cat(pc).cpu().numpy() / n_tta
        r_acc[:, 3] = np.clip(np.expm1(np.clip(r_acc[:, 3], -1.0, 5.0)), 0.0, 99.0)
        return r_acc.astype(np.float32), p_acc.astype(np.float32)

    tgt_w_t = torch.tensor([1.30, 1.15, 1.00, 1.40, 0.55], dtype=torch.float32, device=dev)
    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 22, 64
    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=700 + k)

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.4 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)

        lo_all = data["L"][tr_idx].copy()
        hi_all = data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.70
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx]
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))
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

            torch.manual_seed(42 + 100 * k + s)
            rng = np.random.default_rng(42 + 100 * k + s)
            bb = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
            bb.load_state_dict(mega_sd)
            model = MoLFormerMultiTask(bb, out_dim=5, with_tier=True, drop=0.22).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.backbone.parameters(), "lr": 8e-5, "weight_decay": 1.5e-2},
                    {"params": list(model.head.parameters()) + list(model.reg_out.parameters()) + list(model.tier_out.parameters()), "lr": 7e-4, "weight_decay": 1.5e-2},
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
                        pz, tl, _ = model(inp, msk)
                        err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz), torch.zeros_like(pz)) + torch.where(
                            hh_t[bi_t], F.relu(pz - hi_z[bi_t]), torch.zeros_like(pz)
                        )
                        denom = wt_t[bi_t].sum(dim=0).clamp(min=1e-4)
                        loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / denom)).sum()
                        mt = ty_t[bi_t] >= 0
                        if mt.any():
                            loss = loss + 0.15 * F.cross_entropy(tl[mt], ty_t[bi_t][mt])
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
        print(f"  molformer_mega_ft_tta8 fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), oof_pr[nov_idx][mhn].argmax(1)))
    dt = time.monotonic() - t0
    print(format_metrics_line("molformer_mega_ft_tta8", m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
    save_model_preds(
        "molformer_mega_ft_tta8", oof[nov_idx], te_reg.astype(np.float32),
        herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32),
    )


if __name__ == "__main__":
    main()
