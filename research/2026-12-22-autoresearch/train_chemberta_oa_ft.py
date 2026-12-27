"""Continually pretrain ChemBERTa-77M-MTR on clean OneADMET (97.8k mols x 54 tasks) -> fine-tune on PhareBio with 6x SMILES TTA!

Super fast (~7 min total on RTX 4090) and provides a 4th independent foundation architecture (RoBERTa SMILES MTR).
ZERO outer validation peeking: uses inner 3-fold cluster-disjoint early stopping strictly inside tr_idx_k.
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from transformers import AutoModel, AutoTokenizer

from eval_utils import (
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from src.config import MODELS_DIR

RDLogger.DisableLog("rdApp.*")
CB_DIR = MODELS_DIR / "foundation" / "chemberta-77m-mtr"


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


class ChemBERTaMultiTask(nn.Module):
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
        # Masked mean pooling over token states (stronger than bare CLS for RoBERTa MTR!)
        msk = attention_mask.unsqueeze(-1).float()
        return (out.last_hidden_state * msk).sum(dim=1) / msk.sum(dim=1).clamp(min=1.0)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h_raw = self.encode(input_ids, attention_mask)
        h = self.head(h_raw)
        if self.tier_out is not None:
            return self.reg_out(h), self.tier_out(h), h_raw
        return self.reg_out(h), h_raw


def _pretrain_oneadmet(dev: torch.device, tok) -> tuple[dict, np.ndarray, np.ndarray]:
    ckpt_path = CACHE_DIR / "oneadmet_chemberta_backbone.pt"
    feats_path = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if ckpt_path.exists() and feats_path.exists():
        print("Loaded cached OneADMET-pretrained ChemBERTa-77M-MTR", flush=True)
        return torch.load(ckpt_path, map_location="cpu", weights_only=True), None, None

    t0 = time.monotonic()
    df = pd.read_parquet(CACHE_DIR / "oneadmet_clean.parquet")
    task_cols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw = df[task_cols].to_numpy(dtype=np.float32)
    smis = df["SMILES"].astype(str).tolist()
    n_mols, n_tasks = y_raw.shape

    med = np.nanmedian(y_raw, axis=0).astype(np.float32)
    scale = np.maximum(np.nanmean(np.abs(y_raw - med[None, :]), axis=0).astype(np.float32), 1e-3)
    obs = np.isfinite(y_raw)
    y_z = np.clip(np.where(obs, (y_raw - med[None, :]) / scale[None, :], 0.0), -10.0, 10.0).astype(np.float32)

    task_counts = obs.sum(axis=0).astype(np.float32)
    task_w = np.clip((3000.0 / np.maximum(task_counts, 100.0)) ** 0.35, 0.5, 2.5).astype(np.float32)
    for j, c in enumerate(task_cols):
        cl = c.lower()
        if any(k in cl for k in ("ppb_human", "mdck", "microsome", "herg", "kcnh2", "cyp3a4", "cyp2d6", "cyp2c9", "cp3a4", "cp2d6", "cp2c9", "aofa", "aofb", "hyes", "mdr1", "abcg2", "caco", "pampa", "logd74", "cell-prolif", "pgi50", "renal")):
            task_w[j] *= 1.5
    task_w_t = torch.from_numpy(task_w).to(dev)

    ids_list = tok(smis, padding=False, truncation=True, max_length=256)["input_ids"]
    lens = np.array([len(x) for x in ids_list], dtype=np.int32)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1

    backbone = AutoModel.from_pretrained(CB_DIR, local_files_only=True, use_kernels=False)
    model = ChemBERTaMultiTask(backbone, out_dim=n_tasks, with_tier=False, drop=0.12).to(dev)

    rng = np.random.default_rng(42)
    perm_all = rng.permutation(n_mols)
    mon_idx, tr_idx = perm_all[:3000], perm_all[3000:]

    epochs = 10
    bs = 256
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 2.5e-4, "weight_decay": 1e-2},
            {"params": list(model.head.parameters()) + list(model.reg_out.parameters()), "lr": 1.5e-3, "weight_decay": 1e-3},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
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

    print(f"Pretraining ChemBERTa-77M-MTR on {len(tr_idx):,} clean OneADMET mols x {n_tasks} tasks ({epochs} ep) ...", flush=True)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        order = tr_idx[np.argsort(lens[tr_idx] + rng.integers(-8, 9, size=len(tr_idx)))]
        batches = [order[i : i + bs] for i in range(0, len(order), bs)]
        rng.shuffle(batches)
        lsum = 0.0
        for bi in batches:
            inp, msk = _collate(bi)
            yb, mb = y_z_t[bi].to(dev, non_blocking=True), obs_t[bi].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pred, _ = model(inp, msk)
                err = F.smooth_l1_loss(pred, yb, reduction="none", beta=0.5)
                wm = mb * task_w_t[None, :]
                loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
        sched.step()
        if ep in (1, 5, epochs):
            model.eval()
            me, mc = 0.0, 0.0
            with torch.inference_mode():
                for start in range(0, len(mon_idx), 256):
                    bi = mon_idx[start : start + 256]
                    inp, msk = _collate(bi)
                    yb, mb = y_z_t[bi].to(dev), obs_t[bi].to(dev)
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pred, _ = model(inp, msk)
                    me += float((torch.abs(pred.float() - yb) * mb).sum().item())
                    mc += float(mb.sum().item())
            print(f"  Epoch {ep:2d}/{epochs} | train_loss={lsum/len(batches):.4f} | mon_zMAE={me/max(mc,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    sd_out = {k: v.cpu() for k, v in model.backbone.state_dict().items()}
    torch.save(sd_out, ckpt_path)

    # Extract 4x TTA OneADMET predictions & embeddings for PhareBio
    data = load_canonical_data()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    preds_acc = np.zeros((len(all_smis), n_tasks), dtype=np.float64)
    embs_acc = np.zeros((len(all_smis), model.backbone.config.hidden_size), dtype=np.float64)
    model.eval()
    with torch.inference_mode():
        for tta_i in range(4):
            cur = all_smis if tta_i == 0 else [
                Chem.MolToSmiles(Chem.MolFromSmiles(s), doRandom=True, canonical=False) if Chem.MolFromSmiles(s) else s
                for s in all_smis
            ]
            for start in range(0, len(cur), 256):
                be = tok(cur[start : start + 256], padding=True, truncation=True, max_length=256, return_tensors="pt")
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pz, h = model(be["input_ids"].to(dev), be["attention_mask"].to(dev))
                preds_acc[start : start + 256] += (pz.float().cpu().numpy() * scale[None, :] + med[None, :]) / 4.0
                embs_acc[start : start + 256] += h.float().cpu().numpy() / 4.0
    np.savez_compressed(feats_path, preds=preds_acc.astype(np.float32), emb=embs_acc.astype(np.float16), task_names=np.array(task_cols))
    print(f"Saved {feats_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    return sd_out, preds_acc, embs_acc


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(CB_DIR, local_files_only=True)
    oa_sd, _, _ = _pretrain_oneadmet(dev, tok)

    data = load_canonical_data()
    n_tr = len(data["train_ids"])
    n_te = len(data["test_ids"])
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
        for _ in range(7):
            flat_smis.append(Chem.MolToSmiles(m, doRandom=True, canonical=False) if m else s)
    flat_ids = tok(flat_smis, padding=False, truncation=True, max_length=256)["input_ids"]
    tok_pool = [flat_ids[i * 8 : (i + 1) * 8] for i in range(len(all_smis))]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1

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

    @torch.inference_mode()
    def _predict_tta(model, mol_idx: np.ndarray, med_t, sc_t, n_tta: int = 6):
        model.eval()
        r_acc = np.zeros((len(mol_idx), 5), dtype=np.float64)
        p_acc = np.zeros((len(mol_idx), 3), dtype=np.float64)
        for v in range(n_tta):
            rc, pc = [], []
            for start in range(0, len(mol_idx), 256):
                mi = mol_idx[start : start + 256]
                inp, msk = _collate(mi, np.full(len(mi), v, dtype=np.int64))
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pz, tl, _ = model(inp, msk)
                rc.append(pz.float() * sc_t + med_t)
                pc.append(F.softmax(tl.float(), dim=-1))
            r_acc += torch.cat(rc).cpu().numpy() / n_tta
            p_acc += torch.cat(pc).cpu().numpy() / n_tta
        r_acc[:, 3] = np.expm1(np.clip(r_acc[:, 3], -1.0, 5.0))
        return r_acc.astype(np.float32), p_acc.astype(np.float32)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_probs = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_probs = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 3, 20, 64
    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=400 + k)
        lo_all, hi_all, w_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy(), data["W"][tr_idx].copy()
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig_all = data["y_eval"][tr_idx]
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            in_tr = np.flatnonzero(sub != s)
            in_va = np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)

            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)
            y_in_va, tier_in_va = y_ev_orig_all[in_va], tier_all[in_va]

            torch.manual_seed(42 + 100 * k + s)
            rng = np.random.default_rng(42 + 100 * k + s)
            bb = AutoModel.from_pretrained(CB_DIR, local_files_only=True, use_kernels=False)
            bb.load_state_dict(oa_sd)
            model = ChemBERTaMultiTask(bb, out_dim=5, with_tier=True, drop=0.20).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.backbone.parameters(), "lr": 1.2e-4, "weight_decay": 1e-2},
                    {"params": list(model.head.parameters()) + list(model.reg_out.parameters()) + list(model.tier_out.parameters()), "lr": 8e-4, "weight_decay": 1e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)

            best_err, best_ce = np.full(5, np.inf), np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1/3, dtype=np.float32), np.full((n_te, 3), 1/3, dtype=np.float32)
            in_tr_mols, in_va_mols = tr_idx[in_tr], tr_idx[in_va]

            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(in_tr))
                vdraw = rng.integers(0, 8, size=len(in_tr))
                for start in range(0, len(in_tr), bs):
                    bi = perm[start : start + bs]
                    inp, msk = _collate(in_tr_mols[bi], vdraw[bi])
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pz, tl, _ = model(inp, msk)
                        err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz), torch.zeros_like(pz)) + torch.where(
                            hh_t[bi_t], F.relu(pz - hi_z[bi_t]), torch.zeros_like(pz)
                        )
                        obs = (wt_t[bi_t] > 0).sum(dim=0).clamp(min=1).float()
                        loss = ((wt_t[bi_t] * err).sum(dim=0) / obs).sum()
                        mt = ty_t[bi_t] >= 0
                        if mt.any():
                            loss = loss + 0.12 * F.cross_entropy(tl[mt], ty_t[bi_t][mt])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                    iv_r, iv_p = _predict_tta(model, in_va_mols, med_t, sc_t, n_tta=2)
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
                        ce = float(-np.mean(np.log(np.clip(iv_p[mt, tier_in_va[mt]], 1e-6, 1.0))))
                        if ce < best_ce:
                            best_ce = ce
                            t_imp = True
                    if imp_j or t_imp:
                        ov_r, ov_p = _predict_tta(model, va_idx, med_t, sc_t, n_tta=6)
                        ot_r, ot_p = _predict_tta(model, te_idx, med_t, sc_t, n_tta=6)
                        for j in imp_j:
                            best_va_r[:, j] = ov_r[:, j]
                            best_te_r[:, j] = ot_r[:, j]
                        if t_imp:
                            best_va_p, best_te_p = ov_p, ot_p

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
        print(f"  chemberta_oa_ft_tta fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    m = evaluate_novel_oof(oof[nov_idx], data)
    print(format_metrics_line("chemberta_oa_ft_tta", m, sec=time.monotonic() - t0), flush=True)
    save_model_preds(
        "chemberta_oa_ft_tta", oof[nov_idx], te_reg.astype(np.float32),
        herg_probs_novel=oof_probs[nov_idx], herg_probs_test=te_probs.astype(np.float32),
    )


if __name__ == "__main__":
    main()
