"""End-to-end fine-tuning of ADMET-pretrained MoLFormer-XL with SMILES enumeration & 6x TTA on 7-fold pure-novel Butina.

ZERO outer validation peeking: uses inner 3-fold cluster-disjoint early stopping strictly inside tr_idx_k.
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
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
MF_DIR = MODELS_DIR / "foundation" / "molformer-xl"
OA_MF_CKPT = CACHE_DIR / "oneadmet_molformer_backbone.pt"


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


class PhareBioMoLFormer(nn.Module):
    def __init__(self, backbone: nn.Module, drop: float = 0.25):
        super().__init__()
        self.backbone = backbone
        d = backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(drop),
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.reg_out = nn.Linear(d // 2, 5)
        self.tier_out = nn.Linear(d // 2, 3)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.head(self.backbone(input_ids=input_ids, attention_mask=attention_mask).pooler_output)
        return self.reg_out(h), self.tier_out(h)


def _build_smiles_pool(smis: list[str], n_variants: int = 8) -> list[list[str]]:
    """Pre-generate canonical + (n_variants-1) randomized SMILES per molecule for fast augmentation & TTA."""
    pool: list[list[str]] = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        variants = [s]
        if m is not None:
            for _ in range(n_variants - 1):
                variants.append(Chem.MolToSmiles(m, doRandom=True, canonical=False))
        else:
            variants.extend([s] * (n_variants - 1))
        pool.append(variants)
    return pool


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_canonical_data()
    n_tr = len(data["train_ids"])
    n_te = len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    print(f"Pre-generating 8x SMILES variants for {len(all_smis):,} PhareBio mols ...", flush=True)
    smi_pool = _build_smiles_pool(all_smis, n_variants=8)

    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)
    oa_sd = torch.load(OA_MF_CKPT, map_location="cpu", weights_only=True)

    # Pre-tokenize all 8 variants per molecule once for blazing-fast GPU training & 6x TTA!
    t1 = time.monotonic()
    flat_smis = [v for row in smi_pool for v in row]
    flat_ids = tok(flat_smis, padding=False, truncation=True, max_length=202)["input_ids"]
    tok_pool = [flat_ids[i * 8 : (i + 1) * 8] for i in range(len(all_smis))]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 2
    print(f"Pre-tokenized {len(flat_ids):,} SMILES variants in {time.monotonic()-t1:.1f}s", flush=True)

    def _collate(mol_indices: np.ndarray, var_indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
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
    def _predict_tta(model: nn.Module, mol_idx: np.ndarray, med_t: torch.Tensor, sc_t: torch.Tensor, n_tta: int = 6):
        model.eval()
        reg_acc = np.zeros((len(mol_idx), 5), dtype=np.float64)
        prob_acc = np.zeros((len(mol_idx), 3), dtype=np.float64)
        for v in range(n_tta):
            r_c, p_c = [], []
            for start in range(0, len(mol_idx), 256):
                mi = mol_idx[start : start + 256]
                vi = np.full(len(mi), v, dtype=np.int64)
                inp, msk = _collate(mi, vi)
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pz, tl = model(inp, msk)
                r_c.append(pz.float() * sc_t + med_t)
                p_c.append(F.softmax(tl.float(), dim=-1))
            reg_acc += torch.cat(r_c).cpu().numpy() / n_tta
            prob_acc += torch.cat(p_c).cpu().numpy() / n_tta
        return reg_acc.astype(np.float32), prob_acc.astype(np.float32)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_probs = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_probs = np.zeros((n_te, 3), dtype=np.float64)

    n_inner = 3
    epochs = 14
    bs = 64

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=200 + k)

        lo_all = data["L"][tr_idx]
        hi_all = data["U"][tr_idx]
        w_all = data["W"][tr_idx]
        y_ev_all = data["y_eval"][tr_idx]
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        va_r_bag = np.zeros((len(va_idx), 5), dtype=np.float64)
        te_r_bag = np.zeros((n_te, 5), dtype=np.float64)
        va_p_bag = np.zeros((len(va_idx), 3), dtype=np.float64)
        te_p_bag = np.zeros((n_te, 3), dtype=np.float64)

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
            y_in_va = y_ev_all[in_va]
            tier_in_va = tier_all[in_va]

            torch.manual_seed(42 + 100 * k + s)
            rng = np.random.default_rng(42 + 100 * k + s)

            backbone = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
            backbone.load_state_dict(oa_sd)
            model = PhareBioMoLFormer(backbone, drop=0.25).to(dev)
            opt = torch.optim.AdamW(
                [
                    {"params": model.backbone.parameters(), "lr": 5e-5, "weight_decay": 1e-2},
                    {"params": list(model.head.parameters()) + list(model.reg_out.parameters()) + list(model.tier_out.parameters()), "lr": 5e-4, "weight_decay": 1e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-6)

            best_err = np.full(5, np.inf, dtype=np.float64)
            best_ce = np.inf
            best_va_r = np.zeros((len(va_idx), 5), dtype=np.float32)
            best_te_r = np.zeros((n_te, 5), dtype=np.float32)
            best_va_p = np.full((len(va_idx), 3), 1.0 / 3.0, dtype=np.float32)
            best_te_p = np.full((n_te, 3), 1.0 / 3.0, dtype=np.float32)

            in_tr_mols = tr_idx[in_tr]
            in_va_mols = tr_idx[in_va]

            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(in_tr))
                var_draw = rng.integers(0, 8, size=len(in_tr))
                for start in range(0, len(in_tr), bs):
                    bi = perm[start : start + bs]
                    inp, msk = _collate(in_tr_mols[bi], var_draw[bi])
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pred_z, t_log = model(inp, msk)
                        err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pred_z), torch.zeros_like(pred_z)) + torch.where(
                            hh_t[bi_t], F.relu(pred_z - hi_z[bi_t]), torch.zeros_like(pred_z)
                        )
                        obs = (wt_t[bi_t] > 0).sum(dim=0).clamp(min=1).float()
                        loss = ((wt_t[bi_t] * err).sum(dim=0) / obs).sum()
                        mt = ty_t[bi_t] >= 0
                        if mt.any():
                            loss = loss + 0.12 * F.cross_entropy(t_log[mt], ty_t[bi_t][mt])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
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
        print(f"  molformer_oa_ft_tta fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    oof_nov = oof[nov_idx]
    m = evaluate_novel_oof(oof_nov, data)
    dt = time.monotonic() - t0
    print(format_metrics_line("molformer_oa_ft_tta", m, sec=dt), flush=True)
    save_model_preds(
        "molformer_oa_ft_tta",
        oof_nov,
        te_reg.astype(np.float32),
        herg_probs_novel=oof_probs[nov_idx],
        herg_probs_test=te_probs.astype(np.float32),
    )


if __name__ == "__main__":
    main()
