"""Continually pretrain MoLFormer-XL (44.4M Rotary SMILES Transformer) on clean leak-free OneADMET (97.8k mols x 54 tasks).

Produces:
  1. cache/oneadmet_molformer.pt       : ADMET-pretrained MoLFormer-XL weights for end-to-end PhareBio fine-tuning + SMILES TTA!
  2. cache/oneadmet_molformer_feats.npz:
     - preds (9298, 54): 3rd independent model family's predicted experimental ADMET profile (averaged over 4x SMILES TTA!)
     - emb   (9298, 768): ADMET-adapted MoLFormer-XL representations (averaged over 4x SMILES TTA!)
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from transformers import AutoModel, AutoTokenizer

from eval_utils import CACHE_DIR, load_canonical_data
from src.config import MODELS_DIR

RDLogger.DisableLog("rdApp.*")
MF_DIR = MODELS_DIR / "foundation" / "molformer-xl"


def _rand_smiles(smi: str, rng: np.random.Generator) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    return Chem.MolToSmiles(m, doRandom=True, canonical=False)


class OneADMETMoLFormer(nn.Module):
    def __init__(self, backbone: nn.Module, n_tasks: int, drop: float = 0.15):
        super().__init__()
        self.backbone = backbone
        d = backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(drop),
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d, n_tasks),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.pooler_output
        return self.head(h), h


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(CACHE_DIR / "oneadmet_clean.parquet")
    task_cols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw = df[task_cols].to_numpy(dtype=np.float32)
    smis = df["SMILES"].astype(str).tolist()
    n_mols, n_tasks = y_raw.shape

    med = np.nanmedian(y_raw, axis=0).astype(np.float32)
    mad = np.nanmean(np.abs(y_raw - med[None, :]), axis=0).astype(np.float32)
    scale = np.maximum(mad, 1e-3)
    obs = np.isfinite(y_raw)
    y_z = np.clip(np.where(obs, (y_raw - med[None, :]) / scale[None, :], 0.0), -10.0, 10.0).astype(np.float32)

    task_counts = obs.sum(axis=0).astype(np.float32)
    task_w = np.clip((3000.0 / np.maximum(task_counts, 100.0)) ** 0.35, 0.5, 2.5).astype(np.float32)
    for j, c in enumerate(task_cols):
        cl = c.lower()
        if any(k in cl for k in ("ppb_human", "mdck", "microsome", "herg", "kcnh2", "cyp3a4", "cyp2d6", "cyp2c9", "mdr1", "abcg2", "caco", "pampa", "logd74", "cell-prolif", "pgi50", "renal")):
            task_w[j] *= 1.5
    task_w_t = torch.from_numpy(task_w).to(dev)

    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)
    backbone = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
    model = OneADMETMoLFormer(backbone, n_tasks=n_tasks, drop=0.15).to(dev)

    # Pre-tokenize once (fast, max_len=202)
    t1 = time.monotonic()
    enc = tok(smis, padding=False, truncation=True, max_length=202)
    ids_list = enc["input_ids"]
    lens = np.array([len(x) for x in ids_list], dtype=np.int32)
    print(f"Tokenized {n_mols:,} OneADMET SMILES in {time.monotonic()-t1:.1f}s (max_len={lens.max()}, p99={int(np.percentile(lens, 99))})", flush=True)

    rng = np.random.default_rng(42)
    perm_all = rng.permutation(n_mols)
    n_mon = min(3000, n_mols // 25)
    mon_idx = perm_all[:n_mon]
    tr_idx = perm_all[n_mon:]

    epochs = 6
    batch_size = 256
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 1.2e-4, "weight_decay": 1e-2},
            {"params": model.head.parameters(), "lr": 1.0e-3, "weight_decay": 1e-3},
        ]
    )
    total_steps = epochs * ((len(tr_idx) + batch_size - 1) // batch_size)
    warmup = int(total_steps * 0.08)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / max(warmup, 1)
        prog = float(step - warmup) / max(total_steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 2

    def _collate(indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        batch_ids = [ids_list[i] for i in indices]
        ml = max(len(x) for x in batch_ids)
        inp = torch.full((len(batch_ids), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(batch_ids), ml), dtype=torch.long)
        for r, seq in enumerate(batch_ids):
            L = len(seq)
            inp[r, :L] = torch.tensor(seq, dtype=torch.long)
            msk[r, :L] = 1
        return inp.to(dev, non_blocking=True), msk.to(dev, non_blocking=True)

    y_z_t = torch.from_numpy(y_z)
    obs_t = torch.from_numpy(obs.astype(np.float32))

    print(f"Pretraining MoLFormer-XL on {len(tr_idx):,} clean OneADMET mols x {n_tasks} tasks ({epochs} epochs) ...", flush=True)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        # Length-bucketed mega-batches with noise for 3x faster zero-waste padding!
        noisy_len = lens[tr_idx] + rng.integers(-8, 9, size=len(tr_idx))
        order = tr_idx[np.argsort(noisy_len)]
        batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
        rng.shuffle(batches)

        lsum = 0.0
        for bi in batches:
            inp, msk = _collate(bi)
            yb = y_z_t[bi].to(dev, non_blocking=True)
            mb = obs_t[bi].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pred, _ = model(inp, msk)
                err = F.smooth_l1_loss(pred, yb, reduction="none", beta=0.5)
                wm = mb * task_w_t[None, :]
                loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
            lsum += float(loss.item())

        model.eval()
        mon_err, mon_cnt = 0.0, 0.0
        with torch.inference_mode():
            for start in range(0, len(mon_idx), 256):
                bi = mon_idx[start : start + 256]
                inp, msk = _collate(bi)
                yb = y_z_t[bi].to(dev)
                mb = obs_t[bi].to(dev)
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pred, _ = model(inp, msk)
                mon_err += float((torch.abs(pred.float() - yb) * mb).sum().item())
                mon_cnt += float(mb.sum().item())
        print(
            f"  Epoch {ep}/{epochs} | train_loss={lsum/len(batches):.4f} | "
            f"mon_zMAE={mon_err/max(mon_cnt,1):.4f} ({time.monotonic()-te0:.1f}s)",
            flush=True,
        )

    # Save ADMET-pretrained MoLFormer-XL backbone weights!
    ckpt_out = CACHE_DIR / "oneadmet_molformer_backbone.pt"
    torch.save({k: v.cpu() for k, v in model.backbone.state_dict().items()}, ckpt_out)
    print(f"Saved ADMET-pretrained MoLFormer-XL backbone -> {ckpt_out}", flush=True)

    # Extract 4x SMILES-TTA predicted ADMET profiles & 768-d embeddings for all 9,298 Phare Bio mols
    data = load_canonical_data()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    n_pb = len(all_smis)
    preds_acc = np.zeros((n_pb, n_tasks), dtype=np.float64)
    embs_acc = np.zeros((n_pb, model.backbone.config.hidden_size), dtype=np.float64)
    n_tta = 4

    model.eval()
    with torch.inference_mode():
        for tta_i in range(n_tta):
            cur_smis = all_smis if tta_i == 0 else [_rand_smiles(s, rng) for s in all_smis]
            for start in range(0, n_pb, 256):
                batch_s = cur_smis[start : start + 256]
                be = tok(batch_s, padding=True, truncation=True, max_length=202, return_tensors="pt")
                inp = be["input_ids"].to(dev)
                msk = be["attention_mask"].to(dev)
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    p_z, h = model(inp, msk)
                preds_acc[start : start + 256] += (p_z.float().cpu().numpy() * scale[None, :] + med[None, :]) / n_tta
                embs_acc[start : start + 256] += h.float().cpu().numpy() / n_tta

    assert np.isfinite(preds_acc).all() and np.isfinite(embs_acc).all()
    out_path = CACHE_DIR / "oneadmet_molformer_feats.npz"
    np.savez_compressed(
        out_path,
        preds=preds_acc.astype(np.float32),
        emb=embs_acc.astype(np.float16),
        task_names=np.array(task_cols),
    )
    print(f"Saved {out_path}: preds={preds_acc.shape}, emb={embs_acc.shape} (total {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
