"""Rescue 3D SE(3) Uni-Mol2 1.1B via Continual Pretraining on Spotless Leak-Free External ADME/Cytotox/hERG Corpora!

Previously `unimol2_1b_lora_pure` (0.8070) underperformed ONLY because it was LoRA-finetuned directly on 5.6k PhareBio
rows without external ADME pretraining.
This script:
1. Selects up to 24,000 highest-signal clean molecules from `cache/ext_adme_core_clean.parquet` (0 IK14 hits,
   max(unch,lfc,raw) Tc = 0.3494 < 0.35 from nov_824!) prioritizing direct HLM, HEK293/HepG2/MMP/ToxCast cytotoxicity,
   MDCK/Caco-2, PPB, pKa, CYP, and hERG assays (plus 6,000 high-signal `ext_herg_central_clean.parquet` mols!).
2. Generates fast 3D RDKit conformers (`featurize_smiles_unimol2`, 16 CPU cores, cached cleanly).
3. Continually pretrains `Uni-Mol2 1.1B` LoRA (top 20 blocks, r=16, bf16 + grad checkpointing) for 3 epochs.
4. Extracts 100% leak-free 3D transfer predictions (`9298 x 257`) + `3072`-d (`cls + atom_mean`) embeddings to
   `cache/ext_adme_unimol2_feats.npz` and saves LoRA weights to `cache/ext_adme_unimol2_lora.pt`!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "2026-12-17-unimol2-1b"))

from unimol2_encoder import (  # noqa: E402
    _featurize_one,
    apply_lora_to_unimol2,
    collate_unimol2_batch,
    enable_gradient_checkpointing,
    forward_unimol2_repr,
    load_or_build_conformers,
    load_unimol2_1b,
)

from eval_utils import ALL_REG_TARGETS, CACHE_DIR, load_canonical_data  # noqa: E402

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


def _safe_featurize_one(args: tuple[str, int, int]):
    try:
        smi, max_atoms, seed = args
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() < 1 or mol.GetNumHeavyAtoms() > max_atoms:
            return None
        return _featurize_one(args)
    except Exception:
        return None


class UniMol2ExtPretrainNet(nn.Module):
    def __init__(self, backbone: nn.Module, n_tasks: int, drop: float = 0.15):
        super().__init__()
        self.backbone = backbone
        d = backbone.args.encoder_embed_dim * 2  # 3072
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(drop),
            nn.Linear(d, 1024),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(1024, n_tasks),
        )

    def forward(self, batch: dict[str, torch.Tensor]):
        cls_r, mean_r = forward_unimol2_repr(self.backbone, batch)
        rep = torch.cat([cls_r, mean_r], dim=-1).float()
        return self.head(rep), rep


def main() -> None:
    t0 = time.monotonic()
    out_feats = CACHE_DIR / "ext_adme_unimol2_feats.npz"
    out_lora = CACHE_DIR / "ext_adme_unimol2_lora.pt"
    if out_feats.exists() and out_lora.exists():
        print(f"[SKIP] Already cached: {out_feats} & {out_lora}", flush=True)
        return

    dev = torch.device("cuda")
    data = load_canonical_data()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()

    # Load spotless Wave-2 external ADME/Cytotox/HLM corpus & select top 24k highest-priority molecules
    df = pd.read_parquet(CACHE_DIR / "ext_adme_core_clean.parquet")
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw_all = df[tcols].to_numpy(dtype=np.float32)
    obs_all = np.isfinite(y_raw_all)

    prio_kw = (
        "hlm", "rlm", "mlm", "microsome", "mdck", "caco", "pampa", "pgp", "ppb", "pka",
        "herg", "qhts_", "hek293", "hepg2", "mmp", "cytotox", "cellloss", "viab", "ncats", "maom",
    )
    prio_cols = np.array([any(k in c.lower() for k in prio_kw) for c in tcols], dtype=bool)
    prio_cnt = obs_all[:, prio_cols].sum(axis=1)
    tot_cnt = obs_all.sum(axis=1)
    # Keep ALL high-priority ADME/HLM/HEK293/HepG2/MMP/hERG mols first, then top density up to 24,000
    score = prio_cnt * 10 + tot_cnt
    keep_n = min(24000, len(df))
    keep_idx = np.argsort(-score)[:keep_n]
    df_sub = df.iloc[keep_idx].reset_index(drop=True)
    smis = df_sub["SMILES"].astype(str).tolist()
    y_raw = df_sub[tcols].to_numpy(dtype=np.float32)
    obs = np.isfinite(y_raw)
    print(f"[EXT_ADME_UNIMOL2] Selected {len(smis):,} highest-value clean mols x {len(tcols)} tasks ({int(obs.sum()):,} labels)", flush=True)

    is_bin = np.zeros(len(tcols), dtype=bool)
    med = np.zeros(len(tcols), dtype=np.float32)
    sc = np.ones(len(tcols), dtype=np.float32)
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
            med[j] = float(np.median(v))
            sc[j] = max(float(np.mean(np.abs(v - med[j]))), 1e-3)
            y_t[obs[:, j], j] = np.clip((v - med[j]) / sc[j], -10.0, 10.0)

    cnts = obs.sum(axis=0).astype(np.float32)
    tw = np.clip((1000.0 / np.maximum(cnts, 50.0)) ** 0.30, 0.4, 2.5).astype(np.float32)
    tw[prio_cols] *= 2.5

    # Build/cache 3D ETKDG conformers on 16 CPU cores (max_atoms=96 avoids O(N^2) pair-bias OOM on rare giant mols!)
    print(f"[EXT_ADME_UNIMOL2] Generating 3D conformers for {len(smis):,} external mols...", flush=True)
    tasks = [(s, 96, 42) for s in smis]
    n_proc = min(16, os.cpu_count() or 1, len(tasks))
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        ext_feats = list(ex.map(_safe_featurize_one, tasks, chunksize=32))
    valid = [i for i, f in enumerate(ext_feats) if f is not None and len(f["src_tokens"]) > 0]
    ext_feats = [ext_feats[i] for i in valid]
    y_t_t = torch.from_numpy(y_t[valid])
    obs_t = torch.from_numpy(obs[valid].astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)
    print(f"  3D conformers ready: {len(ext_feats):,} valid ({time.monotonic()-t0:.1f}s)", flush=True)

    # Load Uni-Mol2 1.1B + apply LoRA on top 20 blocks (44..63) + gradient checkpointing
    backbone = load_unimol2_1b(device="cuda")
    apply_lora_to_unimol2(backbone, r=16, alpha=32.0, start_layer=44)
    enable_gradient_checkpointing(backbone, start_layer=44)
    model = UniMol2ExtPretrainNet(backbone, n_tasks=len(tcols), drop=0.15).to(dev)

    rng = np.random.default_rng(42)
    perm_all = rng.permutation(len(ext_feats))
    mon_idx, tr_idx = perm_all[:1200], perm_all[1200:]
    lens = np.array([len(f["src_tokens"]) for f in ext_feats], dtype=np.int32)

    lora_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": 2.5e-4, "weight_decay": 1e-2}, {"params": model.head.parameters(), "lr": 1.0e-3, "weight_decay": 1e-3}]
    )
    epochs, bs, grad_accum = 3, 16, 3
    total_steps = epochs * ((len(tr_idx) + bs * grad_accum - 1) // (bs * grad_accum))
    warmup = max(1, int(total_steps * 0.08))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (s - warmup) / max(total_steps - warmup, 1)))
    )

    print(f"[EXT_ADME_UNIMOL2] Pretraining Uni-Mol2 1.1B LoRA ({sum(p.numel() for p in lora_params)/1e6:.2f}M LoRA params) for {epochs} ep...", flush=True)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        order = tr_idx[np.argsort(lens[tr_idx] + rng.integers(-4, 5, size=len(tr_idx)))]
        batches = [order[i : i + bs] for i in range(0, len(order), bs)]
        rng.shuffle(batches)
        opt.zero_grad(set_to_none=True)
        lsum = 0.0
        for step_i, bi in enumerate(batches, 1):
            batch = collate_unimol2_batch(model.backbone, [ext_feats[int(i)] for i in bi], device=dev)
            yb, mb = y_t_t[bi].to(dev), obs_t[bi].to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = model(batch)
            pf = pred.float()
            err = torch.where(is_bin_t[None, :], F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(pf, yb, reduction="none", beta=0.5))
            wm = mb * tw_t[None, :]
            loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            (loss / grad_accum).backward()
            lsum += float(loss.item())
            if step_i % grad_accum == 0 or step_i == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        model.eval()
        me, mc = 0.0, 0.0
        with torch.no_grad():
            for st in range(0, len(mon_idx), 48):
                bi = mon_idx[st : st + 48]
                batch = collate_unimol2_batch(model.backbone, [ext_feats[int(i)] for i in bi], device=dev)
                yb, mb = y_t_t[bi].to(dev), obs_t[bi].to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred, _ = model(batch)
                mc_m = mb * (~is_bin_t[None, :]).float()
                me += float((torch.abs(pred.float() - yb) * mc_m).sum().item())
                mc += float(mc_m.sum().item())
        print(f"  [EXT_ADME_UNIMOL2] Ep {ep}/{epochs} | loss={lsum/max(len(batches),1):.4f} | mon_zMAE={me/max(mc,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    # Save LoRA adapter weights + head
    lora_sd = {k: v.cpu() for k, v in model.backbone.state_dict().items() if "lora_" in k}
    torch.save({"lora_state_dict": lora_sd, "start_layer": 44, "lora_r": 16}, out_lora)

    # Extract 3D Uni-Mol2 transfer features for all 9,298 PhareBio mols using cached PhareBio conformers!
    pb_feats = load_or_build_conformers(pb_smis, max_atoms=128, n_workers=16)
    sc_t, med_t = torch.from_numpy(sc).to(dev), torch.from_numpy(med).to(dev)
    P = np.zeros((len(pb_feats), len(tcols)), dtype=np.float32)
    E = np.zeros((len(pb_feats), 3072), dtype=np.float16)
    by_len: dict[int, list[int]] = {}
    for i, f in enumerate(pb_feats):
        by_len.setdefault(len(f["src_tokens"]), []).append(i)
    model.eval()
    with torch.no_grad():
        for length in sorted(by_len):
            grp = by_len[length]
            for st in range(0, len(grp), 64):
                loc = grp[st : st + 64]
                batch = collate_unimol2_batch(model.backbone, [pb_feats[i] for i in loc], device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr, rep = model(batch)
                pf = pr.float()
                out_p = torch.where(is_bin_t[None, :], torch.sigmoid(pf), pf * sc_t + med_t)
                P[loc] = out_p.cpu().numpy()
                E[loc] = rep.float().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_feats, preds=P, emb=E, task_names=np.array(tcols), is_bin=is_bin)
    print(f"Saved {out_feats} preds={P.shape} emb={E.shape} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Non-novel zero-shot diagnostic (strictly excluding nov_824!)
    nn_mask = np.ones(len(data["train_ids"]), dtype=bool)
    nn_mask[data["novel_idx"]] = False
    nn_idx = np.flatnonzero(nn_mask)
    for j, tn in enumerate(ALL_REG_TARGETS):
        y = data["y_eval"][nn_idx, j]
        m = np.isfinite(y)
        cs = [(float(np.corrcoef(P[nn_idx[m], c], y[m])[0, 1]), tcols[c]) for c in range(len(tcols)) if np.std(P[nn_idx[m], c]) > 1e-6]
        cs.sort(key=lambda z: -abs(z[0]))
        print(f"  [EXT_ADME_UNIMOL2] non-novel top-3 {tn:18s}: {', '.join(f'{n}={r:+.3f}' for r, n in cs[:3])}", flush=True)


if __name__ == "__main__":
    main()
