"""Wave-F 3D SE(3) `Uni-Mol2 1.1B` Exact-Clone-Free (`cf85`: 0 IK14 & Tc < 0.85 vs ALL 6,509 train) Pretraining!

Adds a genuine 3D atomic-coordinate foundation model (`ext_adme_unimol2_cf85_feats.npz`: 9298 x 256 preds + 9298 x 3072
3D embeddings) strictly trained on `ext_adme_core_cf85.parquet` (ZERO train verbatim memorization, ZERO test peeking!).
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "2026-12-17-unimol2-1b"))

from unimol2_encoder import (  # noqa: E402
    apply_lora_to_unimol2,
    collate_unimol2_batch,
    enable_gradient_checkpointing,
    load_or_build_conformers,
    load_unimol2_1b,
)

from eval_utils import ALL_REG_TARGETS, CACHE_DIR, load_canonical_data  # noqa: E402
from pretrain_unimol2_ext import UniMol2ExtPretrainNet, _safe_featurize_one  # noqa: E402

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.monotonic()
    out_feats = CACHE_DIR / "ext_adme_unimol2_cf85_feats.npz"
    out_lora = CACHE_DIR / "ext_adme_unimol2_cf85_lora.pt"
    if out_feats.exists() and out_lora.exists():
        print(f"[SKIP] Already cached: {out_feats.name}", flush=True)
        return

    dev = torch.device("cuda")
    data = load_canonical_data()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()

    df = pd.read_parquet(CACHE_DIR / "ext_adme_core_cf85.parquet")
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw_all = df[tcols].to_numpy(dtype=np.float32)
    obs_all = np.isfinite(y_raw_all)

    prio_kw = (
        "hlm", "rlm", "mlm", "microsome", "mdck", "caco", "pampa", "pgp", "ppb", "pka",
        "herg", "qhts_", "hek293", "hepg2", "mmp", "cytotox", "cellloss", "viab", "ncats",
    )
    prio_cols = np.array([any(k in c.lower() for k in prio_kw) for c in tcols], dtype=bool)
    score = obs_all[:, prio_cols].sum(axis=1) * 10 + obs_all.sum(axis=1)
    keep_idx = np.argsort(-score)[: min(24000, len(df))]
    df_sub = df.iloc[keep_idx].reset_index(drop=True)
    smis = df_sub["SMILES"].astype(str).tolist()
    y_raw = df_sub[tcols].to_numpy(dtype=np.float32)
    obs = np.isfinite(y_raw)
    print(f"[UNIMOL2_CF85] Selected {len(smis):,} highest-value cf85 mols x {len(tcols)} tasks ({int(obs.sum()):,} labels)", flush=True)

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

    print(f"[UNIMOL2_CF85] Generating 3D conformers for {len(smis):,} cf85 mols...", flush=True)
    tasks = [(s, 96, 142) for s in smis]
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as ex:
        ext_feats = list(ex.map(_safe_featurize_one, tasks, chunksize=32))
    valid = [i for i, f in enumerate(ext_feats) if f is not None and len(f["src_tokens"]) > 0]
    ext_feats = [ext_feats[i] for i in valid]
    y_t_t = torch.from_numpy(y_t[valid])
    obs_t = torch.from_numpy(obs[valid].astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)
    print(f"  3D conformers ready: {len(ext_feats):,} valid ({time.monotonic()-t0:.1f}s)", flush=True)

    backbone = load_unimol2_1b(device="cuda")
    apply_lora_to_unimol2(backbone, r=16, alpha=32.0, start_layer=44)
    enable_gradient_checkpointing(backbone, start_layer=44)
    model = UniMol2ExtPretrainNet(backbone, n_tasks=len(tcols), drop=0.15).to(dev)

    rng = np.random.default_rng(142)
    perm_all = rng.permutation(len(ext_feats))
    mon_idx, tr_idx = perm_all[:1200], perm_all[1200:]
    lens = np.array([len(f["src_tokens"]) for f in ext_feats], dtype=np.int32)

    lora_params = [p for _, p in model.backbone.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": 2.5e-4, "weight_decay": 1e-2},
        {"params": model.head.parameters(), "lr": 1.0e-3, "weight_decay": 1e-3},
    ])
    epochs, bs, grad_accum = 3, 16, 3
    total_steps = epochs * ((len(tr_idx) + bs * grad_accum - 1) // (bs * grad_accum))
    warmup = max(1, int(total_steps * 0.08))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (s - warmup) / max(total_steps - warmup, 1)))
    )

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
        print(f"  [UNIMOL2_CF85] Ep {ep}/{epochs} | loss={lsum/max(len(batches),1):.4f} | mon_zMAE={me/max(mc,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    lora_sd = {k: v.cpu() for k, v in model.backbone.state_dict().items() if "lora_" in k}
    torch.save({"lora_state_dict": lora_sd, "start_layer": 44, "lora_r": 16}, out_lora)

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
                P[loc] = torch.where(is_bin_t[None, :], torch.sigmoid(pf), pf * sc_t + med_t).cpu().numpy()
                E[loc] = rep.float().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_feats, preds=P, emb=E, task_names=np.array(tcols), is_bin=is_bin)
    print(f"Saved {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic()-t0:.1f}s)", flush=True)

    nn_mask = np.ones(len(data["train_ids"]), dtype=bool)
    nn_mask[data["novel_idx"]] = False
    nn_idx = np.flatnonzero(nn_mask)
    for j, tn in enumerate(ALL_REG_TARGETS):
        y = data["y_eval"][nn_idx, j]
        m = np.isfinite(y)
        cs = [(float(np.corrcoef(P[nn_idx[m], c], y[m])[0, 1]), tcols[c]) for c in range(len(tcols)) if np.std(P[nn_idx[m], c]) > 1e-6]
        cs.sort(key=lambda z: -abs(z[0]))
        print(f"  [UNIMOL2_CF85] OOS top-3 {tn:18s}: {', '.join(f'{n}={r:+.3f}' for r, n in cs[:3])}", flush=True)


if __name__ == "__main__":
    main()
