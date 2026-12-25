"""Pretrain 3 Orthogonal Wave-G Backbones on Expanded `ext_adme_plus_cf85.parquet` (~78k mols x ~490 tasks, 0 IK14 & Tc < 0.85!).

Outputs (~12 min total GPU):
1. `cache/ext_adme_plus_chemeleon_cf85_feats.npz` & `_mp.pt` (CheMeleon D-MPNN, ~2.5 min)
2. `cache/ext_adme_plus_molformer_cf85_feats.npz` & `_bb.pt` (Base MoLFormer-XL + 10% warmup + 4x TTA, ~3 min)
3. `cache/ext_adme_plus_graphgps_cf85_feats.npz` & `.pt`     (6-Layer PyG GraphGPS, ~6 min)
"""

from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from torch_geometric.data import Batch
from transformers import AutoModel, AutoTokenizer

from eval_utils import CACHE_DIR, load_canonical_data
from pretrain_ext_adme_tox import MF_DIR, _featurize_chunk
from pretrain_ext_demem import MoLFormerMultiHead, _pretrain_gnn_demem
from pretrain_graphgps_ext import GraphGPSBackbone, GraphGPSMultiHead, featurize_smiles_parallel

RDLogger.DisableLog("rdApp.*")


def _pretrain_mf_plus(pb_smis: list[str], dev: torch.device) -> None:
    out_feats = CACHE_DIR / "ext_adme_plus_molformer_cf85_feats.npz"
    out_bb = CACHE_DIR / "ext_adme_plus_molformer_cf85_bb.pt"
    if out_feats.exists() and out_bb.exists():
        print("[SKIP] ext_adme_plus_molformer_cf85 already cached", flush=True)
        return
    t0 = time.monotonic()
    df = pd.read_parquet(CACHE_DIR / "ext_adme_plus_cf85.parquet")
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    smis = df["SMILES"].astype(str).tolist()
    y_raw = df[tcols].to_numpy(dtype=np.float32)
    obs = np.isfinite(y_raw)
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
    tw = np.clip((1500.0 / np.maximum(cnts, 50.0)) ** 0.30, 0.4, 2.5).astype(np.float32)
    prio_kw = ("hlm", "rlm", "mlm", "mdck", "caco", "pampa", "pgp", "ppb", "plasma", "mgmb", "pka", "herg", "qhts_", "hek293", "hepg2", "mmp", "cytotox", "ncats", "octant", "atg_", "bsk_", "dili")
    for j, c in enumerate(tcols):
        if any(k in c.lower() for k in prio_kw):
            tw[j] *= 2.0

    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)
    ids_list = tok(smis, padding=False, truncation=True, max_length=202)["input_ids"]
    lens = np.array([len(x) for x in ids_list], dtype=np.int32)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 2
    bb = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
    model = MoLFormerMultiHead(bb, n_tasks=len(tcols), drop=0.12).to(dev)
    y_t_t, obs_t = torch.from_numpy(y_t), torch.from_numpy(obs.astype(np.float32))
    is_bin_t, tw_t = torch.from_numpy(is_bin).to(dev), torch.from_numpy(tw).to(dev)
    rng = np.random.default_rng(742)
    tr_idx = np.arange(len(smis))
    epochs, bs = 6, 256
    opt = torch.optim.AdamW([
        {"params": model.bb.parameters(), "lr": 6e-5, "weight_decay": 1e-2},
        {"params": list(model.norm.parameters()) + list(model.head.parameters()), "lr": 1e-3, "weight_decay": 1e-3},
    ])
    total_steps = epochs * ((len(tr_idx) + bs - 1) // bs)
    warmup = max(1, int(total_steps * 0.10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (s - warmup) / max(total_steps - warmup, 1)))
    )
    print(f"[EXT_PLUS_MF] Pretraining MoLFormer-XL on {len(smis):,} mols x {len(tcols)} tasks...", flush=True)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        order = tr_idx[np.argsort(lens[tr_idx] + rng.integers(-6, 7, size=len(tr_idx)))]
        batches = [order[i : i + bs] for i in range(0, len(order), bs)]
        rng.shuffle(batches)
        lsum, n_b = 0.0, 0
        for bi in batches:
            seqs = [ids_list[int(i)] for i in bi]
            ml = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
            am = torch.zeros((len(seqs), ml), dtype=torch.long)
            for r, sq in enumerate(seqs):
                ids[r, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                am[r, : len(sq)] = 1
            ids, am = ids.to(dev, non_blocking=True), am.to(dev, non_blocking=True)
            yb, mb = y_t_t[bi].to(dev, non_blocking=True), obs_t[bi].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = model(ids, am)
            pf = pred.float()
            err = torch.where(is_bin_t[None, :], F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(pf, yb, reduction="none", beta=0.5))
            wm = mb * tw_t[None, :]
            loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            lsum += float(loss.item()); n_b += 1
        print(f"  [EXT_PLUS_MF] Ep {ep}/{epochs} | loss={lsum/max(n_b,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    torch.save({k: v.cpu() for k, v in model.bb.state_dict().items()}, out_bb)
    model.eval()
    sc_t, med_t = torch.from_numpy(sc).to(dev), torch.from_numpy(med).to(dev)
    P_acc = np.zeros((len(pb_smis), len(tcols)), dtype=np.float64)
    E_acc = np.zeros((len(pb_smis), 768), dtype=np.float64)
    pb_mols = [Chem.MolFromSmiles(s) for s in pb_smis]
    with torch.no_grad():
        for tta_i in range(4):
            cur_s = pb_smis if tta_i == 0 else [Chem.MolToSmiles(m, doRandom=True, canonical=False) if m is not None else s for m, s in zip(pb_mols, pb_smis, strict=True)]
            for st in range(0, len(cur_s), 256):
                enc = tok(cur_s[st : st + 256], padding=True, truncation=True, max_length=202, return_tensors="pt")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr, g = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
                pf = pr.float()
                P_acc[st : st + 256] += torch.where(is_bin_t[None, :], torch.sigmoid(pf), pf * sc_t + med_t).cpu().numpy() / 4.0
                E_acc[st : st + 256] += g.float().cpu().numpy() / 4.0
    np.savez_compressed(out_feats, preds=P_acc.astype(np.float32), emb=E_acc.astype(np.float16), task_names=np.array(tcols), is_bin=is_bin)
    print(f"[EXT_PLUS_MF] Saved {out_feats.name} preds={P_acc.shape} emb={E_acc.shape} ({time.monotonic()-t0:.1f}s)", flush=True)
    del model, opt; torch.cuda.empty_cache(); gc.collect()


def _pretrain_gps_plus(pb_smis: list[str], dev: torch.device) -> None:
    out_feats = CACHE_DIR / "ext_adme_plus_graphgps_cf85_feats.npz"
    out_bb = CACHE_DIR / "ext_adme_plus_graphgps_cf85.pt"
    if out_feats.exists() and out_bb.exists():
        print("[SKIP] ext_adme_plus_graphgps_cf85 already cached", flush=True)
        return
    t0 = time.monotonic()
    df = pd.read_parquet(CACHE_DIR / "ext_adme_plus_cf85.parquet")
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    smis = df["SMILES"].astype(str).tolist()
    y_raw = df[tcols].to_numpy(dtype=np.float32)
    obs = np.isfinite(y_raw)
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
    tw = np.clip((1500.0 / np.maximum(cnts, 50.0)) ** 0.30, 0.4, 2.5).astype(np.float32)
    prio_kw = ("hlm", "rlm", "mlm", "mdck", "caco", "pampa", "pgp", "ppb", "plasma", "mgmb", "pka", "herg", "qhts_", "hek293", "hepg2", "mmp", "cytotox", "ncats", "octant", "atg_", "bsk_", "dili")
    for j, c in enumerate(tcols):
        if any(k in c.lower() for k in prio_kw):
            tw[j] *= 2.0

    print(f"[EXT_PLUS_GPS] Featurizing {len(smis):,} PyG graphs...", flush=True)
    g_all = featurize_smiles_parallel(smis, nw=16)
    pb_g = featurize_smiles_parallel(pb_smis, nw=16)
    valid = [i for i, g in enumerate(g_all) if g is not None]
    graphs = [g_all[i] for i in valid]
    y_t_t, obs_t = torch.from_numpy(y_t[valid]), torch.from_numpy(obs[valid].astype(np.float32))
    is_bin_t, tw_t = torch.from_numpy(is_bin).to(dev), torch.from_numpy(tw).to(dev)
    del g_all, y_raw, obs, df; gc.collect()

    torch.manual_seed(842)
    rng = np.random.default_rng(842)
    bb = GraphGPSBackbone(d_model=256, n_layers=6, heads=4, drop=0.12)
    model = GraphGPSMultiHead(bb, n_tasks=len(tcols), drop=0.15).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2)
    epochs, bs = 14, 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        order = rng.permutation(len(graphs))
        ls, nb = 0.0, 0
        for st in range(0, len(order), bs):
            bi = order[st : st + bs]
            batch = Batch.from_data_list([graphs[int(i)] for i in bi]).to(dev)
            yb, mb = y_t_t[bi].to(dev), obs_t[bi].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr, _ = model(batch)
            pf = pr.float()
            err = torch.where(is_bin_t[None, :], F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(pf, yb, reduction="none", beta=0.5))
            wm = mb * tw_t[None, :]
            loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ls += float(loss.item()); nb += 1
        sched.step()
        print(f"  [EXT_PLUS_GPS] Ep {ep}/{epochs} | loss={ls/max(nb,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    torch.save({k: v.cpu() for k, v in model.bb.state_dict().items()}, out_bb)
    model.eval()
    sc_t, med_t = torch.from_numpy(sc).to(dev), torch.from_numpy(med).to(dev)
    P = np.zeros((len(pb_g), len(tcols)), dtype=np.float32)
    E = np.zeros((len(pb_g), 256), dtype=np.float16)
    with torch.no_grad():
        for st in range(0, len(pb_g), 256):
            batch = Batch.from_data_list(pb_g[st : st + 256]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr, g = model(batch)
            pf = pr.float()
            P[st : st + 256] = torch.where(is_bin_t[None, :], torch.sigmoid(pf), pf * sc_t + med_t).cpu().numpy()
            E[st : st + 256] = g.float().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_feats, preds=P, emb=E, task_names=np.array(tcols), is_bin=is_bin)
    print(f"[EXT_PLUS_GPS] Saved {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic()-t0:.1f}s)", flush=True)
    del model, opt, graphs, pb_g; torch.cuda.empty_cache(); gc.collect()


def main() -> None:
    dev = torch.device("cuda")
    data = load_canonical_data()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = _featurize_chunk(pb_smis)

    _pretrain_gnn_demem(
        "ext_adme_plus_cf85.parquet", "ext_adme_plus_chemeleon_cf85_feats.npz", "ext_adme_plus_chemeleon_cf85_mp.pt",
        data, pb_graphs, dev, epochs=12, bs=256, lr_mp=1.5e-4, lr_head=1.0e-3, label="EXT_PLUS_CH",
    )
    _pretrain_mf_plus(pb_smis, dev)
    _pretrain_gps_plus(pb_smis, dev)


if __name__ == "__main__":
    main()
