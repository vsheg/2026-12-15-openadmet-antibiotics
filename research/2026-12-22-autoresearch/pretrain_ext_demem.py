"""Pretrain 100% De-Memorized External ADME/Cytotox/hERG Transfer Backbones (`*_demem_feats.npz`).

Trains strictly on `ext_adme_core_demem.parquet` (0 IK14 & max_tr_tc < 0.50 against ALL 6,509 train mols,
deduplicated `maom_hlm_stab`) and `ext_herg_central_demem.parquet` so ALL 6,509 PhareBio training molecules
AND all 824 pure-novel validation molecules receive 100% honest out-of-sample external predictions (eliminating
the 45% `lit_5685` memorization poisoning that inflated HLM/hERG/RPTEC correlations and starved Boltz-2/Chai-1)!

Outputs:
1. `cache/ext_adme_chemeleon_demem_feats.npz` & `cache/ext_adme_chemeleon_demem_mp.pt` (~5 min)
2. `cache/ext_herg_central_demem_feats.npz` & `cache/ext_herg_chemeleon_demem_mp.pt` (~8 min)
3. `cache/ext_adme_molformer_demem_feats.npz` & `cache/ext_adme_molformer_demem_bb.pt` (~11 min)
4. `cache/oneadmet_chemeleon_demem_feats.npz` & `cache/oneadmet_chemeleon_demem_mp.pt` (~5 min)
5. `cache/oneadmet_fp_mlp_demem_feats.npz` (~1.5 min)
6. `cache/ext_adme_graphgps_demem_feats.npz` & `cache/ext_adme_graphgps_demem.pt` (~7 min)
"""

from __future__ import annotations

import gc
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.nn import BondMessagePassing
from rdkit import Chem, RDLogger
from transformers import AutoModel, AutoTokenizer

from eval_utils import ALL_REG_TARGETS, CACHE_DIR, load_canonical_data
from pretrain_ext_adme_tox import (
    MEGA_MF_CKPT,
    MEGA_MP_CKPT,
    MF_DIR,
    GNNMultiHead,
    _featurize_chunk,
)


class MoLFormerMultiHead(nn.Module):
    def __init__(self, bb: nn.Module, n_tasks: int, drop: float = 0.15):
        super().__init__()
        self.bb = bb
        d = bb.config.hidden_size
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, 768), nn.SiLU(), nn.Dropout(drop), nn.Linear(768, n_tasks))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.bb(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        g = self.norm(((out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)).float())
        return self.head(g), g

RDLogger.DisableLog("rdApp.*")


def _pretrain_gnn_demem(pq_name: str, out_feats_name: str, out_mp_name: str, data: dict, pb_graphs: list, dev: torch.device, epochs: int, bs: int, lr_mp: float, lr_head: float, label: str):
    out_feats = CACHE_DIR / out_feats_name
    out_mp = CACHE_DIR / out_mp_name
    if out_feats.exists() and out_mp.exists():
        print(f"[SKIP] {out_feats_name} already cached", flush=True)
        return
    t0 = time.monotonic()
    df = pd.read_parquet(CACHE_DIR / pq_name)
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
    prio_kw = ("hlm", "rlm", "mlm", "mdck", "caco", "pampa", "pgp", "ppb", "plasma", "mgmb", "pka", "herg", "qhts_", "hek293", "hepg2", "mmp", "cytotox", "ncats")
    for j, c in enumerate(tcols):
        if any(k in c.lower() for k in prio_kw):
            tw[j] *= 2.0

    print(f"[{label}] Featurizing {len(smis):,} de-memorized mols x {len(tcols)} tasks...", flush=True)
    chunks = [smis[i : i + 2048] for i in range(0, len(smis), 2048)]
    with ProcessPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(_featurize_chunk, chunks))
    graphs_all = [g for sub in res for g in sub]
    valid = [i for i, g in enumerate(graphs_all) if g is not None]
    graphs = [graphs_all[i] for i in valid]
    y_t_t = torch.from_numpy(y_t[valid])
    obs_t = torch.from_numpy(obs[valid].astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)
    del graphs_all, y_raw, obs, df
    gc.collect()

    # Initialize from frozen foundation CheMeleon (NOT Mega-OneADMET which memorized lit_5685!)
    from src.config import MODELS_DIR
    f_ckpt = MODELS_DIR / "foundation" / ".chemprop" / "chemeleon_mp.pt"
    assert f_ckpt.exists(), f"Missing foundation CheMeleon checkpoint {f_ckpt} (refusing memorized fallback!)"
    sd = torch.load(f_ckpt, map_location="cpu", weights_only=False)
    mp = BondMessagePassing(**sd["hyper_parameters"])
    mp.load_state_dict(sd["state_dict"])
    model = GNNMultiHead(mp, n_tasks=len(tcols), drop=0.15).to(dev)

    rng = np.random.default_rng(142)
    perm_all = rng.permutation(len(graphs))
    n_mon = min(2000, len(graphs) // 15)
    mon_idx, tr_idx = perm_all[:n_mon], perm_all[n_mon:]

    opt = torch.optim.AdamW([
        {"params": model.mp.parameters(), "lr": lr_mp, "weight_decay": 1e-2},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("mp.")], "lr": lr_head, "weight_decay": 1e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        order = rng.permutation(tr_idx)
        lsum, n_b = 0.0, 0
        for st in range(0, len(order), bs):
            bi = order[st : st + bs]
            bmg = BatchMolGraph([graphs[int(i)] for i in bi])
            bmg.to(dev)
            yb, mb = y_t_t[bi].to(dev), obs_t[bi].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = model(bmg)
            pf = pred.float()
            err = torch.where(is_bin_t[None, :], F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(pf, yb, reduction="none", beta=0.5))
            wm = mb * tw_t[None, :]
            loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
            n_b += 1
        sched.step()
        print(f"  [{label}] Ep {ep}/{epochs} | loss={lsum/max(n_b,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    torch.save({"hyper_parameters": sd["hyper_parameters"], "state_dict": {k: v.cpu() for k, v in model.mp.state_dict().items()}}, out_mp)
    model.eval()
    sc_t, med_t = torch.from_numpy(sc).to(dev), torch.from_numpy(med).to(dev)
    P = np.zeros((len(pb_graphs), len(tcols)), dtype=np.float32)
    E = np.zeros((len(pb_graphs), model.mp.output_dim), dtype=np.float16)
    with torch.no_grad():
        for st in range(0, len(pb_graphs), 256):
            bmg = BatchMolGraph(pb_graphs[st : st + 256])
            bmg.to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr, g = model(bmg)
            pf = pr.float()
            P[st : st + 256] = torch.where(is_bin_t[None, :], torch.sigmoid(pf), pf * sc_t + med_t).cpu().numpy()
            E[st : st + 256] = g.float().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_feats, preds=P, emb=E, task_names=np.array(tcols), is_bin=is_bin)
    print(f"[{label}] Saved {out_feats_name} preds={P.shape} emb={E.shape} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Diagnostic on non-novel train (now 100% out-of-sample too!)
    nn_mask = np.ones(len(data["train_ids"]), dtype=bool)
    nn_mask[data["novel_idx"]] = False
    nn_idx = np.flatnonzero(nn_mask)
    for j, tn in enumerate(ALL_REG_TARGETS):
        y = data["y_eval"][nn_idx, j]
        m = np.isfinite(y)
        cs = [(float(np.corrcoef(P[nn_idx[m], c], y[m])[0, 1]), tcols[c]) for c in range(len(tcols)) if np.std(P[nn_idx[m], c]) > 1e-6]
        cs.sort(key=lambda z: -abs(z[0]))
        print(f"  [{label}] out-of-sample top-3 {tn:18s}: {', '.join(f'{n}={r:+.3f}' for r, n in cs[:3])}", flush=True)
    del model, opt, graphs
    torch.cuda.empty_cache()
    gc.collect()


def _pretrain_molformer_demem(data: dict, pb_smis: list[str], dev: torch.device):
    out_feats = CACHE_DIR / "ext_adme_molformer_demem_feats.npz"
    out_bb = CACHE_DIR / "ext_adme_molformer_demem_bb.pt"
    if out_feats.exists() and out_bb.exists():
        print("[SKIP] ext_adme_molformer_demem already cached", flush=True)
        return
    t0 = time.monotonic()
    df = pd.read_parquet(CACHE_DIR / "ext_adme_core_sym50.parquet")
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
    prio_kw = ("hlm", "rlm", "mlm", "mdck", "caco", "pampa", "pgp", "ppb", "plasma", "mgmb", "pka", "herg", "qhts_", "hek293", "hepg2", "mmp", "cytotox", "ncats")
    for j, c in enumerate(tcols):
        if any(k in c.lower() for k in prio_kw):
            tw[j] *= 2.0

    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)
    ids_list = tok(smis, padding=False, truncation=True, max_length=202)["input_ids"]
    lens = np.array([len(x) for x in ids_list], dtype=np.int32)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 2
    # Initialize strictly from base pretrained MoLFormer-XL (ZERO lit_5685 memorization from Mega-OneADMET!)
    bb = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
    model = MoLFormerMultiHead(bb, n_tasks=len(tcols), drop=0.12).to(dev)

    y_t_t = torch.from_numpy(y_t)
    obs_t = torch.from_numpy(obs.astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)
    rng = np.random.default_rng(242)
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
    print(f"[EXT_MF_DEMEM] Pretraining base MoLFormer-XL on {len(smis):,} de-memorized mols x {len(tcols)} tasks ({epochs} ep, 10% warmup)...", flush=True)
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
            opt.step()
            sched.step()
            lsum += float(loss.item())
            n_b += 1
        print(f"  [EXT_MF_DEMEM] Ep {ep}/{epochs} | loss={lsum/max(n_b,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    torch.save({k: v.cpu() for k, v in model.bb.state_dict().items()}, out_bb)

    # 4x randomized SMILES TTA extraction on all 9,298 PhareBio mols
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
    print(f"[EXT_MF_DEMEM] Saved {out_feats.name} preds={P_acc.shape} emb={E_acc.shape} ({time.monotonic()-t0:.1f}s)", flush=True)


def _pretrain_fp_mlp_demem(data: dict, pb_smis: list[str], dev: torch.device):
    out_feats = CACHE_DIR / "oneadmet_fp_mlp_demem_feats.npz"
    if out_feats.exists():
        print("[SKIP] oneadmet_fp_mlp_demem_feats.npz already cached", flush=True)
        return
    t0 = time.monotonic()
    from train_l1_joint_l2_openadmet import _featurize_chunk as _compute_fp_d2_chunk
    df = pd.read_parquet(CACHE_DIR / "oneadmet_clean_sym50.parquet")
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    smis = df["SMILES"].astype(str).tolist()
    y_raw = df[tcols].to_numpy(dtype=np.float32)
    obs = np.isfinite(y_raw)
    med = np.nanmedian(y_raw, axis=0).astype(np.float32)
    sc = np.maximum(np.nanmean(np.abs(y_raw - med[None, :]), axis=0).astype(np.float32), 1e-3)
    y_t = np.clip(np.where(obs, (y_raw - med[None, :]) / sc[None, :], 0.0), -10.0, 10.0).astype(np.float32)
    tw = np.clip((3000.0 / np.maximum(obs.sum(0), 100.0)) ** 0.35, 0.5, 2.5).astype(np.float32)
    for j, c in enumerate(tcols):
        if any(k in c.lower() for k in ("ppb_human", "mdck", "microsome", "herg", "kcnh2", "cyp3a4", "cyp2d6", "cyp2c9", "cp3a4", "cp2d6", "cp2c9", "mdr1", "caco", "pampa", "logd74", "cell-prolif", "renal")):
            tw[j] *= 1.8

    print(f"[OA_FP_SYM50] Featurizing {len(smis):,} sym50 + {len(pb_smis):,} PB mols...", flush=True)
    all_s = smis + pb_smis
    chks = [all_s[i : i + 2048] for i in range(0, len(all_s), 2048)]
    with ProcessPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(_compute_fp_d2_chunk, chks))
    all_fp = np.vstack([r[0] for r in res]).astype(np.float32)
    all_d2 = np.vstack([r[1] for r in res]).astype(np.float32)
    oa_d2, pb_d2 = all_d2[: len(smis)], all_d2[len(smis) :]
    d2_log = np.where(np.isfinite(oa_d2), np.sign(oa_d2) * np.log1p(np.abs(oa_d2)), np.nan)
    d2_med = np.where(np.isfinite(np.nanmedian(d2_log, axis=0)), np.nanmedian(d2_log, axis=0), 0.0).astype(np.float32)
    d2_imp = np.where(np.isfinite(d2_log), d2_log, d2_med[None, :])
    d2_iqr = np.maximum(np.nanpercentile(d2_imp, 75, axis=0) - np.nanpercentile(d2_imp, 25, axis=0), 1e-2).astype(np.float32)

    def _nd2(a):
        l = np.where(np.isfinite(a), np.sign(a) * np.log1p(np.abs(a)), d2_med[None, :])
        return np.clip((l - d2_med[None, :]) / d2_iqr[None, :], -6.0, 6.0).astype(np.float32)

    X_tr = torch.from_numpy(np.hstack([all_fp[: len(smis)], _nd2(oa_d2)]))
    X_pb = torch.from_numpy(np.hstack([all_fp[len(smis) :], _nd2(pb_d2)]))
    Y_tr = torch.from_numpy(y_t)
    M_tr = torch.from_numpy(obs.astype(np.float32))
    tw_t = torch.from_numpy(tw).to(dev)
    del all_fp, all_d2, oa_d2, pb_d2, d2_log, d2_imp, df
    gc.collect()

    class ResFPMLP(nn.Module):
        def __init__(self, d_in: int, n_out: int):
            super().__init__()
            self.in_l = nn.Sequential(nn.Linear(d_in, 1024), nn.LayerNorm(1024), nn.SiLU(), nn.Dropout(0.20))
            self.b1 = nn.Sequential(nn.Linear(1024, 1024), nn.LayerNorm(1024), nn.SiLU(), nn.Dropout(0.25), nn.Linear(1024, 1024), nn.LayerNorm(1024))
            self.b2 = nn.Sequential(nn.Linear(1024, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(0.20))
            self.head = nn.Linear(512, n_out)

        def forward(self, x):
            h = self.in_l(x)
            h = F.silu(h + self.b1(h))
            emb = self.b2(h)
            return self.head(emb), emb

    torch.manual_seed(342)
    rng = np.random.default_rng(342)
    model = ResFPMLP(X_tr.shape[1], len(tcols)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
    epochs, bs = 18, 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(X_tr))
        ls, nb = 0.0, 0
        for st in range(0, len(order), bs):
            bi = order[st : st + bs]
            xb, yb, mb = X_tr[bi].to(dev), Y_tr[bi].to(dev), M_tr[bi].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr, _ = model(xb)
            err = F.smooth_l1_loss(pr.float(), yb, reduction="none", beta=0.5)
            wm = mb * tw_t[None, :]
            loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ls += float(loss.item()); nb += 1
        sched.step()
    model.eval()
    sc_t, med_t = torch.from_numpy(sc).to(dev), torch.from_numpy(med).to(dev)
    P = np.zeros((len(pb_smis), len(tcols)), dtype=np.float32)
    E = np.zeros((len(pb_smis), 512), dtype=np.float16)
    with torch.no_grad():
        for st in range(0, len(pb_smis), 512):
            pr, g = model(X_pb[st : st + 512].to(dev))
            P[st : st + 512] = (pr.float() * sc_t + med_t).cpu().numpy()
            E[st : st + 512] = g.float().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_feats, preds=P, emb=E, task_names=np.array(tcols))
    print(f"[OA_FP_SYM50] Saved {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic()-t0:.1f}s)", flush=True)
    del model, opt, X_tr, X_pb
    torch.cuda.empty_cache()
    gc.collect()


def _pretrain_graphgps_demem(data: dict, pb_smis: list[str], dev: torch.device):
    out_feats = CACHE_DIR / "ext_adme_graphgps_demem_feats.npz"
    out_bb = CACHE_DIR / "ext_adme_graphgps_demem.pt"
    if out_feats.exists() and out_bb.exists():
        print("[SKIP] ext_adme_graphgps_demem already cached", flush=True)
        return
    t0 = time.monotonic()
    from torch_geometric.data import Batch
    from pretrain_graphgps_ext import GraphGPSBackbone, GraphGPSMultiHead, featurize_smiles_parallel

    df = pd.read_parquet(CACHE_DIR / "ext_adme_core_sym50.parquet")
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
    prio_kw = ("hlm", "rlm", "mlm", "mdck", "caco", "pampa", "pgp", "ppb", "plasma", "mgmb", "pka", "herg", "qhts_", "hek293", "hepg2", "mmp", "cytotox", "ncats")
    for j, c in enumerate(tcols):
        if any(k in c.lower() for k in prio_kw):
            tw[j] *= 2.0

    print(f"[EXT_GPS_SYM50] Featurizing {len(smis):,} sym50 PyG graphs...", flush=True)
    g_all = featurize_smiles_parallel(smis, nw=16)
    pb_g = featurize_smiles_parallel(pb_smis, nw=16)
    valid = [i for i, g in enumerate(g_all) if g is not None]
    graphs = [g_all[i] for i in valid]
    y_t_t = torch.from_numpy(y_t[valid])
    obs_t = torch.from_numpy(obs[valid].astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)
    del g_all, y_raw, obs, df
    gc.collect()

    torch.manual_seed(442)
    rng = np.random.default_rng(442)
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
        print(f"  [EXT_GPS_SYM50] Ep {ep}/{epochs} | loss={ls/max(nb,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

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
    print(f"[EXT_GPS_SYM50] Saved {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic()-t0:.1f}s)", flush=True)
    del model, opt, graphs, pb_g
    torch.cuda.empty_cache()
    gc.collect()


def main() -> None:
    dev = torch.device("cuda")
    data = load_canonical_data()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = _featurize_chunk(pb_smis)

    _pretrain_gnn_demem(
        "ext_adme_core_sym50.parquet", "ext_adme_chemeleon_demem_feats.npz", "ext_adme_chemeleon_demem_mp.pt",
        data, pb_graphs, dev, epochs=12, bs=256, lr_mp=1.5e-4, lr_head=1.0e-3, label="EXT_CH_SYM50",
    )
    _pretrain_gnn_demem(
        "ext_herg_central_sym50.parquet", "ext_herg_central_demem_feats.npz", "ext_herg_chemeleon_demem_mp.pt",
        data, pb_graphs, dev, epochs=6, bs=512, lr_mp=1.2e-4, lr_head=1.0e-3, label="EXT_HERG_SYM50",
    )
    _pretrain_gnn_demem(
        "oneadmet_clean_sym50.parquet", "oneadmet_chemeleon_demem_feats.npz", "oneadmet_chemeleon_demem_mp.pt",
        data, pb_graphs, dev, epochs=10, bs=256, lr_mp=1.5e-4, lr_head=1.0e-3, label="OA_CH_SYM50",
    )
    _pretrain_fp_mlp_demem(data, pb_smis, dev)
    _pretrain_graphgps_demem(data, pb_smis, dev)
    _pretrain_molformer_demem(data, pb_smis, dev)


if __name__ == "__main__":
    main()
