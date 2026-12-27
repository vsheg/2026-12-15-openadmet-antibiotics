"""Pretrain CheMeleon (D-MPNN), GraphGPS, and MoLFormer-XL from base weights on `chembl37_coadd_cf85.parquet`.

Outputs under `research/2026-12-25-coadd-chembl37/cache/`:
  1. `coadd_cb37_chemeleon_cf85_mp.pt` & `coadd_cb37_chemeleon_cf85_feats.npz` (9298 x T preds, 9298 x 2048 emb)
  2. `coadd_cb37_graphgps_cf85.pt`     & `coadd_cb37_graphgps_cf85_feats.npz`  (9298 x T preds, 9298 x 256 emb)
  3. `coadd_cb37_molformer_cf85_bb.pt` & `coadd_cb37_molformer_cf85_feats.npz` (9298 x T preds, 9298 x 768 emb, 4x TTA)
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr
from torch_geometric.data import Batch
from transformers import AutoModel, AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache"
AUTORESEARCH_DIR = EXP_DIR.parent / "2026-12-22-autoresearch"
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

from common import GraphGPSBackbone, featurize_smiles_parallel  # noqa: E402
from eval_utils import ALL_REG_TARGETS, load_canonical_data  # noqa: E402
from src.config import MODELS_DIR  # noqa: E402

RDLogger.DisableLog("rdApp.*")

CHEMELEON_BASE = MODELS_DIR / "foundation" / ".chemprop" / "chemeleon_mp.pt"
MOLFORMER_BASE = MODELS_DIR / "foundation" / "molformer-xl"
DATASET_PQ = CACHE_DIR / "chembl37_coadd_cf85.parquet"

PRIO_KEYWORDS = (
    "hlm", "rlm", "mlm", "hhep", "rhep", "clint", "t12", "rem_pct",
    "mdck", "caco2", "llcpk1", "papp", "er_log10",
    "ppb_human", "ppb_rat", "ppb_mouse", "lfu",
    "herg",
    "hek293", "renal", "kidney", "rbc", "hemolysis", "hepg2", "huh7", "normal_cyto",
    "coadd_hek293", "coadd_rbc", "coadd_pa_efflux",
)


def _featurize_chemprop_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    f = SimpleMoleculeMolGraphFeaturizer()
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        out.append(f(m) if (m is not None and m.GetNumAtoms() > 0) else None)
    return out


def _featurize_chemprop_parallel(smis: list[str], nw: int = 16) -> list:
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res = list(ex.map(_featurize_chemprop_chunk, [smis[i::nw] for i in range(nw)]))
    graphs = [None] * len(smis)
    for wi, chunk in enumerate(res):
        graphs[wi::nw] = chunk
    return graphs


def _prepare_targets(df: pd.DataFrame):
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
    tw = np.clip((2000.0 / np.maximum(cnts, 50.0)) ** 0.30, 0.4, 2.5).astype(np.float32)
    for j, c in enumerate(tcols):
        cl = c.lower()
        if any(k in cl for k in PRIO_KEYWORDS):
            tw[j] *= 2.2

    return smis, tcols, y_t, obs, is_bin, med, sc, tw


def _log_lit_zeroshot(label: str, P: np.ndarray, tcols: list[str], data: dict) -> None:
    """Log top zero-shot Spearman correlates strictly on non-novel training rows (ZERO nov_824 peeking)."""
    n_tr = len(data["train_ids"])
    lit_mask = np.ones(n_tr, dtype=bool)
    lit_mask[data["novel_idx"]] = False
    lit_idx = np.flatnonzero(lit_mask)
    y_lit = data["y_eval"][lit_idx]
    P_lit = P[lit_idx]

    parts = []
    for j, tgt in enumerate(ALL_REG_TARGETS):
        m = np.isfinite(y_lit[:, j])
        best_r, best_name = 0.0, ""
        for c in range(P_lit.shape[1]):
            col = P_lit[m, c]
            if np.isfinite(col).all() and np.std(col) > 1e-6:
                r = float(spearmanr(col, y_lit[m, j]).statistic)
                if abs(r) > abs(best_r):
                    best_r, best_name = r, tcols[c]
        parts.append(f"{tgt}:{best_r:+.3f}({best_name[:22]})")
    print(f"  [{label} lit-only zero-shot] " + " | ".join(parts), flush=True)


class GNNMultiHead(nn.Module):
    def __init__(self, mp: BondMessagePassing, n_tasks: int, drop: float = 0.15):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        self.norm = nn.LayerNorm(mp.output_dim)
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(mp.output_dim, 1024),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(1024, n_tasks),
        )

    def forward(self, bmg: BatchMolGraph):
        g = self.norm(self.agg(self.mp(bmg), bmg.batch))
        return self.head(g), g


class GraphGPSMultiHead(nn.Module):
    def __init__(self, bb: GraphGPSBackbone, n_tasks: int, drop: float = 0.15):
        super().__init__()
        self.bb = bb
        d = bb.d_model
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(d, 512),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(512, n_tasks),
        )

    def forward(self, batch: Batch):
        g = self.norm(self.bb(batch))
        return self.head(g), g


class MoLFormerMultiHead(nn.Module):
    def __init__(self, bb: nn.Module, n_tasks: int, drop: float = 0.12):
        super().__init__()
        self.bb = bb
        d = bb.config.hidden_size
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(d, 768),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(768, n_tasks),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.bb(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        g = self.norm(((out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)).float())
        return self.head(g), g


def pretrain_chemeleon(df: pd.DataFrame, pb_smis: list[str], data: dict, dev: torch.device, force: bool = False) -> None:
    out_mp = CACHE_DIR / "coadd_cb37_chemeleon_cf85_mp.pt"
    out_feats = CACHE_DIR / "coadd_cb37_chemeleon_cf85_feats.npz"
    if not force and out_mp.exists() and out_feats.exists():
        print(f"[skip] CheMeleon already cached at {out_feats.name}", flush=True)
        return

    t0 = time.monotonic()
    assert CHEMELEON_BASE.exists(), f"Missing foundation CheMeleon weights: {CHEMELEON_BASE}"
    smis, tcols, y_t, obs, is_bin, med, sc, tw = _prepare_targets(df)

    print(f"[CheMeleon] Featurizing {len(smis):,} external + {len(pb_smis):,} challenge graphs...", flush=True)
    ext_g = _featurize_chemprop_parallel(smis, nw=16)
    pb_g = _featurize_chemprop_parallel(pb_smis, nw=16)
    valid = [i for i, g in enumerate(ext_g) if g is not None]
    graphs = [ext_g[i] for i in valid]
    y_t_t = torch.from_numpy(y_t[valid])
    obs_t = torch.from_numpy(obs[valid].astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)
    del ext_g, y_t, obs
    gc.collect()

    sd_base = torch.load(CHEMELEON_BASE, map_location="cpu", weights_only=False)
    torch.manual_seed(142)
    rng = np.random.default_rng(142)
    mp = BondMessagePassing(**sd_base["hyper_parameters"])
    mp.load_state_dict(sd_base["state_dict"])
    model = GNNMultiHead(mp, n_tasks=len(tcols), drop=0.15).to(dev)

    perm_all = rng.permutation(len(graphs))
    n_mon = min(2500, len(graphs) // 20)
    mon_idx, tr_idx = perm_all[:n_mon], perm_all[n_mon:]

    epochs = 8 if len(graphs) > 250_000 else (10 if len(graphs) > 120_000 else 12)
    bs = 512 if len(graphs) > 250_000 else (384 if len(graphs) > 120_000 else 256)
    opt = torch.optim.AdamW([
        {"params": model.mp.parameters(), "lr": 1.5e-4, "weight_decay": 1e-2},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("mp.")], "lr": 1.0e-3, "weight_decay": 1e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    print(f"[CheMeleon] Pretraining from base weights on {len(tr_idx):,} mols x {len(tcols)} tasks ({epochs} ep, bs={bs})...", flush=True)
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
                pr, _ = model(bmg)
            pf = pr.float()
            err = torch.where(
                is_bin_t[None, :],
                F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none"),
                F.smooth_l1_loss(pf, yb, reduction="none", beta=0.5),
            )
            wm = mb * tw_t[None, :]
            loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        me, mc = 0.0, 0.0
        with torch.no_grad():
            for st in range(0, len(mon_idx), 512):
                bi = mon_idx[st : st + 512]
                bmg = BatchMolGraph([graphs[int(i)] for i in bi])
                bmg.to(dev)
                yb, mb = y_t_t[bi].to(dev), obs_t[bi].to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr, _ = model(bmg)
                pf = pr.float()
                cont_m = mb * (~is_bin_t)[None, :].float()
                me += float((torch.abs(pf - yb) * cont_m).sum().item())
                mc += float(cont_m.sum().item())
        print(f"  [CheMeleon] Ep {ep:2d}/{epochs} | loss={lsum / max(n_b, 1):.4f} | mon_zMAE={me / max(mc, 1.0):.4f} ({time.monotonic() - te0:.1f}s)", flush=True)

    torch.save(
        {
            "hyper_parameters": sd_base["hyper_parameters"],
            "state_dict": {k: v.cpu() for k, v in model.mp.state_dict().items()},
        },
        out_mp,
    )

    model.eval()
    sc_t, med_t = torch.from_numpy(sc).to(dev), torch.from_numpy(med).to(dev)
    P = np.zeros((len(pb_g), len(tcols)), dtype=np.float32)
    E = np.zeros((len(pb_g), model.mp.output_dim), dtype=np.float16)
    with torch.no_grad():
        for st in range(0, len(pb_g), 256):
            bmg = BatchMolGraph(pb_g[st : st + 256])
            bmg.to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr, g = model(bmg)
            pf = pr.float()
            P[st : st + 256] = torch.where(is_bin_t[None, :], torch.sigmoid(pf), pf * sc_t + med_t).cpu().numpy()
            E[st : st + 256] = g.float().cpu().numpy().astype(np.float16)

    np.savez_compressed(out_feats, preds=P, emb=E, task_names=np.array(tcols), is_bin=is_bin)
    _log_lit_zeroshot("CheMeleon", P, tcols, data)
    print(f"[CheMeleon] Saved {out_mp.name} & {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic() - t0:.1f}s)", flush=True)
    del model, opt, graphs, pb_g, y_t_t, obs_t
    torch.cuda.empty_cache()
    gc.collect()


def pretrain_graphgps(df: pd.DataFrame, pb_smis: list[str], data: dict, dev: torch.device, force: bool = False) -> None:
    out_bb = CACHE_DIR / "coadd_cb37_graphgps_cf85.pt"
    out_feats = CACHE_DIR / "coadd_cb37_graphgps_cf85_feats.npz"
    if not force and out_bb.exists() and out_feats.exists():
        print(f"[skip] GraphGPS already cached at {out_feats.name}", flush=True)
        return

    t0 = time.monotonic()
    smis, tcols, y_t, obs, is_bin, med, sc, tw = _prepare_targets(df)

    print(f"[GraphGPS] Featurizing {len(smis):,} external + {len(pb_smis):,} challenge PyG graphs...", flush=True)
    ext_g = featurize_smiles_parallel(smis, nw=16)
    pb_g = featurize_smiles_parallel(pb_smis, nw=16)
    valid = [i for i, g in enumerate(ext_g) if g is not None]
    graphs = [ext_g[i] for i in valid]
    y_t_t = torch.from_numpy(y_t[valid])
    obs_t = torch.from_numpy(obs[valid].astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)
    del ext_g, y_t, obs
    gc.collect()

    torch.manual_seed(842)
    rng = np.random.default_rng(842)
    bb = GraphGPSBackbone(d_model=256, n_layers=6, heads=4, drop=0.12)
    model = GraphGPSMultiHead(bb, n_tasks=len(tcols), drop=0.15).to(dev)

    perm_all = rng.permutation(len(graphs))
    n_mon = min(2500, len(graphs) // 20)
    mon_idx, tr_idx = perm_all[:n_mon], perm_all[n_mon:]

    epochs = 10 if len(graphs) > 250_000 else (12 if len(graphs) > 120_000 else 14)
    bs = 512 if len(graphs) > 250_000 else (384 if len(graphs) > 120_000 else 256)
    opt = torch.optim.AdamW(model.parameters(), lr=6.0e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    print(f"[GraphGPS] Pretraining 6-layer GraphGPS on {len(tr_idx):,} mols x {len(tcols)} tasks ({epochs} ep, bs={bs})...", flush=True)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        order = rng.permutation(tr_idx)
        lsum, n_b = 0.0, 0
        for st in range(0, len(order), bs):
            bi = order[st : st + bs]
            batch = Batch.from_data_list([graphs[int(i)] for i in bi]).to(dev)
            yb, mb = y_t_t[bi].to(dev), obs_t[bi].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr, _ = model(batch)
            pf = pr.float()
            err = torch.where(
                is_bin_t[None, :],
                F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none"),
                F.smooth_l1_loss(pf, yb, reduction="none", beta=0.5),
            )
            wm = mb * tw_t[None, :]
            loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        me, mc = 0.0, 0.0
        with torch.no_grad():
            for st in range(0, len(mon_idx), 512):
                bi = mon_idx[st : st + 512]
                batch = Batch.from_data_list([graphs[int(i)] for i in bi]).to(dev)
                yb, mb = y_t_t[bi].to(dev), obs_t[bi].to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr, _ = model(batch)
                pf = pr.float()
                cont_m = mb * (~is_bin_t)[None, :].float()
                me += float((torch.abs(pf - yb) * cont_m).sum().item())
                mc += float(cont_m.sum().item())
        print(f"  [GraphGPS] Ep {ep:2d}/{epochs} | loss={lsum / max(n_b, 1):.4f} | mon_zMAE={me / max(mc, 1.0):.4f} ({time.monotonic() - te0:.1f}s)", flush=True)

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
    _log_lit_zeroshot("GraphGPS", P, tcols, data)
    print(f"[GraphGPS] Saved {out_bb.name} & {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic() - t0:.1f}s)", flush=True)
    del model, opt, graphs, pb_g, y_t_t, obs_t
    torch.cuda.empty_cache()
    gc.collect()


def pretrain_molformer(df: pd.DataFrame, pb_smis: list[str], data: dict, dev: torch.device, force: bool = False) -> None:
    out_bb = CACHE_DIR / "coadd_cb37_molformer_cf85_bb.pt"
    out_feats = CACHE_DIR / "coadd_cb37_molformer_cf85_feats.npz"
    if not force and out_bb.exists() and out_feats.exists():
        print(f"[skip] MoLFormer already cached at {out_feats.name}", flush=True)
        return

    t0 = time.monotonic()
    assert MOLFORMER_BASE.exists(), f"Missing base MoLFormer-XL directory: {MOLFORMER_BASE}"
    smis, tcols, y_t, obs, is_bin, med, sc, tw = _prepare_targets(df)

    tok = AutoTokenizer.from_pretrained(MOLFORMER_BASE, trust_remote_code=True, local_files_only=True)
    print(f"[MoLFormer] Tokenizing {len(smis):,} external SMILES...", flush=True)
    ids_list = []
    for st in range(0, len(smis), 50000):
        ids_list.extend(tok(smis[st : st + 50000], padding=False, truncation=True, max_length=202)["input_ids"])
    lens = np.array([len(x) for x in ids_list], dtype=np.int32)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 2

    torch.manual_seed(742)
    rng = np.random.default_rng(742)
    bb = AutoModel.from_pretrained(MOLFORMER_BASE, trust_remote_code=True, local_files_only=True, use_kernels=False)
    model = MoLFormerMultiHead(bb, n_tasks=len(tcols), drop=0.12).to(dev)

    y_t_t = torch.from_numpy(y_t)
    obs_t = torch.from_numpy(obs.astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)
    del y_t, obs
    gc.collect()

    perm_all = rng.permutation(len(smis))
    n_mon = min(2500, len(smis) // 20)
    mon_idx, tr_idx = perm_all[:n_mon], perm_all[n_mon:]

    epochs = 5 if len(smis) > 250_000 else 6
    bs = 256
    opt = torch.optim.AdamW([
        {"params": model.bb.parameters(), "lr": 6.0e-5, "weight_decay": 1e-2},
        {"params": list(model.norm.parameters()) + list(model.head.parameters()), "lr": 1.0e-3, "weight_decay": 1e-3},
    ])
    total_steps = epochs * ((len(tr_idx) + bs - 1) // bs)
    warmup = max(1, int(total_steps * 0.10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (s - warmup) / max(total_steps - warmup, 1))),
    )

    def _collate(bi: np.ndarray):
        seqs = [ids_list[int(i)] for i in bi]
        ml = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        am = torch.zeros((len(seqs), ml), dtype=torch.long)
        for r, sq in enumerate(seqs):
            ids[r, : len(sq)] = torch.tensor(sq, dtype=torch.long)
            am[r, : len(sq)] = 1
        return ids.to(dev, non_blocking=True), am.to(dev, non_blocking=True)

    print(f"[MoLFormer] Pretraining base MoLFormer-XL on {len(tr_idx):,} mols x {len(tcols)} tasks ({epochs} ep, bs={bs}, 10% warmup)...", flush=True)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        order = tr_idx[np.argsort(lens[tr_idx] + rng.integers(-6, 7, size=len(tr_idx)))]
        batches = [order[i : i + bs] for i in range(0, len(order), bs)]
        rng.shuffle(batches)
        lsum, n_b = 0.0, 0
        for bi in batches:
            ids, am = _collate(bi)
            yb = y_t_t[bi].to(dev, non_blocking=True)
            mb = obs_t[bi].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = model(ids, am)
            pf = pred.float()
            err = torch.where(
                is_bin_t[None, :],
                F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none"),
                F.smooth_l1_loss(pf, yb, reduction="none", beta=0.5),
            )
            wm = mb * tw_t[None, :]
            loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            lsum += float(loss.item())
            n_b += 1

        model.eval()
        me, mc = 0.0, 0.0
        with torch.no_grad():
            for st in range(0, len(mon_idx), 256):
                bi = mon_idx[st : st + 256]
                ids, am = _collate(bi)
                yb, mb = y_t_t[bi].to(dev), obs_t[bi].to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr, _ = model(ids, am)
                pf = pr.float()
                cont_m = mb * (~is_bin_t)[None, :].float()
                me += float((torch.abs(pf - yb) * cont_m).sum().item())
                mc += float(cont_m.sum().item())
        print(f"  [MoLFormer] Ep {ep:2d}/{epochs} | loss={lsum / max(n_b, 1):.4f} | mon_zMAE={me / max(mc, 1.0):.4f} ({time.monotonic() - te0:.1f}s)", flush=True)

    torch.save({k: v.cpu() for k, v in model.bb.state_dict().items()}, out_bb)

    model.eval()
    sc_t, med_t = torch.from_numpy(sc).to(dev), torch.from_numpy(med).to(dev)
    P_acc = np.zeros((len(pb_smis), len(tcols)), dtype=np.float64)
    E_acc = np.zeros((len(pb_smis), 768), dtype=np.float64)
    pb_mols = [Chem.MolFromSmiles(s) for s in pb_smis]
    tta_rng = Chem.rdchem  # deterministic RDKit random SMILES via Python/RDKit seed
    torch.manual_seed(999)
    with torch.no_grad():
        for tta_i in range(4):
            cur_s = (
                pb_smis
                if tta_i == 0
                else [Chem.MolToSmiles(m, doRandom=True, canonical=False) if m is not None else s for m, s in zip(pb_mols, pb_smis, strict=True)]
            )
            for st in range(0, len(cur_s), 256):
                enc = tok(cur_s[st : st + 256], padding=True, truncation=True, max_length=202, return_tensors="pt")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr, g = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
                pf = pr.float()
                P_acc[st : st + 256] += torch.where(is_bin_t[None, :], torch.sigmoid(pf), pf * sc_t + med_t).cpu().numpy() / 4.0
                E_acc[st : st + 256] += g.float().cpu().numpy() / 4.0

    del tta_rng
    P = P_acc.astype(np.float32)
    E = E_acc.astype(np.float16)
    np.savez_compressed(out_feats, preds=P, emb=E, task_names=np.array(tcols), is_bin=is_bin)
    _log_lit_zeroshot("MoLFormer", P, tcols, data)
    print(f"[MoLFormer] Saved {out_bb.name} & {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic() - t0:.1f}s)", flush=True)
    del model, opt, ids_list, y_t_t, obs_t
    torch.cuda.empty_cache()
    gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("all", "chemeleon", "graphgps", "molformer"), default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    assert DATASET_PQ.exists(), f"Missing {DATASET_PQ}; run build_dataset.py first!"
    dev = torch.device("cuda")
    data = load_canonical_data()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    df = pd.read_parquet(DATASET_PQ)
    print(f"Loaded {DATASET_PQ.name}: {df.shape[0]:,} cf85 molecules x {df.shape[1] - 2} tasks", flush=True)

    if args.only in ("all", "chemeleon"):
        pretrain_chemeleon(df, pb_smis, data, dev, force=args.force)
    if args.only in ("all", "graphgps"):
        pretrain_graphgps(df, pb_smis, data, dev, force=args.force)
    if args.only in ("all", "molformer"):
        pretrain_molformer(df, pb_smis, data, dev, force=args.force)


if __name__ == "__main__":
    main()
