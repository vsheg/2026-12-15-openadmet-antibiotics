"""Pretrain CheMeleon, MoLFormer-XL, and 3D Uni-Mol2 1.1B LoRA on `chembl37_selective_nov35.parquet`.

Outputs under `research/2026-12-27-checkpoint3-upgrades/cache/`:
  1. `sel_cb37_chemeleon_nov35_mp.pt`  & `sel_cb37_chemeleon_nov35_feats.npz`  (9298 x T preds, 9298 x 2048 emb)
  2. `sel_cb37_molformer_nov35_bb.pt`  & `sel_cb37_molformer_nov35_feats.npz`  (9298 x T preds, 9298 x 768 emb, 4x TTA)
  3. `sel_cb37_unimol2_nov35_lora.pt`  & `sel_cb37_unimol2_nov35_feats.npz`    (9298 x T preds, 9298 x 3072 3D emb)
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache"
ROOT = EXP_DIR.parents[1]
AUTORESEARCH_DIR = EXP_DIR.parent / "2026-12-22-autoresearch"
UNIMOL2_DIR = EXP_DIR.parent / "2026-12-17-unimol2-1b"
for p in (str(AUTORESEARCH_DIR), str(UNIMOL2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from chemprop.data import BatchMolGraph  # noqa: E402
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer  # noqa: E402
from chemprop.nn import BondMessagePassing, MeanAggregation  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from eval_utils import ALL_REG_TARGETS, load_canonical_data  # noqa: E402
from src.config import MODELS_DIR  # noqa: E402
from unimol2_encoder import (  # noqa: E402
    _featurize_one,
    apply_lora_to_unimol2,
    collate_unimol2_batch,
    enable_gradient_checkpointing,
    forward_unimol2_repr,
    load_or_build_conformers,
    load_unimol2_1b,
)

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

CHEMELEON_BASE = MODELS_DIR / "foundation" / ".chemprop" / "chemeleon_mp.pt"
MOLFORMER_BASE = MODELS_DIR / "foundation" / "molformer-xl"
DATASET_PQ = CACHE_DIR / "chembl37_selective_nov35.parquet"

PRIO_KEYWORDS = (
    "ppb_human", "hppb_lfu", "hsa_alb", "agp_orm1",
    "mdck", "caco2", "llcpk1", "pampa", "papp", "er_log10",
    "coadd_pa_efflux", "coadd_inh_pa_efflux_ko", "coadd_hek293", "coadd_rbc", "rptec",
    "herg",
    "cyp3a4", "cyp2d6", "cyp2c9", "cyp2c19", "cyp1a2", "cyp2c8",
    "pgp_abcb1", "bcrp_abcg2", "mate1", "mate2k", "oct2", "oat1", "oat3", "oatp1b",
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


def _safe_featurize_unimol2(args: tuple[str, int, int]):
    try:
        smi, max_atoms, seed = args
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() < 1 or mol.GetNumHeavyAtoms() > max_atoms:
            return None
        return _featurize_one(args)
    except Exception:
        return None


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
        if "ppb_human" in cl or "mdck" in cl or "rptec" in cl or "coadd_hek293" in cl:
            tw[j] *= 1.4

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
        parts.append(f"{tgt}:{best_r:+.3f}({best_name[:24]})")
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


def pretrain_chemeleon(df: pd.DataFrame, pb_smis: list[str], data: dict, dev: torch.device, force: bool = False) -> None:
    out_mp = CACHE_DIR / "sel_cb37_chemeleon_nov35_mp.pt"
    out_feats = CACHE_DIR / "sel_cb37_chemeleon_nov35_feats.npz"
    if not force and out_mp.exists() and out_feats.exists():
        print(f"[skip] CheMeleon already cached at {out_feats.name}", flush=True)
        return

    t0 = time.monotonic()
    assert CHEMELEON_BASE.exists(), f"Missing foundation CheMeleon weights: {CHEMELEON_BASE}"
    smis, tcols, y_t, obs, is_bin, med, sc, tw = _prepare_targets(df)

    print(f"[CheMeleon] Featurizing {len(smis):,} selective + {len(pb_smis):,} challenge graphs...", flush=True)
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
    torch.manual_seed(242)
    rng = np.random.default_rng(242)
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

    print(f"[CheMeleon] Pretraining on {len(tr_idx):,} mols x {len(tcols)} tasks ({epochs} ep, bs={bs})...", flush=True)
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
    _log_lit_zeroshot("CheMeleon-Sel", P, tcols, data)
    print(f"[CheMeleon] Saved {out_mp.name} & {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic() - t0:.1f}s)", flush=True)
    del model, opt, graphs, pb_g, y_t_t, obs_t
    torch.cuda.empty_cache()
    gc.collect()


def pretrain_molformer(df: pd.DataFrame, pb_smis: list[str], data: dict, dev: torch.device, force: bool = False) -> None:
    out_bb = CACHE_DIR / "sel_cb37_molformer_nov35_bb.pt"
    out_feats = CACHE_DIR / "sel_cb37_molformer_nov35_feats.npz"
    if not force and out_bb.exists() and out_feats.exists():
        print(f"[skip] MoLFormer already cached at {out_feats.name}", flush=True)
        return

    t0 = time.monotonic()
    assert MOLFORMER_BASE.exists(), f"Missing base MoLFormer-XL directory: {MOLFORMER_BASE}"
    smis, tcols, y_t, obs, is_bin, med, sc, tw = _prepare_targets(df)

    tok = AutoTokenizer.from_pretrained(MOLFORMER_BASE, trust_remote_code=True, local_files_only=True)
    print(f"[MoLFormer] Tokenizing {len(smis):,} selective SMILES...", flush=True)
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

    print(f"[MoLFormer] Pretraining base MoLFormer-XL on {len(tr_idx):,} mols x {len(tcols)} tasks ({epochs} ep, bs={bs})...", flush=True)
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

    P = P_acc.astype(np.float32)
    E = E_acc.astype(np.float16)
    np.savez_compressed(out_feats, preds=P, emb=E, task_names=np.array(tcols), is_bin=is_bin)
    _log_lit_zeroshot("MoLFormer-Sel", P, tcols, data)
    print(f"[MoLFormer] Saved {out_bb.name} & {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic() - t0:.1f}s)", flush=True)
    del model, opt, ids_list, y_t_t, obs_t
    torch.cuda.empty_cache()
    gc.collect()


def pretrain_unimol2(df: pd.DataFrame, pb_smis: list[str], data: dict, dev: torch.device, force: bool = False) -> None:
    out_lora = CACHE_DIR / "sel_cb37_unimol2_nov35_lora.pt"
    out_feats = CACHE_DIR / "sel_cb37_unimol2_nov35_feats.npz"
    if not force and out_lora.exists() and out_feats.exists():
        print(f"[skip] Uni-Mol2 1.1B already cached at {out_feats.name}", flush=True)
        return

    t0 = time.monotonic()
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw_all = df[tcols].to_numpy(dtype=np.float32)
    obs_all = np.isfinite(y_raw_all)

    # Prioritize molecules with highest label density on ADME / CO-ADD toxicity / efflux / CYP / transporter tasks
    hi_kw = (
        "ppb_human", "hppb", "mdck", "caco2", "papp", "er_log10",
        "coadd_hek293", "coadd_rbc", "coadd_pa_efflux", "rptec",
        "herg", "cyp3a4", "cyp2d6", "cyp2c9", "pgp_abcb1", "bcrp", "mate", "oct2", "oat",
    )
    hi_cols = np.array([any(k in c.lower() for k in hi_kw) for c in tcols], dtype=bool)
    score = obs_all[:, hi_cols].sum(axis=1) * 12 + obs_all.sum(axis=1)
    keep_idx = np.argsort(-score)[: min(22000, len(df))]
    df_sub = df.iloc[keep_idx].reset_index(drop=True)
    smis, tcols, y_t, obs, is_bin, med, sc, tw = _prepare_targets(df_sub)
    print(f"[Uni-Mol2 1.1B] Selected {len(smis):,} highest-signal nov35 mols x {len(tcols)} tasks ({int(obs.sum()):,} labels)", flush=True)

    tasks = [(s, 96, 142) for s in smis]
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as ex:
        ext_feats = list(ex.map(_safe_featurize_unimol2, tasks, chunksize=32))
    valid = [i for i, f in enumerate(ext_feats) if f is not None and len(f["src_tokens"]) > 0]
    ext_feats = [ext_feats[i] for i in valid]
    y_t_t = torch.from_numpy(y_t[valid])
    obs_t = torch.from_numpy(obs[valid].astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)
    print(f"  [Uni-Mol2 1.1B] 3D conformers ready: {len(ext_feats):,} valid ({time.monotonic() - t0:.1f}s)", flush=True)

    torch.manual_seed(342)
    rng = np.random.default_rng(342)
    backbone = load_unimol2_1b(device="cuda")
    apply_lora_to_unimol2(backbone, r=16, alpha=32.0, start_layer=44)
    enable_gradient_checkpointing(backbone, start_layer=44)
    model = UniMol2ExtPretrainNet(backbone, n_tasks=len(tcols), drop=0.15).to(dev)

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
        opt,
        lambda s: float(s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (s - warmup) / max(total_steps - warmup, 1))),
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
            err = torch.where(
                is_bin_t[None, :],
                F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none"),
                F.smooth_l1_loss(pf, yb, reduction="none", beta=0.5),
            )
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
        print(f"  [Uni-Mol2 1.1B] Ep {ep}/{epochs} | loss={lsum / max(len(batches), 1):.4f} | mon_zMAE={me / max(mc, 1.0):.4f} ({time.monotonic() - te0:.1f}s)", flush=True)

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
    _log_lit_zeroshot("Uni-Mol2-Sel", P, tcols, data)
    print(f"[Uni-Mol2 1.1B] Saved {out_lora.name} & {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic() - t0:.1f}s)", flush=True)
    del model, opt, ext_feats, pb_feats, y_t_t, obs_t
    torch.cuda.empty_cache()
    gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("all", "chemeleon", "molformer", "unimol2"), default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    assert DATASET_PQ.exists(), f"Missing {DATASET_PQ}; run build_selective_corpus.py first!"
    dev = torch.device("cuda")
    data = load_canonical_data()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    df = pd.read_parquet(DATASET_PQ)
    print(f"Loaded {DATASET_PQ.name}: {df.shape[0]:,} nov35 molecules x {df.shape[1] - 2} tasks", flush=True)

    if args.only in ("all", "chemeleon"):
        pretrain_chemeleon(df, pb_smis, data, dev, force=args.force)
    if args.only in ("all", "molformer"):
        pretrain_molformer(df, pb_smis, data, dev, force=args.force)
    if args.only in ("all", "unimol2"):
        pretrain_unimol2(df, pb_smis, data, dev, force=args.force)


if __name__ == "__main__":
    main()
