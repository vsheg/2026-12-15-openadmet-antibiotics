"""Continually pretrain 2D Graph (CheMeleon D-MPNN) & SMILES (Mega-MoLFormer-XL) on leak-free External ADME+Cytotox+hERG_Central!

Outputs (all 100% leak-free: 0 IK14 hits & max(std_tc, raw_tc) < 0.35 from nov_824!):
1. `cache/ext_adme_chemeleon_feats.npz` & `cache/ext_adme_chemeleon_mp.pt`:
   CheMeleon D-MPNN continually pretrained on `ext_adme_core_clean.parquet` (~200 direct HLM CLint, MDCK, PPB, CYP, pKa, ToxCast/Tox21/PXR/AhR Cytotoxicity tasks).
2. `cache/ext_herg_central_feats.npz` & `cache/ext_herg_chemeleon_mp.pt`:
   CheMeleon D-MPNN continually pretrained on `ext_herg_central_clean.parquet` (~290k continuous `% hERG inhibition at 10 uM & 1 uM` + `hERG_Karim`!).
3. `cache/ext_adme_molformer_feats.npz` & `cache/ext_adme_molformer_bb.pt`:
   Mega-MoLFormer-XL continually pretrained on `ext_adme_core_clean.parquet` (4x randomized SMILES TTA!).
"""

from __future__ import annotations

import argparse
import gc
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem, RDLogger
from transformers import AutoModel, AutoTokenizer

from eval_utils import CACHE_DIR, load_canonical_data
from src.config import MODELS_DIR

RDLogger.DisableLog("rdApp.*")
MEGA_MP_CKPT = CACHE_DIR / "oneadmet_mega_chemeleon_mp.pt"
MEGA_MF_CKPT = CACHE_DIR / "oneadmet_mega_molformer_backbone.pt"
MF_DIR = MODELS_DIR / "foundation" / "molformer-xl"


def _featurize_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    f = SimpleMoleculeMolGraphFeaturizer()
    return [f(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else None for s in smis]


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


def _train_gnn_on_parquet(
    pq_path, out_feats_path, out_mp_path, pb_graphs: list, data: dict,
    epochs: int, bs: int, lr_mp: float, lr_head: float, dev: torch.device, label: str, force: bool = False,
):
    if not force and out_feats_path.exists() and out_mp_path.exists():
        print(f"[SKIP] {label} already cached at {out_feats_path}", flush=True)
        return
    t0 = time.monotonic()
    df = pd.read_parquet(pq_path)
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw = df[tcols].to_numpy(dtype=np.float32)
    smis = df["SMILES"].astype(str).tolist()

    # Standardize each task cleanly (continuous: median/MAD; binary {0,1}: exact BCE!)
    is_bin = np.zeros(len(tcols), dtype=bool)
    med = np.zeros(len(tcols), dtype=np.float32)
    sc = np.ones(len(tcols), dtype=np.float32)
    obs = np.isfinite(y_raw)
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

    # Task importance weights: upweight direct HLM, Cytotoxicity, MDCK, PPB, pKa, hERG!
    cnts = obs.sum(axis=0).astype(np.float32)
    tw = np.clip((2000.0 / np.maximum(cnts, 100.0)) ** 0.30, 0.4, 2.5).astype(np.float32)
    for j, c in enumerate(tcols):
        cl = c.lower()
        if any(k in cl for k in (
            "hlm", "rlm", "mlm", "microsome", "cyp", "mdck", "caco", "pampa", "pgp", "qhts", "hek293", "hepg2", "mmp", "ncats", "maom",
            "ppb", "pka", "herg", "cytotox", "cellloss", "viab", "mito", "dili", "clintox", "ld50", "renal", "tox21",
        )):
            tw[j] *= 2.5

    print(f"[{label}] Featurizing {len(smis):,} graphs x {len(tcols)} tasks ({int(is_bin.sum())} bin, {int((~is_bin).sum())} cont)...", flush=True)
    nw = 16
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res = list(ex.map(_featurize_chunk, [smis[i::nw] for i in range(nw)]))
    graphs = [None] * len(smis)
    for wi, g_c in enumerate(res):
        graphs[wi::nw] = g_c
    valid = [i for i, g in enumerate(graphs) if g is not None]
    graphs = [graphs[i] for i in valid]
    y_t_all = torch.from_numpy(y_t[valid])
    obs_all = torch.from_numpy(obs[valid].astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)

    rng = np.random.default_rng(42)
    perm_all = rng.permutation(len(graphs))
    n_mon = min(3000, max(500, len(graphs) // 20))
    mon_idx, tr_idx = perm_all[:n_mon], perm_all[n_mon:]

    sd = torch.load(MEGA_MP_CKPT, map_location="cpu", weights_only=False)
    mp = BondMessagePassing(**sd["hyper_parameters"])
    mp.load_state_dict(sd["state_dict"])
    model = GNNMultiHead(mp, n_tasks=len(tcols), drop=0.15).to(dev)

    opt = torch.optim.AdamW(
        [
            {"params": model.mp.parameters(), "lr": lr_mp, "weight_decay": 1e-2},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("mp.")], "lr": lr_head, "weight_decay": 1e-3},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        for p in model.mp.parameters():
            p.requires_grad_(ep > 1)
        perm = rng.permutation(tr_idx)
        lsum, nb = 0.0, 0
        for st in range(0, len(perm), bs):
            bi = perm[st : st + bs]
            bmg = BatchMolGraph([graphs[int(i)] for i in bi])
            bmg.to(dev)
            yb, mb = y_t_all[bi].to(dev, non_blocking=True), obs_all[bi].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = model(bmg)
                err_c = F.smooth_l1_loss(pred, yb, reduction="none", beta=0.5)
                err_b = F.binary_cross_entropy_with_logits(pred, yb.clamp(0.0, 1.0), reduction="none")
                err = torch.where(is_bin_t[None, :], err_b, err_c)
                wm = mb * tw_t[None, :]
                loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        me_c, mc_c, me_b, mc_b = 0.0, 0.0, 0.0, 0.0
        with torch.no_grad():
            for st in range(0, len(mon_idx), 256):
                bi = mon_idx[st : st + 256]
                bmg = BatchMolGraph([graphs[int(i)] for i in bi])
                bmg.to(dev)
                yb, mb = y_t_all[bi].to(dev), obs_all[bi].to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred, _ = model(bmg)
                pf = pred.float()
                m_cont = mb * (~is_bin_t[None, :]).float()
                m_bin = mb * is_bin_t[None, :].float()
                me_c += float((torch.abs(pf - yb) * m_cont).sum().item())
                mc_c += float(m_cont.sum().item())
                me_b += float((F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none") * m_bin).sum().item())
                mc_b += float(m_bin.sum().item())
        print(
            f"  [{label}] Ep {ep:2d}/{epochs} | loss={lsum/max(nb,1):.4f} | "
            f"mon_zMAE={me_c/max(mc_c,1):.4f} | mon_BCE={me_b/max(mc_b,1):.4f} ({time.monotonic()-te0:.1f}s)",
            flush=True,
        )

    torch.save({"hyper_parameters": sd["hyper_parameters"], "state_dict": {k: v.cpu() for k, v in model.mp.state_dict().items()}}, out_mp_path)

    # Extract predictions & 2048-d graph embeddings for all 9,298 PhareBio mols
    model.eval()
    p_all, e_all = [], []
    with torch.no_grad():
        for st in range(0, len(pb_graphs), 256):
            bmg = BatchMolGraph(pb_graphs[st : st + 256])
            bmg.to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr, emb = model(bmg)
            pf = pr.float()
            out_p = torch.where(is_bin_t[None, :], torch.sigmoid(pf), pf * torch.from_numpy(sc).to(dev) + torch.from_numpy(med).to(dev))
            p_all.append(out_p.cpu().numpy())
            e_all.append(emb.float().cpu().numpy())
    preds_np = np.vstack(p_all).astype(np.float32)
    embs_np = np.vstack(e_all).astype(np.float16)
    np.savez_compressed(out_feats_path, preds=preds_np, emb=embs_np, task_names=np.array(tcols), is_bin=is_bin)
    print(f"Saved {out_feats_path} preds={preds_np.shape} emb={embs_np.shape} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Print diagnostic non-novel zero-shot correlations (NEVER touching nov_824!)
    non_nov = np.ones(len(data["train_ids"]), dtype=bool)
    non_nov[data["novel_idx"]] = False
    nn_idx = np.flatnonzero(non_nov)
    y_ev = data["y_eval"]
    for j, tname in enumerate(["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_Inhibition"]):
        m = np.isfinite(y_ev[nn_idx, j])
        sub = nn_idx[m]
        yt = y_ev[sub, j]
        corrs = [(float(np.corrcoef(preds_np[sub, c], yt)[0, 1]), tcols[c]) for c in range(len(tcols)) if np.std(preds_np[sub, c]) > 1e-6]
        corrs.sort(key=lambda x: -abs(x[0]))
        top3 = ", ".join(f"{nm}={r:+.3f}" for r, nm in corrs[:3])
        print(f"  [{label}] non-novel top-3 for {tname:18s}: {top3}", flush=True)

    del model, graphs, y_t_all, obs_all
    gc.collect()
    torch.cuda.empty_cache()


class MFMultiHead(nn.Module):
    def __init__(self, bb: nn.Module, n_tasks: int, drop: float = 0.12):
        super().__init__()
        self.backbone = bb
        d = bb.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, n_tasks))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        return self.head(h), h


def _train_molformer_on_core(pq_path, out_feats_path, out_bb_path, data: dict, dev: torch.device, force: bool = False):
    if not force and out_feats_path.exists() and out_bb_path.exists():
        print(f"[SKIP] EXT_ADME_MOLFORMER already cached at {out_feats_path}", flush=True)
        return
    t0 = time.monotonic()
    df = pd.read_parquet(pq_path)
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw = df[tcols].to_numpy(dtype=np.float32)
    smis = df["SMILES"].astype(str).tolist()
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
    tw = np.clip((2000.0 / np.maximum(cnts, 100.0)) ** 0.30, 0.4, 2.5).astype(np.float32)
    for j, c in enumerate(tcols):
        if any(k in c.lower() for k in ("hlm", "rlm", "mlm", "microsome", "cyp", "mdck", "caco", "pampa", "pgp", "qhts", "hek293", "hepg2", "mmp", "ncats", "maom", "ppb", "pka", "herg", "cytotox", "cellloss", "viab", "mito", "dili", "clintox", "ld50", "renal", "tox21")):
            tw[j] *= 2.5

    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)
    ids_list = tok(smis, padding=False, truncation=True, max_length=202)["input_ids"]
    lens = np.array([len(x) for x in ids_list], dtype=np.int32)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 2

    bb = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
    if MEGA_MF_CKPT.exists():
        bb.load_state_dict(torch.load(MEGA_MF_CKPT, map_location="cpu", weights_only=True))
    model = MFMultiHead(bb, n_tasks=len(tcols), drop=0.12).to(dev)

    y_t_all = torch.from_numpy(y_t)
    obs_all = torch.from_numpy(obs.astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)

    rng = np.random.default_rng(77)
    perm_all = rng.permutation(len(smis))
    mon_idx, tr_idx = perm_all[:2500], perm_all[2500:]

    epochs, bs = 6, 256
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 8e-5, "weight_decay": 1e-2},
            {"params": model.head.parameters(), "lr": 1e-3, "weight_decay": 1e-3},
        ]
    )
    total_steps = epochs * ((len(tr_idx) + bs - 1) // bs)
    warmup = max(1, int(total_steps * 0.08))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (s - warmup) / max(total_steps - warmup, 1)))
    )

    def _col(idxs):
        seqs = [ids_list[int(i)] for i in idxs]
        ml = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long)
        for r, sq in enumerate(seqs):
            inp[r, : len(sq)] = torch.tensor(sq, dtype=torch.long)
            msk[r, : len(sq)] = 1
        return inp.to(dev, non_blocking=True), msk.to(dev, non_blocking=True)

    print(f"[EXT_ADME_MOLFORMER] Continually pretraining Mega-MoLFormer on {len(tr_idx):,} mols x {len(tcols)} tasks ({epochs} ep)...", flush=True)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        order = tr_idx[np.argsort(lens[tr_idx] + rng.integers(-6, 7, size=len(tr_idx)))]
        batches = [order[i : i + bs] for i in range(0, len(order), bs)]
        rng.shuffle(batches)
        lsum = 0.0
        for bi in batches:
            inp, msk = _col(bi)
            yb, mb = y_t_all[bi].to(dev, non_blocking=True), obs_all[bi].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = model(inp, msk)
                err = torch.where(is_bin_t[None, :], F.binary_cross_entropy_with_logits(pred, yb.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(pred, yb, reduction="none", beta=0.5))
                wm = mb * tw_t[None, :]
                loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            lsum += float(loss.item())

        model.eval()
        me_c, mc_c, me_b, mc_b = 0.0, 0.0, 0.0, 0.0
        with torch.no_grad():
            for st in range(0, len(mon_idx), 256):
                bi = mon_idx[st : st + 256]
                inp, msk = _col(bi)
                yb, mb = y_t_all[bi].to(dev), obs_all[bi].to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred, _ = model(inp, msk)
                pf = pred.float()
                mc_m = mb * (~is_bin_t[None, :]).float()
                mb_m = mb * is_bin_t[None, :].float()
                me_c += float((torch.abs(pf - yb) * mc_m).sum().item())
                mc_c += float(mc_m.sum().item())
                me_b += float((F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none") * mb_m).sum().item())
                mc_b += float(mb_m.sum().item())
        print(f"  [EXT_ADME_MOLFORMER] Ep {ep}/{epochs} | loss={lsum/len(batches):.4f} | mon_zMAE={me_c/max(mc_c,1):.4f} | mon_BCE={me_b/max(mc_b,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    torch.save({k: v.cpu() for k, v in model.backbone.state_dict().items()}, out_bb_path)

    # Extract 4x randomized SMILES TTA predictions & embeddings for all 9,298 PhareBio mols
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    preds_acc = np.zeros((len(all_smis), len(tcols)), dtype=np.float64)
    embs_acc = np.zeros((len(all_smis), model.backbone.config.hidden_size), dtype=np.float64)
    sc_t, med_t = torch.from_numpy(sc).to(dev), torch.from_numpy(med).to(dev)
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
                    pr, h = model(be["input_ids"].to(dev), be["attention_mask"].to(dev))
                pf = pr.float()
                out_p = torch.where(is_bin_t[None, :], torch.sigmoid(pf), pf * sc_t + med_t)
                preds_acc[st : st + 256] += out_p.cpu().numpy() / 4.0
                embs_acc[st : st + 256] += h.float().cpu().numpy() / 4.0
    np.savez_compressed(out_feats_path, preds=preds_acc.astype(np.float32), emb=embs_acc.astype(np.float16), task_names=np.array(tcols), is_bin=is_bin)
    print(f"Saved {out_feats_path} ({time.monotonic()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda")
    data = load_canonical_data()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]

    # 1. Core External ADME + Cytotoxicity + CYP + pKa CheMeleon GNN
    _train_gnn_on_parquet(
        CACHE_DIR / "ext_adme_core_clean.parquet",
        CACHE_DIR / "ext_adme_chemeleon_feats.npz",
        CACHE_DIR / "ext_adme_chemeleon_mp.pt",
        pb_graphs, data, epochs=12, bs=128, lr_mp=1.5e-4, lr_head=1.0e-3, dev=dev, label="EXT_ADME_CHEMELEON", force=args.force,
    )
    # 2. Massive ~290k hERG_Central (10 uM & 1 uM % inhibition!) + hERG_Karim CheMeleon GNN
    _train_gnn_on_parquet(
        CACHE_DIR / "ext_herg_central_clean.parquet",
        CACHE_DIR / "ext_herg_central_feats.npz",
        CACHE_DIR / "ext_herg_chemeleon_mp.pt",
        pb_graphs, data, epochs=5, bs=256, lr_mp=1.2e-4, lr_head=1.0e-3, dev=dev, label="EXT_HERG_CENTRAL_GNN", force=args.force,
    )
    # 3. Core External ADME + Cytotoxicity + CYP + pKa Mega-MoLFormer-XL (4x TTA)
    _train_molformer_on_core(
        CACHE_DIR / "ext_adme_core_clean.parquet",
        CACHE_DIR / "ext_adme_molformer_feats.npz",
        CACHE_DIR / "ext_adme_molformer_bb.pt",
        data, dev, force=args.force,
    )


if __name__ == "__main__":
    main()
