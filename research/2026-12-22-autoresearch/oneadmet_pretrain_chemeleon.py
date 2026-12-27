"""Continually pretrain CheMeleon D-MPNN on the 100% leak-free OneADMET dataset (Tc < 0.35 from nov_824).

Produces:
1. cache/oneadmet_chemeleon_mp.pt : ADMET-pretrained CheMeleon message-passing checkpoint (for fine-tuning on PhareBio!)
2. cache/oneadmet_chemeleon_feats.npz :
   - preds (9298, N_tasks): predicted experimental ADMET properties for all Phare Bio train+test ligands
   - emb   (9298, 2048)   : ADMET-adapted CheMeleon graph embeddings (float16 on disk)
   - task_names           : exact task names
"""

from __future__ import annotations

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

from eval_utils import CACHE_DIR, load_canonical_data
from src.config import MODELS_DIR

RDLogger.DisableLog("rdApp.*")
CHEMELEON_CKPT = MODELS_DIR / "foundation" / ".chemprop" / "chemeleon_mp.pt"


def _featurize_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        out.append(featurizer(m) if m is not None else None)
    return out


class OneADMETCheMeleon(nn.Module):
    def __init__(self, mp: BondMessagePassing, n_tasks: int, hidden: int = 1024, dropout: float = 0.15):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        self.head = nn.Sequential(
            nn.LayerNorm(mp.output_dim),
            nn.Linear(mp.output_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_tasks),
        )

    def encode(self, bmg: BatchMolGraph) -> torch.Tensor:
        return self.agg(self.mp(bmg), bmg.batch)

    def forward(self, bmg: BatchMolGraph) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(bmg)
        return self.head(h), h


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(CACHE_DIR / "oneadmet_clean.parquet")
    task_cols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw = df[task_cols].to_numpy(dtype=np.float32)
    smis = df["SMILES"].astype(str).tolist()
    n_mols, n_tasks = y_raw.shape
    print(f"Loaded oneadmet_clean.parquet: {n_mols:,} clean mols x {n_tasks} tasks", flush=True)

    # Standardize each task (median / robust scale) & compute inverse-sqrt task weights so rare crucial tasks (MDCK, PPB, hERG, HLM) aren't drowned out by 38k LogS_DMSO!
    med = np.nanmedian(y_raw, axis=0).astype(np.float32)
    mad = np.nanmean(np.abs(y_raw - med[None, :]), axis=0).astype(np.float32)
    scale = np.maximum(mad, 1e-3)
    obs = np.isfinite(y_raw)
    y_z = np.where(obs, (y_raw - med[None, :]) / scale[None, :], 0.0).astype(np.float32)
    y_z = np.clip(y_z, -10.0, 10.0)

    # Task importance weights: upweight core ADMET & direct challenge analogs, downweight 38k DMSO slightly
    task_counts = obs.sum(axis=0).astype(np.float32)
    task_w = np.clip((3000.0 / np.maximum(task_counts, 100.0)) ** 0.35, 0.5, 2.5).astype(np.float32)
    for j, c in enumerate(task_cols):
        cl = c.lower()
        if any(k in cl for k in ("ppb_human", "mdck", "microsome", "herg", "kcnh2", "cyp3a4", "cyp2d6", "cyp2c9", "mdr1", "abcg2", "caco", "pampa", "logd74", "cell-prolif", "pgi50", "renal")):
            task_w[j] *= 1.5
    task_w_t = torch.from_numpy(task_w).to(dev)

    # Featurize OneADMET molecules in parallel
    t1 = time.monotonic()
    n_workers = 12
    chunks = [smis[i::n_workers] for i in range(n_workers)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_featurize_chunk, chunks))
    graphs = [None] * n_mols
    for wi, g_c in enumerate(res):
        graphs[wi::n_workers] = g_c
    valid_idx = [i for i, g in enumerate(graphs) if g is not None]
    graphs = [graphs[i] for i in valid_idx]
    y_z = y_z[valid_idx]
    obs = obs[valid_idx]
    n_mols = len(graphs)
    print(f"Featurized {n_mols:,} OneADMET graphs in {time.monotonic()-t1:.1f}s", flush=True)

    # Hold out 5% random internal OneADMET monitor split (purely for logging pretrain convergence)
    rng = np.random.default_rng(42)
    perm_all = rng.permutation(n_mols)
    n_mon = min(4000, n_mols // 20)
    mon_idx = perm_all[:n_mon]
    tr_idx = perm_all[n_mon:]

    sd = torch.load(CHEMELEON_CKPT, map_location="cpu", weights_only=True)
    mp = BondMessagePassing(**sd["hyper_parameters"])
    mp.load_state_dict(sd["state_dict"])
    model = OneADMETCheMeleon(mp, n_tasks=n_tasks, hidden=1024, dropout=0.15).to(dev)

    # Differential LR: gentle on pretrained MP, faster on new ADMET head
    opt = torch.optim.AdamW(
        [
            {"params": model.mp.parameters(), "lr": 2.5e-4, "weight_decay": 1e-4},
            {"params": model.head.parameters(), "lr": 1.2e-3, "weight_decay": 1e-4},
        ]
    )
    epochs = 16
    batch_size = 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    y_z_t = torch.from_numpy(y_z)
    obs_t = torch.from_numpy(obs.astype(np.float32))

    print(f"Pretraining CheMeleon on {len(tr_idx):,} clean OneADMET mols x {n_tasks} tasks for {epochs} epochs ...", flush=True)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        ep_perm = tr_idx[rng.permutation(len(tr_idx))]
        tr_loss_sum, tr_steps = 0.0, 0
        for start in range(0, len(ep_perm), batch_size):
            bi = ep_perm[start : start + batch_size]
            bmg = BatchMolGraph([graphs[i] for i in bi])
            bmg.to(dev)
            yb = y_z_t[bi].to(dev, non_blocking=True)
            mb = obs_t[bi].to(dev, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = model(bmg)
                err = F.smooth_l1_loss(pred, yb, reduction="none", beta=0.5)
                w_mat = mb * task_w_t[None, :]
                loss = (err * w_mat).sum() / w_mat.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            tr_steps += 1
        sched.step()

        # Monitor MAE on 4k internal OneADMET holdout
        if ep in (1, 4, 8, 12, epochs):
            model.eval()
            mon_err, mon_cnt = 0.0, 0.0
            with torch.inference_mode():
                for start in range(0, len(mon_idx), 512):
                    bi = mon_idx[start : start + 512]
                    bmg = BatchMolGraph([graphs[i] for i in bi])
                    bmg.to(dev)
                    yb = y_z_t[bi].to(dev)
                    mb = obs_t[bi].to(dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred, _ = model(bmg)
                    mon_err += float((torch.abs(pred.float() - yb) * mb).sum().item())
                    mon_cnt += float(mb.sum().item())
            print(
                f"  Epoch {ep:2d}/{epochs} | train_loss={tr_loss_sum/max(tr_steps,1):.4f} | "
                f"mon_zMAE={mon_err/max(mon_cnt,1):.4f} ({time.monotonic()-te0:.1f}s)",
                flush=True,
            )

    # Save ADMET-pretrained CheMeleon MP checkpoint for downstream end-to-end fine-tuning!
    ckpt_out = CACHE_DIR / "oneadmet_chemeleon_mp.pt"
    torch.save(
        {
            "hyper_parameters": sd["hyper_parameters"],
            "state_dict": {k: v.cpu() for k, v in model.mp.state_dict().items()},
            "task_names": task_cols,
            "med": med,
            "scale": scale,
        },
        ckpt_out,
    )
    print(f"Saved ADMET-pretrained MP checkpoint -> {ckpt_out}", flush=True)

    # Extract predicted ADMET profiles & 2048-d embeddings for all 9,298 Phare Bio train+test molecules
    data = load_canonical_data()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
    n_pb = len(pb_graphs)
    preds_all = np.zeros((n_pb, n_tasks), dtype=np.float32)
    embs_all = np.zeros((n_pb, model.mp.output_dim), dtype=np.float16)

    model.eval()
    with torch.inference_mode():
        for start in range(0, n_pb, 256):
            bmg = BatchMolGraph(pb_graphs[start : start + 256])
            bmg.to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_z, h = model(bmg)
            p_real = p_z.float().cpu().numpy() * scale[None, :] + med[None, :]
            preds_all[start : start + 256] = p_real
            embs_all[start : start + 256] = h.float().cpu().numpy().astype(np.float16)

    assert np.isfinite(preds_all).all() and np.isfinite(embs_all).all()
    feat_out = CACHE_DIR / "oneadmet_chemeleon_feats.npz"
    np.savez_compressed(
        feat_out,
        preds=preds_all,
        emb=embs_all,
        task_names=np.array(task_cols),
    )
    print(
        f"Saved {feat_out}: preds={preds_all.shape}, emb={embs_all.shape} "
        f"(total {time.monotonic()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
