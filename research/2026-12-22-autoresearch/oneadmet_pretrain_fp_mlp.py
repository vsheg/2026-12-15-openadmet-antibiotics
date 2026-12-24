"""Train a second independent OneADMET transfer model family: Multi-Task ResMLP on RDKit2D + Count FPs.

Trained strictly on cache/oneadmet_clean.parquet (100% Tc < 0.35 disjoint from nov_824).
Outputs cache/oneadmet_fp_mlp_feats.npz:
  - preds (9298, N_tasks): independent predicted experimental ADMET properties
  - emb   (9298, 512)    : penultimate ADMET representation
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from sklearn.preprocessing import QuantileTransformer

from eval_utils import CACHE_DIR, load_canonical_data

RDLogger.DisableLog("rdApp.*")
DESC_FUNCS = [fn for _, fn in Descriptors._descList]


def _featurize_chunk(smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
    RDLogger.DisableLog("rdApp.*")
    ecfp4_g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ap_g = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024)
    n = len(smis)
    d2 = np.full((n, len(DESC_FUNCS)), np.nan, dtype=np.float64)
    fp = np.zeros((n, 2048 + 1024 + 167), dtype=np.float32)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fp[i, :2048] = np.log1p(ecfp4_g.GetCountFingerprintAsNumPy(m))
        fp[i, 2048:3072] = np.log1p(ap_g.GetCountFingerprintAsNumPy(m))
        fp[i, 3072:] = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.float32)
        vals = []
        for fn in DESC_FUNCS:
            try:
                v = float(fn(m))
            except Exception:
                v = np.nan
            vals.append(v)
        d2[i] = vals
    d2[~np.isfinite(d2)] = np.nan
    d2 = np.clip(d2, -1e6, 1e6).astype(np.float32)
    return d2, fp


def featurize_parallel(smis: list[str], n_workers: int = 12) -> tuple[np.ndarray, np.ndarray]:
    chunks = [smis[i::n_workers] for i in range(n_workers)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_featurize_chunk, chunks))
    n = len(smis)
    d2 = np.empty((n, len(DESC_FUNCS)), dtype=np.float32)
    fp = np.empty((n, 2048 + 1024 + 167), dtype=np.float32)
    for wi, (d_c, f_c) in enumerate(res):
        d2[wi::n_workers] = d_c
        fp[wi::n_workers] = f_c
    return d2, fp


class ResBlock(nn.Module):
    def __init__(self, d: int, drop: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class OneADMETResMLP(nn.Module):
    def __init__(self, d_2d: int, d_fp: int, n_tasks: int, d_hid: int = 768, drop: float = 0.25):
        super().__init__()
        self.enc_2d = nn.Sequential(nn.Linear(d_2d, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(drop))
        self.enc_fp = nn.Sequential(nn.Linear(d_fp, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(drop))
        self.blocks = nn.Sequential(ResBlock(d_hid, drop), ResBlock(d_hid, drop), ResBlock(d_hid, drop))
        self.proj = nn.Sequential(nn.Linear(d_hid, 512), nn.LayerNorm(512), nn.SiLU())
        self.head = nn.Linear(512, n_tasks)

    def forward(self, x2d: torch.Tensor, xfp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.cat([self.enc_2d(x2d), self.enc_fp(xfp)], dim=-1)
        h = self.blocks(h)
        emb = self.proj(h)
        return self.head(emb), emb


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(CACHE_DIR / "oneadmet_clean.parquet")
    task_cols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw = df[task_cols].to_numpy(dtype=np.float32)
    oa_smis = df["SMILES"].astype(str).tolist()
    n_mols, n_tasks = y_raw.shape

    data = load_canonical_data()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()

    print(f"Featurizing {n_mols:,} OneADMET + {len(pb_smis):,} PhareBio mols (RDKit2D + ECFP4/AP/MACCS) ...", flush=True)
    oa_2d, oa_fp = featurize_parallel(oa_smis, n_workers=12)
    pb_2d, pb_fp = featurize_parallel(pb_smis, n_workers=12)
    print(f"Featurization done in {time.monotonic()-t0:.1f}s", flush=True)

    # Fit QuantileTransformer strictly on OneADMET (0% nov_824!)
    med2d = np.nanmedian(oa_2d.astype(np.float64), axis=0)
    med2d = np.where(np.isfinite(med2d), med2d, 0.0)
    oa_2d64 = np.where(np.isfinite(oa_2d), oa_2d.astype(np.float64), med2d)
    pb_2d64 = np.where(np.isfinite(pb_2d), pb_2d.astype(np.float64), med2d)
    keep = np.ptp(oa_2d64, axis=0) > 1e-12
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=42)
    oa_2d_z = np.clip(qt.fit_transform(oa_2d64[:, keep]), -5.0, 5.0).astype(np.float32)
    pb_2d_z = np.clip(qt.transform(pb_2d64[:, keep]), -5.0, 5.0).astype(np.float32)

    # Target scaling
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

    # 3-seed ensemble for crisp low-variance transfer predictions; concatenate (NOT average!) per-seed embeddings
    pb_preds_ens = np.zeros((len(pb_smis), n_tasks), dtype=np.float64)
    pb_embs_list: list[np.ndarray] = []
    oa_2d_t = torch.from_numpy(oa_2d_z)
    oa_fp_t = torch.from_numpy(oa_fp)
    y_z_t = torch.from_numpy(y_z)
    obs_t = torch.from_numpy(obs.astype(np.float32))
    pb_2d_t = torch.from_numpy(pb_2d_z).to(dev)
    pb_fp_t = torch.from_numpy(pb_fp).to(dev)

    epochs = 22
    batch_size = 512
    for sd_i, seed in enumerate([42, 43, 44]):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = OneADMETResMLP(oa_2d_z.shape[1], oa_fp.shape[1], n_tasks=n_tasks).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

        t_s = time.monotonic()
        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(n_mols)
            lsum, steps = 0.0, 0
            for start in range(0, n_mols, batch_size):
                bi = perm[start : start + batch_size]
                x2 = oa_2d_t[bi].to(dev, non_blocking=True)
                xf = oa_fp_t[bi].to(dev, non_blocking=True)
                yb = y_z_t[bi].to(dev, non_blocking=True)
                mb = obs_t[bi].to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred, _ = model(x2, xf)
                    err = F.smooth_l1_loss(pred, yb, reduction="none", beta=0.5)
                    wm = mb * task_w_t[None, :]
                    loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                lsum += float(loss.item())
                steps += 1
            sched.step()
        print(f"  Seed {seed} finished ({epochs} ep, final_loss={lsum/steps:.4f}) in {time.monotonic()-t_s:.1f}s", flush=True)

        model.eval()
        with torch.inference_mode():
            p_chunks, e_chunks = [], []
            for start in range(0, len(pb_smis), 512):
                p_z, e = model(pb_2d_t[start : start + 512], pb_fp_t[start : start + 512])
                p_chunks.append(p_z.float().cpu().numpy() * scale[None, :] + med[None, :])
                e_chunks.append(e.float().cpu().numpy())
            pb_preds_ens += np.vstack(p_chunks) / 3.0
            pb_embs_list.append(np.vstack(e_chunks).astype(np.float32))
        del model
        torch.cuda.empty_cache()

    pb_embs_cat = np.hstack(pb_embs_list)  # (9298, 1536) — preserves unscrambled per-seed latent spaces!
    assert np.isfinite(pb_preds_ens).all() and np.isfinite(pb_embs_cat).all()
    out_path = CACHE_DIR / "oneadmet_fp_mlp_feats.npz"
    np.savez_compressed(
        out_path,
        preds=pb_preds_ens.astype(np.float32),
        emb=pb_embs_cat.astype(np.float16),
        task_names=np.array(task_cols),
    )
    print(f"Saved {out_path}: preds={pb_preds_ens.shape}, emb={pb_embs_cat.shape} (total {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
