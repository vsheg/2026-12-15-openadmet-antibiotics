"""OneADMET MEGA Pretraining: 300+ ADMET + Human Proteome/Kinome/Channel/GPCR BindingDB tasks across ~400k+ clean mols.

Anti-leakage guarantee (STRICTEST POSSIBLE):
- Filters out EVERY molecule matching ANY of the 824 pure-novel validation molecules by standardized InChIKey-14
  OR with max(standardized_ECFP4_Tc, raw_ECFP4_Tc) >= 0.35!
- Pretrains CheMeleon D-MPNN on all ~300 tasks simultaneously (upweighting the 54 core ADMET tasks so they remain crisp
  while the ~250 dense human BindingDB off-target tasks teach deep polypharmacology for RPTEC cytotoxicity & HLM metabolism!).
- Outputs:
    1. cache/oneadmet_mega_chemeleon_mp.pt    (for end-to-end PhareBio fine-tuning!)
    2. cache/oneadmet_mega_chemeleon_feats.npz (preds=(9298, ~300), emb=(9298, 2048), task_names)
"""

from __future__ import annotations

import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import inchi, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

from eval_utils import CACHE_DIR, load_canonical_data
from src.config import EXTERNAL_DATA_DIR, MODELS_DIR

RDLogger.DisableLog("rdApp.*")
ONEADMET_ZIP = EXTERNAL_DATA_DIR / "oneadmet" / "jm6c00049_si_002.zip"
CHEMELEON_CKPT = MODELS_DIR / "foundation" / ".chemprop" / "chemeleon_mp.pt"
DROP_DUPLICATES = {
    "Stability-Microsomal_Mouse_Public.csv",
    "Stability-Microsomal_Rat_Public.csv",
}
ADMET_KWS = ("cyp", "mdr1", "abcg2", "kcnh2", "herg", "soat1", "ppb")


def _worker_filter_dual_tc(args: tuple[list[str], list[str], list[str]]) -> tuple[list[str | None], np.ndarray]:
    """Compute (ik14, max(std_tc, raw_tc)) against all 824 pure-novel validation molecules."""
    RDLogger.DisableLog("rdApp.*")
    smis, nov_std_bits, nov_raw_bits = args
    lfc = rdMolStandardize.LargestFragmentChooser()
    unch = rdMolStandardize.Uncharger()
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    nov_std_fps = [DataStructs.CreateFromBitString(b) for b in nov_std_bits]
    nov_raw_fps = [DataStructs.CreateFromBitString(b) for b in nov_raw_bits]

    iks: list[str | None] = [None] * len(smis)
    mtc = np.ones(len(smis), dtype=np.float32)
    for i, s in enumerate(smis):
        try:
            mol_raw = Chem.MolFromSmiles(str(s))
            if mol_raw is None:
                continue
            fp_raw = fpg.GetFingerprint(mol_raw)
            tc_r = max(DataStructs.BulkTanimotoSimilarity(fp_raw, nov_raw_fps))
            if tc_r >= 0.35:
                mtc[i] = float(tc_r)
                continue
            mol_std = unch.uncharge(lfc.choose(mol_raw))
            ik = inchi.MolToInchiKey(mol_std)[:14]
            fp_std = fpg.GetFingerprint(mol_std)
            tc_s = max(DataStructs.BulkTanimotoSimilarity(fp_std, nov_std_fps))
            iks[i] = ik
            mtc[i] = float(max(tc_r, tc_s))
        except Exception:
            iks[i] = None
            mtc[i] = 1.0
    return iks, mtc


def _featurize_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        out.append(featurizer(m) if m is not None else None)
    return out


class MegaOneADMETCheMeleon(nn.Module):
    def __init__(self, mp: BondMessagePassing, n_tasks: int, hidden: int = 1280, drop: float = 0.15):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        self.head = nn.Sequential(
            nn.LayerNorm(mp.output_dim),
            nn.Linear(mp.output_dim, hidden),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden // 2, n_tasks),
        )

    def forward(self, bmg: BatchMolGraph) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.agg(self.mp(bmg), bmg.batch)
        return self.head(h), h


def build_mega_parquet(data: dict) -> pd.DataFrame:
    out_path = CACHE_DIR / "oneadmet_mega_clean.parquet"
    if out_path.exists():
        print(f"Loaded cached {out_path}", flush=True)
        return pd.read_parquet(out_path)

    t0 = time.monotonic()
    tr_df = data["train_df"]
    nov_idx = data["novel_idx"]
    lfc = rdMolStandardize.LargestFragmentChooser()
    unch = rdMolStandardize.Uncharger()
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    nov_ik14: set[str] = set()
    nov_std_bits, nov_raw_bits = [], []
    for s in tr_df.iloc[nov_idx]["SMILES"].astype(str).tolist():
        mr = Chem.MolFromSmiles(s)
        ms = unch.uncharge(lfc.choose(mr))
        nov_ik14.add(inchi.MolToInchiKey(ms)[:14])
        nov_raw_bits.append(fpg.GetFingerprint(mr).ToBitString())
        nov_std_bits.append(fpg.GetFingerprint(ms).ToBitString())

    with zipfile.ZipFile(ONEADMET_ZIP) as zf:
        with zf.open("oneADMET.csv") as f:
            header = f.readline().decode("utf-8").strip().split(",")

    public_admet = [c for c in header if not c.startswith("BindingDB___") and c not in ("SMILES", "Set") and c not in DROP_DUPLICATES]
    bdb_cols = [c for c in header if c.startswith("BindingDB___")]
    # Count non-nulls across BindingDB cols
    counts = np.zeros(len(bdb_cols), dtype=np.int64)
    with zipfile.ZipFile(ONEADMET_ZIP) as zf:
        with zf.open("oneADMET.csv") as f:
            for ch in pd.read_csv(f, usecols=bdb_cols, chunksize=100000, low_memory=False):
                counts += ch.notna().sum().to_numpy()
    bdb_admet = [c for c in bdb_cols if any(k in c.lower() for k in ADMET_KWS)]
    top_bdb = [bdb_cols[i] for i in np.argsort(-counts) if counts[i] >= 1000][:250]
    target_cols = list(dict.fromkeys(public_admet + sorted(bdb_admet) + top_bdb))
    print(f"Mega task selection: {len(target_cols)} tasks (36 public + ADMET-protein + top 250 BindingDB >=1k)", flush=True)

    with zipfile.ZipFile(ONEADMET_ZIP) as zf:
        with zf.open("oneADMET.csv") as f:
            df = pd.read_csv(f, usecols=["SMILES", *target_cols], low_memory=False)
    df = df.loc[df[target_cols].notna().any(axis=1)].reset_index(drop=True)
    print(f"Mega raw rows with >=1 task: {len(df):,} ({time.monotonic()-t0:.1f}s)", flush=True)

    smis = df["SMILES"].astype(str).tolist()
    n_w = 16
    chunks = [smis[i::n_w] for i in range(n_w)]
    t1 = time.monotonic()
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        res = list(ex.map(_worker_filter_dual_tc, [(ch, nov_std_bits, nov_raw_bits) for ch in chunks]))
    iks = [None] * len(smis)
    mtcs = np.ones(len(smis), dtype=np.float32)
    for wi, (ikc, tcc) in enumerate(res):
        iks[wi::n_w] = ikc
        mtcs[wi::n_w] = tcc
    print(f"Dual-Tc (std+raw) anti-leakage filter done in {time.monotonic()-t1:.1f}s", flush=True)

    df["ik14"] = iks
    df["max_tc"] = mtcs
    keep = df["ik14"].notna() & (~df["ik14"].isin(nov_ik14)) & (df["max_tc"] < 0.35)
    print(f"Mega anti-leakage audit: kept {keep.sum():,} / {len(df):,} ({100*keep.mean():.2f}%), max_tc={df.loc[keep, 'max_tc'].max():.4f}", flush=True)
    clean = df.loc[keep].copy()
    assert not clean["ik14"].isin(nov_ik14).any() and float(clean["max_tc"].max()) < 0.35

    first_smi = clean.groupby("ik14", sort=False)["SMILES"].first()
    agg_vals = clean.groupby("ik14", sort=False)[target_cols].mean().astype(np.float32)
    out_df = agg_vals.reset_index()
    out_df.insert(1, "SMILES", first_smi.values)
    valid_tasks = [c for c in target_cols if out_df[c].notna().sum() >= 100]
    out_df = out_df[["ik14", "SMILES", *valid_tasks]]
    out_df.to_parquet(out_path, index=False)
    print(f"Saved {out_path}: {len(out_df):,} unique clean mols x {len(valid_tasks)} tasks in {time.monotonic()-t0:.1f}s", flush=True)
    return out_df


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_canonical_data()
    df = build_mega_parquet(data)
    task_cols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    y_raw = df[task_cols].to_numpy(dtype=np.float32)
    smis = df["SMILES"].astype(str).tolist()
    n_mols, n_tasks = y_raw.shape

    med = np.nanmedian(y_raw, axis=0).astype(np.float32)
    scale = np.maximum(np.nanmean(np.abs(y_raw - med[None, :]), axis=0).astype(np.float32), 1e-3)
    obs = np.isfinite(y_raw)
    y_z = np.clip(np.where(obs, (y_raw - med[None, :]) / scale[None, :], 0.0), -10.0, 10.0).astype(np.float32)

    # Upweight core ADMET tasks 2.5x vs general BindingDB proteome tasks so ADMET precision stays razor-sharp!
    task_counts = obs.sum(axis=0).astype(np.float32)
    task_w = np.clip((3000.0 / np.maximum(task_counts, 100.0)) ** 0.30, 0.5, 2.0).astype(np.float32)
    for j, c in enumerate(task_cols):
        if not c.startswith("BindingDB___") or any(k in c.lower() for k in ADMET_KWS):
            task_w[j] *= 2.5
    task_w_t = torch.from_numpy(task_w).to(dev)

    t1 = time.monotonic()
    n_w = 16
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        res = list(ex.map(_featurize_chunk, [smis[i::n_w] for i in range(n_w)]))
    graphs = [None] * n_mols
    for wi, gc in enumerate(res):
        graphs[wi::n_w] = gc
    valid = [i for i, g in enumerate(graphs) if g is not None]
    graphs = [graphs[i] for i in valid]
    y_z, obs = y_z[valid], obs[valid]
    n_mols = len(graphs)
    print(f"Featurized {n_mols:,} Mega-OneADMET graphs in {time.monotonic()-t1:.1f}s", flush=True)

    rng = np.random.default_rng(42)
    perm_all = rng.permutation(n_mols)
    mon_idx, tr_idx = perm_all[:5000], perm_all[5000:]

    sd = torch.load(CHEMELEON_CKPT, map_location="cpu", weights_only=True)
    mp = BondMessagePassing(**sd["hyper_parameters"])
    mp.load_state_dict(sd["state_dict"])
    model = MegaOneADMETCheMeleon(mp, n_tasks=n_tasks, hidden=1280, drop=0.15).to(dev)

    opt = torch.optim.AdamW(
        [
            {"params": model.mp.parameters(), "lr": 3e-4, "weight_decay": 1e-4},
            {"params": model.head.parameters(), "lr": 1.5e-3, "weight_decay": 1e-4},
        ]
    )
    epochs = 10
    bs = 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    # Store targets compactly on CPU and slice per batch
    y_z_t = torch.from_numpy(y_z)
    obs_t = torch.from_numpy(obs.astype(np.float32))

    print(f"Mega-pretraining CheMeleon on {len(tr_idx):,} clean mols x {n_tasks} tasks for {epochs} epochs ...", flush=True)
    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        ep_perm = tr_idx[rng.permutation(len(tr_idx))]
        lsum, steps = 0.0, 0
        for start in range(0, len(ep_perm), bs):
            bi = ep_perm[start : start + bs]
            bmg = BatchMolGraph([graphs[int(i)] for i in bi])
            bmg.to(dev)
            yb = y_z_t[bi].to(dev, non_blocking=True)
            mb = obs_t[bi].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pred, _ = model(bmg)
                err = F.smooth_l1_loss(pred, yb, reduction="none", beta=0.5)
                wm = mb * task_w_t[None, :]
                loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
            steps += 1
        sched.step()

        if ep in (1, 3, 6, epochs):
            model.eval()
            me, mc = 0.0, 0.0
            with torch.inference_mode():
                for start in range(0, len(mon_idx), 512):
                    bi = mon_idx[start : start + 512]
                    bmg = BatchMolGraph([graphs[int(i)] for i in bi])
                    bmg.to(dev)
                    yb, mb = y_z_t[bi].to(dev), obs_t[bi].to(dev)
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pred, _ = model(bmg)
                    me += float((torch.abs(pred.float() - yb) * mb).sum().item())
                    mc += float(mb.sum().item())
            print(f"  Epoch {ep:2d}/{epochs} | train_loss={lsum/max(steps,1):.4f} | mon_zMAE={me/max(mc,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    ckpt_out = CACHE_DIR / "oneadmet_mega_chemeleon_mp.pt"
    torch.save(
        {"hyper_parameters": sd["hyper_parameters"], "state_dict": {k: v.cpu() for k, v in model.mp.state_dict().items()}, "task_names": task_cols},
        ckpt_out,
    )

    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
    preds_all = np.zeros((len(pb_graphs), n_tasks), dtype=np.float32)
    embs_all = np.zeros((len(pb_graphs), model.mp.output_dim), dtype=np.float16)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(pb_graphs), 256):
            bmg = BatchMolGraph(pb_graphs[start : start + 256])
            bmg.to(dev)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pz, h = model(bmg)
            preds_all[start : start + 256] = pz.float().cpu().numpy() * scale[None, :] + med[None, :]
            embs_all[start : start + 256] = h.float().cpu().numpy().astype(np.float16)

    assert np.isfinite(preds_all).all() and np.isfinite(embs_all).all()
    feat_out = CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz"
    np.savez_compressed(feat_out, preds=preds_all, emb=embs_all, task_names=np.array(task_cols))
    print(f"Saved {ckpt_out} & {feat_out} preds={preds_all.shape}, emb={embs_all.shape} (total {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
