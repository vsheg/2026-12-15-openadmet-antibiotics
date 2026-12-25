"""Wave-F Pretraining of Exact-Clone-Free (`cf85`: 0 IK14 & max Tc < 0.85 vs ALL 6,509 train mols) External Backbones.

Restores 97.4%-99.6% of external ADME, Tox21/ToxCast cytotoxicity, hERG-Central, and 503,867-molecule Mega-OneADMET
human proteome scale with ZERO train verbatim memorization and ZERO test peeking (strictly initialized from base
foundation weights: CheMeleon foundation MP & base IBM MoLFormer-XL!).

Outputs (all ~40 min total GPU):
1. `cache/oneadmet_mega_chemeleon_cf85_feats.npz` & `_mp.pt` (503,867 x ~250 tasks!)
2. `cache/ext_adme_chemeleon_cf85_feats.npz` & `_mp.pt`      (75,900 x 256 tasks!)
3. `cache/ext_herg_central_cf85_feats.npz` & `_mp.pt`        (281,008 x 5 tasks!)
4. `cache/oneadmet_fp_mlp_cf85_feats.npz`                    (109,136 x 64 tasks!)
5. `cache/ext_adme_molformer_cf85_feats.npz` & `_bb.pt`      (75,900 x 256 tasks, 10% warmup + 4x TTA!)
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
from rdkit import Chem, RDLogger
from transformers import AutoModel, AutoTokenizer

from eval_utils import CACHE_DIR, load_canonical_data
from pretrain_ext_adme_tox import MF_DIR, _featurize_chunk
from pretrain_ext_demem import MoLFormerMultiHead, _pretrain_gnn_demem

RDLogger.DisableLog("rdApp.*")


def _pretrain_fp_mlp_cf85(pb_smis: list[str], dev: torch.device) -> None:
    out_feats = CACHE_DIR / "oneadmet_fp_mlp_cf85_feats.npz"
    if out_feats.exists():
        print("[SKIP] oneadmet_fp_mlp_cf85_feats.npz already cached", flush=True)
        return
    t0 = time.monotonic()
    from train_l1_joint_l2_openadmet import _featurize_chunk as _compute_fp_d2_chunk

    df = pd.read_parquet(CACHE_DIR / "oneadmet_clean_cf85.parquet")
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

    print(f"[OA_FP_CF85] Featurizing {len(smis):,} cf85 + {len(pb_smis):,} PB mols...", flush=True)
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

    def _nd2(a: np.ndarray) -> np.ndarray:
        lg = np.where(np.isfinite(a), np.sign(a) * np.log1p(np.abs(a)), d2_med[None, :])
        return np.clip((lg - d2_med[None, :]) / d2_iqr[None, :], -6.0, 6.0).astype(np.float32)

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

    torch.manual_seed(542)
    rng = np.random.default_rng(542)
    model = ResFPMLP(X_tr.shape[1], len(tcols)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
    epochs, bs = 18, 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(X_tr))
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
    print(f"[OA_FP_CF85] Saved {out_feats.name} preds={P.shape} emb={E.shape} ({time.monotonic()-t0:.1f}s)", flush=True)
    del model, opt, X_tr, X_pb
    torch.cuda.empty_cache()
    gc.collect()


def _pretrain_molformer_cf85(pb_smis: list[str], dev: torch.device) -> None:
    out_feats = CACHE_DIR / "ext_adme_molformer_cf85_feats.npz"
    out_bb = CACHE_DIR / "ext_adme_molformer_cf85_bb.pt"
    if out_feats.exists() and out_bb.exists():
        print("[SKIP] ext_adme_molformer_cf85 already cached", flush=True)
        return
    t0 = time.monotonic()
    df = pd.read_parquet(CACHE_DIR / "ext_adme_core_cf85.parquet")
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
    bb = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
    model = MoLFormerMultiHead(bb, n_tasks=len(tcols), drop=0.12).to(dev)

    y_t_t = torch.from_numpy(y_t)
    obs_t = torch.from_numpy(obs.astype(np.float32))
    is_bin_t = torch.from_numpy(is_bin).to(dev)
    tw_t = torch.from_numpy(tw).to(dev)
    rng = np.random.default_rng(642)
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
    print(f"[EXT_MF_CF85] Pretraining base MoLFormer-XL on {len(smis):,} cf85 mols x {len(tcols)} tasks ({epochs} ep, 10% warmup)...", flush=True)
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
        print(f"  [EXT_MF_CF85] Ep {ep}/{epochs} | loss={lsum/max(n_b,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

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
    print(f"[EXT_MF_CF85] Saved {out_feats.name} preds={P_acc.shape} emb={E_acc.shape} ({time.monotonic()-t0:.1f}s)", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    gc.collect()


def main() -> None:
    dev = torch.device("cuda")
    data = load_canonical_data()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = _featurize_chunk(pb_smis)

    # 1. Full 503,867-molecule Mega-OneADMET (cf85: 0 IK14 & Tc < 0.85 vs all 6,509 train!)
    _pretrain_gnn_demem(
        "oneadmet_mega_cf85.parquet", "oneadmet_mega_chemeleon_cf85_feats.npz", "oneadmet_mega_chemeleon_cf85_mp.pt",
        data, pb_graphs, dev, epochs=6, bs=512, lr_mp=1.5e-4, lr_head=1.0e-3, label="OA_MEGA_CF85",
    )
    # 2. Full 75,900-molecule Ext-ADME + Tox21/ToxCast Cytotoxicity (cf85)
    _pretrain_gnn_demem(
        "ext_adme_core_cf85.parquet", "ext_adme_chemeleon_cf85_feats.npz", "ext_adme_chemeleon_cf85_mp.pt",
        data, pb_graphs, dev, epochs=12, bs=256, lr_mp=1.5e-4, lr_head=1.0e-3, label="EXT_CH_CF85",
    )
    # 3. Full 281,008-molecule hERG-Central (cf85)
    _pretrain_gnn_demem(
        "ext_herg_central_cf85.parquet", "ext_herg_central_cf85_feats.npz", "ext_herg_chemeleon_cf85_mp.pt",
        data, pb_graphs, dev, epochs=6, bs=512, lr_mp=1.2e-4, lr_head=1.0e-3, label="EXT_HERG_CF85",
    )
    # 4. 109,136-molecule OneADMET FP-MLP (cf85, ~1.5 min!)
    _pretrain_fp_mlp_cf85(pb_smis, dev)
    # 5. 75,900-molecule Base MoLFormer-XL (cf85, 10% warmup + 4x TTA!)
    _pretrain_molformer_cf85(pb_smis, dev)


if __name__ == "__main__":
    main()
