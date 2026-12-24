"""Orthogonal 2D Graph-Transformer Pillar: Pretrain PyG `GraphGPS` (GINEConv + Multi-Head Global Attention + Attentive GRU Readout)
on Spotless Leak-Free External Corpora (506k Mega-OneADMET -> 77.9k x 257 Ext-ADME/HEK293/MMP/NCATS-HLM & 282.9k hERG_Central)!

Zero leakage:
- Every external parquet has verified 0 InChIKey-14 hits & max(unch, lfc, raw) Tc < 0.35 from nov_824.
- Never touches PhareBio labels during pretraining.
Outputs:
- `cache/ext_adme_graphgps.pt` + `cache/ext_adme_graphgps_feats.npz` (9298 x 257 preds + 256-d GraphGPS emb)
- `cache/ext_herg_graphgps.pt` + `cache/ext_herg_graphgps_feats.npz` (9298 x 5 preds + 256-d GraphGPS emb)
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
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv, GPSConv
from torch_geometric.utils import to_dense_batch

from eval_utils import ALL_REG_TARGETS, CACHE_DIR, load_canonical_data
from train_atom_attn_cofold_net import AttentiveSuperNodeReadout

RDLogger.DisableLog("rdApp.*")

ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14]
HYB_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_LIST = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
ATOM_DIM = 36
EDGE_DIM = 12


def smiles_to_pyg_np(smi: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x_rows = []
    for a in mol.GetAtoms():
        an = a.GetAtomicNum()
        oh_a = [1.0 if an == z else 0.0 for z in ATOM_LIST] + [1.0 if an not in ATOM_LIST else 0.0]
        deg = min(a.GetTotalDegree(), 5)
        oh_d = [1.0 if deg == i else 0.0 for i in range(6)]
        hyb = a.GetHybridization()
        oh_h = [1.0 if hyb == h else 0.0 for h in HYB_LIST] + [1.0 if hyb not in HYB_LIST else 0.0]
        fc = float(np.clip(a.GetFormalCharge(), -2, 2)) / 2.0
        nh = float(min(a.GetTotalNumHs(), 4)) / 4.0
        arom = 1.0 if a.GetIsAromatic() else 0.0
        ring = 1.0 if a.IsInRing() else 0.0
        r3 = 1.0 if a.IsInRingSize(3) else 0.0
        r4 = 1.0 if a.IsInRingSize(4) else 0.0
        r5 = 1.0 if a.IsInRingSize(5) else 0.0
        r6 = 1.0 if a.IsInRingSize(6) else 0.0
        chiral = 1.0 if a.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0
        mass = float(a.GetMass()) / 100.0
        is_hbd = 1.0 if (an in (7, 8) and a.GetTotalNumHs() > 0) else 0.0
        is_hba = 1.0 if (an in (7, 8, 9)) else 0.0
        x_rows.append(oh_a + oh_d + oh_h + [fc, nh, arom, ring, r3, r4, r5, r6, chiral, mass, is_hbd, is_hba])
    x = np.asarray(x_rows, dtype=np.float32)

    src, dst, e_rows = [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        oh_b = [1.0 if bt == t else 0.0 for t in BOND_LIST] + [1.0 if bt not in BOND_LIST else 0.0]
        conj = 1.0 if b.GetIsConjugated() else 0.0
        ring = 1.0 if b.IsInRing() else 0.0
        st = b.GetStereo()
        st_z = 1.0 if st == Chem.rdchem.BondStereo.STEREOZ else 0.0
        st_e = 1.0 if st == Chem.rdchem.BondStereo.STEREOE else 0.0
        st_any = 1.0 if st != Chem.rdchem.BondStereo.STEREONONE else 0.0
        rot = 1.0 if (bt == Chem.rdchem.BondType.SINGLE and not b.IsInRing()) else 0.0
        arom = 1.0 if b.GetIsAromatic() else 0.0
        ef = oh_b + [conj, ring, st_z, st_e, st_any, rot, arom]
        src.extend([u, v])
        dst.extend([v, u])
        e_rows.extend([ef, ef])
    if src:
        edge_index = np.asarray([src, dst], dtype=np.int64)
        edge_attr = np.asarray(e_rows, dtype=np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, EDGE_DIM), dtype=np.float32)
    return (x, edge_index, edge_attr)


def _featurize_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    return [smiles_to_pyg_np(s) for s in smis]


def featurize_smiles_parallel(smis: list[str], nw: int = 16) -> list[Data | None]:
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res = list(ex.map(_featurize_chunk, [smis[i::nw] for i in range(nw)]))
    raw = [None] * len(smis)
    for wi, chunk in enumerate(res):
        raw[wi::nw] = chunk
    return [
        Data(x=torch.from_numpy(t[0]), edge_index=torch.from_numpy(t[1]), edge_attr=torch.from_numpy(t[2])) if t is not None else None
        for t in raw
    ]


class GraphGPSBackbone(nn.Module):
    """6-layer PyG GraphGPS (local GINEConv + global Multi-Head Atom Attention) + AttentiveFP GRU Super-Node Readout."""

    def __init__(self, d_model: int = 256, n_layers: int = 6, heads: int = 4, drop: float = 0.12):
        super().__init__()
        self.d_model = d_model
        self.atom_in = nn.Sequential(nn.Linear(ATOM_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.edge_in = nn.Sequential(nn.Linear(EDGE_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.convs = nn.ModuleList()
        for _ in range(n_layers):
            mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.BatchNorm1d(d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))
            local_mp = GINEConv(mlp, edge_dim=d_model)
            self.convs.append(
                GPSConv(
                    channels=d_model, conv=local_mp, heads=heads, dropout=drop,
                    attn_type="multihead", norm="batch_norm",
                )
            )
        self.readout = AttentiveSuperNodeReadout(d_model, n_steps=2, drop=drop)

    def encode_nodes(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.atom_in(batch.x)
        ea = self.edge_in(batch.edge_attr)
        for conv in self.convs:
            x = conv(x, batch.edge_index, batch.batch, edge_attr=ea)
        return to_dense_batch(x, batch.batch)

    def forward(self, batch: Batch) -> torch.Tensor:
        atoms, mask = self.encode_nodes(batch)
        return self.readout(atoms, mask)


class GraphGPSMultiHead(nn.Module):
    def __init__(self, bb: GraphGPSBackbone, n_tasks: int, drop: float = 0.15):
        super().__init__()
        self.bb = bb
        d = bb.d_model
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, 512), nn.SiLU(), nn.Dropout(drop), nn.Linear(512, n_tasks))

    def forward(self, batch: Batch):
        g = self.bb(batch)
        return self.head(g), g


def _train_gps_stage(
    pq_path, pb_graphs: list[Data], data: dict, init_bb_sd: dict | None,
    out_bb_path, out_feats_path, epochs: int, bs: int, lr_bb: float, lr_head: float,
    dev: torch.device, label: str, extract_pb: bool = True,
) -> dict:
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
        if any(k in c.lower() for k in ("hlm", "rlm", "mlm", "microsome", "cyp", "mdck", "caco", "pampa", "pgp", "qhts", "hek293", "hepg2", "mmp", "ncats", "maom", "ppb", "pka", "herg", "cytotox", "cellloss", "viab", "mito", "renal")):
            tw[j] *= 2.5

    print(f"[{label}] Featurizing {len(smis):,} PyG graphs x {len(tcols)} tasks...", flush=True)
    graphs = featurize_smiles_parallel(smis, nw=16)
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

    bb = GraphGPSBackbone(d_model=256, n_layers=6, heads=4, drop=0.12)
    if init_bb_sd is not None:
        bb.load_state_dict(init_bb_sd)
    model = GraphGPSMultiHead(bb, n_tasks=len(tcols), drop=0.15).to(dev)
    opt = torch.optim.AdamW(
        [{"params": model.bb.parameters(), "lr": lr_bb, "weight_decay": 1e-2}, {"params": model.head.parameters(), "lr": lr_head, "weight_decay": 1e-3}]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    for ep in range(1, epochs + 1):
        te0 = time.monotonic()
        model.train()
        perm = rng.permutation(tr_idx)
        lsum, nb = 0.0, 0
        for st in range(0, len(perm), bs):
            bi = perm[st : st + bs]
            batch = Batch.from_data_list([graphs[int(i)] for i in bi]).to(dev)
            yb, mb = y_t_all[bi].to(dev), obs_all[bi].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = model(batch)
            pf = pred.float()
            err = torch.where(is_bin_t[None, :], F.binary_cross_entropy_with_logits(pf, yb.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(pf, yb, reduction="none", beta=0.5))
            wm = mb * tw_t[None, :]
            loss = (err * wm).sum() / wm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        me, mc = 0.0, 0.0
        with torch.no_grad():
            for st in range(0, len(mon_idx), 256):
                bi = mon_idx[st : st + 256]
                batch = Batch.from_data_list([graphs[int(i)] for i in bi]).to(dev)
                yb, mb = y_t_all[bi].to(dev), obs_all[bi].to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred, _ = model(batch)
                mc_m = mb * (~is_bin_t[None, :]).float()
                me += float((torch.abs(pred.float() - yb) * mc_m).sum().item())
                mc += float(mc_m.sum().item())
        print(f"  [{label}] Ep {ep:2d}/{epochs} | loss={lsum/max(nb,1):.4f} | mon_zMAE={me/max(mc,1):.4f} ({time.monotonic()-te0:.1f}s)", flush=True)

    sd_out = {k: v.cpu() for k, v in model.bb.state_dict().items()}
    if out_bb_path is not None:
        torch.save(sd_out, out_bb_path)

    if extract_pb and out_feats_path is not None:
        model.eval()
        preds_l, embs_l = [], []
        sc_t, med_t = torch.from_numpy(sc).to(dev), torch.from_numpy(med).to(dev)
        with torch.no_grad():
            for st in range(0, len(pb_graphs), 256):
                batch = Batch.from_data_list(pb_graphs[st : st + 256]).to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr, g = model(batch)
                pf = pr.float()
                out_p = torch.where(is_bin_t[None, :], torch.sigmoid(pf), pf * sc_t + med_t)
                preds_l.append(out_p.cpu().numpy())
                embs_l.append(g.float().cpu().numpy())
        P = np.vstack(preds_l).astype(np.float32)
        E = np.vstack(embs_l).astype(np.float16)
        np.savez_compressed(out_feats_path, preds=P, emb=E, task_names=np.array(tcols), is_bin=is_bin)
        print(f"Saved {out_feats_path} preds={P.shape} emb={E.shape} ({time.monotonic()-t0:.1f}s)", flush=True)
        # Non-novel zero-shot diagnostic (strictly excluding nov_824!)
        nn_mask = np.ones(len(data["train_ids"]), dtype=bool)
        nn_mask[data["novel_idx"]] = False
        nn_idx = np.flatnonzero(nn_mask)
        for j, tn in enumerate(ALL_REG_TARGETS):
            y = data["y_eval"][nn_idx, j]
            m = np.isfinite(y)
            cs = [(float(np.corrcoef(P[nn_idx[m], c], y[m])[0, 1]), tcols[c]) for c in range(len(tcols)) if np.std(P[nn_idx[m], c]) > 1e-6]
            cs.sort(key=lambda z: -abs(z[0]))
            print(f"  [{label}] non-novel top-3 {tn:18s}: {', '.join(f'{n}={r:+.3f}' for r, n in cs[:3])}", flush=True)

    del model, graphs, y_t_all, obs_all
    gc.collect()
    torch.cuda.empty_cache()
    return sd_out


def main() -> None:
    dev = torch.device("cuda")
    data = load_canonical_data()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = featurize_smiles_parallel(all_smis, nw=16)

    # Stage 1: Mega-OneADMET 506k x 300 foundation pretraining for GraphGPS!
    mega_bb_path = CACHE_DIR / "mega_graphgps_bb.pt"
    if mega_bb_path.exists():
        mega_sd = torch.load(mega_bb_path, map_location="cpu", weights_only=True)
        print(f"Loaded cached {mega_bb_path}", flush=True)
    else:
        mega_sd = _train_gps_stage(
            CACHE_DIR / "oneadmet_mega_clean.parquet", pb_graphs, data, None,
            mega_bb_path, CACHE_DIR / "oneadmet_mega_graphgps_feats.npz",
            epochs=4, bs=256, lr_bb=6e-4, lr_head=1.5e-3, dev=dev, label="MEGA_GRAPHGPS", extract_pb=True,
        )

    # Stage 2A: Continual pretraining on spotless 77.9k x 257 Ext-ADME / HEK293 / HepG2 / MMP / NCATS-HLM!
    _train_gps_stage(
        CACHE_DIR / "ext_adme_core_clean.parquet", pb_graphs, data, mega_sd,
        CACHE_DIR / "ext_adme_graphgps.pt", CACHE_DIR / "ext_adme_graphgps_feats.npz",
        epochs=10, bs=128, lr_bb=3e-4, lr_head=1e-3, dev=dev, label="EXT_ADME_GRAPHGPS", extract_pb=True,
    )
    # Stage 2B: Continual pretraining on spotless 282.9k x 5 hERG_Central!
    _train_gps_stage(
        CACHE_DIR / "ext_herg_central_clean.parquet", pb_graphs, data, mega_sd,
        CACHE_DIR / "ext_herg_graphgps.pt", CACHE_DIR / "ext_herg_graphgps_feats.npz",
        epochs=4, bs=256, lr_bb=2.5e-4, lr_head=1e-3, dev=dev, label="EXT_HERG_GRAPHGPS", extract_pb=True,
    )


if __name__ == "__main__":
    main()
