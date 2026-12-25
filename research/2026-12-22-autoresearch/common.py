"""Shared utilities, TFM wrappers, cf85 transfer loader, and GNN/CoFold modules for Checkpoint #7."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data import BatchMolGraph
from chemprop.nn import BondMessagePassing
from rdkit import Chem, RDLogger
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv, GPSConv
from torch_geometric.utils import to_dense_batch

from eval_utils import CACHE_DIR

RDLogger.DisableLog("rdApp.*")

B2_TARGET_PK = {
    "HLM_CLint": ("CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C19", "CYP2C8"),
    "MDCK-MDR1_Papp": ("Pgp_ABCB1", "BCRP_ABCG2"),
    "PPB_fu": ("HSA_ALB_Site1", "HSA_ALB_Site2", "AGP_ORM"),
    "RPTEC_Cytotoxicity": ("MATE1_SLC47A1", "OCT2_SLC22A2", "OAT1_SLC22A6"),
    "hERG_Inhibition": ("hERG_KCNH2",),
}

TARGET_U2_DOCK = {
    "HLM_CLint": "u2_dock_cyp6",
    "MDCK-MDR1_Papp": "u2_dock_efflux2",
    "PPB_fu": "u2_dock_ppb3",
    "RPTEC_Cytotoxicity": "u2_dock_renal3",
    "hERG_Inhibition": "u2_dock_herg",
}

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


def _impute_median(xtr: np.ndarray, xva: np.ndarray, xte: np.ndarray):
    med = np.nanmedian(xtr.astype(np.float64), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return (
        np.where(np.isfinite(xtr), xtr, med).astype(np.float32),
        np.where(np.isfinite(xva), xva, med).astype(np.float32),
        np.where(np.isfinite(xte), xte, med).astype(np.float32),
    )


def _svd_std_block(src: np.ndarray, tr_idx, va_idx, te_idx, nc: int, seed: int):
    a = src.astype(np.float64)
    med = np.nanmedian(a[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr = np.where(np.isfinite(a[tr_idx]), a[tr_idx], med)
    va = np.where(np.isfinite(a[va_idx]), a[va_idx], med)
    te = np.where(np.isfinite(a[te_idx]), a[te_idx], med)
    ss = StandardScaler().fit(tr)
    tr_s = np.clip(ss.transform(tr), -6.0, 6.0).astype(np.float32)
    va_s = np.clip(ss.transform(va), -6.0, 6.0).astype(np.float32)
    te_s = np.clip(ss.transform(te), -6.0, 6.0).astype(np.float32)
    svd = TruncatedSVD(n_components=min(nc, tr_s.shape[1] - 1), random_state=seed)
    return svd.fit_transform(tr_s).astype(np.float32), svd.transform(va_s).astype(np.float32), svd.transform(te_s).astype(np.float32)


def _std_clip(arr: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray):
    a = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
    med = np.nanmedian(a[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    tr = np.where(np.isfinite(a[tr_idx]), a[tr_idx], med)
    va = np.where(np.isfinite(a[va_idx]), a[va_idx], med)
    te = np.where(np.isfinite(a[te_idx]), a[te_idx], med)
    mu = tr.mean(axis=0, keepdims=True)
    sd = np.maximum(tr.std(axis=0, keepdims=True), 1e-4)
    return np.clip((tr - mu) / sd, -6.0, 6.0), np.clip((va - mu) / sd, -6.0, 6.0), np.clip((te - mu) / sd, -6.0, 6.0)


def _qt_block(arr: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray, seed: int):
    a = arr.astype(np.float64)
    med = np.nanmedian(a[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr = np.where(np.isfinite(a[tr_idx]), a[tr_idx], med)
    va = np.where(np.isfinite(a[va_idx]), a[va_idx], med)
    te = np.where(np.isfinite(a[te_idx]), a[te_idx], med)
    keep = np.ptp(tr, axis=0) > 1e-12
    qt = QuantileTransformer(n_quantiles=min(512, len(tr)), output_distribution="normal", random_state=seed)
    return (
        np.clip(qt.fit_transform(tr[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(va[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(te[:, keep]), -5.0, 5.0).astype(np.float32),
    )


def _cluster_inner_folds(tr_idx: np.ndarray, cluster_ids: np.ndarray, n_sub: int = 4, seed: int = 42) -> np.ndarray:
    by_cl: dict[int, list[int]] = defaultdict(list)
    for pos, row_i in enumerate(tr_idx):
        by_cl[int(cluster_ids[row_i])].append(pos)
    rng = np.random.default_rng(seed)
    groups = list(by_cl.values())
    order = sorted(range(len(groups)), key=lambda i: (-len(groups[i]), float(rng.random())))
    sizes = [0] * n_sub
    sub = np.zeros(len(tr_idx), dtype=np.int64)
    for gi in order:
        b = int(np.argmin(sizes))
        for p in groups[gi]:
            sub[p] = b
        sizes[b] += len(groups[gi])
    return sub


def _ord_to_probs(ord_logits: torch.Tensor, cls_logits: torch.Tensor) -> torch.Tensor:
    s1 = torch.sigmoid(ord_logits[:, 0])
    s2 = s1 * torch.sigmoid(ord_logits[:, 1])
    p_ord = torch.stack([(1.0 - s1).clamp(min=1e-5), (s1 - s2).clamp(min=1e-5), s2.clamp(min=1e-5)], dim=-1)
    p_ord = p_ord / p_ord.sum(dim=-1, keepdim=True)
    p_cls = F.softmax(cls_logits, dim=-1)
    p = 0.5 * p_ord + 0.5 * p_cls
    return p / p.sum(dim=-1, keepdim=True)


def load_all_wave_g_transfer_pool() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    files = (
        ("oa_mega", "oneadmet_mega_chemeleon_cf85_feats.npz"),
        ("oa_fp", "oneadmet_fp_mlp_cf85_feats.npz"),
        ("ext_ch", "ext_adme_plus_chemeleon_cf85_feats.npz"),
        ("ext_mf", "ext_adme_plus_molformer_cf85_feats.npz"),
        ("ext_gps", "ext_adme_plus_graphgps_cf85_feats.npz"),
        ("ext_u2", "ext_adme_unimol2_cf85_feats.npz"),
        ("ext_herg", "ext_herg_central_cf85_feats.npz"),
    )
    preds_list, embs = [], {}
    for tag, fn in files:
        p = CACHE_DIR / fn
        assert p.exists(), f"Missing {p}!"
        d = np.load(p, allow_pickle=True)
        P = d["preds"].astype(np.float32)
        if "task_names" in d:
            keep = [i for i, n in enumerate([str(x) for x in d["task_names"]]) if n != "maom_hlm_stab"]
            P = P[:, keep]
        preds_list.append(P)
        embs[f"{tag}_emb"] = d["emb"].astype(np.float32)
    return np.hstack(preds_list).astype(np.float32), embs


def select_fold_topk_transfer(P_all: np.ndarray, y_tr: np.ndarray, tr_idx: np.ndarray, k_top: int = 200) -> np.ndarray:
    m = np.isfinite(y_tr)
    X_sub, yt = P_all[tr_idx[m]], y_tr[m]
    ry = rankdata(yt).astype(np.float64)
    ry -= ry.mean()
    ry /= max(np.linalg.norm(ry), 1e-12)
    scores = np.zeros(X_sub.shape[1], dtype=np.float64)
    for c in range(X_sub.shape[1]):
        col = X_sub[:, c]
        fin = np.isfinite(col)
        if fin.sum() < 50 or np.nanstd(col) < 1e-7:
            continue
        rx = rankdata(np.where(fin, col, np.nanmedian(col))).astype(np.float64)
        rx -= rx.mean()
        nrx = np.linalg.norm(rx)
        if nrx > 1e-12:
            scores[c] = abs(float(np.dot(rx / nrx, ry)))
    return np.sort(np.argsort(-scores)[: min(k_top, X_sub.shape[1])])


def _predict_causilo(xtr, ytr, xva, xte, is_clf: bool, seed: int):
    from causilo import CausiloClassifier, CausiloRegressor

    xtr, xva, xte = _impute_median(xtr, xva, xte)
    if is_clf:
        m = CausiloClassifier(device="cuda", model_version="1.5", random_state=seed)
        m.fit(xtr, ytr.astype(np.int64))
        pv, pt = m.predict_proba(xva).astype(np.float32), m.predict_proba(xte).astype(np.float32)
    else:
        m = CausiloRegressor(device="cuda", model_version="1.5", random_state=seed)
        m.fit(xtr, ytr.astype(np.float32))
        pv, pt = m.predict(xva, output_type="median").astype(np.float32), m.predict(xte, output_type="median").astype(np.float32)
    del m
    torch.cuda.empty_cache()
    return pv, pt


def _predict_causilo_reg_with_qtier(xtr, ytr, xva, xte, seed: int = 42, lo_cut: float = 30.0, hi_cut: float = 70.0):
    from causilo import CausiloRegressor

    xtr, xva, xte = _impute_median(xtr, xva, xte)
    m = CausiloRegressor(device="cuda", model_version="1.5", random_state=seed)
    m.fit(xtr, ytr.astype(np.float32))
    q_va = np.asarray(m.predict(xva, output_type="raw"), dtype=np.float32)
    q_te = np.asarray(m.predict(xte, output_type="raw"), dtype=np.float32)
    del m
    torch.cuda.empty_cache()

    def _to_mp(q_mat: np.ndarray):
        med = np.median(q_mat, axis=1).astype(np.float32)
        p0, p2 = (q_mat < lo_cut).mean(axis=1), (q_mat >= hi_cut).mean(axis=1)
        pr = np.clip(np.column_stack([p0, np.clip(1.0 - p0 - p2, 0.0, 1.0), p2]).astype(np.float32), 1e-4, 1.0)
        return med, pr / pr.sum(axis=1, keepdims=True)

    mv, pv = _to_mp(q_va)
    mt, pt = _to_mp(q_te)
    return mv, mt, pv, pt


def _predict_kumo_n(xtr, ytr, xva, xte, is_clf: bool, model_cache: dict, seed: int, num_estimators: int = 16):
    import sdm

    dev = torch.device("cuda")
    xtr, xva, xte = _impute_median(xtr, xva, xte)
    key = "clf" if is_clf else "reg"
    if key not in model_cache:
        model_cache[key] = sdm.models.KumoTabular(task="classification" if is_clf else "regression", size="large", pretrained=True, device=dev)
    model = model_cache[key]
    cols = [f"f{i}" for i in range(xtr.shape[1])]
    n_tr, n_va = len(xtr), len(xva)
    tbl_x = sdm.TableTensor.from_pandas(pd.DataFrame(np.vstack([xtr, xva, xte]), columns=cols), stypes={c: "numerical" for c in cols}, device=dev)
    tbl_y = sdm.TableTensor.from_pandas(
        pd.DataFrame({"y": ytr.astype(int if is_clf else np.float32)}), stypes={"y": "categorical" if is_clf else "numerical"}, device=dev
    )["y"]
    gen = torch.Generator(device=dev).manual_seed(seed)
    try:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x_context=tbl_x[:n_tr], y_context=tbl_y, x_query=tbl_x[n_tr:], num_estimators=num_estimators, estimator_batch_size=1, generator=gen)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gen = torch.Generator(device=dev).manual_seed(seed)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x_context=tbl_x[:n_tr], y_context=tbl_y, x_query=tbl_x[n_tr:], num_estimators=num_estimators, estimator_batch_size=1, offload="cpu", generator=gen)
    df_o = out.to_pandas()
    if is_clf:
        arr = df_o[["0", "1", "2"] if "0" in df_o.columns else [0, 1, 2]].to_numpy(dtype=np.float32)
    else:
        arr = df_o["q500"].to_numpy(dtype=np.float32) if "q500" in df_o.columns else np.median(df_o.to_numpy(dtype=np.float32), axis=1)
    del tbl_x, tbl_y, out
    torch.cuda.empty_cache()
    return arr[:n_va], arr[n_va:]


def _predict_kumo_reg_with_qtier(xtr, ytr, xva, xte, model_cache: dict, seed: int = 42, num_estimators: int = 16, lo_cut: float = 30.0, hi_cut: float = 70.0):
    import sdm

    dev = torch.device("cuda")
    xtr, xva, xte = _impute_median(xtr, xva, xte)
    if "reg" not in model_cache:
        model_cache["reg"] = sdm.models.KumoTabular(task="regression", size="large", pretrained=True, device=dev)
    model = model_cache["reg"]
    n_tr, n_va = len(xtr), len(xva)
    x_all = np.vstack([xtr, xva, xte]).astype(np.float32)
    cols = [f"f{i}" for i in range(x_all.shape[1])]
    tbl_x = sdm.TableTensor.from_pandas(pd.DataFrame(x_all, columns=cols), stypes={c: "numerical" for c in cols}, device=dev)
    tbl_y = sdm.TableTensor.from_pandas(pd.DataFrame({"y": ytr.astype(np.float32)}), stypes={"y": "numerical"}, device=dev)["y"]
    gen = torch.Generator(device=dev).manual_seed(seed)
    try:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x_context=tbl_x[:n_tr], y_context=tbl_y, x_query=tbl_x[n_tr:], num_estimators=num_estimators, estimator_batch_size=1, generator=gen)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gen = torch.Generator(device=dev).manual_seed(seed)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x_context=tbl_x[:n_tr], y_context=tbl_y, x_query=tbl_x[n_tr:], num_estimators=num_estimators, estimator_batch_size=1, offload="cpu", generator=gen)
    df_o = out.to_pandas()
    q_mat = df_o.to_numpy(dtype=np.float32)
    med = df_o["q500"].to_numpy(dtype=np.float32) if "q500" in df_o.columns else np.median(q_mat, axis=1)
    p0, p2 = (q_mat < lo_cut).mean(axis=1), (q_mat >= hi_cut).mean(axis=1)
    probs = np.clip(np.column_stack([p0, np.clip(1.0 - p0 - p2, 0.0, 1.0), p2]).astype(np.float32), 1e-4, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    del tbl_x, tbl_y, out
    torch.cuda.empty_cache()
    return med[:n_va], med[n_va:], probs[:n_va], probs[n_va:]


class AttentiveSuperNodeReadout(nn.Module):
    def __init__(self, d_model: int, n_steps: int = 2, drop: float = 0.20):
        super().__init__()
        self.n_steps = n_steps
        self.q_proj, self.k_proj, self.v_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.attn_score = nn.Linear(d_model * 2, 1)
        self.gru = nn.GRUCell(d_model, d_model)
        self.drop = nn.Dropout(drop)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, atoms: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.float().unsqueeze(-1)
        s = (atoms * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        k, v = self.k_proj(atoms), self.v_proj(atoms)
        for _ in range(self.n_steps):
            q = self.q_proj(s).unsqueeze(1).expand_as(k)
            e = F.leaky_relu(self.attn_score(torch.cat([q, k], dim=-1)).squeeze(-1), 0.2).masked_fill(~mask, -1e4)
            ctx = (torch.softmax(e, dim=-1).unsqueeze(-1) * self.drop(v)).sum(dim=1)
            s = self.gru(F.elu(ctx), s)
        return self.norm(s)


class AtomAttnCoFoldNet(nn.Module):
    def __init__(self, mp: BondMessagePassing, token_dims: list[int], d_model: int = 256, drop: float = 0.28):
        super().__init__()
        self.mp = mp
        self.atom_proj = nn.Sequential(nn.LayerNorm(mp.output_dim), nn.Dropout(0.15), nn.Linear(mp.output_dim, d_model), nn.LayerNorm(d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True)
        self.atom_xfmr = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.super_readout = AttentiveSuperNodeReadout(d_model, n_steps=2, drop=drop)
        self.tok_projs = nn.ModuleList([nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, d_model), nn.LayerNorm(d_model)) for dim in token_dims])
        self.mod_emb = nn.Parameter(torch.randn(1, len(token_dims), d_model) * 0.02)
        self.atom_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.task_queries = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)
        self.cross_attn1 = nn.MultiheadAttention(d_model, num_heads=8, dropout=drop, batch_first=True)
        self.q_norm1 = nn.LayerNorm(d_model)
        self.q_ffn1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))
        self.cross_attn2 = nn.MultiheadAttention(d_model, num_heads=8, dropout=drop, batch_first=True)
        self.q_norm2 = nn.LayerNorm(d_model)
        self.q_ffn2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))
        self.task_heads = nn.ModuleList([nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 1)) for _ in range(5)])
        self.herg_ord_head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 2))
        self.herg_cls_head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 3))

    def forward(self, bmg: BatchMolGraph, mod_tokens: list[torch.Tensor]):
        atoms, atom_mask = to_dense_batch(self.atom_proj(self.mp(bmg)), bmg.batch)
        atoms = self.atom_xfmr(atoms, src_key_padding_mask=~atom_mask)
        super_tok = self.super_readout(atoms, atom_mask)
        m_toks = torch.stack([p(x) for x, p in zip(mod_tokens, self.tok_projs, strict=True)], dim=1) + self.mod_emb
        B, n_m, _ = m_toks.shape
        kv = torch.cat([atoms + self.atom_type_emb, super_tok.unsqueeze(1), m_toks], dim=1)
        pad_mask = torch.cat([~atom_mask, torch.zeros((B, 1 + n_m), dtype=torch.bool, device=atoms.device)], dim=1)
        q = self.task_queries.expand(B, -1, -1)
        a1, _ = self.cross_attn1(self.q_norm1(q), kv, kv, key_padding_mask=pad_mask, need_weights=False)
        q = q + a1 + self.q_ffn1(q + a1)
        a2, _ = self.cross_attn2(self.q_norm2(q), kv, kv, key_padding_mask=pad_mask, need_weights=False)
        q = q + a2 + self.q_ffn2(q + a2)
        reg_out = torch.cat([self.task_heads[j](torch.cat([q[:, j], super_tok], dim=-1)) for j in range(5)], dim=-1)
        h_herg = torch.cat([q[:, 4], super_tok], dim=-1)
        return reg_out, self.herg_ord_head(h_herg), self.herg_cls_head(h_herg)


def smiles_to_pyg_np(smi: str):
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
        x_rows.append(oh_a + oh_d + oh_h + [
            float(np.clip(a.GetFormalCharge(), -2, 2)) / 2.0, float(min(a.GetTotalNumHs(), 4)) / 4.0,
            float(a.GetIsAromatic()), float(a.IsInRing()), float(a.IsInRingSize(3)), float(a.IsInRingSize(4)),
            float(a.IsInRingSize(5)), float(a.IsInRingSize(6)),
            float(a.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED), float(a.GetMass()) / 100.0,
            float(an in (7, 8) and a.GetTotalNumHs() > 0), float(an in (7, 8, 9)),
        ])
    src, dst, e_rows = [], [], []
    for b in mol.GetBonds():
        u, v, bt = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType()
        oh_b = [1.0 if bt == t else 0.0 for t in BOND_LIST] + [1.0 if bt not in BOND_LIST else 0.0]
        st = b.GetStereo()
        ef = oh_b + [
            float(b.GetIsConjugated()), float(b.IsInRing()),
            float(st == Chem.rdchem.BondStereo.STEREOZ), float(st == Chem.rdchem.BondStereo.STEREOE),
            float(st != Chem.rdchem.BondStereo.STEREONONE), float(bt == Chem.rdchem.BondType.SINGLE and not b.IsInRing()),
            float(b.GetIsAromatic()),
        ]
        src.extend([u, v]); dst.extend([v, u]); e_rows.extend([ef, ef])
    edge_index = np.asarray([src, dst], dtype=np.int64) if src else np.zeros((2, 0), dtype=np.int64)
    edge_attr = np.asarray(e_rows, dtype=np.float32) if src else np.zeros((0, EDGE_DIM), dtype=np.float32)
    return (np.asarray(x_rows, dtype=np.float32), edge_index, edge_attr)


def _featurize_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    return [smiles_to_pyg_np(s) for s in smis]


def featurize_smiles_parallel(smis: list[str], nw: int = 16) -> list[Data | None]:
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res = list(ex.map(_featurize_chunk, [smis[i::nw] for i in range(nw)]))
    raw = [None] * len(smis)
    for wi, chunk in enumerate(res):
        raw[wi::nw] = chunk
    return [Data(x=torch.from_numpy(t[0]), edge_index=torch.from_numpy(t[1]), edge_attr=torch.from_numpy(t[2])) if t is not None else None for t in raw]


class GraphGPSBackbone(nn.Module):
    def __init__(self, d_model: int = 256, n_layers: int = 6, heads: int = 4, drop: float = 0.12):
        super().__init__()
        self.d_model = d_model
        self.atom_in = nn.Sequential(nn.Linear(ATOM_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.edge_in = nn.Sequential(nn.Linear(EDGE_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.convs = nn.ModuleList([
            GPSConv(channels=d_model, conv=GINEConv(nn.Sequential(nn.Linear(d_model, d_model * 2), nn.BatchNorm1d(d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model)), edge_dim=d_model), heads=heads, dropout=drop, attn_type="multihead", norm="batch_norm")
            for _ in range(n_layers)
        ])
        self.readout = AttentiveSuperNodeReadout(d_model, n_steps=2, drop=drop)

    def encode_nodes(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        x, ea = self.atom_in(batch.x), self.edge_in(batch.edge_attr)
        for conv in self.convs:
            x = conv(x, batch.edge_index, batch.batch, edge_attr=ea)
        return to_dense_batch(x, batch.batch)

    def forward(self, batch: Batch) -> torch.Tensor:
        atoms, mask = self.encode_nodes(batch)
        return self.readout(atoms, mask)


class GraphGPSCoFoldNet(nn.Module):
    def __init__(self, bb: GraphGPSBackbone, token_dims: list[int], d_model: int = 256, drop: float = 0.28):
        super().__init__()
        self.bb = bb
        self.tok_projs = nn.ModuleList([nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, d_model), nn.LayerNorm(d_model)) for dim in token_dims])
        self.mod_emb = nn.Parameter(torch.randn(1, len(token_dims), d_model) * 0.02)
        self.atom_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.task_queries = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)
        self.cross_attn1 = nn.MultiheadAttention(d_model, num_heads=8, dropout=drop, batch_first=True)
        self.q_norm1 = nn.LayerNorm(d_model)
        self.q_ffn1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))
        self.cross_attn2 = nn.MultiheadAttention(d_model, num_heads=8, dropout=drop, batch_first=True)
        self.q_norm2 = nn.LayerNorm(d_model)
        self.q_ffn2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))
        self.task_heads = nn.ModuleList([nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 1)) for _ in range(5)])
        self.herg_ord_head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 2))
        self.herg_cls_head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_model // 2, 3))

    def forward(self, batch: Batch, mod_tokens: list[torch.Tensor]):
        atoms, atom_mask = self.bb.encode_nodes(batch)
        super_tok = self.bb.readout(atoms, atom_mask)
        m_toks = torch.stack([p(x) for x, p in zip(mod_tokens, self.tok_projs, strict=True)], dim=1) + self.mod_emb
        B, n_m, _ = m_toks.shape
        kv = torch.cat([atoms + self.atom_type_emb, super_tok.unsqueeze(1), m_toks], dim=1)
        pad_mask = torch.cat([~atom_mask, torch.zeros((B, 1 + n_m), dtype=torch.bool, device=atoms.device)], dim=1)
        q = self.task_queries.expand(B, -1, -1)
        a1, _ = self.cross_attn1(self.q_norm1(q), kv, kv, key_padding_mask=pad_mask, need_weights=False)
        q = q + a1 + self.q_ffn1(q + a1)
        a2, _ = self.cross_attn2(self.q_norm2(q), kv, kv, key_padding_mask=pad_mask, need_weights=False)
        q = q + a2 + self.q_ffn2(q + a2)
        reg_out = torch.cat([self.task_heads[j](torch.cat([q[:, j], super_tok], dim=-1)) for j in range(5)], dim=-1)
        h_herg = torch.cat([q[:, 4], super_tok], dim=-1)
        return reg_out, self.herg_ord_head(h_herg), self.herg_cls_head(h_herg)


def bayes_expected_mcc_decode(probs: np.ndarray, n_sweeps: int = 8) -> np.ndarray:
    """Zero-parameter, zero-label Bayes-optimal multiclass MCC decoder given calibrated posterior P (N, 3)."""
    P = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    P /= P.sum(axis=1, keepdims=True)
    N, K = P.shape
    yhat = P.argmax(axis=1).astype(np.int64)
    C = np.zeros((K, K), dtype=np.float64)
    for j in range(K):
        C[:, j] = P[yhat == j].sum(axis=0)
    t = C.sum(axis=1)
    denom_t = np.sqrt(max(N * N - float(np.sum(t * t)), 1e-12))

    for _ in range(n_sweeps):
        changed = 0
        c_cur = float(np.trace(C))
        p_cur = C.sum(axis=0)
        for n in range(N):
            old_j = yhat[n]
            pn = P[n]
            c_base = c_cur - pn[old_j]
            p_cur[old_j] -= 1.0
            sum_p2_base = float(np.dot(p_cur, p_cur))
            tp_base = float(np.dot(t, p_cur))
            best_j, best_v = old_j, -1e9
            for j in range(K):
                c_new = c_base + pn[j]
                tp_new = tp_base + t[j]
                sp2_new = sum_p2_base + 2.0 * p_cur[j] + 1.0
                v = (c_new * N - tp_new) / (denom_t * np.sqrt(max(N * N - sp2_new, 1e-12)))
                if v > best_v:
                    best_v, best_j = v, j
            p_cur[best_j] += 1.0
            c_cur = c_base + pn[best_j]
            if best_j != old_j:
                C[:, old_j] -= pn
                C[:, best_j] += pn
                yhat[n] = best_j
                changed += 1
        if changed == 0:
            break
    return yhat.astype(int)
