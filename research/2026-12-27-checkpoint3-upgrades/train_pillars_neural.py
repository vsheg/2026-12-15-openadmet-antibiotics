"""Train Neural Selective Wave-2 Pillars (`molformer_sel_tta8`, `atom_attn_3d_sel`, `gnn_cotrain_3d_sel`)
and End-to-End 3D Conformer Pillar (`unimol2_3d_cofold_lora`).

Pillars (`--pillar`):
  - `molformer`:  Pure SMILES 8x-TTA MoLFormer-XL fine-tuned from `sel_cb37_molformer_nov35_bb.pt` (`molformer_sel_tta8`).
  - `atom_attn`:  15-Boltz2 + 5-Chai1 + 15-AEV-PLIG + 3D-UniMol2 AtomAttn CoFold Net from `sel_cb37_chemeleon_nov35_mp.pt` (`atom_attn_3d_sel`).
  - `cotrain`:    Live Multi-Assay Co-Trained GNN co-trained on single-lab `ext_adme_core_clean` + selective `nov35` + `hERG_Central` (`gnn_cotrain_3d_sel`).
  - `unimol2_3d`: End-to-End 3D Conformer `Uni-Mol2 1.1B` LoRA + Pure-3D CoFold Transformer (`unimol2_3d_cofold_lora`).

Strictly 7-fold pure-novel Taylor-Butina CV (`N = 824` novel val, ZERO outer-fold peeking).
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

EXP_DIR = Path(__file__).resolve().parent
AUTORESEARCH_DIR = EXP_DIR.parent / "2026-12-22-autoresearch"
UNIMOL2_DIR = EXP_DIR.parent / "2026-12-17-unimol2-1b"
for p in (str(AUTORESEARCH_DIR), str(UNIMOL2_DIR), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.config import MODELS_DIR  # noqa: E402

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from chemprop.data import BatchMolGraph  # noqa: E402
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer  # noqa: E402
from chemprop.nn import BondMessagePassing, MeanAggregation  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from sklearn.metrics import log_loss, matthews_corrcoef  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from eval_leaderboard import _norm_probs, bayes_expected_mcc_decode  # noqa: E402
from eval_utils import evaluate_novel_oof, format_metrics_line, load_canonical_data  # noqa: E402
from train_atom_attn_cofold_net import AtomAttnCoFoldNet  # noqa: E402
from train_e2e_mol_cofold_net import _ord_to_probs, _qt_block, _std_clip  # noqa: E402
from train_finetune_gnn import _cluster_inner_folds  # noqa: E402
from unimol2_encoder import (  # noqa: E402
    apply_lora_to_unimol2,
    collate_unimol2_batch,
    enable_gradient_checkpointing,
    forward_unimol2_repr,
    load_or_build_conformers,
    load_unimol2_1b,
)
from upgrade_features import (  # noqa: E402
    BASE_CACHE_DIR,
    CACHE_DIR,
    PREDS_DIR,
    load_complete_3d_and_selective_features,
)

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")
MF_DIR = MODELS_DIR / "foundation" / "molformer-xl"


def _save_and_log(name: str, oof: np.ndarray, te: np.ndarray, oof_pr: np.ndarray, te_pr: np.ndarray, data: dict, dt: float) -> None:
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    nov_idx = data["novel_idx"]
    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = data["herg_tier"][nov_idx]
    mhn = np.isfinite(ht_n)
    pn = _norm_probs(oof_pr[nov_idx][mhn])
    ll = float(log_loss(ht_n[mhn].astype(int), pn, labels=[0, 1, 2]))
    bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(pn)))
    print(format_metrics_line(name, m, sec=dt) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
    np.savez_compressed(
        PREDS_DIR / f"{name}.npz",
        oof_novel=oof[nov_idx].astype(np.float32),
        test_pred=te.astype(np.float32),
        herg_probs_novel=_norm_probs(oof_pr[nov_idx]).astype(np.float32),
        herg_probs_test=_norm_probs(te_pr).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Pillar 2A: Selective `nov35` MoLFormer-XL 8x-TTA (`molformer_sel_tta8`)
# ---------------------------------------------------------------------------
class MoLFormerOrdinalNet(nn.Module):
    def __init__(self, backbone: nn.Module, drop: float = 0.22):
        super().__init__()
        self.backbone = backbone
        d = backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Dropout(drop),
            nn.Linear(d * 2, 512),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(512, 256),
            nn.SiLU(),
        )
        self.reg_out = nn.Linear(256, 5)
        self.ord_out = nn.Linear(256, 2)
        self.cls_out = nn.Linear(256, 3)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        mean_p = (hs * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        h = self.head(torch.cat([hs[:, 0], mean_p], dim=-1).float())
        return self.reg_out(h), self.ord_out(h), self.cls_out(h)


def train_molformer_sel(data: dict, dev: torch.device, force: bool = False) -> None:
    out_p = PREDS_DIR / "molformer_sel_tta8.npz"
    if not force and out_p.exists():
        print("[skip] molformer_sel_tta8 already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    bb_ckpt = CACHE_DIR / "sel_cb37_molformer_nov35_bb.pt"
    assert bb_ckpt.exists(), f"Missing {bb_ckpt}; run pretrain_selective.py first!"
    bb_sd = torch.load(bb_ckpt, map_location="cpu", weights_only=True)
    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    torch.manual_seed(2027)
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    flat_smis = []
    for s in all_smis:
        m = Chem.MolFromSmiles(s)
        flat_smis.append(s)
        for _ in range(9):
            flat_smis.append(Chem.MolToSmiles(m, doRandom=True, canonical=False) if m else s)
    flat_ids = tok(flat_smis, padding=False, truncation=True, max_length=202)["input_ids"]
    tok_pool = [flat_ids[i * 10 : (i + 1) * 10] for i in range(len(all_smis))]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 2

    def _collate(mol_indices: np.ndarray, var_indices: np.ndarray):
        seqs = [tok_pool[int(m)][int(v)] for m, v in zip(mol_indices, var_indices, strict=True)]
        ml = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long)
        for r, seq in enumerate(seqs):
            inp[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            msk[r, : len(seq)] = 1
        return inp.to(dev, non_blocking=True), msk.to(dev, non_blocking=True)

    @torch.no_grad()
    def _predict_tta(model, mol_idx: np.ndarray, med_t, sc_t, n_tta: int = 8):
        model.eval()
        r_acc = np.zeros((len(mol_idx), 5), dtype=np.float64)
        p_acc = np.zeros((len(mol_idx), 3), dtype=np.float64)
        for v in range(n_tta):
            rc, pc = [], []
            for st in range(0, len(mol_idx), 256):
                mi = mol_idx[st : st + 256]
                inp, msk = _collate(mi, np.full(len(mi), v, dtype=np.int64))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, ol, cl = model(inp, msk)
                rc.append(pz.float() * sc_t + med_t)
                pc.append(_ord_to_probs(ol.float(), cl.float()))
            r_v = torch.cat(rc).cpu().numpy()
            r_v[:, 3] = np.clip(np.expm1(np.clip(r_v[:, 3], -1.0, 5.0)), 0.0, 99.0)
            r_acc += r_v / n_tta
            p_acc += torch.cat(pc).cpu().numpy() / n_tta
        return r_acc.astype(np.float32), p_acc.astype(np.float32)

    tgt_w_t = torch.tensor([1.40, 1.15, 1.00, 1.45, 0.72], dtype=torch.float32, device=dev)
    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 22, 64
    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=1300 + k)

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.40 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)

        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        hi_all[data["lt_mask"][tr_idx, 1], 1] = -0.50
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.70
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)

            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)
            y_in_va, tier_in_va = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(3042 + 100 * k + s)
            rng = np.random.default_rng(3042 + 100 * k + s)
            bb = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
            bb.load_state_dict(bb_sd)
            model = MoLFormerOrdinalNet(bb, drop=0.22).to(dev)
            opt = torch.optim.AdamW([
                {"params": model.backbone.parameters(), "lr": 7.5e-5, "weight_decay": 1.5e-2},
                {"params": [p for n_, p in model.named_parameters() if not n_.startswith("backbone.")], "lr": 7.0e-4, "weight_decay": 1.5e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)

            best_score, best_ce = np.inf, np.inf
            best_sd_reg, best_sd_clf = None, None
            in_tr_mols, in_va_mols = tr_idx[in_tr], tr_idx[in_va]

            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(in_tr))
                vdraw = rng.integers(0, 10, size=len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    inp, msk = _collate(in_tr_mols[bi], vdraw[bi])
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(inp, msk)
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        yt_b = ty_t[bi_t][mt]
                        s1 = torch.sigmoid(ol_f[mt, 0])
                        s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                        l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                            s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                        )
                        loss = loss + 0.14 * l_ord + 0.12 * F.cross_entropy(cl_f[mt], yt_b)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                    iv_r, iv_p = _predict_tta(model, in_va_mols, med_t, sc_t, n_tta=2)
                    raes = []
                    for j in range(4):
                        mj = np.isfinite(y_in_va[:, j])
                        if mj.any():
                            yt = y_in_va[mj, j]
                            raes.append(float(np.abs(yt - iv_r[mj, j]).sum() / max(np.abs(yt - yt.mean()).sum(), 1e-8)))
                    sc_val = float(np.mean(raes))
                    if sc_val < best_score:
                        best_score = sc_val
                        best_sd_reg = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}
                    mt = tier_in_va >= 0
                    if mt.any():
                        ce = float(-np.mean(np.log(np.clip(iv_p[mt, tier_in_va[mt]], 1e-6, 1.0))))
                        if ce < best_ce:
                            best_ce = ce
                            best_sd_clf = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}

            if best_sd_reg is not None:
                model.load_state_dict({n: v.to(dev) for n, v in best_sd_reg.items()})
            best_va_r, best_va_p = _predict_tta(model, va_idx, med_t, sc_t, n_tta=8)
            best_te_r, best_te_p = _predict_tta(model, te_idx, med_t, sc_t, n_tta=8)
            if best_sd_clf is not None:
                model.load_state_dict({n: v.to(dev) for n, v in best_sd_clf.items()})
                _, best_va_p = _predict_tta(model, va_idx, med_t, sc_t, n_tta=8)
                _, best_te_p = _predict_tta(model, te_idx, med_t, sc_t, n_tta=8)

            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model, best_sd_reg, best_sd_clf
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  [MoLFormer-Sel TTA8] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    _save_and_log("molformer_sel_tta8", oof, te_reg, oof_pr, te_pr, data, time.monotonic() - t0)


# ---------------------------------------------------------------------------
# Pillar 2B: Complete-3D + Selective `nov35` AtomAttn CoFold Net (`atom_attn_3d_sel`)
# ---------------------------------------------------------------------------
def _build_3d_modality_tokens(feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, fold_k: int):
    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    aev_all_emb = np.hstack([feats[k] for k in sorted(feats) if k.startswith("aev_plig_emb_")]).astype(np.float32)
    cofold_scal = np.hstack([
        feats["adme_domain_full3d"],
        feats["boltz2_scores_all15"],
        feats["chai1_scores_all5"],
        feats["aev_plig_scores_all15"],
        feats["gnina_scores"],
        feats["drugclip_sims"],
        feats["sand_sims"],
        feats["prolif_summary"],
        feats["u2_dock_shifts"],
    ]).astype(np.float32)

    emb_mats = [feats[ek] for ek in b2_keys + c1_keys] + [
        aev_all_emb,
        feats["u2_dock_all15_cnn"],
        feats["u2_vac_mean_boltz"],
        feats["oa_mega_emb"],
        feats["oa_mega_mf_emb"],
        feats["sel_ch_emb"],
        feats["sel_mf_emb"],
        feats["sel_u2_emb"],
    ]
    for opt_e in ("ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb", "ext_adme_gps_emb", "ext_herg_gps_emb"):
        if opt_e in feats:
            emb_mats.append(feats[opt_e])

    m_tr, m_va, m_te = [], [], []
    for mat in emb_mats:
        a, b, c = _std_clip(mat, tr_idx, va_idx, te_idx)
        m_tr.append(a); m_va.append(b); m_te.append(c)
    for si, mat in enumerate((cofold_scal, feats["transfer_pool_clean"], np.hstack([feats["rdkit_2d"], c6a_k]))):
        a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=42 + 17 * si + fold_k)
        m_tr.append(a); m_va.append(b); m_te.append(c)
    return m_tr, m_va, m_te


def train_atom_attn_3d_sel(data: dict, feats: dict, c6a_fold: np.ndarray, dev: torch.device, force: bool = False) -> None:
    out_p = PREDS_DIR / "atom_attn_3d_sel.npz"
    if not force and out_p.exists():
        print("[skip] atom_attn_3d_sel already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]

    mp_ckpt = CACHE_DIR / "sel_cb37_chemeleon_nov35_mp.pt"
    sd = torch.load(mp_ckpt, map_location="cpu", weights_only=False)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 24, 64
    tgt_w_t = torch.tensor([1.40, 1.15, 1.00, 1.50, 0.85], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        m_tr, m_va, m_te = _build_3d_modality_tokens(feats, c6a_fold[k], tr_idx, va_idx, te_idx, k)
        tok_dims = [x.shape[1] for x in m_tr]
        m_tr_t = [torch.from_numpy(x).to(dev) for x in m_tr]
        m_va_t = [torch.from_numpy(x).to(dev) for x in m_va]
        m_te_t = [torch.from_numpy(x).to(dev) for x in m_te]

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        hi_all[data["lt_mask"][tr_idx, 1], 1] = -0.50
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=2100 + k)
        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(5042 + 100 * k + s)
            rng = np.random.default_rng(5042 + 100 * k + s)
            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = AtomAttnCoFoldNet(mp, tok_dims, d_model=256, drop=0.28).to(dev)
            opt = torch.optim.AdamW([
                {"params": model.mp.parameters(), "lr": 9.0e-5, "weight_decay": 1.5e-2},
                {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 6.0e-4, "weight_decay": 2.0e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err, best_ce = np.full(5, np.inf), np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_batch(graphs_list, mod_list, idx_tensor=None):
                rc, pc = [], []
                for st in range(0, len(graphs_list), 256):
                    bmg = BatchMolGraph(graphs_list[st : st + 256])
                    bmg.to(dev)
                    ml = [x[idx_tensor[st : st + 256]] for x in mod_list] if idx_tensor is not None else [x[st : st + 256] for x in mod_list]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg, ml)
                    rc.append(pz.float() * sc_t + med_t)
                    pc.append(_ord_to_probs(ol.float(), cl.float()))
                r_np = torch.cat(rc).cpu().numpy()
                r_np[:, 3] = np.clip(np.expm1(np.clip(r_np[:, 3], -1.0, 5.0)), 0.0, 99.0)
                return r_np, torch.cat(pc).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                for p in model.mp.parameters():
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bmg = BatchMolGraph([in_tr_graphs[i] for i in bi])
                    bmg.to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    gi = in_tr_t[bi_t]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model(bmg, [x[gi] for x in m_tr_t])
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        yt_b = ty_t[bi_t][mt]
                        s1 = torch.sigmoid(ol_f[mt, 0])
                        s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                        l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                            s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                        )
                        loss = loss + 0.16 * l_ord + 0.12 * F.cross_entropy(cl_f[mt], yt_b)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    iv_r, iv_p = _eval_batch(in_va_graphs, m_tr_t, in_va_t)
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_iv[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_r[mj, j] - y_iv[mj, j])))
                            if ej < best_err[j]:
                                best_err[j] = ej
                                imp_j.append(j)
                    t_imp = False
                    mt = t_iv >= 0
                    if mt.any():
                        ce = float(-np.mean(np.log(np.clip(iv_p[mt, t_iv[mt]], 1e-6, 1.0))))
                        if ce < best_ce:
                            best_ce = ce
                            t_imp = True
                    if imp_j or t_imp:
                        ov_r, ov_p = _eval_batch(va_graphs, m_va_t)
                        ot_r, ot_p = _eval_batch(te_graphs, m_te_t)
                        for j in imp_j:
                            best_va_r[:, j], best_te_r[:, j] = ov_r[:, j], ot_r[:, j]
                        if t_imp:
                            best_va_p, best_te_p = ov_p, ot_p

            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  [AtomAttn 3D+Sel] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    _save_and_log("atom_attn_3d_sel", oof, te_reg, oof_pr, te_pr, data, time.monotonic() - t0)


# ---------------------------------------------------------------------------
# Pillar 2C: Live Multi-Assay Co-Trained GNN (`gnn_cotrain_3d_sel`)
# ---------------------------------------------------------------------------
def _featurize_cp_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    f = SimpleMoleculeMolGraphFeaturizer()
    return [f(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else None for s in smis]


def _prep_ext_cotrain(pq_path: Path, max_mols: int | None = None, prioritize_dense: bool = False, seed: int = 42):
    df = pd.read_parquet(pq_path)
    tcols = [c for c in df.columns if c not in ("ik14", "SMILES")]
    if max_mols is not None and len(df) > max_mols:
        if prioritize_dense:
            obs_cnt = np.isfinite(df[tcols].to_numpy(dtype=np.float32)).sum(axis=1)
            keep = np.argsort(-obs_cnt)[:max_mols]
            df = df.iloc[keep].reset_index(drop=True)
        else:
            df = df.sample(n=max_mols, random_state=seed).reset_index(drop=True)
    y_raw = df[tcols].to_numpy(dtype=np.float32)
    smis = df["SMILES"].astype(str).tolist()
    obs = np.isfinite(y_raw)
    is_bin = np.zeros(len(tcols), dtype=bool)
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
            med = float(np.median(v))
            sc = max(float(np.mean(np.abs(v - med))), 1e-3)
            y_t[obs[:, j], j] = np.clip((v - med) / sc, -10.0, 10.0)
    cnts = obs.sum(axis=0).astype(np.float32)
    tw = np.clip((2000.0 / np.maximum(cnts, 50.0)) ** 0.30, 0.4, 2.5).astype(np.float32)
    for j, c in enumerate(tcols):
        if any(k in c.lower() for k in ("hlm", "rlm", "mlm", "clint", "mdck", "caco", "papp", "ppb", "lfu", "herg", "hek293", "rptec", "coadd", "cyp3a4", "cyp2d6", "pgp", "bcrp", "mate", "oct2", "oat")):
            tw[j] *= 2.2
    nw = 16
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res = list(ex.map(_featurize_cp_chunk, [smis[i::nw] for i in range(nw)]))
    graphs = [None] * len(smis)
    for wi, gc_ in enumerate(res):
        graphs[wi::nw] = gc_
    valid = [i for i, g in enumerate(graphs) if g is not None]
    return [graphs[i] for i in valid], torch.from_numpy(y_t[valid]), torch.from_numpy(obs[valid].astype(np.float32)), torch.from_numpy(is_bin), torch.from_numpy(tw)


class CoTrain3DSelNet(nn.Module):
    def __init__(self, mp: BondMessagePassing, token_dims: list[int], n_core: int, n_sel: int, n_herg: int, d_model: int = 256, drop: float = 0.28):
        super().__init__()
        self.mp = mp
        self.agg = MeanAggregation()
        self.g_norm = nn.LayerNorm(mp.output_dim)
        self.g_proj = nn.Sequential(nn.Dropout(0.15), nn.Linear(mp.output_dim, d_model), nn.LayerNorm(d_model))
        self.tok_projs = nn.ModuleList([nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, d_model), nn.LayerNorm(d_model)) for dim in token_dims])
        self.mod_emb = nn.Parameter(torch.randn(1, 1 + len(token_dims), d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True)
        self.xfmr = nn.TransformerEncoder(enc, num_layers=2, enable_nested_tensor=False)
        self.pb_head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model), nn.SiLU(), nn.Dropout(drop))
        self.reg_out = nn.Linear(d_model, 5)
        self.ord_out = nn.Linear(d_model, 2)
        self.cls_out = nn.Linear(d_model, 3)
        self.core_head = nn.Sequential(nn.Linear(mp.output_dim, 768), nn.SiLU(), nn.Dropout(0.15), nn.Linear(768, n_core))
        self.sel_head = nn.Sequential(nn.Linear(mp.output_dim, 768), nn.SiLU(), nn.Dropout(0.15), nn.Linear(768, n_sel))
        self.herg_head = nn.Sequential(nn.Linear(mp.output_dim, 512), nn.SiLU(), nn.Dropout(0.15), nn.Linear(512, n_herg))

    def forward_pb(self, bmg: BatchMolGraph, mod_tokens: list[torch.Tensor]):
        g_raw = self.g_norm(self.agg(self.mp(bmg), bmg.batch))
        g_tok = self.g_proj(g_raw).unsqueeze(1)
        m_toks = torch.stack([p(x) for x, p in zip(mod_tokens, self.tok_projs, strict=True)], dim=1)
        out = self.xfmr(torch.cat([g_tok, m_toks], dim=1) + self.mod_emb)
        h = self.pb_head(torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=-1))
        return self.reg_out(h), self.ord_out(h), self.cls_out(h)

    def forward_ext(self, bmg: BatchMolGraph, which: str):
        g = self.g_norm(self.agg(self.mp(bmg), bmg.batch))
        if which == "core":
            return self.core_head(g)
        if which == "sel":
            return self.sel_head(g)
        return self.herg_head(g)


def train_cotrain_3d_sel(data: dict, feats: dict, c6a_fold: np.ndarray, dev: torch.device, force: bool = False) -> None:
    out_p = PREDS_DIR / "gnn_cotrain_3d_sel.npz"
    if not force and out_p.exists():
        print("[skip] gnn_cotrain_3d_sel already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    pb_graphs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]

    p_core = BASE_CACHE_DIR / "ext_adme_core_clean.parquet"
    if not p_core.exists():
        p_core = BASE_CACHE_DIR / "ext_adme_core_cf85.parquet"
    p_herg = BASE_CACHE_DIR / "ext_herg_central_clean.parquet"
    if not p_herg.exists():
        p_herg = BASE_CACHE_DIR / "ext_herg_central_cf85.parquet"

    print(f"[CoTrain 3D+Sel] Featurizing {p_core.name} + selective nov35 (45k) + {p_herg.name} (50k)...", flush=True)
    c_g, c_y, c_o, c_bin, c_tw = _prep_ext_cotrain(p_core, max_mols=60000, seed=42)
    s_g, s_y, s_o, s_bin, s_tw = _prep_ext_cotrain(CACHE_DIR / "chembl37_selective_nov35.parquet", max_mols=45000, prioritize_dense=True, seed=42)
    h_g, h_y, h_o, h_bin, h_tw = _prep_ext_cotrain(p_herg, max_mols=50000, seed=42)
    c_bin_t, c_tw_t = c_bin.to(dev), c_tw.to(dev)
    s_bin_t, s_tw_t = s_bin.to(dev), s_tw.to(dev)
    h_bin_t, h_tw_t = h_bin.to(dev), h_tw.to(dev)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    te_graphs = [pb_graphs[i] for i in te_idx]

    mp_ckpt = CACHE_DIR / "sel_cb37_chemeleon_nov35_mp.pt"
    sd = torch.load(mp_ckpt, map_location="cpu", weights_only=False)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    n_inner, epochs, bs = 4, 22, 64
    tgt_w_t = torch.tensor([1.45, 1.15, 1.00, 1.50, 0.85], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_graphs = [pb_graphs[i] for i in va_idx]

        m_tr, m_va, m_te = _build_3d_modality_tokens(feats, c6a_fold[k], tr_idx, va_idx, te_idx, k)
        tok_dims = [x.shape[1] for x in m_tr]
        m_tr_t = [torch.from_numpy(x).to(dev) for x in m_tr]
        m_va_t = [torch.from_numpy(x).to(dev) for x in m_va]
        m_te_t = [torch.from_numpy(x).to(dev) for x in m_te]

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        hi_all[data["lt_mask"][tr_idx, 1], 1] = -0.50
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=1700 + k)
        va_r_bag, te_r_bag = np.zeros((len(va_idx), 5)), np.zeros((n_te, 5))
        va_p_bag, te_p_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))

        for s in range(n_inner):
            in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
            med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
            sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
            med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
            lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
            hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
            lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
            hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
            ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

            in_tr_graphs = [pb_graphs[tr_idx[i]] for i in in_tr]
            in_va_graphs = [pb_graphs[tr_idx[i]] for i in in_va]
            in_tr_t, in_va_t = torch.from_numpy(in_tr).to(dev), torch.from_numpy(in_va).to(dev)
            y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]

            torch.manual_seed(4042 + 100 * k + s)
            rng = np.random.default_rng(4042 + 100 * k + s)
            mp = BondMessagePassing(**sd["hyper_parameters"])
            mp.load_state_dict(sd["state_dict"])
            model = CoTrain3DSelNet(mp, tok_dims, c_y.shape[1], s_y.shape[1], h_y.shape[1], d_model=256, drop=0.28).to(dev)
            opt = torch.optim.AdamW([
                {"params": model.mp.parameters(), "lr": 1.0e-4, "weight_decay": 1.5e-2},
                {"params": [p for n_, p in model.named_parameters() if not n_.startswith("mp.")], "lr": 6.5e-4, "weight_decay": 2.0e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_err, best_ce = np.full(5, np.inf), np.inf
            best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
            best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.inference_mode()
            def _eval_batch(graphs_list, mod_list, idx_tensor=None):
                rc, pc = [], []
                for st in range(0, len(graphs_list), 256):
                    bmg = BatchMolGraph(graphs_list[st : st + 256])
                    bmg.to(dev)
                    ml = [x[idx_tensor[st : st + 256]] for x in mod_list] if idx_tensor is not None else [x[st : st + 256] for x in mod_list]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model.forward_pb(bmg, ml)
                    rc.append(pz.float() * sc_t + med_t)
                    pc.append(_ord_to_probs(ol.float(), cl.float()))
                r_np = torch.cat(rc).cpu().numpy()
                r_np[:, 3] = np.clip(np.expm1(np.clip(r_np[:, 3], -1.0, 5.0)), 0.0, 99.0)
                return r_np, torch.cat(pc).cpu().numpy()

            for ep in range(1, epochs + 1):
                model.train()
                for p in model.mp.parameters():
                    p.requires_grad_(ep > 2)
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bmg = BatchMolGraph([in_tr_graphs[i] for i in bi])
                    bmg.to(dev)
                    bi_t = torch.from_numpy(bi).to(dev)
                    gi = in_tr_t[bi_t]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, ol, cl = model.forward_pb(bmg, [x[gi] for x in m_tr_t])
                    pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                    err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                        hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                    )
                    loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                    mt = ty_t[bi_t] >= 0
                    if mt.any():
                        yt_b = ty_t[bi_t][mt]
                        s1 = torch.sigmoid(ol_f[mt, 0])
                        s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                        l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                            s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                        )
                        loss = loss + 0.16 * l_ord + 0.12 * F.cross_entropy(cl_f[mt], yt_b)

                    if ep > 2:
                        for which, eg, ey, eo, ebin_t, etw_t, w_aux in (
                            ("core", c_g, c_y, c_o, c_bin_t, c_tw_t, 0.20),
                            ("sel", s_g, s_y, s_o, s_bin_t, s_tw_t, 0.20),
                            ("herg", h_g, h_y, h_o, h_bin_t, h_tw_t, 0.16),
                        ):
                            ai = rng.integers(0, len(eg), size=64)
                            bmg_e = BatchMolGraph([eg[int(i)] for i in ai])
                            bmg_e.to(dev)
                            ye, me_b = ey[ai].to(dev), eo[ai].to(dev)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                pe = model.forward_ext(bmg_e, which)
                            pe_f = pe.float()
                            ee = torch.where(ebin_t[None, :], F.binary_cross_entropy_with_logits(pe_f, ye.clamp(0.0, 1.0), reduction="none"), F.smooth_l1_loss(pe_f, ye, reduction="none", beta=0.5))
                            we = me_b * etw_t[None, :]
                            loss = loss + w_aux * ((ee * we).sum() / we.sum().clamp(min=1.0))

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    iv_r, iv_p = _eval_batch(in_va_graphs, m_tr_t, in_va_t)
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_iv[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_r[mj, j] - y_iv[mj, j])))
                            if ej < best_err[j]:
                                best_err[j] = ej
                                imp_j.append(j)
                    t_imp = False
                    mt = t_iv >= 0
                    if mt.any():
                        ce = float(-np.mean(np.log(np.clip(iv_p[mt, t_iv[mt]], 1e-6, 1.0))))
                        if ce < best_ce:
                            best_ce = ce
                            t_imp = True
                    if imp_j or t_imp:
                        ov_r, ov_p = _eval_batch(va_graphs, m_va_t)
                        ot_r, ot_p = _eval_batch(te_graphs, m_te_t)
                        for j in imp_j:
                            best_va_r[:, j], best_te_r[:, j] = ov_r[:, j], ot_r[:, j]
                        if t_imp:
                            best_va_p, best_te_p = ov_p, ot_p

            va_r_bag += best_va_r / n_inner
            te_r_bag += best_te_r / n_inner
            va_p_bag += best_va_p / n_inner
            te_p_bag += best_te_p / n_inner
            del model
            torch.cuda.empty_cache()

        oof[va_idx] = va_r_bag.astype(np.float32)
        te_reg += te_r_bag / n_folds
        oof_pr[va_idx] = va_p_bag.astype(np.float32)
        te_pr += te_p_bag / n_folds
        print(f"  [CoTrain 3D+Sel] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    del c_g, s_g, h_g, c_y, s_y, h_y, c_o, s_o, h_o
    gc.collect()
    torch.cuda.empty_cache()
    _save_and_log("gnn_cotrain_3d_sel", oof, te_reg, oof_pr, te_pr, data, time.monotonic() - t0)


# ---------------------------------------------------------------------------
# Pillar 3: End-to-End 3D Conformer `Uni-Mol2 1.1B` LoRA + 3D CoFold Transformer
# ---------------------------------------------------------------------------
class UniMol2CoFoldLoRANet(nn.Module):
    def __init__(self, backbone: nn.Module, token_dims: list[int], d_model: int = 256, drop: float = 0.25):
        super().__init__()
        self.backbone = backbone
        u2_dim = backbone.args.encoder_embed_dim * 2  # 3072
        self.u2_proj = nn.Sequential(nn.LayerNorm(u2_dim), nn.Dropout(0.15), nn.Linear(u2_dim, d_model), nn.LayerNorm(d_model))
        self.tok_projs = nn.ModuleList([nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, d_model), nn.LayerNorm(d_model)) for dim in token_dims])
        self.mod_emb = nn.Parameter(torch.randn(1, 1 + len(token_dims), d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True)
        self.xfmr = nn.TransformerEncoder(enc, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(drop), nn.Linear(d_model * 2, d_model), nn.SiLU(), nn.Dropout(drop))
        self.reg_out = nn.Linear(d_model, 5)
        self.ord_out = nn.Linear(d_model, 2)
        self.cls_out = nn.Linear(d_model, 3)

    def forward(self, batch: dict[str, torch.Tensor], mod_tokens: list[torch.Tensor]):
        cls_r, mean_r = forward_unimol2_repr(self.backbone, batch)
        u2_tok = self.u2_proj(torch.cat([cls_r, mean_r], dim=-1).float()).unsqueeze(1)
        m_toks = torch.stack([p(x) for x, p in zip(mod_tokens, self.tok_projs, strict=True)], dim=1)
        out = self.xfmr(torch.cat([u2_tok, m_toks], dim=1) + self.mod_emb)
        h = self.head(torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=-1))
        return self.reg_out(h), self.ord_out(h), self.cls_out(h)


def _build_pure3d_tokens_for_unimol2(feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, fold_k: int):
    """Build 100% 3D geometric protein-pocket & conformer tokens (ZERO 2D-FP / ZERO 2D-GNN shortcut!)."""
    b2_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    aev_all_emb = np.hstack([feats[k] for k in sorted(feats) if k.startswith("aev_plig_emb_")]).astype(np.float32)
    scal_3d = np.hstack([
        feats["adme_domain_full3d"],
        feats["boltz2_scores_all15"],
        feats["chai1_scores_all5"],
        feats["aev_plig_scores_all15"],
        feats["gnina_scores"],
        feats["drugclip_sims"],
        feats["sand_sims"],
        feats["prolif_summary"],
        feats["u2_dock_shifts"],
        c6a_k,
    ]).astype(np.float32)
    P_3d = np.hstack([feats["sel_u2_preds"]] + ([feats["ext_u2_cf85_preds"]] if "ext_u2_cf85_preds" in feats else [])).astype(np.float32)

    emb_mats = [feats[ek] for ek in b2_keys + c1_keys] + [
        aev_all_emb,
        feats["u2_dock_all15_cnn"],
        feats["u2_vac_mean_boltz"],
        feats["sel_u2_emb"],
    ]
    m_tr, m_va, m_te = [], [], []
    for mat in emb_mats:
        a, b, c = _std_clip(mat, tr_idx, va_idx, te_idx)
        m_tr.append(a); m_va.append(b); m_te.append(c)
    for si, mat in enumerate((scal_3d, P_3d)):
        a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=742 + 19 * si + fold_k)
        m_tr.append(a); m_va.append(b); m_te.append(c)
    return m_tr, m_va, m_te


def train_unimol2_3d(data: dict, feats: dict, c6a_fold: np.ndarray, dev: torch.device, force: bool = False) -> None:
    out_p = PREDS_DIR / "unimol2_3d_cofold_lora.npz"
    if not force and out_p.exists():
        print("[skip] unimol2_3d_cofold_lora already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    conf_all = load_or_build_conformers(all_smis)
    conf_tr, conf_te = conf_all[:n_tr], conf_all[n_tr:]

    lora_ckpt = CACHE_DIR / "sel_cb37_unimol2_nov35_lora.pt"
    assert lora_ckpt.exists(), f"Missing {lora_ckpt}; run pretrain_selective.py first!"
    ck = torch.load(lora_ckpt, map_location="cpu", weights_only=True)
    pre_lora_sd = ck["lora_state_dict"]
    start_layer = int(ck.get("start_layer", 44))
    lora_r = int(ck.get("lora_r", 16))
    print(f"[Uni-Mol2 1.1B 3D CoFold] Loaded warm-started LoRA from {lora_ckpt.name} (start_layer={start_layer}, r={lora_r})", flush=True)

    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    epochs, bs, grad_accum, eval_bs = 7, 16, 3, 48
    # Emphasize RPTEC_Cytotoxicity (1.60) and HLM_CLint (1.45) per README Item 3
    tgt_w_t = torch.tensor([1.45, 1.20, 1.00, 1.60, 0.85], dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _predict_u2(net: UniMol2CoFoldLoRANet, conf_list: list[dict], mod_tensors: list[torch.Tensor], row_indices: np.ndarray, med_t, sc_t):
        net.eval()
        sub = [conf_list[int(i)] for i in row_indices]
        reg = np.zeros((len(sub), 5), dtype=np.float32)
        pr = np.zeros((len(sub), 3), dtype=np.float32)
        by_len: dict[int, list[int]] = {}
        for li, f in enumerate(sub):
            by_len.setdefault(len(f["src_tokens"]), []).append(li)
        for length in sorted(by_len):
            grp = by_len[length]
            for start in range(0, len(grp), eval_bs):
                loc = grp[start : start + eval_bs]
                loc_rows = torch.from_numpy(row_indices[loc]).to(dev)
                batch = collate_unimol2_batch(net.backbone, [sub[i] for i in loc], device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, ol, cl = net(batch, [x[loc_rows] for x in mod_tensors])
                reg[loc] = (pz.float() * sc_t + med_t).cpu().numpy()
                pr[loc] = _ord_to_probs(ol.float(), cl.float()).cpu().numpy()
        reg[:, 3] = np.clip(np.expm1(np.clip(reg[:, 3], -1.0, 5.0)), 0.0, 99.0)
        return reg, pr

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        va_confs = [conf_tr[int(i)] for i in va_idx]

        m_tr, m_va, m_te = _build_pure3d_tokens_for_unimol2(feats, c6a_fold[k], tr_idx, va_idx, te_idx, k)
        tok_dims = [x.shape[1] for x in m_tr]
        m_tr_t = [torch.from_numpy(x).to(dev) for x in m_tr]
        m_va_t = [torch.from_numpy(x).to(dev) for x in m_va]
        m_te_t = [torch.from_numpy(x).to(dev) for x in m_te]

        # 7-subfold cluster-disjoint split -> 1/7 (~14.3%) inner validation, 6/7 inner train
        sub_f = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=7, seed=8100 + k)
        in_tr_pos = np.flatnonzero(sub_f != 0)
        in_va_pos = np.flatnonzero(sub_f == 0)

        cnt = Counter(int(cluster_ids[tr_idx[i]]) for i in in_tr_pos)
        cl_w = np.ones(len(tr_idx), dtype=np.float32)
        raw_cw = np.array([(1.0 / max(cnt[int(cluster_ids[tr_idx[i]])], 1)) ** 0.40 for i in in_tr_pos], dtype=np.float32)
        cl_w[in_tr_pos] = raw_cw / np.mean(raw_cw)

        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        hi_all[data["lt_mask"][tr_idx, 1], 1] = -0.50
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.70
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_all = data["y_eval"][tr_idx].copy()
        y_ev_orig = data["y_eval"][tr_idx].copy()
        for arr in (lo_all, hi_all, y_ev_all):
            fin = np.isfinite(arr[:, 3])
            arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, 99.0))
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        med_np = np.array([float(np.nanmedian(y_ev_all[in_tr_pos, j])) for j in range(5)], dtype=np.float32)
        sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr_pos, j] - np.nanmean(y_ev_all[in_tr_pos, j])))), 1e-4) for j in range(5)], dtype=np.float32)
        med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
        lo_t, hi_t, wt_t = torch.from_numpy(lo_all).to(dev), torch.from_numpy(hi_all).to(dev), torch.from_numpy(w_all).to(dev)
        hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
        lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
        hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
        ty_t = torch.from_numpy(tier_all).to(dev)

        torch.manual_seed(8242 + k)
        rng = np.random.default_rng(8242 + k)
        backbone = load_unimol2_1b(device="cuda", dtype=torch.bfloat16)
        apply_lora_to_unimol2(backbone, r=lora_r, alpha=2.0 * lora_r, dropout=0.05, start_layer=start_layer, target_ffn=False)
        _, unexpected = backbone.load_state_dict(pre_lora_sd, strict=False)
        assert len(unexpected) == 0, f"Unexpected LoRA keys: {unexpected}"
        enable_gradient_checkpointing(backbone, start_layer=start_layer)
        net = UniMol2CoFoldLoRANet(backbone, tok_dims, d_model=256, drop=0.25).to(dev)

        lora_params = [p for n_, p in net.named_parameters() if p.requires_grad and "lora_" in n_]
        head_params = [p for n_, p in net.named_parameters() if p.requires_grad and "lora_" not in n_]
        opt = torch.optim.AdamW([
            {"params": lora_params, "lr": 1.8e-4, "weight_decay": 1e-2},
            {"params": head_params, "lr": 7.0e-4, "weight_decay": 1.8e-2},
        ])
        steps_ep = math.ceil(len(in_tr_pos) / bs / grad_accum)
        tot_steps = max(1, steps_ep * epochs)
        warm = max(1, int(0.10 * tot_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda st: (st + 1) / warm if st < warm else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, tot_steps - warm)))),
        )

        tr_confs = [conf_tr[int(i)] for i in tr_idx]
        va_row_idx = np.arange(len(va_idx), dtype=np.int64)
        te_row_idx = np.arange(n_te, dtype=np.int64)
        y_iv, t_iv = y_ev_orig[in_va_pos], tier_all[in_va_pos]
        best_err, best_ce = np.full(5, np.inf), np.inf
        best_va_r, best_te_r = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((n_te, 5), dtype=np.float32)
        best_va_p, best_te_p = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((n_te, 3), 1 / 3, dtype=np.float32)

        for ep in range(1, epochs + 1):
            net.train()
            lengths = np.array([len(tr_confs[int(i)]["src_tokens"]) for i in in_tr_pos], dtype=np.float32)
            order = in_tr_pos[np.argsort(lengths + rng.uniform(-5.0, 5.0, size=len(in_tr_pos)))]
            batches = [order[i : i + bs] for i in range(0, len(order), bs)]
            rng.shuffle(batches)
            opt.zero_grad(set_to_none=True)

            for step_i, bi in enumerate(batches, 1):
                batch = collate_unimol2_batch(net.backbone, [tr_confs[int(i)] for i in bi], device=dev)
                bi_t = torch.from_numpy(bi).to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, ol, cl = net(batch, [x[bi_t] for x in m_tr_t])
                pz_f, ol_f, cl_f = pz.float(), ol.float(), cl.float()
                err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(
                    hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f)
                )
                loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                mt = ty_t[bi_t] >= 0
                if mt.any():
                    yt_b = ty_t[bi_t][mt]
                    s1 = torch.sigmoid(ol_f[mt, 0])
                    s2 = s1 * torch.sigmoid(ol_f[mt, 1])
                    l_ord = F.binary_cross_entropy(s1.clamp(1e-5, 1 - 1e-5), (yt_b >= 1).float()) + F.binary_cross_entropy(
                        s2.clamp(1e-5, 1 - 1e-5), (yt_b >= 2).float()
                    )
                    loss = loss + 0.16 * l_ord + 0.12 * F.cross_entropy(cl_f[mt], yt_b)
                (loss / grad_accum).backward()
                if step_i % grad_accum == 0 or step_i == len(batches):
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            if ep >= 2:
                iv_r, iv_p = _predict_u2(net, tr_confs, m_tr_t, in_va_pos, med_t, sc_t)
                imp_j = []
                for j in range(5):
                    mj = np.isfinite(y_iv[:, j])
                    if mj.any():
                        ej = float(np.mean(np.abs(iv_r[mj, j] - y_iv[mj, j])))
                        if ej < best_err[j]:
                            best_err[j] = ej
                            imp_j.append(j)
                t_imp = False
                mt = t_iv >= 0
                if mt.any():
                    ce = float(-np.mean(np.log(np.clip(iv_p[mt, t_iv[mt]], 1e-6, 1.0))))
                    if ce < best_ce:
                        best_ce = ce
                        t_imp = True
                if imp_j or t_imp:
                    ov_r, ov_p = _predict_u2(net, va_confs, m_va_t, va_row_idx, med_t, sc_t)
                    ot_r, ot_p = _predict_u2(net, conf_te, m_te_t, te_row_idx, med_t, sc_t)
                    for j in imp_j:
                        best_va_r[:, j], best_te_r[:, j] = ov_r[:, j], ot_r[:, j]
                    if t_imp:
                        best_va_p, best_te_p = ov_p, ot_p

        oof[va_idx] = best_va_r
        te_reg += best_te_r / n_folds
        oof_pr[va_idx] = best_va_p
        te_pr += best_te_p / n_folds
        del net, backbone, opt
        torch.cuda.empty_cache()
        gc.collect()
        print(f"  [Uni-Mol2 1.1B 3D CoFold] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    _save_and_log("unimol2_3d_cofold_lora", oof, te_reg, oof_pr, te_pr, data, time.monotonic() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pillar", choices=("all", "molformer", "atom_attn", "cotrain", "unimol2_3d"), default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda")
    data = load_canonical_data()
    if args.pillar in ("all", "atom_attn", "cotrain", "unimol2_3d"):
        feats, c6a_fold = load_complete_3d_and_selective_features(data)
    else:
        feats, c6a_fold = {}, np.empty((0, 0, 0))

    if args.pillar in ("all", "molformer"):
        train_molformer_sel(data, dev, force=args.force)
    if args.pillar in ("all", "atom_attn"):
        train_atom_attn_3d_sel(data, feats, c6a_fold, dev, force=args.force)
    if args.pillar in ("all", "cotrain"):
        train_cotrain_3d_sel(data, feats, c6a_fold, dev, force=args.force)
    if args.pillar in ("all", "unimol2_3d"):
        train_unimol2_3d(data, feats, c6a_fold, dev, force=args.force)


if __name__ == "__main__":
    main()
