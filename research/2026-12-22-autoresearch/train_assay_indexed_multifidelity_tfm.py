"""Assay-Indexed Multi-Fidelity In-Context Learning TFMs (`multifid_ic_causilo`, `multifid_ic_kumo`).

A genuinely orthogonal paradigm to transfer-feature TFMs:
Instead of feeding only PhareBio rows (~2.1k MDCK, ~4.6k HLM) into Causilo 1.5 / Kumo-Tabular Large,
we append 3,300-5,300 REAL wet-lab molecules from our spotless leak-free external corpora
(`ext_adme_core_clean.parquet`, `ext_herg_central_clean.parquet`; 0 IK14 hits & max(unch,lfc,raw) Tc = 0.3494 < 0.35
from nov_824!) DIRECTLY as in-context training rows tagged with explicit `(assay_id, is_pharebio)` columns!

Critical zero-leakage & zero-label-shortcut safeguards:
1. Shared features are 100% LABEL-FREE foundation/physicochemical descriptors computed identically for PhareBio and
   external molecules: exact 217 RDKit 2D descriptors (Ipc log1p-stabilized), frozen foundation CheMeleon (2048-d),
   and log1p(ECFP4-2048) counts. ZERO external-label-trained encoders, ZERO OneADMET/Boltz-2 kitchen sink!
2. Cross-assay unit/distribution alignment (median+IQR matching to PhareBio `tr_idx`), SVD, and L1 LightGBM feature
   selection are fit STRICTLY inside outer fold `tr_idx_k` (ZERO outer validation peeking!).
3. Val/test queries are conditioned at `assay_id = 0, is_pharebio = 1.0` (exact PhareBio assay calibration), and
   `hERG_Tier` posteriors come directly from exact 999-quantile continuous regression (`q001..q999`).
"""

from __future__ import annotations

import gc
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.config import FEATURES_DIR, MODELS_DIR

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import StandardScaler

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    ALL_REG_TARGETS,
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from train_causilo_kumo_v2 import _predict_kumo_n
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

FROZEN_CHEMELEON = MODELS_DIR / "foundation" / ".chemprop" / "chemeleon_mp.pt"
EXT_FEAT_CACHE = CACHE_DIR / "multifid_ext_shared_feats.npz"


def _compute_rdkit_ecfp_chunk(args: tuple[list[str], list[str]]):
    smis, desc_names = args
    RDLogger.DisableLog("rdApp.*")
    dmap = dict(Descriptors._descList)
    funcs = [dmap[n] for n in desc_names]
    ipc_idx = desc_names.index("Ipc") if "Ipc" in desc_names else -1
    mfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    d2 = np.full((len(smis), len(desc_names)), np.nan, dtype=np.float32)
    fp = np.zeros((len(smis), 2048), dtype=np.float32)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        vals = np.empty(len(funcs), dtype=np.float64)
        for j, fn in enumerate(funcs):
            try:
                v = float(fn(m))
                vals[j] = v if np.isfinite(v) else np.nan
            except Exception:
                vals[j] = np.nan
        if ipc_idx >= 0 and np.isfinite(vals[ipc_idx]):
            v = vals[ipc_idx]
            vals[ipc_idx] = np.sign(v) * np.log1p(abs(v))
        d2[i] = vals.astype(np.float32)
        fp[i] = np.log1p(mfp.GetCountFingerprintAsNumPy(m).astype(np.float32))
    return d2, fp


def _compute_chemeleon_frozen(smis: list[str], dev: torch.device) -> np.ndarray:
    sd = torch.load(FROZEN_CHEMELEON, map_location="cpu", weights_only=True)
    mp = BondMessagePassing(**sd["hyper_parameters"])
    mp.load_state_dict(sd["state_dict"])
    agg = MeanAggregation()
    mp.to(dev).eval()
    agg.to(dev).eval()

    featurizer = SimpleMoleculeMolGraphFeaturizer()
    graphs = [featurizer(Chem.MolFromSmiles(s)) for s in smis]
    out = np.zeros((len(smis), mp.output_dim), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(graphs), 256):
            bmg = BatchMolGraph(graphs[st : st + 256])
            bmg.to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = agg(mp(bmg), bmg.batch)
            out[st : st + 256] = h.float().cpu().numpy()
    del mp, agg
    torch.cuda.empty_cache()
    return out


def _curate_external_assays() -> tuple[list[str], dict[int, list[tuple[int, np.ndarray, np.ndarray, bool]]]]:
    """Select clean external wet-lab rows per endpoint: returns (unique_smis, {tgt_idx: [(assay_id, row_idx, y_raw, align_iqr), ...]})."""
    df_adme = pd.read_parquet(CACHE_DIR / "ext_adme_core_clean.parquet")
    df_herg = pd.read_parquet(CACHE_DIR / "ext_herg_central_clean.parquet")
    rng = np.random.default_rng(42)

    smi_to_uid: dict[str, int] = {}
    uniq_smis: list[str] = []

    def _register(smis_arr: np.ndarray, vals_arr: np.ndarray, max_n: int | None = None, stratify: str | None = None):
        valid_s, valid_v = [], []
        for s, v in zip(smis_arr, vals_arr, strict=True):
            if not np.isfinite(v) or not isinstance(s, str):
                continue
            if Chem.MolFromSmiles(s) is None:
                continue
            valid_s.append(s)
            valid_v.append(float(v))
        valid_s = np.array(valid_s, dtype=object)
        valid_v = np.array(valid_v, dtype=np.float32)
        if max_n is not None and len(valid_v) > max_n:
            if stratify == "herg_tiers":
                # Keep tier balance similar to PhareBio (~60% <30, 20% 30-70, 20% >=70)
                i0 = np.flatnonzero(valid_v < 30.0)
                i1 = np.flatnonzero((valid_v >= 30.0) & (valid_v < 70.0))
                i2 = np.flatnonzero(valid_v >= 70.0)
                n2 = min(len(i2), int(max_n * 0.22))
                n1 = min(len(i1), int(max_n * 0.23))
                n0 = min(len(i0), max_n - n1 - n2)
                sel = np.concatenate([
                    rng.choice(i0, n0, replace=False),
                    rng.choice(i1, n1, replace=False),
                    rng.choice(i2, n2, replace=False),
                ])
            elif stratify == "active_tail":
                # Keep ALL active rows (>= 15% death) + random background up to max_n
                ia = np.flatnonzero(valid_v >= 15.0)
                ib = np.flatnonzero(valid_v < 15.0)
                if len(ia) >= max_n:
                    sel = rng.choice(ia, max_n, replace=False)
                else:
                    sel = np.concatenate([ia, rng.choice(ib, min(len(ib), max_n - len(ia)), replace=False)])
            else:
                sel = rng.choice(len(valid_v), max_n, replace=False)
            valid_s, valid_v = valid_s[sel], valid_v[sel]

        uids = np.empty(len(valid_s), dtype=np.int64)
        for i, s in enumerate(valid_s):
            if s not in smi_to_uid:
                smi_to_uid[s] = len(uniq_smis)
                uniq_smis.append(s)
            uids[i] = smi_to_uid[s]
        return uids, valid_v

    ext_spec: dict[int, list[tuple[int, np.ndarray, np.ndarray, bool]]] = {j: [] for j in range(5)}

    # 0: HLM_CLint (exact log10 uL/min/mg + Fang HLM aligned + ASAP HLM exact)
    for aid, col, max_n, align in (
        (1, "exp_HLM_CLint", 3200, False),
        (2, "fang_LOG_HLM_CLint_(mL/min/kg)", 1500, True),
        (3, "asap_HLM", 400, False),
    ):
        if col in df_adme.columns:
            m = df_adme[col].notna().to_numpy()
            u, y = _register(df_adme.loc[m, "SMILES"].to_numpy(), df_adme.loc[m, col].to_numpy(dtype=np.float32), max_n=max_n)
            ext_spec[0].append((aid, u, y, align))

    # 1: MDCK-MDR1_Papp (ASAP MDR1-MDCKII exact + ExpansionRx Caco-2 Papp aligned + TDC Caco-2 aligned)
    for aid, col, max_n, align in (
        (1, "asap_MDR1-MDCKII", 500, False),
        (2, "exp_Caco-2_Permeability_Papp_A>B", 3200, True),
        (3, "tdc_caco2_wang", 900, True),
    ):
        if col in df_adme.columns:
            m = df_adme[col].notna().to_numpy()
            u, y = _register(df_adme.loc[m, "SMILES"].to_numpy(), df_adme.loc[m, col].to_numpy(dtype=np.float32), max_n=max_n)
            ext_spec[1].append((aid, u, y, align))

    # 2: PPB_fu (TDC PPBR_AZ exact log10(fu) + ExpansionRx MPPB aligned + Fang hPPB exact log10(fu))
    if "tdc_ppbr_az" in df_adme.columns:
        m = df_adme["tdc_ppbr_az"].notna().to_numpy()
        y_fu = np.log10(np.clip((100.0 - df_adme.loc[m, "tdc_ppbr_az"].to_numpy(dtype=np.float32)) / 100.0, 1e-3, 0.999))
        u, y = _register(df_adme.loc[m, "SMILES"].to_numpy(), y_fu, max_n=1600)
        ext_spec[2].append((1, u, y, False))
    if "exp_MPPB" in df_adme.columns:
        m = df_adme["exp_MPPB"].notna().to_numpy()
        y_fu = np.clip(df_adme.loc[m, "exp_MPPB"].to_numpy(dtype=np.float32) - 2.0, -3.0, 0.0)
        u, y = _register(df_adme.loc[m, "SMILES"].to_numpy(), y_fu, max_n=1700)
        ext_spec[2].append((2, u, y, True))
    fang_hppb = [c for c in df_adme.columns if c.startswith("fang_LOG_PLASMA_PROTEIN_BINDING_(HUMAN)")]
    if fang_hppb:
        col = fang_hppb[0]
        m = df_adme[col].notna().to_numpy()
        y_fu = np.clip(df_adme.loc[m, col].to_numpy(dtype=np.float32) - 2.0, -3.0, 0.0)
        u, y = _register(df_adme.loc[m, "SMILES"].to_numpy(), y_fu, max_n=300)
        ext_spec[2].append((3, u, y, False))

    # 3: RPTEC_Cytotoxicity (Human kidney HEK293 viability @ 77uM & 35uM -> % cell death + MMP score)
    if "qhts_hek293_viab_77uM" in df_adme.columns:
        m = df_adme["qhts_hek293_viab_77uM"].notna().to_numpy()
        y_cd = np.clip(-df_adme.loc[m, "qhts_hek293_viab_77uM"].to_numpy(dtype=np.float32), 0.0, 99.0)
        u, y = _register(df_adme.loc[m, "SMILES"].to_numpy(), y_cd, max_n=2800, stratify="active_tail")
        ext_spec[3].append((1, u, y, False))
    if "qhts_mmp_score" in df_adme.columns:
        m = df_adme["qhts_mmp_score"].notna().to_numpy()
        y_mmp = np.clip(df_adme.loc[m, "qhts_mmp_score"].to_numpy(dtype=np.float32), 0.0, 99.0)
        u, y = _register(df_adme.loc[m, "SMILES"].to_numpy(), y_mmp, max_n=1000, stratify="active_tail")
        ext_spec[3].append((2, u, y, False))

    # 4: hERG_Inhibition (hERG_Central continuous % inhibition at 10uM, stratified across tiers!)
    if "herg_c_10uM" in df_herg.columns:
        m = df_herg["herg_c_10uM"].notna().to_numpy()
        y_inh = np.clip(100.0 - df_herg.loc[m, "herg_c_10uM"].to_numpy(dtype=np.float32), -10.0, 105.0)
        u, y = _register(df_herg.loc[m, "SMILES"].to_numpy(), y_inh, max_n=4000, stratify="herg_tiers")
        ext_spec[4].append((1, u, y, False))

    return uniq_smis, ext_spec


def _load_or_build_ext_shared_feats(uniq_smis: list[str], desc_names: list[str], dev: torch.device):
    if EXT_FEAT_CACHE.exists():
        d = np.load(EXT_FEAT_CACHE, allow_pickle=True)
        if len(d["smis"]) == len(uniq_smis) and list(d["smis"]) == uniq_smis:
            print(f"Loaded cached label-free external shared features: {EXT_FEAT_CACHE.name} ({len(uniq_smis):,} mols)", flush=True)
            return d["rdkit_2d"].astype(np.float32), d["fp_ecfp4"].astype(np.float32), d["chemeleon"].astype(np.float32)

    t0 = time.monotonic()
    print(f"Computing label-free shared features (RDKit2D + ECFP4 + frozen CheMeleon) for {len(uniq_smis):,} unique clean external mols...", flush=True)
    n_proc = min(16, os.cpu_count() or 1)
    chunks = [uniq_smis[i : i + 512] for i in range(0, len(uniq_smis), 512)]
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        res = list(ex.map(_compute_rdkit_ecfp_chunk, [(c, desc_names) for c in chunks]))
    d2 = np.vstack([r[0] for r in res]).astype(np.float32)
    fp = np.vstack([r[1] for r in res]).astype(np.float32)
    ch = _compute_chemeleon_frozen(uniq_smis, dev)
    np.savez_compressed(EXT_FEAT_CACHE, smis=np.array(uniq_smis, dtype=object), rdkit_2d=d2, fp_ecfp4=fp.astype(np.float16), chemeleon=ch.astype(np.float16))
    print(f"Saved {EXT_FEAT_CACHE.name} in {time.monotonic()-t0:.1f}s", flush=True)
    return d2, fp, ch


def _align_iqr_to_ref(y_ext: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
    """Strictly inside-fold robust median+IQR alignment of a cross-assay external target onto PhareBio tr_idx scale."""
    med_r = float(np.median(y_ref))
    iqr_r = max(float(np.percentile(y_ref, 75) - np.percentile(y_ref, 25)), 1e-3)
    med_e = float(np.median(y_ext))
    iqr_e = max(float(np.percentile(y_ext, 75) - np.percentile(y_ext, 25)), 1e-3)
    y_al = med_r + (y_ext - med_e) * (iqr_r / iqr_e)
    lo, hi = float(np.quantile(y_ref, 0.002)), float(np.quantile(y_ref, 0.998))
    return np.clip(y_al, lo, hi).astype(np.float32)


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    df2d_cols = [c for c in pq.read_table(FEATURES_DIR / "rdkit" / "2d-descriptors.parquet").column_names if c != "ligand_id"]

    uniq_smis, ext_spec = _curate_external_assays()
    for j, tgt in enumerate(ALL_REG_TARGETS):
        tot_ext = sum(len(u) for _, u, _, _ in ext_spec[j])
        print(f"  Multi-Fidelity Context [{tgt:18s}]: +{tot_ext:,} clean external wet-lab rows ({len(ext_spec[j])} assays)", flush=True)

    ext_d2, ext_fp, ext_ch = _load_or_build_ext_shared_feats(uniq_smis, df2d_cols, dev)
    pb_d2 = feats["rdkit_2d"].astype(np.float32)
    pb_fp = feats["fp_ecfp4"].astype(np.float32)
    pb_ch = feats["chemeleon"].astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_oof, pr_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_k_oof, pr_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}

    k_budget = (220, 240, 240, 180, 240)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        # Fold-pure standardized SVD on shared label-free CheMeleon (64d) + ECFP4 (64d), fit strictly on PhareBio tr_idx!
        ss_ch = StandardScaler().fit(pb_ch[tr_idx])
        svd_ch = TruncatedSVD(n_components=64, random_state=2142 + k).fit(np.clip(ss_ch.transform(pb_ch[tr_idx]), -6.0, 6.0))
        ch_tr = svd_ch.transform(np.clip(ss_ch.transform(pb_ch[tr_idx]), -6.0, 6.0)).astype(np.float32)
        ch_va = svd_ch.transform(np.clip(ss_ch.transform(pb_ch[va_idx]), -6.0, 6.0)).astype(np.float32)
        ch_te = svd_ch.transform(np.clip(ss_ch.transform(pb_ch[te_idx]), -6.0, 6.0)).astype(np.float32)
        ch_ex = svd_ch.transform(np.clip(ss_ch.transform(ext_ch), -6.0, 6.0)).astype(np.float32)

        svd_fp = TruncatedSVD(n_components=64, random_state=2242 + k).fit(pb_fp[tr_idx])
        fp_tr = svd_fp.transform(pb_fp[tr_idx]).astype(np.float32)
        fp_va = svd_fp.transform(pb_fp[va_idx]).astype(np.float32)
        fp_te = svd_fp.transform(pb_fp[te_idx]).astype(np.float32)
        fp_ex = svd_fp.transform(ext_fp).astype(np.float32)

        X_pb_tr = np.hstack([pb_d2[tr_idx], ch_tr, fp_tr]).astype(np.float32)
        X_pb_va = np.hstack([pb_d2[va_idx], ch_va, fp_va]).astype(np.float32)
        X_pb_te = np.hstack([pb_d2[te_idx], ch_te, fp_te]).astype(np.float32)
        X_ex_all = np.hstack([ext_d2, ch_ex, fp_ex]).astype(np.float32)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            mj = np.isfinite(y_eval[tr_idx, j])
            y_pb = y_eval[tr_idx, j][mj].astype(np.float32)
            if j == 1:
                y_pb = np.clip(y_pb, -1.6, 1.85)
            elif j == 3:
                y_pb = np.clip(y_pb, 0.0, 99.0)
            elif j == 4:
                y_pb = np.clip(y_pb, -10.0, 105.0)

            # Select top shared features strictly on PhareBio tr_idx!
            m_sel = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=260, learning_rate=0.04, num_leaves=23,
                min_child_samples=30, subsample=0.8, colsample_bytree=0.5, n_jobs=16, random_state=2342 + k + j, verbose=-1,
            )
            m_sel.fit(X_pb_tr[mj], y_pb)
            imp = m_sel.booster_.feature_importance(importance_type="gain")
            cols = np.sort(np.argsort(-imp)[: min(k_budget[j] - 2, X_pb_tr.shape[1])])

            # Stack PhareBio tr_idx (assay_id=0, is_pb=1) + clean external wet-lab rows (assay_id=1..K, is_pb=0)!
            x_blocks = [np.hstack([np.zeros((int(mj.sum()), 1), dtype=np.float32), np.ones((int(mj.sum()), 1), dtype=np.float32), X_pb_tr[mj][:, cols]])]
            y_blocks = [y_pb]
            for aid, uids, y_ext_raw, do_align in ext_spec[j]:
                y_e = _align_iqr_to_ref(y_ext_raw, y_pb) if do_align else y_ext_raw.astype(np.float32)
                aid_col = np.full((len(uids), 1), float(aid), dtype=np.float32)
                pb_col = np.zeros((len(uids), 1), dtype=np.float32)
                x_blocks.append(np.hstack([aid_col, pb_col, X_ex_all[uids][:, cols]]))
                y_blocks.append(y_e)

            X_ctx = np.vstack(x_blocks).astype(np.float32)
            y_ctx = np.concatenate(y_blocks).astype(np.float32)
            # Query at exact PhareBio assay_id=0, is_pb=1!
            X_va_q = np.hstack([np.zeros((len(va_idx), 1), dtype=np.float32), np.ones((len(va_idx), 1), dtype=np.float32), X_pb_va[:, cols]]).astype(np.float32)
            X_te_q = np.hstack([np.zeros((n_te, 1), dtype=np.float32), np.ones((n_te, 1), dtype=np.float32), X_pb_te[:, cols]]).astype(np.float32)

            if j == 4:
                pc_v, pc_t, qcv, qct = _predict_causilo_reg_with_qtier(X_ctx, y_ctx, X_va_q, X_te_q, seed=2442 + k)
                pk_v, pk_t, qkv, qkt = _predict_kumo_reg_with_qtier(X_ctx, y_ctx, X_va_q, X_te_q, model_cache=kumo_cache, seed=2442 + k, num_estimators=16)
                pr_c_oof[va_idx] = qcv
                pr_c_te += qct / n_folds
                pr_k_oof[va_idx] = qkv
                pr_k_te += qkt / n_folds
            else:
                pc_v, pc_t = _predict_causilo(X_ctx, y_ctx, X_va_q, X_te_q, is_clf=False, seed=2442 + k)
                pk_v, pk_t = _predict_kumo_n(X_ctx, y_ctx, X_va_q, X_te_q, is_clf=False, model_cache=kumo_cache, seed=2442 + k, num_estimators=16)

            if j == 3:
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)
            oof_c[va_idx, j] = pc_v
            te_c[:, j] += pc_t / n_folds
            oof_k[va_idx, j] = pk_v
            te_k[:, j] += pk_t / n_folds

        print(f"  MultiFidelity-IC fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)
        gc.collect()

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    rows = []
    for nm, oo, te, po, pt in (
        ("multifid_ic_causilo", oof_c, te_c, pr_c_oof, pr_c_te),
        ("multifid_ic_kumo", oof_k, te_k, pr_k_oof, pr_k_te),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(po[nov_idx][mhn], 1e-6, 1.0)))
        bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(po[nov_idx][mhn])))
        print(format_metrics_line(nm, m, sec=dt) + f" | 999Q LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
        save_model_preds(nm, oo[nov_idx], te.astype(np.float32), herg_probs_novel=po[nov_idx], herg_probs_test=pt.astype(np.float32))
        rows.append({"model": nm, **m, "clf_logloss": ll, "clf_bayes_mcc": bmcc})
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_multifid_ic_tfm.csv", index=False)


if __name__ == "__main__":
    main()
