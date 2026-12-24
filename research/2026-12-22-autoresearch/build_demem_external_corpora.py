"""Build De-Memorized External Pretraining Corpora (Scrubbing ALL train_6509 IK14 & Tc >= 0.50 + Deduplicating maom_hlm_stab!).

DeepInvestigator proved that 2,557 / 5,685 (45.0%) of published training rows (`lit_5685`) appear verbatim inside
`ext_adme_core_clean`, `ext_herg_central_clean`, and `oneadmet_clean`. Even with 0.0% leakage on `nov_824`,
this in-sample memorization on `lit_5685` inflated external transfer correlations on HLM (`-0.711 vs -0.356`),
hERG (`+0.788 vs +0.484`), and RPTEC (`+0.443 vs +0.377`), starving Boltz-2/Chai-1/physicochemical features
and causing 0.85-0.86 calibration-slope over-dispersion on `nov_824`!

Fix (ZERO test peeking — strictly scrubs against `train_6509` ONLY, preserving `nov_824` Tc < 0.35):
1. Drops exact bit-for-bit duplicate column `maom_hlm_stab` (100.0% identical to `ncats_hlm_stab`).
2. Removes ANY external molecule matching `train_6509` (raw, LFC, or uncharged) by exact `ik14` OR `ECFP4 Tc >= 0.50`!
3. Saves `cache/ext_adme_core_demem.parquet`, `cache/ext_herg_central_demem.parquet`, and `cache/oneadmet_clean_demem.parquet`.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

from eval_utils import CACHE_DIR, load_canonical_data

RDLogger.DisableLog("rdApp.*")


def _extract_tr_sigs(smis: list[str]):
    lfc = rdMolStandardize.LargestFragmentChooser()
    unch = rdMolStandardize.Uncharger()
    ik14s: set[str] = set()
    fps_bs: list[bytes] = []
    seen_fp: set[bytes] = set()
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        m_l = lfc.choose(m)
        m_u = unch.uncharge(m_l)
        for mm in (m, m_l, m_u):
            try:
                ik14s.add(Chem.MolToInchiKey(mm)[:14])
                b = AllChem.GetMorganFingerprintAsBitVect(mm, 2, nBits=2048).ToBitString().encode("ascii")
                if b not in seen_fp:
                    seen_fp.add(b)
                    fps_bs.append(b)
            except Exception:
                pass
    return ik14s, fps_bs


def _filter_chunk(args):
    idxs, smis, iks, tr_ik14, tr_fps_bs, tc_thresh = args
    RDLogger.DisableLog("rdApp.*")
    tr_fps = [DataStructs.CreateFromBitString(b.decode("ascii")) for b in tr_fps_bs]
    keep = []
    n_ik, n_tc, n_bad = 0, 0, 0
    max_tc_seen = 0.0
    for row_i, s, ik in zip(idxs, smis, iks, strict=True):
        if ik in tr_ik14:
            n_ik += 1
            continue
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            n_bad += 1
            continue
        ik_chk = Chem.MolToInchiKey(m)[:14]
        if ik_chk in tr_ik14:
            n_ik += 1
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        mt = max(DataStructs.BulkTanimotoSimilarity(fp, tr_fps))
        if mt >= tc_thresh:
            n_tc += 1
            continue
        if mt > max_tc_seen:
            max_tc_seen = mt
        keep.append(row_i)
    return keep, n_ik, n_tc, n_bad, max_tc_seen


def _scrub_parquet(in_name: str, out_name: str, tr_ik14: set[str], tr_fps_bs: list[bytes], tc_thresh: float = 0.50, drop_cols: tuple[str, ...] = ()):
    t0 = time.monotonic()
    df = pd.read_parquet(CACHE_DIR / in_name)
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])
    n_orig = len(df)
    smis = df["SMILES"].astype(str).tolist()
    iks = df["ik14"].astype(str).tolist() if "ik14" in df.columns else [""] * n_orig
    n_proc = min(16, os.cpu_count() or 1)
    chunk = max(1000, (n_orig + n_proc * 4 - 1) // (n_proc * 4))
    tasks = [
        (list(range(st, min(st + chunk, n_orig))), smis[st : st + chunk], iks[st : st + chunk], tr_ik14, tr_fps_bs, tc_thresh)
        for st in range(0, n_orig, chunk)
    ]
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        res = list(ex.map(_filter_chunk, tasks))
    keep = sorted(i for r in res for i in r[0])
    n_ik = sum(r[1] for r in res)
    n_tc = sum(r[2] for r in res)
    n_bad = sum(r[3] for r in res)
    max_tc = max(r[4] for r in res)
    df_out = df.iloc[keep].reset_index(drop=True)
    assert max_tc < tc_thresh, f"Leakage assertion failed: max_tc={max_tc} >= {tc_thresh}"
    df_out.to_parquet(CACHE_DIR / out_name, index=False)
    print(
        f"[{out_name}] {n_orig:,} -> {len(df_out):,} kept ({100*len(df_out)/n_orig:.1f}%) | "
        f"dropped ik14={n_ik:,}, tc>={tc_thresh:.2f}={n_tc:,}, bad_smi={n_bad} | max_tr_tc={max_tc:.4f} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )


def main() -> None:
    data = load_canonical_data()
    tr_smis = data["train_df"]["SMILES"].astype(str).tolist()
    print(f"Extracting train_6509 ({len(tr_smis):,} mols) raw+LFC+uncharged signatures (ZERO test peeking)...", flush=True)
    tr_ik14, tr_fps_bs = _extract_tr_sigs(tr_smis)
    print(f"  train_6509 unique ik14={len(tr_ik14):,}, unique ECFP4={len(tr_fps_bs):,}", flush=True)

    _scrub_parquet("ext_adme_core_clean.parquet", "ext_adme_core_demem.parquet", tr_ik14, tr_fps_bs, tc_thresh=0.50, drop_cols=("maom_hlm_stab",))
    _scrub_parquet("oneadmet_clean.parquet", "oneadmet_clean_demem.parquet", tr_ik14, tr_fps_bs, tc_thresh=0.50)
    _scrub_parquet("ext_herg_central_clean.parquet", "ext_herg_central_demem.parquet", tr_ik14, tr_fps_bs, tc_thresh=0.50)


if __name__ == "__main__":
    main()
