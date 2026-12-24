"""Build 100% Symmetric De-Memorized External Corpora Directly From RAW `data/external/` (IK14 == 0 & Tc < 0.50 vs ALL train_6509).

Follows `verifier` Safeguard #1 from the EDA & Splitting Strategy Audit:
- Rebuilds directly from RAW external sources (NOT post-filtering `nov_824 < 0.35` parquets!) at a uniform,
  symmetric threshold of `IK14 == 0` & `max(unch, lfc, raw) Tc < 0.50` against ALL 6,509 training rows.
- Drops exact bit-for-bit duplicate column `maom_hlm_stab` (100% identical to `ncats_hlm_stab`).
- Eliminates 43.7% in-sample memorization on `lit_5685`, aligns `tr->ext` (`0.405-0.435`) identically with
  `te->ext` (`0.404-0.421`), and NEVER touches `test_2789` (zero test peeking!).

Outputs:
- `cache/ext_adme_core_sym50.parquet`
- `cache/ext_herg_central_sym50.parquet`
- `cache/oneadmet_clean_sym50.parquet`
"""

from __future__ import annotations

import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import inchi, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

from build_ext_adme_tox_corpus import (
    EXT_DIR,
    _add_table,
    _dedupe_and_filter,
    _load_core_records,
    _num,
    _std_smi_worker,
)
from eval_utils import CACHE_DIR, load_canonical_data
from oneadmet_prep import ADMET_PROTEIN_KWS, DROP_DUPLICATES, ONEADMET_ZIP, _worker_standardize_and_max_tc

RDLogger.DisableLog("rdApp.*")


def _build_oneadmet_sym50(tr_ik14: set[str], tr_fp_bits: list[str]) -> None:
    t0 = time.monotonic()
    with zipfile.ZipFile(ONEADMET_ZIP) as zf:
        with zf.open("oneADMET.csv") as f:
            header = f.readline().decode("utf-8").strip().split(",")
        public_admet = [c for c in header if not c.startswith("BindingDB___") and c not in ("SMILES", "Set") and c not in DROP_DUPLICATES]
        admet_bdb = [c for c in header if c.startswith("BindingDB___") and any(kw in c.lower() for kw in ADMET_PROTEIN_KWS)]
        use_cols = ["SMILES", *public_admet, *admet_bdb]
        with zf.open("oneADMET.csv") as f:
            df = pd.read_csv(f, usecols=use_cols, low_memory=False)
    tcols = [c for c in use_cols if c != "SMILES"]
    has_any = df[tcols].notna().any(axis=1)
    df = df.loc[has_any].reset_index(drop=True)
    smis = df["SMILES"].astype(str).tolist()

    n_w = 16
    chunks = [(smis[i::n_w], tr_fp_bits) for i in range(n_w)]
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        res = list(ex.map(_worker_standardize_and_max_tc, chunks))
    iks = [None] * len(smis)
    max_tcs = np.ones(len(smis), dtype=np.float32)
    for wi, (ik_c, tc_c) in enumerate(res):
        iks[wi::n_w] = ik_c
        max_tcs[wi::n_w] = tc_c

    keep = [i for i, (ik, tc) in enumerate(zip(iks, max_tcs, strict=True)) if ik is not None and ik not in tr_ik14 and tc < 0.50]
    df_k = df.iloc[keep].copy()
    df_k.insert(0, "ik14", [iks[i] for i in keep])
    # Deduplicate by ik14 (median across duplicate SMILES)
    agg = {c: "median" for c in tcols}
    agg["SMILES"] = "first"
    df_out = df_k.groupby("ik14", as_index=False).agg(agg)
    for c in tcols:
        df_out[c] = df_out[c].astype(np.float32)
    assert len(set(df_out["ik14"]) & tr_ik14) == 0
    mt_kept = float(max_tcs[keep].max()) if keep else 0.0
    assert mt_kept < 0.50, f"max_tc={mt_kept} >= 0.50"
    p_out = CACHE_DIR / "oneadmet_clean_sym50.parquet"
    df_out.to_parquet(p_out, index=False)
    print(f"[ONEADMET_SYM50] raw={len(df):,} -> unique={len(df_out):,} x {len(tcols)} tasks | max_tr_tc={mt_kept:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)


def main() -> None:
    data = load_canonical_data()
    tr_smis = data["train_df"]["SMILES"].astype(str).tolist()
    tr_parsed = _std_smi_worker(tr_smis)
    tr_ik14 = {x[0] for x in tr_parsed if x[0] is not None}
    tr_all_bs = list({b for x in tr_parsed if x[0] is not None for b in (x[2], x[3], x[4])})
    tr_fp_bits = [b.decode("ascii") for b in tr_all_bs]
    print(f"Symmetric Tc<0.50 filter against ALL train_6509: {len(tr_ik14):,} unique IK14, {len(tr_all_bs):,} unique unch/lfc/raw FPs", flush=True)

    # 1. Core External ADME + Cytotox + CYP + pKa (directly from raw, dropping duplicate maom_hlm_stab!)
    core_rec = _load_core_records()
    for td in core_rec.values():
        td.pop("maom_hlm_stab", None)
    df_core = _dedupe_and_filter(core_rec, tr_ik14, tr_all_bs, "EXT_ADME_CORE_SYM50", tc_thresh=0.50)
    df_core.to_parquet(CACHE_DIR / "ext_adme_core_sym50.parquet", index=False)

    # 2. Dedicated hERG_Central + hERG_Karim (directly from raw!)
    herg_rec: dict[str, dict[str, list[float]]] = {}
    for fn, tname in [
        ("tdc_herg_c10_tdc_herg_central_at_10um.csv", "herg_c_10uM"),
        ("tdc_herg_c1_tdc_herg_central_at_1um.csv", "herg_c_1uM"),
        ("tdc_herg_cinhib_tdc_herg_central_inhib.csv", "herg_c_inhib"),
        ("tdc_herg_karim_tdc_herg_karim.csv", "herg_karim"),
        ("tdc_herg_tdc_herg.csv", "herg_tdc"),
    ]:
        p = EXT_DIR / fn
        if p.exists():
            df = pd.read_csv(p)
            sc = "SMILES" if "SMILES" in df.columns else "smiles"
            yc = "Y" if "Y" in df.columns else df.columns[-1]
            vals = _num(df[yc])
            if tname in ("herg_c_10uM", "herg_c_1uM"):
                vals = vals.clip(-50.0, 120.0)
            _add_table(herg_rec, df[sc], {tname: vals})
    df_herg = _dedupe_and_filter(herg_rec, tr_ik14, tr_all_bs, "EXT_HERG_CENTRAL_SYM50", tc_thresh=0.50)
    df_herg.to_parquet(CACHE_DIR / "ext_herg_central_sym50.parquet", index=False)

    # 3. OneADMET Clean (directly from raw zip!)
    _build_oneadmet_sym50(tr_ik14, tr_fp_bits)


if __name__ == "__main__":
    main()
