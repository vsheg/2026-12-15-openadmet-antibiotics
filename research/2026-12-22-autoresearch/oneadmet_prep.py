"""Build 100% leak-free OneADMET multi-task transfer dataset.

Anti-leakage guarantee:
- Excludes EVERY OneADMET molecule matching ANY of the 824 pure-novel validation molecules
  by standardized InChIKey-14 OR with ECFP4 Tanimoto similarity >= 0.35 (exact match to the
  Taylor-Butina Tc >= 0.35 cluster-disjoint validation rule!).
- Extracts all 36 unique public ADMET endpoints + ADMET-relevant BindingDB human/mammalian
  endpoints (KCNH2/hERG, MDR1/P-gp, ABCG2/BCRP, CYPs, SOAT1).
- Saves clean canonical SMILES + target matrix to research/2026-12-22-autoresearch/cache/oneadmet_clean.parquet.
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

from eval_utils import CACHE_DIR, load_canonical_data
from src.config import EXTERNAL_DATA_DIR

RDLogger.DisableLog("rdApp.*")

ONEADMET_ZIP = EXTERNAL_DATA_DIR / "oneadmet" / "jm6c00049_si_002.zip"

DROP_DUPLICATES = {
    "Stability-Microsomal_Mouse_Public.csv",
    "Stability-Microsomal_Rat_Public.csv",
}
ADMET_PROTEIN_KWS = (
    "cyp",
    "cp3a4",
    "cp2d6",
    "cp2c9",
    "cp1a2",
    "cp2c19",
    "aofa",
    "aofb",
    "hyes",
    "hyep",
    "est1",
    "est2",
    "mdr1",
    "mrp1",
    "abcg2",
    "kcnh2",
    "herg",
    "soat1",
    "ppb",
    "hdac4",
    "plk1",
    "cdk6",
    "casp1",
    "casp7",
    "gstp1",
)


def _worker_standardize_and_max_tc(args: tuple[list[str], list[str]]) -> tuple[list[str | None], np.ndarray]:
    """Standardize a chunk of SMILES to (ik14, max_tc_to_nov824)."""
    RDLogger.DisableLog("rdApp.*")
    smi_chunk, nov_fp_bits = args
    lfc = rdMolStandardize.LargestFragmentChooser()
    unch = rdMolStandardize.Uncharger()
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    nov_fps = [DataStructs.CreateFromBitString(b) for b in nov_fp_bits]
    ik_out: list[str | None] = [None] * len(smi_chunk)
    max_tc = np.ones(len(smi_chunk), dtype=np.float32)

    for i, smi in enumerate(smi_chunk):
        try:
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                continue
            mol_std = unch.uncharge(lfc.choose(mol))
            ik = inchi.MolToInchiKey(mol_std)[:14]
            fp = fpg.GetFingerprint(mol_std)
            fp_raw = fpg.GetFingerprint(mol)
            sims = DataStructs.BulkTanimotoSimilarity(fp, nov_fps)
            sims_raw = DataStructs.BulkTanimotoSimilarity(fp_raw, nov_fps)
            ik_out[i] = ik
            max_tc[i] = float(max(max(sims) if sims else 0.0, max(sims_raw) if sims_raw else 0.0))
        except Exception:
            ik_out[i] = None
            max_tc[i] = 1.0
    return ik_out, max_tc


def main() -> None:
    t0 = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data = load_canonical_data()
    tr_df = data["train_df"]
    nov_idx = data["novel_idx"]

    lfc = rdMolStandardize.LargestFragmentChooser()
    unch = rdMolStandardize.Uncharger()
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    nov_ik14: set[str] = set()
    nov_fp_bits: list[str] = []
    for smi in tr_df.iloc[nov_idx]["SMILES"].tolist():
        mol = unch.uncharge(lfc.choose(Chem.MolFromSmiles(str(smi))))
        nov_ik14.add(inchi.MolToInchiKey(mol)[:14])
        nov_fp_bits.append(fpg.GetFingerprint(mol).ToBitString())
    print(f"Prepared {len(nov_fp_bits)} pure-novel validation fingerprints ({len(nov_ik14)} unique ik14)", flush=True)

    with zipfile.ZipFile(ONEADMET_ZIP) as zf:
        with zf.open("oneADMET.csv") as f:
            header = f.readline().decode("utf-8").strip().split(",")

    public_admet = [
        c for c in header
        if not c.startswith("BindingDB___") and c not in ("SMILES", "Set") and c not in DROP_DUPLICATES
    ]
    bindingdb_admet = [
        c for c in header
        if c.startswith("BindingDB___") and any(k in c.lower() for k in ADMET_PROTEIN_KWS)
    ]
    target_cols = public_admet + sorted(bindingdb_admet)
    print(f"Selected {len(public_admet)} public ADMET + {len(bindingdb_admet)} BindingDB ADMET-protein = {len(target_cols)} tasks", flush=True)

    with zipfile.ZipFile(ONEADMET_ZIP) as zf:
        with zf.open("oneADMET.csv") as f:
            df = pd.read_csv(f, usecols=["SMILES", *target_cols], low_memory=False)
    has_any = df[target_cols].notna().any(axis=1)
    df = df.loc[has_any].reset_index(drop=True)
    print(f"Rows with >=1 target non-null: {len(df):,} (read in {time.monotonic()-t0:.1f}s)", flush=True)

    smis = df["SMILES"].astype(str).tolist()
    n_workers = 12
    chunks = [smis[i::n_workers] for i in range(n_workers)]
    t1 = time.monotonic()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_worker_standardize_and_max_tc, [(ch, nov_fp_bits) for ch in chunks]))

    iks = [None] * len(smis)
    max_tcs = np.zeros(len(smis), dtype=np.float32)
    for w_i, (ik_c, tc_c) in enumerate(res):
        iks[w_i::n_workers] = ik_c
        max_tcs[w_i::n_workers] = tc_c
    print(f"Computed InChIKey-14 & maxTc(nov_824) for {len(smis):,} mols in {time.monotonic()-t1:.1f}s", flush=True)

    df["ik14"] = iks
    df["max_tc_nov824"] = max_tcs

    invalid_m = df["ik14"].isna()
    exact_leak = df["ik14"].isin(nov_ik14)
    tc35_leak = df["max_tc_nov824"] >= 0.35
    keep_m = (~invalid_m) & (~exact_leak) & (~tc35_leak)
    print(
        f"Leakage audit: invalid={invalid_m.sum():,}, exact_ik14_match={exact_leak.sum():,}, "
        f"Tc>=0.35_to_nov824={tc35_leak.sum():,} ({100*tc35_leak.mean():.2f}%) -> keeping {keep_m.sum():,} molecules!",
        flush=True,
    )

    clean = df.loc[keep_m].copy()
    assert not clean["ik14"].isin(nov_ik14).any()
    assert float(clean["max_tc_nov824"].max()) < 0.35

    first_smi = clean.groupby("ik14", sort=False)["SMILES"].first()
    agg_vals = clean.groupby("ik14", sort=False)[target_cols].mean()
    out_df = agg_vals.reset_index()
    out_df.insert(1, "SMILES", first_smi.values)

    valid_tasks = [c for c in target_cols if out_df[c].notna().sum() >= 100]
    out_df = out_df[["ik14", "SMILES", *valid_tasks]]
    out_path = CACHE_DIR / "oneadmet_clean.parquet"
    out_df.to_parquet(out_path, index=False)
    print(f"Saved {out_path}: {len(out_df):,} unique clean molecules x {len(valid_tasks)} tasks in {time.monotonic()-t0:.1f}s", flush=True)
    for c in valid_tasks:
        n_v = int(out_df[c].notna().sum())
        print(f"  {c:55s}: n={n_v:6d}")


if __name__ == "__main__":
    main()
