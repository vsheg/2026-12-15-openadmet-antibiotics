"""Build Expanded Wave-G Exact-Clone-Free Corpus (`cache/ext_adme_plus_cf85.parquet`, ~78k mols x ~490 tasks).

Ingests ALL remaining high-signal local datasets on disk that `build_ext_adme_tox_corpus.py` capped/omitted:
1. All ~227 previously dropped valid ToxCast assays (`n >= 500`, `0.03 <= pos <= 0.97`, incl. `ATG_PXRE_CIS_up`,
   `ATG_NRF2_ARE_CIS_up`, `ATG_PXR_TRANS_up`, `ATG_Xbp1_CIS_up`, `BSK_*` primary human cell panels) + `tc_atg_stress_rate`
   & `tc_bsk_cyto_rate` summary rates!
2. `oa_octant_cyp_inhibition.tsv` (~1,297 new `CYP3A4_pIC50` & `emax_log2fc` SMILES NOT in `oa_cyp_full`!).
3. `oa_pxr_pxr-challenge_htchem-libraries_TRAIN.csv` (`pxr_htchem_pec50`, `pxr_htchem_emax`).
4. `hf_liuganghuggingface_moldata-dili_xu_full.parquet` (`moldata_dili_xu`).

Enforces strict `cf85` anti-leakage (`0` IK14 & `max(unch, lfc, raw) Tc < 0.85` vs ALL 6,509 train mols, ZERO test peeking!).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from build_cf85_external_corpora import _filter_chunk, _init_w, _std_views
from eval_utils import CACHE_DIR
from src.config import DATA_DIR, RAW_DATA_DIR, SMILES_COL

RDLogger.DisableLog("rdApp.*")
EXT_DIR = DATA_DIR / "external" / "adme_tox_public"


def _ik14_chunk(smis: list[str]) -> list[str | None]:
    RDLogger.DisableLog("rdApp.*")
    lfc = rdMolStandardize.LargestFragmentChooser()
    unch = rdMolStandardize.Uncharger()
    out = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                out.append(None)
                continue
            u = unch.uncharge(lfc.choose(m))
            out.append(Chem.MolToInchiKey(u)[:14])
        except Exception:
            out.append(None)
    return out


def _add_ik14(df: pd.DataFrame, smi_col: str) -> pd.DataFrame:
    smis = df[smi_col].astype(str).tolist()
    chks = [smis[i : i + 1024] for i in range(0, len(smis), 1024)]
    with ProcessPoolExecutor(max_workers=16) as ex:
        iks = [x for sub in ex.map(_ik14_chunk, chks) for x in sub]
    out = df.copy()
    out["ik14"] = iks
    out["SMILES"] = smis
    out = out.loc[out["ik14"].notna()].reset_index(drop=True)
    return out


def main() -> None:
    t0 = time.monotonic()
    base = pd.read_parquet(CACHE_DIR / "ext_adme_core_cf85.parquet")
    base_cols = set(base.columns)
    print(f"[Wave-G Plus] Base ext_adme_core_cf85: {base.shape}", flush=True)

    # Load ALL 6,509 train IK14 + ECFP4 fps for strict cf85 filtering (ZERO test peeking!)
    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    tr_ik14 = set()
    tr_fps_bits = []
    for s in tr[SMILES_COL].astype(str):
        v = _std_views(s)
        if v is not None:
            tr_ik14.add(v[0])
            tr_fps_bits.append(v[1].ToBitString())

    new_frames = []

    # 1. ALL previously dropped ToxCast assays (n >= 500, 0.03 <= pos <= 0.97) + ATG/BSK stress rates!
    tc = pd.read_csv(EXT_DIR / "toxcast_data.csv.gz")
    tc_cols = [c for c in tc.columns if c != "smiles"]
    keep_tc = []
    for c in tc_cols:
        cname = f"tc_{c}"
        if cname in base_cols:
            continue
        v = pd.to_numeric(tc[c], errors="coerce")
        n_obs = int(v.notna().sum())
        if n_obs < 500:
            continue
        pos = float(v.mean())
        if 0.03 <= pos <= 0.97:
            keep_tc.append(c)
    tc_sub = tc[["smiles", *keep_tc]].copy()
    for c in keep_tc:
        tc_sub[c] = pd.to_numeric(tc_sub[c], errors="coerce").astype(np.float32)
    atg_cols = [c for c in tc_cols if c.startswith("ATG_")]
    bsk_cols = [c for c in tc_cols if c.startswith("BSK_")]
    tc_sub["tc_atg_stress_rate"] = tc[atg_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).astype(np.float32)
    tc_sub["tc_bsk_cyto_rate"] = tc[bsk_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).astype(np.float32)
    tc_sub = tc_sub.rename(columns={c: f"tc_{c}" for c in keep_tc})
    tc_sub = _add_ik14(tc_sub, "smiles").drop(columns=["smiles"])
    tc_num = [c for c in tc_sub.columns if c not in ("ik14", "SMILES")]
    tc_agg = tc_sub.groupby("ik14", as_index=False).agg({"SMILES": "first", **{c: "mean" for c in tc_num}})
    print(f"  + ToxCast expanded: {len(tc_agg):,} mols x {len(tc_num)} NEW assays (+ATG/BSK rates)", flush=True)
    new_frames.append(tc_agg)

    # 2. oa_octant_cyp_inhibition.tsv (1,340 SMILES, ~1,297 new CYP3A4 pIC50/Emax!)
    oct_df = pd.read_csv(EXT_DIR / "oa_octant_cyp_inhibition.tsv", sep="\t")
    oct_sub = pd.DataFrame({
        "smi": oct_df["standardized_smiles"],
        "octant_cyp3a4_pic50": pd.to_numeric(oct_df["CYP3A4_pIC50"], errors="coerce").astype(np.float32),
        "octant_cyp3a4_emax": pd.to_numeric(oct_df["emax_log2fc"], errors="coerce").astype(np.float32),
    })
    oct_sub = _add_ik14(oct_sub, "smi").drop(columns=["smi"])
    oct_agg = oct_sub.groupby("ik14", as_index=False).agg({"SMILES": "first", "octant_cyp3a4_pic50": "mean", "octant_cyp3a4_emax": "mean"})
    print(f"  + Octant CYP3A4: {len(oct_agg):,} mols x 2 tasks", flush=True)
    new_frames.append(oct_agg)

    # 3. oa_pxr_htchem-libraries_TRAIN.csv
    pxr_df = pd.read_csv(EXT_DIR / "oa_pxr_pxr-challenge_htchem-libraries_TRAIN.csv")
    pxr_sub = pd.DataFrame({
        "smi": pxr_df["SMILES"],
        "pxr_htchem_pec50": pd.to_numeric(pxr_df["Corrected Crude pEC50 (log)"], errors="coerce").astype(np.float32),
        "pxr_htchem_emax": pd.to_numeric(pxr_df["Crude Emax normalized"], errors="coerce").astype(np.float32),
    })
    pxr_sub = _add_ik14(pxr_sub, "smi").drop(columns=["smi"])
    pxr_agg = pxr_sub.groupby("ik14", as_index=False).agg({"SMILES": "first", "pxr_htchem_pec50": "mean", "pxr_htchem_emax": "mean"})
    print(f"  + PXR htchem: {len(pxr_agg):,} mols x 2 tasks", flush=True)
    new_frames.append(pxr_agg)

    # 4. moldata-dili_xu_full.parquet
    dili_df = pd.read_parquet(EXT_DIR / "hf_liuganghuggingface_moldata-dili_xu_full.parquet")
    dili_sub = pd.DataFrame({
        "smi": dili_df["SMILES_canonical"],
        "moldata_dili_xu": pd.to_numeric(dili_df["Y"], errors="coerce").astype(np.float32),
    })
    dili_sub = _add_ik14(dili_sub, "smi").drop(columns=["smi"])
    dili_agg = dili_sub.groupby("ik14", as_index=False).agg({"SMILES": "first", "moldata_dili_xu": "mean"})
    print(f"  + MolData DILI: {len(dili_agg):,} mols x 1 task", flush=True)
    new_frames.append(dili_agg)

    # Strictly cf85-filter EVERY new frame against ALL 6,509 train mols (0 IK14 & max Tc < 0.85)!
    filtered_new = []
    for nf in new_frames:
        smis = nf["SMILES"].astype(str).tolist()
        chks = [smis[i : i + 1024] for i in range(0, len(smis), 1024)]
        with ProcessPoolExecutor(max_workers=16, initializer=_init_w, initargs=(tr_ik14, tr_fps_bits)) as ex:
            res = [x for sub in ex.map(_filter_chunk, chks) for x in sub]
        keep = np.array([r[0] for r in res], dtype=bool)
        nf_c = nf.loc[keep].reset_index(drop=True)
        filtered_new.append(nf_c)
        print(f"    cf85 kept {len(nf_c):,}/{len(nf):,} (max_tc={max((r[1] for r in res if r[0]), default=0.0):.4f})", flush=True)

    # Outer merge onto base ext_adme_core_cf85 by ik14 (preserving base SMILES when present)
    merged = base.copy()
    for nf_c in filtered_new:
        tcols_n = [c for c in nf_c.columns if c not in ("ik14", "SMILES")]
        merged = merged.merge(nf_c[["ik14", "SMILES", *tcols_n]], on="ik14", how="outer", suffixes=("", "_new"))
        merged["SMILES"] = merged["SMILES"].fillna(merged["SMILES_new"])
        merged = merged.drop(columns=["SMILES_new"])

    # Drop any all-NaN columns
    tcols_all = [c for c in merged.columns if c not in ("ik14", "SMILES")]
    keep_cols = [c for c in tcols_all if merged[c].notna().sum() >= 50]
    merged = merged[["ik14", "SMILES", *keep_cols]].reset_index(drop=True)
    for c in keep_cols:
        merged[c] = merged[c].astype(np.float32)

    out_p = CACHE_DIR / "ext_adme_plus_cf85.parquet"
    merged.to_parquet(out_p, index=False)
    print(f"[Wave-G Plus] Saved {out_p.name}: shape={merged.shape} ({len(keep_cols)} tasks, {int(merged[keep_cols].notna().sum().sum()):,} labels, {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
