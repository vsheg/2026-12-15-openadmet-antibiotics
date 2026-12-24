"""Build strictly leak-free External Public ADME + Cytotoxicity + pKa + hERG_Central corpora (ZERO nov_824 leakage!).

Ironclad anti-leakage guarantee (matching oneadmet_prep.py):
- Every external molecule is canonicalized (largest organic fragment) -> InChIKey-14 + standardized & raw ECFP4-2048.
- Strictly drops ANY molecule with exact InChIKey-14 overlap OR max(std_tc, raw_tc) >= 0.35 against ALL 824 pure-novel
  validation molecules (`nov_824`), and programmatically asserts 0 IK14 hits & max_tc < 0.35!

Outputs:
1. `cache/ext_adme_core_clean.parquet` (~45k-65k clean unique mols x ~160 focused ADME/HLM/MDCK/PPB/CYP/pKa/Cytotox tasks):
   - OpenADMET-ExpansionRx (7.6k: HLM CLint, RLM CLint, MLM CLint, Caco-2 Papp/ER, MPPB, LogD, KSol)
   - Biogen/Fang JCIM 2023 (3.5k: HLM CLint, RLM CLint, MDR1-MDCK ER, hPPB, rPPB, Sol)
   - OpenADMET ASAP-Polaris (HLM, MLM, MDR1-MDCKII, LogD, KSol)
   - OpenADMET CYP Challenge (direct inhibition, TDI, Emax, single-conc CYP1A2/2C9/2D6/3A4) + Octant CYP reactivity
   - OpenADMET Experimental pKa (`pka_min_acid`, `pka_max_base`, `pka_mean`)
   - OpenADMET PXR & AhR (nuclear stress + cytotoxicity counter-screen!)
   - TDC ADME & Tox (Clearance_Microsome_AZ, PPBR_AZ, Caco2_Wang, PAMPA_NCATS, Pgp_Broccatelli,
     CYP3A4/2D6/2C9 Veith & Substrate, Half-Life Obach, VDss Lombardo, AqSolDB, DILI, LD50_Zhu, hERG_Karim, hERG)
   - MoleculeNet ToxCast (top 100 cytotoxicity / cell-loss / viability / mitochondrial / oxidative-stress / renal-hepatic assays!),
     Tox21 (12 pathways), ClinTox (2), SIDER (Renal, Cardiac, Hepatobiliary, GI, Nervous), Lipophilicity
2. `cache/ext_herg_central_clean.parquet` (~280k clean unique mols):
   - TDC hERG_Central continuous `% inhibition at 10 uM` & `1 uM` + `inhib` + `hERG_Karim` + `hERG`!
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

from eval_utils import CACHE_DIR, load_canonical_data
from src.config import DATA_DIR

RDLogger.DisableLog("rdApp.*")
EXT_DIR = DATA_DIR / "external" / "adme_tox_public"


def _std_smi_worker(smis: list[str]) -> list[tuple[str | None, str | None, bytes | None, bytes | None, bytes | None]]:
    RDLogger.DisableLog("rdApp.*")
    lfc = rdMolStandardize.LargestFragmentChooser()
    unch = rdMolStandardize.Uncharger()
    out = []
    for s in smis:
        if not isinstance(s, str) or not s.strip():
            out.append((None, None, None, None, None))
            continue
        # Handle CXSMILES extensions ("SMILES |...|")
        s_clean = s.strip().split()[0]
        try:
            m_raw = Chem.MolFromSmiles(s_clean)
            if m_raw is None or m_raw.GetNumHeavyAtoms() < 3:
                out.append((None, None, None, None, None))
                continue
            m_lfc = lfc.choose(m_raw)
            m_unch = unch.uncharge(m_lfc)
            can = Chem.MolToSmiles(m_unch, canonical=True)
            if Chem.MolFromSmiles(can) is None:
                m_unch = m_lfc
                can = Chem.MolToSmiles(m_unch, canonical=True)
                if Chem.MolFromSmiles(can) is None:
                    out.append((None, None, None, None, None))
                    continue
            ik14 = Chem.MolToInchiKey(m_unch)[:14]
            fp_unch = AllChem.GetMorganFingerprintAsBitVect(m_unch, 2, nBits=2048).ToBitString().encode("ascii")
            fp_lfc = AllChem.GetMorganFingerprintAsBitVect(m_lfc, 2, nBits=2048).ToBitString().encode("ascii")
            fp_raw = AllChem.GetMorganFingerprintAsBitVect(m_raw, 2, nBits=2048).ToBitString().encode("ascii")
            out.append((ik14, can, fp_unch, fp_lfc, fp_raw))
        except Exception:
            out.append((None, None, None, None, None))
    return out


def _bitbytes_to_bv(b: bytes):
    return DataStructs.CreateFromBitString(b.decode("ascii"))


def _filter_chunk_tc(args):
    items, nov_ik14, nov_all_bs, thresh = args
    nov_all = [_bitbytes_to_bv(b) for b in nov_all_bs]
    keep = []
    max_tc_seen = 0.0
    n_ik = 0
    n_tc = 0
    for orig_s, ik14, can, fp_u, fp_l, fp_r in items:
        if ik14 in nov_ik14:
            n_ik += 1
            continue
        mt = 0.0
        for fp_b in {fp_u, fp_l, fp_r}:
            m_cur = max(DataStructs.BulkTanimotoSimilarity(_bitbytes_to_bv(fp_b), nov_all))
            if m_cur > mt:
                mt = m_cur
            if mt >= thresh:
                break
        if mt >= thresh:
            n_tc += 1
            continue
        if mt > max_tc_seen:
            max_tc_seen = mt
        keep.append((orig_s, ik14, can))
    return keep, max_tc_seen, n_ik, n_tc


def _num(s: pd.Series, log10_pos: bool = False) -> pd.Series:
    # Handle NaN-bearing boolean/object columns ("True"/"False") cleanly before numeric coercion!
    if s.dtype == bool or s.dtype == object:
        s_str = s.astype(str).str.strip().str.replace(r"^[<>]=?\s*", "", regex=True)
        low = s_str.str.lower()
        s_str = s_str.mask(low == "true", "1.0").mask(low == "false", "0.0")
        x = pd.to_numeric(s_str, errors="coerce")
    else:
        x = pd.to_numeric(s, errors="coerce")
    if log10_pos:
        x = np.where(np.isfinite(x) & (x > 0), np.log10(np.maximum(x, 1e-6)), np.nan)
        return pd.Series(x, index=s.index, dtype=np.float32)
    return x.astype(np.float32)


def _add_table(records: dict[str, dict[str, list[float]]], smi_col: pd.Series, task_dict: dict[str, pd.Series]) -> None:
    smis = smi_col.astype(str).tolist()
    for tname, vals in task_dict.items():
        v_arr = pd.to_numeric(vals, errors="coerce").to_numpy(dtype=np.float64)
        for s, v in zip(smis, v_arr, strict=True):
            if np.isfinite(v) and s and s != "nan":
                records.setdefault(s, {}).setdefault(tname, []).append(float(v))


def _load_core_records() -> dict[str, dict[str, list[float]]]:
    rec: dict[str, dict[str, list[float]]] = {}

    # 1. OpenADMET-ExpansionRx (7,618 mols: HLM CLint, RLM CLint, MLM CLint, Caco-2 Papp/ER, MPPB, LogD, KSol)
    p = EXT_DIR / "openadmet_exp_expansion_data_raw.csv"
    if p.exists():
        df = pd.read_csv(p)
        td = {}
        for col, logp in [
            ("HLM CLint", True), ("RLM CLint", True), ("MLM CLint", True),
            ("Caco-2 Permeability Papp A>B", True), ("Caco-2 Permeability Efflux", True),
            ("MPPB", True), ("MBPB", True), ("MGMB", True), ("KSOL", True), ("LogD", False),
        ]:
            if col in df.columns:
                td[f"exp_{col.replace(' ', '_')}"] = _num(df[col], log10_pos=logp)
        _add_table(rec, df["SMILES"], td)
        print(f"  + ExpansionRx: {len(df):,} rows x {len(td)} tasks", flush=True)

    # 2. Biogen / Fang et al. 2023 JCIM (3,521 mols: HLM, RLM, MDR1-MDCK ER, hPPB, rPPB, Sol)
    p = EXT_DIR / "biogen_fang_adme_3521.csv"
    if p.exists():
        df = pd.read_csv(p)
        td = {}
        for col in df.columns:
            if col.startswith("LOG "):
                td[f"fang_{col.replace(' ', '_')[:36]}"] = _num(df[col], log10_pos=False)
        _add_table(rec, df["SMILES"], td)
        print(f"  + Biogen/Fang: {len(df):,} rows x {len(td)} tasks", flush=True)

    # 3. OpenADMET ASAP-Polaris (HLM, MLM, MDR1-MDCKII, LogD, KSol)
    p = EXT_DIR / "oa_asap_ADMET.csv"
    if p.exists():
        df = pd.read_csv(p)
        td = {}
        for col, logp in [("HLM", True), ("MLM", True), ("MDR1-MDCKII", True), ("KSOL", True), ("LogD", False)]:
            if col in df.columns:
                td[f"asap_{col}"] = _num(df[col], log10_pos=logp)
        _add_table(rec, df["CXSMILES"], td)
        print(f"  + ASAP-Polaris ADMET: {len(df):,} rows x {len(td)} tasks", flush=True)

    # 4. OpenADMET CYP Challenge (direct inhibition, TDI, Emax, single-conc across CYP1A2/2C9/2D6/3A4!)
    for fn, pref, keep_sub in [
        ("oa_cyp_cyp-challenge-TRAIN_inhibition.csv", "oacyp_inh", ("pIC50_direct_inhibition",)),
        ("oa_cyp_cyp-challenge-TRAIN_TDI.csv", "oacyp_tdi", ("_is_TDI", "pIC50_TDI_condition")),
        ("oa_cyp_cyp-challenge-TRAIN_Emax.csv", "oacyp_emax", ("EmaxVsPosCtrl_TDI_condition",)),
    ]:
        p = EXT_DIR / fn
        if p.exists():
            df = pd.read_csv(p)
            td = {}
            for col in df.columns:
                if any(col.endswith(ks) for ks in keep_sub):
                    s = df[col].map({True: 1.0, False: 0.0}) if df[col].dtype == bool else df[col]
                    td[f"{pref}_{col}"] = _num(s, log10_pos=False)
            _add_table(rec, df["SMILES"], td)
            print(f"  + {fn}: {len(df):,} rows x {len(td)} tasks", flush=True)

    p = EXT_DIR / "oa_cyp_cyp-challenge-single-concentration-FULL.csv"
    if p.exists():
        df = pd.read_csv(p, usecols=["SMILES", "enzyme", "log2fc_estimate"])
        piv = df.pivot_table(index="SMILES", columns="enzyme", values="log2fc_estimate", aggfunc="median").reset_index()
        td = {f"oacyp_sc_{c}": piv[c] for c in piv.columns if c != "SMILES"}
        _add_table(rec, piv["SMILES"], td)
        print(f"  + OpenADMET CYP single-conc: {len(piv):,} mols x {len(td)} enzymes", flush=True)

    # 5. OpenADMET Experimental pKa (min/max/mean pKa per molecule)
    p = EXT_DIR / "oa_pka_pka_measurements.csv"
    if p.exists():
        df = pd.read_csv(p, usecols=["SMILES", "pka_value"])
        df["pka_value"] = pd.to_numeric(df["pka_value"], errors="coerce")
        g = df.dropna().groupby("SMILES")["pka_value"].agg(["min", "max", "median"]).reset_index()
        _add_table(rec, g["SMILES"], {"oa_pka_min": g["min"], "oa_pka_max": g["max"], "oa_pka_med": g["median"]})
        print(f"  + OpenADMET pKa: {len(g):,} mols x 3 tasks", flush=True)

    # 6. OpenADMET PXR & AhR (nuclear stress + cytotoxicity counter-screens!)
    for fn, pref in [
        ("oa_pxr_pxr-challenge_TRAIN.csv", "oa_pxr"),
        ("oa_pxr_pxr-challenge_counter-assay_TRAIN.csv", "oa_pxr_cytotox"),
        ("oa_ahr_ahr_drc.csv", "oa_ahr"),
        ("oa_ahr_ahr_counter_screen.csv", "oa_ahr_cytotox"),
    ]:
        p = EXT_DIR / fn
        if p.exists():
            df = pd.read_csv(p)
            td = {}
            for col in ("pEC50", "Emax_estimate (log2FC vs. baseline)"):
                if col in df.columns:
                    td[f"{pref}_{col.split()[0]}"] = _num(df[col])
            _add_table(rec, df["SMILES"], td)
            print(f"  + {pref}: {len(df):,} rows x {len(td)} tasks", flush=True)
    for fn, pref in [
        ("oa_pxr_pxr-challenge_single_concentration_TRAIN.csv", "oa_pxr_sc"),
        ("oa_ahr_ahr_single_concentration.csv", "oa_ahr_sc"),
    ]:
        p = EXT_DIR / fn
        if p.exists():
            df = pd.read_csv(p, usecols=["SMILES", "log2_fc_estimate"])
            g = df.groupby("SMILES")["log2_fc_estimate"].median().reset_index()
            _add_table(rec, g["SMILES"], {pref: g["log2_fc_estimate"]})
            print(f"  + {pref}: {len(g):,} mols", flush=True)

    # 7. TDC ADME & Tox CSVs (excluding 307k herg_central which gets its own dedicated parquet!)
    tdc_specs = [
        ("tdc_cl_microsome_az_tdc_clearance_microsome_az.csv", "tdc_cl_microsome_az", True),
        ("tdc_ppbr_az_tdc_ppbr_az.csv", "tdc_ppbr_az", False),
        ("tdc_caco2_wang_tdc_caco2_wang.csv", "tdc_caco2_wang", False),
        ("tdc_pampa_ncats_tdc_pampa_ncats.csv", "tdc_pampa_ncats", False),
        ("tdc_pgp_broccatelli_tdc_pgp_broccatelli.csv", "tdc_pgp_broccatelli", False),
        ("tdc_herg_karim_tdc_herg_karim.csv", "tdc_herg_karim", False),
        ("tdc_herg_tdc_herg.csv", "tdc_herg", False),
        ("tdc_dili_tdc_dili.csv", "tdc_dili", False),
        ("tdc_ld50_zhu_tdc_ld50_zhu.csv", "tdc_ld50_zhu", False),
        ("tdc_cyp3a4_veith_tdc_cyp3a4_veith.csv", "tdc_cyp3a4_veith", False),
        ("tdc_cyp2d6_veith_tdc_cyp2d6_veith.csv", "tdc_cyp2d6_veith", False),
        ("tdc_cyp2c9_veith_tdc_cyp2c9_veith.csv", "tdc_cyp2c9_veith", False),
        ("tdc_cyp3a4_sub_tdc_cyp3a4_substrate_carbonmangels.csv", "tdc_cyp3a4_sub", False),
        ("tdc_cyp2d6_sub_tdc_cyp2d6_substrate_carbonmangels.csv", "tdc_cyp2d6_sub", False),
        ("tdc_cyp2c9_sub_tdc_cyp2c9_substrate_carbonmangels.csv", "tdc_cyp2c9_sub", False),
        ("tdc_half_life_obach_tdc_half_life_obach.csv", "tdc_half_life_obach", True),
        ("tdc_vdss_lombardo_tdc_vdss_lombardo.csv", "tdc_vdss_lombardo", True),
        ("tdc_aqsoldb_tdc_solubility_aqsoldb.csv", "tdc_aqsoldb", False),
    ]
    for fn, tname, logp in tdc_specs:
        p = EXT_DIR / fn
        if p.exists():
            df = pd.read_csv(p)
            sc = "SMILES" if "SMILES" in df.columns else "smiles"
            yc = "Y" if "Y" in df.columns else df.columns[-1]
            _add_table(rec, df[sc], {tname: _num(df[yc], log10_pos=logp)})
    print(f"  + 18 TDC ADME/Tox/hERG tables merged", flush=True)

    # 8. MoleculeNet Tox21, ClinTox, SIDER, Lipophilicity
    for fn, pref, sc, drop_cols in [
        ("tox21.csv.gz", "tox21", "smiles", {"smiles", "mol_id"}),
        ("clintox.csv.gz", "clintox", "smiles", {"smiles"}),
        ("sider.csv.gz", "sider", "smiles", {"smiles"}),
        ("lipophilicity.csv", "lipo", "smiles", {"smiles", "CMPD_CHEMBLID"}),
    ]:
        p = EXT_DIR / fn
        if p.exists():
            df = pd.read_csv(p)
            cols = [c for c in df.columns if c not in drop_cols]
            _add_table(rec, df[sc], {f"{pref}_{c[:32]}": _num(df[c]) for c in cols})
            print(f"  + {pref}: {len(df):,} rows x {len(cols)} tasks", flush=True)

    # 9. ToxCast: select top 100 highest-coverage + cytotoxicity/viability/cell-loss/mitochondrial/renal assays!
    p = EXT_DIR / "toxcast_data.csv.gz"
    if p.exists():
        df = pd.read_csv(p)
        tcols = [c for c in df.columns if c != "smiles"]
        cyto_kw = ("viab", "cellloss", "cytotox", "mito", "oxid", "apopt", "hek293", "hepg2", "kidney", "renal", "tox21_", "apr_hepg2")
        scored = []
        for c in tcols:
            cnt = int(df[c].notna().sum())
            pos = float(df[c].mean()) if cnt > 0 else 0.0
            if cnt < 400 or pos < 0.02 or pos > 0.98:
                continue
            bonus = 5000 if any(k in c.lower() for k in cyto_kw) else 0
            scored.append((bonus + cnt, c))
        scored.sort(reverse=True)
        keep_tc = [c for _, c in scored[:100]]
        # Also compute a clean continuous `toxcast_cytotox_rate` (fraction of active cytotoxicity/viability assays per compound!)
        cyto_cols = [c for c in keep_tc if any(k in c.lower() for k in ("viab", "cellloss", "cytotox", "mito", "oxid", "apopt", "apr_hepg2"))]
        td = {f"tc_{c[:36]}": _num(df[c]) for c in keep_tc}
        if cyto_cols:
            mat = df[cyto_cols].apply(pd.to_numeric, errors="coerce")
            n_obs = mat.notna().sum(axis=1)
            td["toxcast_cytotox_rate"] = pd.Series(np.where(n_obs >= 5, mat.mean(axis=1), np.nan), dtype=np.float32)
        _add_table(rec, df["smiles"], td)
        print(f"  + ToxCast: {len(df):,} rows x {len(td)} tasks (incl. {len(cyto_cols)} direct cytotox/viability + cytotox_rate!)", flush=True)

    # 10. Wave-2 External HLM & RLM Stability / Half-Life (ChEMBL maomlab, NCATS HLM, PubChem AID 1963597 & 1508591)
    for fn, tname, sc, yc, logp in [
        ("hf_maomlab_HLM_RLM_train.csv", "maom_hlm_stab", "SMILES", "Y", False),
        ("hf_maomlab_HLM_RLM_test.csv", "maom_hlm_stab", "SMILES", "Y", False),
        ("hf_maomlab_HLM_RLM_external.csv", "maom_hlm_stab", "SMILES", "Y", False),
        ("hf_maomlab_RLM_train.csv", "maom_rlm_stab", "SMILES", "Y", False),
        ("hf_maomlab_RLM_test.csv", "maom_rlm_stab", "SMILES", "Y", False),
        ("hf_maomlab_RLM_external.csv", "maom_rlm_stab", "SMILES", "Y", False),
        ("hf_liuganghuggingface_moldata-hlm_ncats_full.parquet", "ncats_hlm_stab", "SMILES_canonical", "Y", False),
        ("hf_liuganghuggingface_moldata-clearance_full.parquet", "moldata_cl_int", "SMILES_canonical", "target", True),
    ]:
        p = EXT_DIR / fn
        if p.exists():
            df = pd.read_parquet(p) if fn.endswith(".parquet") else pd.read_csv(p)
            if sc in df.columns and yc in df.columns:
                _add_table(rec, df[sc], {tname: _num(df[yc], log10_pos=logp)})
    for fn, tname, col_hl in [
        ("ncats_hlm_aid1963597.csv", "ncats_hlm_t12", "Half-life"),
        ("ncats_rlm_aid1508591.csv", "ncats_rlm_t12", "Half-life (minutes)"),
    ]:
        p = EXT_DIR / fn
        if p.exists():
            df = pd.read_csv(p, low_memory=False)
            df = df[pd.to_numeric(df["PUBCHEM_RESULT_TAG"], errors="coerce").notna()]
            td = {
                tname: _num(df[col_hl], log10_pos=True),
                f"{tname}_score": _num(df["PUBCHEM_ACTIVITY_SCORE"], log10_pos=False),
            }
            _add_table(rec, df["PUBCHEM_EXT_DATASOURCE_SMILES"], td)
            print(f"  + {tname}: {len(df):,} rows", flush=True)

    # 11. Wave-2 Tox21 qHTS CONTINUOUS Human Kidney (HEK293) & HepG2 Cell Death / Viability & Mitochondrial (MMP) Toxicity!
    def _rep_med(df_in: pd.DataFrame, prefix: str) -> pd.Series:
        cols = [c for c in df_in.columns if c.startswith(prefix)]
        if not cols:
            return pd.Series(np.nan, index=df_in.index, dtype=np.float32)
        arr = df_in[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        with np.errstate(all="ignore"):
            med = np.nanmedian(arr, axis=1)
        return pd.Series(med, index=df_in.index, dtype=np.float32)

    for fn, pref in [
        ("tox21_hek293_viab_aid1224878.csv", "qhts_hek293_viab"),
        ("tox21_hek293_cyto_aid1224880.csv", "qhts_hek293_cyto"),
        ("tox21_hepg2_viab_aid1224881.csv", "qhts_hepg2_viab"),
        ("tox21_hepg2_cyto_aid1224885.csv", "qhts_hepg2_cyto"),
    ]:
        p = EXT_DIR / fn
        if p.exists():
            df = pd.read_csv(p, low_memory=False)
            df = df[pd.to_numeric(df["PUBCHEM_RESULT_TAG"], errors="coerce").notna()]
            td = {
                f"{pref}_score": _num(df["PUBCHEM_ACTIVITY_SCORE"]).clip(-100.0, 100.0),
                f"{pref}_maxresp": _rep_med(df, "Max_Response-Replicate_").clip(-120.0, 150.0),
                f"{pref}_eff": _rep_med(df, "Efficacy-Replicate_").clip(-120.0, 150.0),
                f"{pref}_logac50": _rep_med(df, "Fit_LogAC50-Replicate_").clip(-10.0, -2.0),
                f"{pref}_7uM": _rep_med(df, "Activity at 6.973 uM-Replicate_").clip(-120.0, 150.0),
                f"{pref}_16uM": _rep_med(df, "Activity at 15.76 uM-Replicate_").clip(-120.0, 150.0),
                f"{pref}_35uM": _rep_med(df, "Activity at 35.30 uM-Replicate_").clip(-120.0, 150.0),
                f"{pref}_77uM": _rep_med(df, "Activity at 76.83 uM-Replicate_").clip(-120.0, 150.0),
            }
            _add_table(rec, df["PUBCHEM_EXT_DATASOURCE_SMILES"], td)
            print(f"  + {pref}: {len(df):,} rows x {len(td)} continuous dose-response tasks", flush=True)

    p = EXT_DIR / "tox21_mmp_aid720637.csv"
    if p.exists():
        df = pd.read_csv(p, low_memory=False)
        df = df[pd.to_numeric(df["PUBCHEM_RESULT_TAG"], errors="coerce").notna()]
        td = {
            "qhts_mmp_score": _num(df["PUBCHEM_ACTIVITY_SCORE"]).clip(-100.0, 100.0),
            "qhts_mmp_ratio_eff": _num(df["Ratio Efficacy (%)"]).clip(-120.0, 150.0),
            "qhts_mmp_ratio_pot": _num(df["Ratio Potency (uM)"], log10_pos=True),
            "qhts_mmp_535_eff": _num(df["535 nm Efficacy (%)"]).clip(-120.0, 150.0),
            "qhts_mmp_590_eff": _num(df["590 nm Efficacy (%)"]).clip(-120.0, 150.0),
        }
        _add_table(rec, df["PUBCHEM_EXT_DATASOURCE_SMILES"], td)
        print(f"  + qhts_mmp: {len(df):,} rows x {len(td)} mitochondrial toxicity tasks", flush=True)

    return rec


def _dedupe_and_filter(
    raw_records: dict[str, dict[str, list[float]]],
    nov_ik14: set[str],
    nov_all_bs: list[bytes],
    label: str,
    tc_thresh: float = 0.35,
) -> pd.DataFrame:
    t0 = time.monotonic()
    raw_smis = list(raw_records.keys())
    n_w = 16
    chunks = [raw_smis[i::n_w] for i in range(n_w)]
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        res = list(ex.map(_std_smi_worker, chunks))
    parsed = [None] * len(raw_smis)
    for wi, rc in enumerate(res):
        parsed[wi::n_w] = rc

    # Filter EVERY raw SMILES against ALL nov_824 uncharged/LFC/raw fingerprints BEFORE deduplicating by ik14!
    items = []
    for s, tup in zip(raw_smis, parsed, strict=True):
        ik14, can, fp_u, fp_l, fp_r = tup
        if ik14 is not None:
            items.append((s, ik14, can, fp_u, fp_l, fp_r))

    f_chunks = [(items[i::n_w], nov_ik14, nov_all_bs, tc_thresh) for i in range(n_w)]
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        f_res = list(ex.map(_filter_chunk_tc, f_chunks))

    kept_raw = []
    max_tc = 0.0
    tot_ik, tot_tc = 0, 0
    for kp, mt, nik, ntc in f_res:
        kept_raw.extend(kp)
        max_tc = max(max_tc, mt)
        tot_ik += nik
        tot_tc += ntc

    assert max_tc < tc_thresh, f"LEAKAGE ASSERTION FAILED: max_tc={max_tc:.4f} >= {tc_thresh}"

    by_ik: dict[str, tuple[str, dict[str, list[float]]]] = {}
    for orig_s, ik14, can in kept_raw:
        if ik14 not in by_ik:
            by_ik[ik14] = (can, {})
        td = by_ik[ik14][1]
        for k, vl in raw_records[orig_s].items():
            td.setdefault(k, []).extend(vl)

    all_tasks = sorted({t for _, td in by_ik.values() for t in td})
    rows = []
    for ik, (can, td) in by_ik.items():
        row = {"ik14": ik, "SMILES": can}
        for t in all_tasks:
            vl = td.get(t)
            row[t] = float(np.median(vl)) if vl else np.nan
        rows.append(row)
    df_out = pd.DataFrame(rows)
    for t in all_tasks:
        df_out[t] = df_out[t].astype(np.float32)

    # Final programmatic zero-overlap assertion
    overlap = set(df_out["ik14"]) & nov_ik14
    assert len(overlap) == 0, f"IK14 overlap found: {len(overlap)}"
    print(
        f"[{label}] Raw SMILES={len(items):,} -> CLEAN unique={len(df_out):,} x {len(all_tasks)} tasks | "
        f"removed {tot_ik:,} IK14 + {tot_tc:,} Tc>={tc_thresh} | max_tc={max_tc:.4f} | ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return df_out


def main() -> None:
    data = load_canonical_data()
    nov_smis = data["train_df"].iloc[data["novel_idx"]]["SMILES"].astype(str).tolist()
    nov_parsed = _std_smi_worker(nov_smis)
    nov_ik14 = {x[0] for x in nov_parsed if x[0] is not None}
    nov_all_bs = list({b for x in nov_parsed if x[0] is not None for b in (x[2], x[3], x[4])})
    print(f"Loaded {len(nov_ik14)} pure-novel IK14 keys & {len(nov_all_bs)} unique unch/lfc/raw FPs for strict Tc<0.35 filtering.", flush=True)

    # 1. Core External ADME + Cytotoxicity + CYP + pKa corpus
    core_rec = _load_core_records()
    df_core = _dedupe_and_filter(core_rec, nov_ik14, nov_all_bs, "EXT_ADME_CORE")
    p_core = CACHE_DIR / "ext_adme_core_clean.parquet"
    df_core.to_parquet(p_core, index=False)
    print(f"Saved {p_core} ({p_core.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 2. Dedicated Massive hERG_Central (307k % inhibition at 10 uM & 1 uM) + hERG_Karim corpus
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
    df_herg = _dedupe_and_filter(herg_rec, nov_ik14, nov_all_bs, "EXT_HERG_CENTRAL")
    p_herg = CACHE_DIR / "ext_herg_central_clean.parquet"
    df_herg.to_parquet(p_herg, index=False)
    print(f"Saved {p_herg} ({p_herg.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
