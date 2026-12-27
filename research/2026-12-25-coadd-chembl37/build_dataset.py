"""Build leak-free CO-ADD + ChEMBL-37 external ADMET & toxicity dataset (`cf85` vs `pharebio_train.csv`).

Queries `data/external/chembl/chembl_37.db` across five assay groups:
  1. CO-ADD screens (`src_id = 40` + CO-ADD method HEK293/RBC toxicity assays)
  2. Human kidney and general cell toxicity (strictly excluding protein-binding & antiviral cytoprotection)
  3. Liver microsome & hepatocyte stability (human, rat, and mouse: CLint, CL, T1/2, % remaining, CYP IC50)
  4. Cell permeability (MDCK-MDR1, MDCK, Caco-2, LLC-PK1, PAMPA) & plasma protein binding (Human, Rat, Mouse log10 fu)
  5. hERG (KCNH2) channel inhibition (pIC50, pKi, % inhibition at 1 uM / 10 uM / 30 uM)

Anti-leakage rules (ZERO test set inspection):
  - Strips salts (`LargestFragmentChooser`), neutralizes charges (`Uncharger`), computes `ik14` and 2048-bit ECFP4.
  - Drops any molecule with matching `ik14` (standardized or raw) OR `max(unch, lfc, raw) Tanimoto >= 0.85`
    against ANY molecule in `data/raw/pharebio_train.csv`.
  - Never opens or inspects `pharebio_test.csv`.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

from src.config import DATA_DIR, RAW_DATA_DIR, SMILES_COL

RDLogger.DisableLog("rdApp.*")

EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache"
DB_PATH = DATA_DIR / "external" / "chembl" / "chembl_37.db"
OUT_PARQUET = CACHE_DIR / "chembl37_coadd_cf85.parquet"

_TR_IK14: set[str] | None = None
_TR_FPS: list | None = None

CYTO_EXCLUDE_KW = (
    "antiviral", "sars-cov", "virus", "viral", "infected", "cytopathic",
    "protection against", "neuroprotect", "cytoprotect", "hepatoprotect",
    "induced cytotox", "induced toxicity", "induced cell death", "induced apoptosis",
    "leishmania", "trypanosoma", "plasmodium", "schistosoma", "toxoplasma",
    "streptococcus", "mycobacterium", "candida", "staphylococcus", "escherichia",
    "klebsiella", "pseudomonas", "acinetobacter", "cryptococcus", "aspergillus",
)

MAXINHIB_RE = re.compile(r"Maxinhib\s*(-?\d+(?:\.\d+)?)\s*Pct", re.IGNORECASE)
CONC_10UM_RE = re.compile(r"(?:^|[\s@(,;])10(?:\.0)?\s*(?:uM|microM|µM|umol/L)\b", re.IGNORECASE)
CONC_1UM_RE = re.compile(r"(?:^|[\s@(,;])1(?:\.0)?\s*(?:uM|microM|µM|umol/L)\b", re.IGNORECASE)
CONC_30UM_RE = re.compile(r"(?:^|[\s@(,;])(?:25|30)(?:\.0)?\s*(?:uM|microM|µM|umol/L)\b", re.IGNORECASE)


def _train_views(smi: str):
    m = Chem.MolFromSmiles(str(smi))
    if m is None or m.GetNumAtoms() == 0:
        return None
    lfc = rdMolStandardize.LargestFragmentChooser().choose(m)
    unch = rdMolStandardize.Uncharger().uncharge(lfc)
    ik_std = Chem.MolToInchiKey(unch)[:14]
    ik_raw = Chem.MolToInchiKey(m)[:14]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return ik_std, ik_raw, gen.GetFingerprint(unch), gen.GetFingerprint(lfc), gen.GetFingerprint(m)


def _init_worker(tr_ik14: set[str], tr_fps_bits: list[str]) -> None:
    global _TR_IK14, _TR_FPS
    RDLogger.DisableLog("rdApp.*")
    _TR_IK14 = tr_ik14
    _TR_FPS = [DataStructs.CreateFromBitString(b) for b in tr_fps_bits]


def _clean_and_filter_chunk(items: list[tuple[int, str]]) -> list[tuple[int, str, str | None, str | None, float, float]]:
    """Return (molregno, status, ik14, clean_smiles, mw, max_tc)."""
    lfc_chooser = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for mreg, smi in items:
        try:
            m = Chem.MolFromSmiles(smi)
            if m is None or m.GetNumHeavyAtoms() < 3 or m.GetNumHeavyAtoms() > 130:
                out.append((mreg, "bad", None, None, 0.0, 1.0))
                continue
            lfc = lfc_chooser.choose(m)
            unch = uncharger.uncharge(lfc)
            if unch.GetNumHeavyAtoms() < 3 or not any(a.GetAtomicNum() == 6 for a in unch.GetAtoms()):
                out.append((mreg, "bad", None, None, 0.0, 1.0))
                continue
            ik_std = Chem.MolToInchiKey(unch)[:14]
            if ik_std in _TR_IK14 or Chem.MolToInchiKey(m)[:14] in _TR_IK14:
                out.append((mreg, "ik14", ik_std, None, 0.0, 1.0))
                continue
            f_unch = gen.GetFingerprint(unch)
            tc1 = max(DataStructs.BulkTanimotoSimilarity(f_unch, _TR_FPS))
            if tc1 >= 0.85:
                out.append((mreg, "tc85", ik_std, None, 0.0, float(tc1)))
                continue
            f_lfc = gen.GetFingerprint(lfc)
            tc2 = max(DataStructs.BulkTanimotoSimilarity(f_lfc, _TR_FPS))
            if tc2 >= 0.85:
                out.append((mreg, "tc85", ik_std, None, 0.0, float(tc2)))
                continue
            f_raw = gen.GetFingerprint(m)
            tc3 = max(DataStructs.BulkTanimotoSimilarity(f_raw, _TR_FPS))
            max_tc = float(max(tc1, tc2, tc3))
            if max_tc >= 0.85:
                out.append((mreg, "tc85", ik_std, None, 0.0, max_tc))
                continue
            clean_smi = Chem.MolToSmiles(unch, canonical=True)
            mw = float(Descriptors.MolWt(unch))
            out.append((mreg, "ok", ik_std, clean_smi, mw, max_tc))
        except Exception:
            out.append((mreg, "bad", None, None, 0.0, 1.0))
    return out


def _to_pconc(val: float | None, units: str | None, rel: str | None, mw: float, cens_shift: float = 0.20) -> float | None:
    """Convert nM / uM / ug.mL-1 concentration (IC50/CC50/MIC/HC10) to -log10(M)."""
    if val is None or not np.isfinite(val) or val <= 0:
        return None
    u = (units or "").strip()
    if u == "nM":
        molar = val * 1e-9
    elif u in ("uM", "umol.L-1", "umol/L", "microM"):
        molar = val * 1e-6
    elif u in ("mM",):
        molar = val * 1e-3
    elif u in ("M",):
        molar = val
    elif u in ("ug.mL-1", "ug ml-1", "ug/mL", "ug/ml", "mg.L-1", "mg/L") and mw > 20.0:
        # ug/mL == mg/L; molar = (mg/L * 1e-3 g/L) / (MW g/mol) = val * 1e-3 / MW
        molar = (val * 1e-3) / mw
    else:
        return None
    if molar <= 1e-13 or molar >= 10.0:
        return None
    p = float(-np.log10(molar))
    r = (rel or "=").strip()
    if r in (">", ">="):
        p -= cens_shift
    elif r in ("<", "<="):
        p += cens_shift
    return float(np.clip(p, 2.0, 11.0))


def _species_tag(org: str | None, desc_l: str) -> str:
    ol = (org or "").lower()
    if "homo" in ol or "human" in desc_l or " hlm" in desc_l or desc_l.startswith("hlm") or "hsa" in desc_l:
        return "human"
    if "rattus" in ol or " rat " in f" {desc_l} " or "rat," in desc_l or " rlm" in desc_l or desc_l.startswith("rlm"):
        return "rat"
    if "mus " in ol or "mouse" in desc_l or "murine" in desc_l or " mlm" in desc_l or desc_l.startswith("mlm"):
        return "mouse"
    return "other"


def main() -> None:
    t0 = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert DB_PATH.exists(), f"Missing {DB_PATH}"

    # 1. Load ONLY pharebio_train.csv for cf85 anti-leakage (NEVER touch pharebio_test.csv!)
    tr_df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    tr_ik14: set[str] = set()
    tr_fps_bits: list[str] = []
    for s in tr_df[SMILES_COL].astype(str):
        v = _train_views(s)
        if v is not None:
            ik_std, ik_raw, f1, f2, f3 = v
            tr_ik14.add(ik_std)
            tr_ik14.add(ik_raw)
            # Store standardized parent ECFP4 bitstrings (and raw if different)
            b1 = f1.ToBitString()
            tr_fps_bits.append(b1)
            b3 = f3.ToBitString()
            if b3 != b1:
                tr_fps_bits.append(b3)
    print(f"[anti-leakage] Loaded {len(tr_df):,} train rows -> {len(tr_ik14):,} IK14s, {len(tr_fps_bits):,} ECFP4 bitvectors (ZERO test access)", flush=True)

    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)

    # 2. Query candidate activities across the 5 assay groups
    print("[sqlite] Querying 5 assay groups from chembl_37.db...", flush=True)
    tq = time.monotonic()

    # Group 1: CO-ADD (src_id = 40 or CO-ADD description)
    q1 = """
    SELECT 'G1_COADD' as grp, a.assay_id, a.chembl_id, a.assay_type, a.assay_organism, a.assay_cell_type,
           COALESCE(cd.cell_name, ''), COALESCE(td.target_type, ''), a.description,
           act.molregno, act.standard_type, act.standard_relation, act.standard_value,
           act.standard_units, act.units, act.pchembl_value, COALESCE(act.activity_comment, '')
    FROM assays a
    JOIN activities act ON act.assay_id = a.assay_id
    LEFT JOIN cell_dictionary cd ON cd.cell_id = a.cell_id
    LEFT JOIN target_dictionary td ON td.tid = a.tid
    WHERE (a.src_id = 40 OR a.description LIKE '%CO-ADD%')
      AND act.data_validity_comment IS NULL
      AND act.molregno IS NOT NULL
    """

    # Group 2: Human kidney & general mammalian cell cytotoxicity / hemolysis
    q2 = """
    SELECT 'G2_CYTO' as grp, a.assay_id, a.chembl_id, a.assay_type, a.assay_organism, a.assay_cell_type,
           COALESCE(cd.cell_name, ''), COALESCE(td.target_type, ''), a.description,
           act.molregno, act.standard_type, act.standard_relation, act.standard_value,
           act.standard_units, act.units, act.pchembl_value, ''
    FROM assays a
    JOIN activities act ON act.assay_id = a.assay_id
    LEFT JOIN cell_dictionary cd ON cd.cell_id = a.cell_id
    LEFT JOIN target_dictionary td ON td.tid = a.tid
    WHERE a.src_id != 40
      AND a.assay_type IN ('T', 'A', 'F')
      AND COALESCE(td.target_type, '') NOT IN (
          'SINGLE PROTEIN', 'PROTEIN COMPLEX', 'PROTEIN FAMILY', 'CHIMERIC PROTEIN',
          'SELECTIVITY GROUP', 'PROTEIN-PROTEIN INTERACTION', 'NUCLEIC-ACID'
      )
      AND act.standard_value IS NOT NULL
      AND act.data_validity_comment IS NULL
      AND act.molregno IS NOT NULL
      AND act.standard_type IN (
          'CC50', 'TC50', 'LC50', 'IC50', 'GI50', 'EC50', 'HC10', 'HC50',
          'Inhibition', 'INHIBITION', 'Cytotoxicity', 'Viability', 'Cell viability', 'Activity'
      )
      AND (
          a.assay_type = 'T'
          OR act.standard_type IN ('CC50', 'TC50', 'HC10', 'HC50', 'Cytotoxicity')
          OR LOWER(a.description) LIKE '%cytotox%'
          OR LOWER(a.description) LIKE '%cell viability%'
          OR LOWER(a.description) LIKE '%cell death%'
          OR LOWER(a.description) LIKE '%hemolysis%'
          OR LOWER(a.description) LIKE '%haemolysis%'
          OR LOWER(a.description) LIKE '%nephrotox%'
          OR LOWER(a.description) LIKE '%rptec%'
          OR LOWER(a.description) LIKE '%proximal tubul%'
      )
    """

    # Group 3: Liver microsome & hepatocyte stability (human, rat, mouse)
    q3 = """
    SELECT 'G3_LM' as grp, a.assay_id, a.chembl_id, a.assay_type, a.assay_organism, a.assay_cell_type,
           COALESCE(cd.cell_name, ''), COALESCE(td.target_type, ''), a.description,
           act.molregno, act.standard_type, act.standard_relation, act.standard_value,
           act.standard_units, act.units, act.pchembl_value, ''
    FROM assays a
    JOIN activities act ON act.assay_id = a.assay_id
    LEFT JOIN cell_dictionary cd ON cd.cell_id = a.cell_id
    LEFT JOIN target_dictionary td ON td.tid = a.tid
    WHERE act.standard_value IS NOT NULL
      AND act.data_validity_comment IS NULL
      AND act.molregno IS NOT NULL
      AND act.standard_type IN (
          'CL', 'CLint', 'CLH', 'Intrinsic clearance', 'T1/2', 'Half-life',
          'Stability', 'Remaining', 'Drug metabolism', 'ERH', 'IC50', 'Ki'
      )
      AND (
          LOWER(a.description) LIKE '%microsom%'
          OR a.description LIKE '%HLM%'
          OR a.description LIKE '%RLM%'
          OR a.description LIKE '%MLM%'
          OR LOWER(a.description) LIKE '%hepatocyt%'
      )
    """

    # Group 4: Cell permeability (MDCK, Caco-2, LLC-PK1, PAMPA) & Plasma protein binding (PPB / Fu)
    q4 = """
    SELECT 'G4_PERM_PPB' as grp, a.assay_id, a.chembl_id, a.assay_type, a.assay_organism, a.assay_cell_type,
           COALESCE(cd.cell_name, ''), COALESCE(td.target_type, ''), a.description,
           act.molregno, act.standard_type, act.standard_relation, act.standard_value,
           act.standard_units, act.units, act.pchembl_value, ''
    FROM assays a
    JOIN activities act ON act.assay_id = a.assay_id
    LEFT JOIN cell_dictionary cd ON cd.cell_id = a.cell_id
    LEFT JOIN target_dictionary td ON td.tid = a.tid
    WHERE act.standard_value IS NOT NULL
      AND act.data_validity_comment IS NULL
      AND act.molregno IS NOT NULL
      AND (
          (
              act.standard_type IN ('Papp', 'permeability', 'Permeability', 'Peff', 'Pc', 'Ratio', 'Efflux ratio', 'ER')
              AND (
                  UPPER(a.description) LIKE '%MDCK%'
                  OR UPPER(a.description) LIKE '%CACO%'
                  OR UPPER(a.description) LIKE '%PAMPA%'
                  OR UPPER(a.description) LIKE '%LLC-PK%'
                  OR LOWER(a.description) LIKE '%permeab%'
              )
          )
          OR act.standard_type IN ('PPB', 'Fu', 'fu', 'Fraction unbound', 'Unbound', 'Protein binding', 'Plasma protein binding')
      )
    """

    # Group 5: hERG (KCNH2: tid 165 human, 101236 guinea pig, 105502 rabbit, 107964 dog)
    q5 = """
    SELECT 'G5_HERG' as grp, a.assay_id, a.chembl_id, a.assay_type, a.assay_organism, a.assay_cell_type,
           COALESCE(cd.cell_name, ''), COALESCE(td.target_type, ''), a.description,
           act.molregno, act.standard_type, act.standard_relation, act.standard_value,
           act.standard_units, act.units, act.pchembl_value, ''
    FROM assays a
    JOIN activities act ON act.assay_id = a.assay_id
    LEFT JOIN cell_dictionary cd ON cd.cell_id = a.cell_id
    LEFT JOIN target_dictionary td ON td.tid = a.tid
    WHERE a.tid IN (165, 101236, 105502, 107964)
      AND act.standard_value IS NOT NULL
      AND act.data_validity_comment IS NULL
      AND act.molregno IS NOT NULL
      AND act.standard_type IN ('IC50', 'Ki', 'AC50', 'EC50', 'Potency', 'pIC50', 'Inhibition', 'INHIBITION', 'Activity')
    """

    raw_rows = []
    for label, q in (("G1_COADD", q1), ("G2_CYTO", q2), ("G3_LM", q3), ("G4_PERM_PPB", q4), ("G5_HERG", q5)):
        t_sub = time.monotonic()
        rows_g = con.execute(q).fetchall()
        raw_rows.extend(rows_g)
        print(f"  {label:12s}: {len(rows_g):8,} activity rows ({time.monotonic() - t_sub:.1f}s)", flush=True)

    cand_molregnos = sorted({r[9] for r in raw_rows})
    print(f"[sqlite] Total raw rows={len(raw_rows):,} across {len(cand_molregnos):,} distinct molregnos ({time.monotonic() - tq:.1f}s)", flush=True)

    # Fetch canonical_smiles for all candidate molregnos (excluding polymers/inorganics)
    ts = time.monotonic()
    mol_smis: list[tuple[int, str]] = []
    for st in range(0, len(cand_molregnos), 25000):
        batch_ids = ",".join(str(x) for x in cand_molregnos[st : st + 25000])
        q_smi = f"""
        SELECT cs.molregno, cs.canonical_smiles
        FROM compound_structures cs
        JOIN molecule_dictionary md ON md.molregno = cs.molregno
        WHERE cs.molregno IN ({batch_ids})
          AND cs.canonical_smiles IS NOT NULL
          AND COALESCE(md.polymer_flag, 0) != 1
          AND COALESCE(md.inorganic_flag, 0) != 1
        """
        mol_smis.extend(con.execute(q_smi).fetchall())
    con.close()
    print(f"[sqlite] Fetched {len(mol_smis):,} organic SMILES ({time.monotonic() - ts:.1f}s)", flush=True)

    # 3. Parallel RDKit desalting, neutralization, and strict cf85 Tanimoto < 0.85 filtering vs train
    tf = time.monotonic()
    chunks = [mol_smis[i : i + 2048] for i in range(0, len(mol_smis), 2048)]
    with ProcessPoolExecutor(max_workers=16, initializer=_init_worker, initargs=(tr_ik14, tr_fps_bits)) as ex:
        filt_res = [x for sub in ex.map(_clean_and_filter_chunk, chunks) for x in sub]

    mreg_info: dict[int, tuple[str, str, float]] = {}
    ik14_to_smi: dict[str, str] = {}
    n_drop_ik, n_drop_tc, n_bad_smi = 0, 0, 0
    max_kept_tc = 0.0
    for mreg, status, ik14, clean_smi, mw, max_tc in filt_res:
        if status == "ok" and ik14 is not None and clean_smi is not None:
            mreg_info[mreg] = (ik14, clean_smi, mw)
            if ik14 not in ik14_to_smi:
                ik14_to_smi[ik14] = clean_smi
            if max_tc > max_kept_tc:
                max_kept_tc = max_tc
        elif status == "ik14":
            n_drop_ik += 1
        elif status == "tc85":
            n_drop_tc += 1
        else:
            n_bad_smi += 1

    print(
        f"[cf85] Kept {len(mreg_info):,}/{len(mol_smis):,} molregnos ({len(ik14_to_smi):,} unique clean ik14s) | "
        f"dropped IK14={n_drop_ik:,}, Tc>=0.85={n_drop_tc:,}, bad/large={n_bad_smi:,} | "
        f"max_kept_tc={max_kept_tc:.4f} ({time.monotonic() - tf:.1f}s)",
        flush=True,
    )
    assert max_kept_tc < 0.85, f"Anti-leakage violation: max_kept_tc={max_kept_tc}"

    # 4. Map activity rows into harmonized multi-task columns + top homogeneous single-assay HTS columns
    th = time.monotonic()
    bucket: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    single_assay_bucket: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for (
        grp, assay_id, assay_cid, assay_type, org, cell_type,
        cell_name, target_type, desc, mreg, stype, srel, sval, sunits, raw_units, pch, cmt,
    ) in raw_rows:
        info = mreg_info.get(mreg)
        if info is None:
            continue
        ik14, _, mw = info
        desc_s = desc or ""
        desc_l = desc_s.lower()
        st = (stype or "").strip()
        su = (sunits or "").strip()
        sr = (srel or "=").strip()
        val = float(sval) if sval is not None else None

        if grp == "G1_COADD":
            # Parse Maxinhib Pct from CO-ADD human kidney HEK293 & RBC haemolysis comments
            if cmt:
                m_inh = MAXINHIB_RE.search(cmt)
                if m_inh:
                    mi_val = float(np.clip(float(m_inh.group(1)), -25.0, 110.0))
                    if "hek" in desc_l or "293" in desc_l or assay_cid in ("CHEMBL4296191", "CHEMBL3832921"):
                        bucket["coadd_hek293_maxinhib_pct"][ik14].append(mi_val)
                    elif "erythrocyte" in (cell_type or "").lower() or "blood" in desc_l or "rbc" in desc_l or assay_cid == "CHEMBL4296784":
                        bucket["coadd_rbc_maxinhib_pct"][ik14].append(mi_val)

            if "hek" in desc_l or "293" in desc_l or assay_cid in ("CHEMBL4296191", "CHEMBL3832921", "CHEMBL4725154", "CHEMBL4725158"):
                if st in ("CC50", "IC50"):
                    pc = _to_pconc(val, su or raw_units, sr, mw)
                    if pc is not None:
                        bucket["coadd_hek293_pcc50"][ik14].append(pc)
                        bucket["coadd_hek293_toxic_bin"][ik14].append(1.0 if (sr == "=" and pc >= 4.5) else 0.0)
                elif st in ("Inhibition", "INHIBITION", "Activity") and su == "%" and val is not None:
                    bucket["coadd_hek293_maxinhib_pct"][ik14].append(float(np.clip(val, -25.0, 110.0)))
                continue

            if "erythrocyte" in (cell_type or "").lower() or "haemolysis" in desc_l or "hemolytic" in desc_l or assay_cid == "CHEMBL4296784":
                if st in ("HC10", "HC50", "CC50"):
                    pc = _to_pconc(val, su or raw_units, sr, mw)
                    if pc is not None:
                        bucket["coadd_rbc_phc10"][ik14].append(pc)
                elif st in ("Inhibition", "INHIBITION", "Activity", "Hemolysis") and su == "%" and val is not None:
                    bucket["coadd_rbc_maxinhib_pct"][ik14].append(float(np.clip(val, -25.0, 110.0)))
                continue

            # Pathogen screens
            org_l = (org or "").lower()
            strain = None
            if "pao397" in desc_l or "gn_211" in desc_l:
                strain = "pa_efflux_ko"
            elif "pseudomonas" in org_l:
                strain = "pa_wt"
            elif "acinetobacter" in org_l:
                strain = "ab"
            elif "klebsiella" in org_l:
                strain = "kp"
            elif "escherichia" in org_l:
                strain = "ec"
            elif "staphylococcus" in org_l:
                strain = "sa"
            elif "candida" in org_l:
                strain = "ca"
            elif "cryptococcus" in org_l:
                strain = "cn"

            if strain is not None and val is not None:
                if st in ("Inhibition", "INHIBITION") and su == "%":
                    v_c = float(np.clip(val, -30.0, 115.0))
                    bucket[f"coadd_inh_{strain}"][ik14].append(v_c)
                    single_assay_bucket[f"cb37_{assay_cid}_inh"][ik14].append(v_c)
                elif st == "MIC":
                    pm = _to_pconc(val, su or raw_units, sr, mw)
                    if pm is not None:
                        bucket[f"coadd_pmic_{strain}"][ik14].append(pm)

        elif grp == "G2_CYTO":
            if val is None or any(kw in desc_l for kw in CYTO_EXCLUDE_KW):
                continue
            cn_l = f"{cell_name} {cell_type or ''}".lower()
            # Reject generic non-toxicity functional screens unless cell is renal/normal/hepatic or assay_type == 'T' or CC50/TC50/HC
            is_human = "homo" in (org or "").lower() or "human" in desc_l
            is_hek = any(k in cn_l or k in desc_l for k in ("hek293", "hek-293", "293t", "hek 293"))
            is_renal_human = any(k in cn_l or k in desc_l for k in ("rptec", "proximal tubul", "hk-2", "hk2", "hrce", "achn", "786-0", "786-o", "caki", "a498", "a-498", "uo-31", "sn12c", "tk-10", "rxf 393"))
            is_renal_mamm = any(k in cn_l or k in desc_l for k in ("vero", "mdck", "llc-pk", "bhk-21", "bhk21", "cos-7", "nrk"))
            is_hepg2 = "hepg2" in cn_l or "hep g2" in desc_l or "hepg2" in desc_l
            is_huh7 = "huh-7" in cn_l or "huh7" in cn_l or "huh7" in desc_l or "huh-7" in desc_l
            is_rbc = any(k in cn_l or k in desc_l for k in ("erythrocyte", "red blood cell", " rbc", "hemolysis", "haemolysis", "hemolytic"))
            is_norm_hum = any(k in cn_l or k in desc_l for k in ("mrc-5", "mrc5", "wi-38", "wi38", " bj ", "huvec", "hff", "nhdf", "pbmc", "h9c2", "fibroblast"))

            if st in ("CC50", "TC50", "LC50", "IC50", "GI50", "EC50", "HC10", "HC50"):
                pc = _to_pconc(val, su or raw_units, sr, mw) if pch is None else float(pch)
                if pc is None:
                    continue
                if is_hek:
                    bucket["cb37_hek293_cyto_pcc50"][ik14].append(pc)
                elif is_renal_human:
                    bucket["cb37_human_renal_cyto_pcc50"][ik14].append(pc)
                elif is_renal_mamm:
                    bucket["cb37_mamm_kidney_cyto_pcc50"][ik14].append(pc)
                elif is_hepg2:
                    bucket["cb37_hepg2_cyto_pcc50"][ik14].append(pc)
                elif is_huh7:
                    bucket["cb37_huh7_cyto_pcc50"][ik14].append(pc)
                elif is_rbc:
                    bucket["cb37_rbc_hemolysis_phc"][ik14].append(pc)
                elif is_norm_hum:
                    bucket["cb37_human_normal_cyto_pcc50"][ik14].append(pc)
                elif is_human:
                    bucket["cb37_human_general_cyto_pcc50"][ik14].append(pc)
                else:
                    bucket["cb37_mamm_general_cyto_pcc50"][ik14].append(pc)
                single_assay_bucket[f"cb37_{assay_cid}_pcyto"][ik14].append(pc)

            elif st in ("Inhibition", "INHIBITION", "Cytotoxicity", "Viability", "Cell viability", "Activity") and su == "%":
                if val < -150.0 or val > 200.0:
                    continue
                # Harmonize polarity so HIGHER = MORE CYTOTOXIC / CELL DEATH (matching RPTEC_Cytotoxicity)
                is_viab = st in ("Viability", "Cell viability") or (
                    st == "Activity"
                    and ("viability" in desc_l or "survival" in desc_l)
                    and not any(w in desc_l for w in ("inhibition", "reduction", "decrease", "loss"))
                )
                inh_pct = float(np.clip(100.0 - val if is_viab else val, -35.0, 110.0))
                if is_hek:
                    bucket["cb37_hek293_cyto_inh_pct"][ik14].append(inh_pct)
                elif is_renal_human:
                    bucket["cb37_human_renal_cyto_inh_pct"][ik14].append(inh_pct)
                elif is_renal_mamm:
                    bucket["cb37_mamm_kidney_cyto_inh_pct"][ik14].append(inh_pct)
                elif is_hepg2:
                    bucket["cb37_hepg2_cyto_inh_pct"][ik14].append(inh_pct)
                elif is_rbc:
                    bucket["cb37_rbc_hemolysis_pct"][ik14].append(inh_pct)
                elif is_norm_hum:
                    bucket["cb37_human_normal_cyto_inh_pct"][ik14].append(inh_pct)
                else:
                    bucket["cb37_mamm_general_cyto_inh_pct"][ik14].append(inh_pct)
                single_assay_bucket[f"cb37_{assay_cid}_cyto_pct"][ik14].append(inh_pct)

        elif grp == "G3_LM":
            if val is None:
                continue
            sp = _species_tag(org, desc_l)
            if sp not in ("human", "rat", "mouse"):
                continue
            is_hep = "hepatocyt" in desc_l and "microsom" not in desc_l
            sys_p = f"{sp[0]}hep" if is_hep else f"{sp[0]}lm"

            if st in ("CL", "CLint", "Intrinsic clearance", "Stability") and su in ("mL.min-1.g-1", "uL.min-1.mg-1", "microL/min/mg", "uL/min/mg"):
                if 0.05 <= val <= 50000.0:
                    lv = float(np.log10(val))
                    if sr == "=":
                        bucket[f"cb37_{sys_p}_clint_exact_log10"][ik14].append(lv)
                    adj = lv - 0.15 if sr in ("<", "<=") else (lv + 0.15 if sr in (">", ">=") else lv)
                    bucket[f"cb37_{sys_p}_clint_all_log10"][ik14].append(adj)
                    single_assay_bucket[f"cb37_{assay_cid}_clint"][ik14].append(adj)
            elif st in ("CL", "CLint") and su == "mL.min-1.kg-1":
                if 0.05 <= val <= 5000.0:
                    lv = float(np.log10(val))
                    adj = lv - 0.15 if sr in ("<", "<=") else (lv + 0.15 if sr in (">", ">=") else lv)
                    bucket[f"cb37_{sys_p}_cl_kg_log10"][ik14].append(adj)
                    single_assay_bucket[f"cb37_{assay_cid}_clkg"][ik14].append(adj)
            elif st == "CLH" and su in ("uL/min", "ml/min"):
                v_ul = val * 1000.0 if su == "ml/min" else val
                if 0.05 <= v_ul <= 1e6:
                    bucket[f"cb37_{sys_p}_clh_log10"][ik14].append(float(np.log10(v_ul)))
            elif st in ("T1/2", "Half-life") and su in ("hr", "min"):
                t_min = val * 60.0 if su == "hr" else val
                if 0.2 <= t_min <= 5000.0:
                    lt = float(np.log10(t_min))
                    adj = lt + 0.15 if sr in (">", ">=") else (lt - 0.15 if sr in ("<", "<=") else lt)
                    bucket[f"cb37_{sys_p}_t12_log10"][ik14].append(adj)
                    single_assay_bucket[f"cb37_{assay_cid}_t12"][ik14].append(adj)
            elif st in ("Stability", "Remaining") and su == "%":
                if -20.0 <= val <= 130.0:
                    vp = float(np.clip(val, 0.0, 105.0))
                    bucket[f"cb37_{sys_p}_rem_pct"][ik14].append(vp)
                    single_assay_bucket[f"cb37_{assay_cid}_rem"][ik14].append(vp)
            elif st == "Drug metabolism" and su == "%":
                if -20.0 <= val <= 130.0:
                    bucket[f"cb37_{sys_p}_metab_pct"][ik14].append(float(np.clip(val, 0.0, 105.0)))
            elif st == "ERH" and 0.0 <= val <= 1.2:
                bucket[f"cb37_{sys_p}_erh"][ik14].append(float(np.clip(val, 0.0, 1.0)))
            elif st in ("IC50", "Ki") and not is_hep:
                pc = _to_pconc(val, su or raw_units, sr, mw) if pch is None else float(pch)
                if pc is not None:
                    bucket[f"cb37_{sys_p}_cyp_pic50"][ik14].append(pc)

        elif grp == "G4_PERM_PPB":
            if val is None:
                continue
            if st in ("PPB", "Fu", "fu", "Fraction unbound", "Unbound", "Protein binding", "Plasma protein binding"):
                sp = _species_tag(org, desc_l)
                fu = None
                if st in ("Fu", "fu", "Fraction unbound", "Unbound"):
                    if su == "":
                        if 0.0 <= val <= 1.02:
                            fu = float(np.clip(val, 1e-4, 1.0))
                        elif 1.02 < val <= 100.0 and (raw_units or "") in ("", "%"):
                            fu = float(np.clip(val / 100.0, 1e-4, 1.0))
                    elif su == "%" and 0.0 <= val <= 100.0:
                        fu = float(np.clip(val / 100.0, 1e-4, 1.0))
                elif su == "%" and 0.0 <= val <= 100.0:
                    is_unb = "unbound" in desc_l and "bound" not in desc_l.replace("unbound", "")
                    fu = float(np.clip((val if is_unb else (100.0 - val)) / 100.0, 1e-4, 1.0))
                if fu is not None:
                    lfu = float(np.log10(fu))
                    bucket[f"cb37_ppb_{sp}_log10fu"][ik14].append(lfu)
                    single_assay_bucket[f"cb37_{assay_cid}_lfu"][ik14].append(lfu)
                continue

            # Permeability
            cn_u = f"{cell_name} {desc_s}".upper()
            if "MDCK" in cn_u:
                psys = "mdck_mdr1" if any(k in cn_u for k in ("MDR1", "MDR-1", "P-GP", "PGP", "ABCB1")) else "mdck"
            elif "CACO" in cn_u:
                psys = "caco2"
            elif "LLC-PK" in cn_u or "LLCPK" in cn_u:
                psys = "llcpk1"
            elif "PAMPA" in cn_u:
                psys = "pampa"
            else:
                psys = "other_perm"

            if st in ("Ratio", "Efflux ratio", "ER") or "efflux ratio" in desc_l:
                if 0.02 <= val <= 500.0 and su == "":
                    ler = float(np.log10(val))
                    bucket[f"cb37_{psys}_er_log10"][ik14].append(ler)
                    single_assay_bucket[f"cb37_{assay_cid}_er"][ik14].append(ler)
            else:
                papp = None
                if su in ("10^-6 cm/s", "10'-6 cm/s", "ucm/s", "10^-6cm/s", "10^-6 cm.s-1"):
                    papp = val
                elif su in ("nm/s", "nm s-1", "nm.s-1"):
                    papp = val * 0.1
                elif su in ("cm/s", "cm.s-1") and 0.0 < val < 1e-2:
                    papp = val * 1e6
                if papp is not None and 1e-3 <= papp <= 500.0:
                    lp = float(np.log10(papp))
                    adj = lp - 0.15 if sr in ("<", "<=") else (lp + 0.15 if sr in (">", ">=") else lp)
                    is_ba = any(k in desc_l for k in ("basolateral to apical", "basolateral-to-apical", "b to a", "b-a", "b->a", "b -> a", "bl to ap"))
                    if psys == "pampa":
                        bucket["cb37_pampa_papp_log10"][ik14].append(adj)
                    elif is_ba:
                        bucket[f"cb37_{psys}_papp_ba_log10"][ik14].append(adj)
                    else:
                        bucket[f"cb37_{psys}_papp_ab_log10"][ik14].append(adj)
                    single_assay_bucket[f"cb37_{assay_cid}_papp"][ik14].append(adj)

        elif grp == "G5_HERG":
            if val is None:
                continue
            if st in ("IC50", "Ki", "AC50", "EC50", "Potency", "pIC50"):
                if st == "pIC50" and 2.5 <= val <= 10.5:
                    pc = val - 0.25 if sr in ("<", "<=") else val
                else:
                    pc = _to_pconc(val, su or raw_units, sr, mw, cens_shift=0.25) if pch is None else float(pch)
                if pc is not None:
                    if st == "Ki":
                        bucket["cb37_herg_pki"][ik14].append(pc)
                    if sr == "=":
                        bucket["cb37_herg_pic50_exact"][ik14].append(pc)
                    bucket["cb37_herg_pic50_all"][ik14].append(pc)
                    if sr in ("=", "<", "<=") and pc >= 5.0:
                        bucket["cb37_herg_active_10uM_bin"][ik14].append(1.0)
                    elif sr in ("=", ">", ">=") and pc <= 4.85:
                        bucket["cb37_herg_active_10uM_bin"][ik14].append(0.0)
                    if sr in ("=", "<", "<=") and pc >= 6.0:
                        bucket["cb37_herg_active_1uM_bin"][ik14].append(1.0)
                    elif sr in ("=", ">", ">=") and pc <= 5.75:
                        bucket["cb37_herg_active_1uM_bin"][ik14].append(0.0)
                    single_assay_bucket[f"cb37_{assay_cid}_herg_p"][ik14].append(pc)
            elif st in ("Inhibition", "INHIBITION", "Activity") and su == "%":
                if -50.0 <= val <= 130.0:
                    vh = float(np.clip(val, -30.0, 115.0))
                    if CONC_10UM_RE.search(desc_s):
                        bucket["cb37_herg_inh_10uM_pct"][ik14].append(vh)
                        if vh >= 50.0:
                            bucket["cb37_herg_active_10uM_bin"][ik14].append(1.0)
                        elif vh < 30.0:
                            bucket["cb37_herg_active_10uM_bin"][ik14].append(0.0)
                    elif CONC_1UM_RE.search(desc_s):
                        bucket["cb37_herg_inh_1uM_pct"][ik14].append(vh)
                    elif CONC_30UM_RE.search(desc_s):
                        bucket["cb37_herg_inh_30uM_pct"][ik14].append(vh)
                    else:
                        bucket["cb37_herg_inh_other_pct"][ik14].append(vh)
                    single_assay_bucket[f"cb37_{assay_cid}_herg_pct"][ik14].append(vh)

    # Add top homogeneous single-assay HTS columns (>= 500 unique cf85 molecules)
    top_single = sorted(
        ((col, d) for col, d in single_assay_bucket.items() if len(d) >= 500),
        key=lambda x: -len(x[1]),
    )[:65]
    for col, d in top_single:
        bucket[col] = d

    # Keep harmonized tasks with >= 40 molecules (or >= 15 for precious CO-ADD HEK293/RBC tasks)
    keep_tasks = sorted(
        col for col, d in bucket.items()
        if len(d) >= (15 if col.startswith("coadd_") else 40)
    )

    active_iks = sorted({ik for col in keep_tasks for ik in bucket[col]})
    ik_pos = {ik: i for i, ik in enumerate(active_iks)}
    mat = np.full((len(active_iks), len(keep_tasks)), np.nan, dtype=np.float32)

    for j, col in enumerate(keep_tasks):
        is_bin_col = col.endswith("_bin")
        for ik, vals in bucket[col].items():
            row_i = ik_pos[ik]
            v = float(np.median(vals))
            mat[row_i, j] = (1.0 if v >= 0.5 else 0.0) if is_bin_col else v

    # Derive CO-ADD P. aeruginosa efflux-pump shift (PAO397 efflux-KO minus ATCC 27853 WT)
    if "coadd_inh_pa_efflux_ko" in keep_tasks and "coadd_inh_pa_wt" in keep_tasks:
        j_ko = keep_tasks.index("coadd_inh_pa_efflux_ko")
        j_wt = keep_tasks.index("coadd_inh_pa_wt")
        diff = (mat[:, j_ko] - mat[:, j_wt]).astype(np.float32)
        if np.isfinite(diff).sum() >= 100:
            keep_tasks.append("coadd_pa_efflux_shift")
            mat = np.column_stack([mat, diff])

    out_df = pd.DataFrame(mat, columns=keep_tasks)
    out_df.insert(0, "SMILES", [ik14_to_smi[ik] for ik in active_iks])
    out_df.insert(0, "ik14", active_iks)
    out_df.to_parquet(OUT_PARQUET, index=False)

    n_labels = int(np.isfinite(mat).sum())
    print(
        f"[done] Saved {OUT_PARQUET}: {len(out_df):,} unique cf85 molecules x {len(keep_tasks)} tasks "
        f"({n_labels:,} clean labels, {time.monotonic() - th:.1f}s harmonize, {time.monotonic() - t0:.1f}s total)",
        flush=True,
    )
    print("\nTop 35 harmonized tasks by molecule count:")
    counts = [(col, int(np.isfinite(out_df[col].to_numpy()).sum())) for col in keep_tasks]
    for col, cnt in sorted(counts, key=lambda x: -x[1])[:35]:
        print(f"  {col:42s}: {cnt:7,}", flush=True)


if __name__ == "__main__":
    main()
