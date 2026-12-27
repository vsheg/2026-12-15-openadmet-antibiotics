"""Build leak-free selective high-signal ChEMBL-37 + CO-ADD dataset (`nov35` vs `nov_824`).

Follows `research/2026-12-27-checkpoint3-upgrades/README.md` Item 2:
  1. CO-ADD screens (`src_id = 40`: bacterial efflux-KO PAO397 & wild-type ESKAPE/fungal screens + CO-ADD single-lab human HEK293 & RBC screens) and primary human kidney proximal tubule (`RPTEC`, `HK-2`, `HRCE`) assays only.
  2. Human & mammalian plasma protein binding (`PPB` / `fu` + single-protein `HSA` and `AGP`) and cell permeability (`MDCK-MDR1`, `MDCK`, `Caco-2`, `LLC-PK1`, `PAMPA` Papp & efflux ratios).
  3. `hERG` (`KCNH2`) channel potency (`pIC50`, `pKi`, `% inhibition` at `1 / 10 / 30 uM`).
  4. Single-protein human CYPs (`CYP3A4`, `CYP2D6`, `CYP2C9`, `CYP2C19`, `CYP1A2`, `CYP2C8`, `CYP2B6`, `CYP3A5`) and human renal/efflux transporters (`P-gp/ABCB1`, `BCRP/ABCG2`, `MATE1`, `MATE2-K`, `OCT2`, `OCT1`, `OAT1`, `OAT3`, `OATP1B1`, `OATP1B3`).
  - Strictly excludes noisy multi-lab microsomal/hepatocyte `CLint`/`T1/2` clearance assays and random immortalized tumor cell-line screens.

Anti-leakage rules (ZERO test-set access):
  - Never opens or inspects `pharebio_test.csv`.
  - Drops any molecule with `max(unch, lfc, raw) ECFP4 Tanimoto >= 0.35` or exact `ik14` overlap against ANY of the `824` pure-novel validation molecules (`nov_824`), keeping validation 100% leak-free (`Tc < 0.35`).
  - Also drops exact `ik14` self-matches to `pharebio_train.csv` so extracted features on `pharebio_train.csv` remain 100% out-of-sample, while preserving all public analogs (`Tc < 1.0`) for published antibiotic scaffolds.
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
from src.splits import load_butina_splits

RDLogger.DisableLog("rdApp.*")

EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache"
DB_PATH = DATA_DIR / "external" / "chembl" / "chembl_37.db"
OUT_PARQUET = CACHE_DIR / "chembl37_selective_nov35.parquet"

# Verified human single-protein ADME targets in ChEMBL-37 (tid -> short_tag)
HUMAN_SINGLE_PROTEIN_TIDS: dict[int, str] = {
    17045: "cyp3a4",
    11365: "cyp2d6",
    12911: "cyp2c9",
    12912: "cyp2c19",
    12594: "cyp1a2",
    10163: "cyp2c8",
    20085: "cyp2b6",
    12739: "cyp3a5",
    11398: "pgp_abcb1",
    100974: "bcrp_abcg2",
    104067: "mate1_slc47a1",
    104068: "mate2k_slc47a2",
    104063: "oct2_slc22a2",
    101283: "oct1_slc22a1",
    103829: "oat1_slc22a6",
    103830: "oat3_slc22a8",
    103947: "oatp1b1_slco1b1",
    104062: "oatp1b3_slco1b3",
    10697: "hsa_alb",
    12675: "agp_orm1",
}

MAXINHIB_RE = re.compile(r"Maxinhib\s*(-?\d+(?:\.\d+)?)\s*Pct", re.IGNORECASE)
CONC_10UM_RE = re.compile(r"(?:^|[\s@(,;])10(?:\.0)?\s*(?:uM|microM|µM|umol/L)\b", re.IGNORECASE)
CONC_1UM_RE = re.compile(r"(?:^|[\s@(,;])1(?:\.0)?\s*(?:uM|microM|µM|umol/L)\b", re.IGNORECASE)
CONC_30UM_RE = re.compile(r"(?:^|[\s@(,;])(?:25|30)(?:\.0)?\s*(?:uM|microM|µM|umol/L)\b", re.IGNORECASE)

_NOV_IK14: set[str] | None = None
_TR_ALL_IK14: set[str] | None = None
_NOV_FPS: list | None = None


def _mol_views(smi: str):
    m = Chem.MolFromSmiles(str(smi))
    if m is None or m.GetNumAtoms() == 0:
        return None
    lfc = rdMolStandardize.LargestFragmentChooser().choose(m)
    unch = rdMolStandardize.Uncharger().uncharge(lfc)
    ik_std = Chem.MolToInchiKey(unch)[:14]
    ik_lfc = Chem.MolToInchiKey(lfc)[:14]
    ik_raw = Chem.MolToInchiKey(m)[:14]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return ik_std, ik_lfc, ik_raw, gen.GetFingerprint(unch), gen.GetFingerprint(lfc), gen.GetFingerprint(m)


def _init_worker(nov_ik14: set[str], tr_all_ik14: set[str], nov_fps_bits: list[str]) -> None:
    global _NOV_IK14, _TR_ALL_IK14, _NOV_FPS
    RDLogger.DisableLog("rdApp.*")
    _NOV_IK14 = nov_ik14
    _TR_ALL_IK14 = tr_all_ik14
    _NOV_FPS = [DataStructs.CreateFromBitString(b) for b in nov_fps_bits]


def _clean_and_filter_chunk(items: list[tuple[int, str]]) -> list[tuple[int, str, str | None, str | None, float, float]]:
    """Return (molregno, status, ik14, clean_smiles, mw, max_nov_tc)."""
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
            ik_lfc = Chem.MolToInchiKey(lfc)[:14]
            ik_raw = Chem.MolToInchiKey(m)[:14]
            if ik_std in _NOV_IK14 or ik_lfc in _NOV_IK14 or ik_raw in _NOV_IK14:
                out.append((mreg, "nov_ik14", ik_std, None, 0.0, 1.0))
                continue
            if ik_std in _TR_ALL_IK14 or ik_lfc in _TR_ALL_IK14 or ik_raw in _TR_ALL_IK14:
                out.append((mreg, "train_exact_ik14", ik_std, None, 0.0, 0.0))
                continue

            f_unch = gen.GetFingerprint(unch)
            tc1 = max(DataStructs.BulkTanimotoSimilarity(f_unch, _NOV_FPS))
            if tc1 >= 0.35:
                out.append((mreg, "nov_tc35", ik_std, None, 0.0, float(tc1)))
                continue
            f_lfc = gen.GetFingerprint(lfc)
            tc2 = max(DataStructs.BulkTanimotoSimilarity(f_lfc, _NOV_FPS))
            if tc2 >= 0.35:
                out.append((mreg, "nov_tc35", ik_std, None, 0.0, float(tc2)))
                continue
            f_raw = gen.GetFingerprint(m)
            tc3 = max(DataStructs.BulkTanimotoSimilarity(f_raw, _NOV_FPS))
            max_tc = float(max(tc1, tc2, tc3))
            if max_tc >= 0.35:
                out.append((mreg, "nov_tc35", ik_std, None, 0.0, max_tc))
                continue

            clean_smi = Chem.MolToSmiles(unch, canonical=True)
            mw = float(Descriptors.MolWt(unch))
            out.append((mreg, "ok", ik_std, clean_smi, mw, max_tc))
        except Exception:
            out.append((mreg, "bad", None, None, 0.0, 1.0))
    return out


def _to_pconc(val: float | None, units: str | None, rel: str | None, mw: float, cens_shift: float = 0.20) -> float | None:
    if val is None or not np.isfinite(val) or val <= 0:
        return None
    u = (units or "").strip()
    if u == "nM":
        molar = val * 1e-9
    elif u in ("uM", "umol.L-1", "umol/L", "microM"):
        molar = val * 1e-6
    elif u == "mM":
        molar = val * 1e-3
    elif u == "M":
        molar = val
    elif u in ("ug.mL-1", "ug ml-1", "ug/mL", "ug/ml", "mg.L-1", "mg/L") and mw > 20.0:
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
    if "homo" in ol or "human" in desc_l or " hlm" in desc_l or "hsa" in desc_l:
        return "human"
    if "rattus" in ol or " rat " in f" {desc_l} " or "rat," in desc_l:
        return "rat"
    if "mus " in ol or "mouse" in desc_l or "murine" in desc_l:
        return "mouse"
    return "other"


def main() -> None:
    t0 = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert DB_PATH.exists(), f"Missing {DB_PATH}"

    # 1. Load ONLY pharebio_train.csv + canonical 7-fold Butina split (NEVER touch pharebio_test.csv!)
    tr_df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    splits = load_butina_splits()
    nov_idx = np.array(splits["novel_idx"], dtype=np.int64)
    nov_set = set(int(i) for i in nov_idx)

    nov_ik14: set[str] = set()
    tr_all_ik14: set[str] = set()
    nov_fps_set: set[str] = set()
    for idx, s in enumerate(tr_df[SMILES_COL].astype(str)):
        v = _mol_views(s)
        if v is None:
            continue
        ik_std, ik_lfc, ik_raw, f1, f2, f3 = v
        tr_all_ik14.update((ik_std, ik_lfc, ik_raw))
        if idx in nov_set:
            nov_ik14.update((ik_std, ik_lfc, ik_raw))
            nov_fps_set.update((f1.ToBitString(), f2.ToBitString(), f3.ToBitString()))

    nov_fps_bits = sorted(nov_fps_set)
    print(
        f"[anti-leakage] nov_824={len(nov_idx)} rows -> {len(nov_ik14):,} nov IK14s & {len(nov_fps_bits):,} ECFP4 views "
        f"(Tc<0.35 vs nov_824; {len(tr_all_ik14):,} exact train IK14s excluded; ZERO test-set access)",
        flush=True,
    )

    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    tq = time.monotonic()

    # S1: CO-ADD screens (src_id = 40) + primary human renal proximal tubule (RPTEC / HK-2 / HRCE) toxicity ONLY
    q1 = """
    SELECT 'S1_COADD_RENAL' as grp, a.assay_id, a.chembl_id, a.tid, a.assay_organism, a.assay_cell_type,
           COALESCE(cd.cell_name, ''), a.description,
           act.molregno, act.standard_type, act.standard_relation, act.standard_value,
           act.standard_units, act.units, act.pchembl_value, COALESCE(act.activity_comment, '')
    FROM assays a
    JOIN activities act ON act.assay_id = a.assay_id
    LEFT JOIN cell_dictionary cd ON cd.cell_id = a.cell_id
    WHERE act.data_validity_comment IS NULL
      AND act.molregno IS NOT NULL
      AND (
          a.src_id = 40
          OR a.description LIKE '%CO-ADD%'
          OR (
              act.standard_value IS NOT NULL
              AND (
                  LOWER(a.description) LIKE '%rptec%'
                  OR LOWER(a.description) LIKE '%proximal tubul%'
                  OR LOWER(COALESCE(cd.cell_name, '')) IN ('rptec', 'hk-2', 'hk2', 'hrce')
              )
          )
      )
    """

    # S2: Cell permeability (MDCK-MDR1, MDCK, Caco-2, LLC-PK1, PAMPA) & Plasma protein binding (PPB / Fu)
    q2 = """
    SELECT 'S2_PERM_PPB' as grp, a.assay_id, a.chembl_id, a.tid, a.assay_organism, a.assay_cell_type,
           COALESCE(cd.cell_name, ''), a.description,
           act.molregno, act.standard_type, act.standard_relation, act.standard_value,
           act.standard_units, act.units, act.pchembl_value, ''
    FROM assays a
    JOIN activities act ON act.assay_id = a.assay_id
    LEFT JOIN cell_dictionary cd ON cd.cell_id = a.cell_id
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

    # S3: hERG (KCNH2: tid 165 human + mammalian cardiac KCNH2)
    q3 = """
    SELECT 'S3_HERG' as grp, a.assay_id, a.chembl_id, a.tid, a.assay_organism, a.assay_cell_type,
           COALESCE(cd.cell_name, ''), a.description,
           act.molregno, act.standard_type, act.standard_relation, act.standard_value,
           act.standard_units, act.units, act.pchembl_value, ''
    FROM assays a
    JOIN activities act ON act.assay_id = a.assay_id
    LEFT JOIN cell_dictionary cd ON cd.cell_id = a.cell_id
    WHERE a.tid IN (165, 101236, 105502, 107964)
      AND act.standard_value IS NOT NULL
      AND act.data_validity_comment IS NULL
      AND act.molregno IS NOT NULL
      AND act.standard_type IN ('IC50', 'Ki', 'Kd', 'AC50', 'EC50', 'Potency', 'pIC50', 'Inhibition', 'INHIBITION', 'Activity')
    """

    # S4: Single-protein Human CYPs, Renal/Efflux/Hepatic Transporters, HSA, and AGP (NO microsomal/hepatocyte CLint!)
    sp_tids_sql = ",".join(str(t) for t in sorted(HUMAN_SINGLE_PROTEIN_TIDS))
    q4 = f"""
    SELECT 'S4_HUMAN_PROTEIN' as grp, a.assay_id, a.chembl_id, a.tid, a.assay_organism, a.assay_cell_type,
           COALESCE(cd.cell_name, ''), a.description,
           act.molregno, act.standard_type, act.standard_relation, act.standard_value,
           act.standard_units, act.units, act.pchembl_value, ''
    FROM assays a
    JOIN activities act ON act.assay_id = a.assay_id
    LEFT JOIN cell_dictionary cd ON cd.cell_id = a.cell_id
    WHERE a.tid IN ({sp_tids_sql})
      AND act.standard_value IS NOT NULL
      AND act.data_validity_comment IS NULL
      AND act.molregno IS NOT NULL
      AND act.standard_type IN ('IC50', 'Ki', 'Kd', 'AC50', 'EC50', 'Potency', 'pIC50', 'Inhibition', 'INHIBITION', 'Activity', 'Ratio', 'ER')
    """

    raw_rows = []
    for label, q in (("S1_COADD_RENAL", q1), ("S2_PERM_PPB", q2), ("S3_HERG", q3), ("S4_HUMAN_PROTEIN", q4)):
        t_sub = time.monotonic()
        rows_g = con.execute(q).fetchall()
        raw_rows.extend(rows_g)
        print(f"  {label:18s}: {len(rows_g):8,} activity rows ({time.monotonic() - t_sub:.1f}s)", flush=True)

    cand_molregnos = sorted({r[8] for r in raw_rows})
    print(f"[sqlite] Total raw rows={len(raw_rows):,} across {len(cand_molregnos):,} distinct molregnos ({time.monotonic() - tq:.1f}s)", flush=True)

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

    # 3. Parallel RDKit desalting, neutralization, and strict nov_824 Tc < 0.35 + exact train IK14 filtering
    tf = time.monotonic()
    chunks = [mol_smis[i : i + 2048] for i in range(0, len(mol_smis), 2048)]
    with ProcessPoolExecutor(max_workers=16, initializer=_init_worker, initargs=(nov_ik14, tr_all_ik14, nov_fps_bits)) as ex:
        filt_res = [x for sub in ex.map(_clean_and_filter_chunk, chunks) for x in sub]

    mreg_info: dict[int, tuple[str, str, float]] = {}
    ik14_to_smi: dict[str, str] = {}
    n_nov_ik, n_tr_ik, n_nov_tc, n_bad = 0, 0, 0, 0
    max_kept_nov_tc = 0.0
    for mreg, status, ik14, clean_smi, mw, max_tc in filt_res:
        if status == "ok" and ik14 is not None and clean_smi is not None:
            mreg_info[mreg] = (ik14, clean_smi, mw)
            if ik14 not in ik14_to_smi:
                ik14_to_smi[ik14] = clean_smi
            if max_tc > max_kept_nov_tc:
                max_kept_nov_tc = max_tc
        elif status == "nov_ik14":
            n_nov_ik += 1
        elif status == "train_exact_ik14":
            n_tr_ik += 1
        elif status == "nov_tc35":
            n_nov_tc += 1
        else:
            n_bad += 1

    print(
        f"[nov35] Kept {len(mreg_info):,}/{len(mol_smis):,} molregnos ({len(ik14_to_smi):,} unique clean ik14s) | "
        f"dropped nov_IK14={n_nov_ik:,}, nov_Tc>=0.35={n_nov_tc:,}, exact_train_IK14={n_tr_ik:,}, bad={n_bad:,} | "
        f"max_kept_nov_tc={max_kept_nov_tc:.4f} ({time.monotonic() - tf:.1f}s)",
        flush=True,
    )
    assert max_kept_nov_tc < 0.35, f"Anti-leakage violation vs nov_824: max_kept_nov_tc={max_kept_nov_tc}"
    assert len(set(ik14_to_smi) & nov_ik14) == 0, "IK14 overlap with nov_824!"
    assert len(set(ik14_to_smi) & tr_all_ik14) == 0, "Exact IK14 overlap with pharebio_train!"

    # 4. Harmonize high-signal tasks
    th = time.monotonic()
    bucket: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    single_assay_bucket: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for (
        grp, assay_id, assay_cid, tid, org, cell_type,
        cell_name, desc, mreg, stype, srel, sval, sunits, raw_units, pch, cmt,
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

        if grp == "S1_COADD_RENAL":
            # Primary non-CO-ADD RPTEC / HK-2 / HRCE proximal tubule toxicity
            is_coadd = "co-add" in desc_l or assay_cid.startswith("CHEMBL3832") or assay_cid.startswith("CHEMBL4296") or assay_cid.startswith("CHEMBL4725")
            cn_l = f"{cell_name} {cell_type or ''}".lower()
            if not is_coadd and any(k in cn_l or k in desc_l for k in ("rptec", "proximal tubul", "hk-2", "hk2", "hrce")):
                if st in ("CC50", "TC50", "LC50", "IC50", "EC50", "GI50") and val is not None:
                    pc = _to_pconc(val, su or raw_units, sr, mw) if pch is None else float(pch)
                    if pc is not None:
                        bucket["sel_rptec_prox_pcc50"][ik14].append(pc)
                elif st in ("Inhibition", "INHIBITION", "Cytotoxicity", "Viability", "Cell viability", "Activity") and su == "%" and val is not None:
                    if -100.0 <= val <= 150.0:
                        is_viab = "viability" in st.lower() or ("viability" in desc_l and "inhibition" not in desc_l)
                        inh_pct = float(np.clip(100.0 - val if is_viab else val, -25.0, 105.0))
                        bucket["sel_rptec_prox_inh_pct"][ik14].append(inh_pct)
                continue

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
                    single_assay_bucket[f"sel_{assay_cid}_coadd_inh"][ik14].append(v_c)
                elif st == "MIC":
                    pm = _to_pconc(val, su or raw_units, sr, mw)
                    if pm is not None:
                        bucket[f"coadd_pmic_{strain}"][ik14].append(pm)

        elif grp == "S2_PERM_PPB":
            if val is None:
                continue
            if st in ("PPB", "Fu", "fu", "Fraction unbound", "Unbound", "Protein binding", "Plasma protein binding"):
                sp = _species_tag(org, desc_l)
                if sp not in ("human", "rat", "mouse"):
                    continue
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
                    bucket[f"sel_ppb_{sp}_log10fu"][ik14].append(lfu)
                    if sp == "human":
                        single_assay_bucket[f"sel_{assay_cid}_hppb_lfu"][ik14].append(lfu)
                continue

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
                continue

            if st in ("Ratio", "Efflux ratio", "ER") or "efflux ratio" in desc_l:
                if 0.02 <= val <= 500.0 and su == "":
                    ler = float(np.log10(val))
                    bucket[f"sel_{psys}_er_log10"][ik14].append(ler)
                    single_assay_bucket[f"sel_{assay_cid}_er"][ik14].append(ler)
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
                        bucket["sel_pampa_papp_log10"][ik14].append(adj)
                    elif is_ba:
                        bucket[f"sel_{psys}_papp_ba_log10"][ik14].append(adj)
                    else:
                        bucket[f"sel_{psys}_papp_ab_log10"][ik14].append(adj)
                    single_assay_bucket[f"sel_{assay_cid}_papp"][ik14].append(adj)

        elif grp == "S3_HERG":
            if val is None:
                continue
            if st in ("IC50", "Ki", "Kd", "AC50", "EC50", "Potency", "pIC50"):
                if st == "pIC50" and 2.5 <= val <= 10.5:
                    pc = val - 0.25 if sr in ("<", "<=") else val
                else:
                    pc = _to_pconc(val, su or raw_units, sr, mw, cens_shift=0.25) if pch is None else float(pch)
                if pc is not None:
                    if st in ("Ki", "Kd"):
                        bucket["sel_herg_pki"][ik14].append(pc)
                    if sr == "=":
                        bucket["sel_herg_pic50_exact"][ik14].append(pc)
                    bucket["sel_herg_pic50_all"][ik14].append(pc)
                    if sr in ("=", "<", "<=") and pc >= 5.0:
                        bucket["sel_herg_active_10uM_bin"][ik14].append(1.0)
                    elif sr in ("=", ">", ">=") and pc <= 4.85:
                        bucket["sel_herg_active_10uM_bin"][ik14].append(0.0)
                    if sr in ("=", "<", "<=") and pc >= 6.0:
                        bucket["sel_herg_active_1uM_bin"][ik14].append(1.0)
                    elif sr in ("=", ">", ">=") and pc <= 5.75:
                        bucket["sel_herg_active_1uM_bin"][ik14].append(0.0)
                    single_assay_bucket[f"sel_{assay_cid}_herg_p"][ik14].append(pc)
            elif st in ("Inhibition", "INHIBITION", "Activity") and su == "%":
                if -50.0 <= val <= 130.0:
                    vh = float(np.clip(val, -30.0, 115.0))
                    if CONC_10UM_RE.search(desc_s):
                        bucket["sel_herg_inh_10uM_pct"][ik14].append(vh)
                    elif CONC_1UM_RE.search(desc_s):
                        bucket["sel_herg_inh_1uM_pct"][ik14].append(vh)
                    elif CONC_30UM_RE.search(desc_s):
                        bucket["sel_herg_inh_30uM_pct"][ik14].append(vh)
                    else:
                        bucket["sel_herg_inh_other_pct"][ik14].append(vh)
                    single_assay_bucket[f"sel_{assay_cid}_herg_pct"][ik14].append(vh)

        elif grp == "S4_HUMAN_PROTEIN":
            if val is None:
                continue
            ptag = HUMAN_SINGLE_PROTEIN_TIDS.get(int(tid)) if tid is not None else None
            if ptag is None:
                continue
            if st in ("IC50", "Ki", "Kd", "AC50", "EC50", "Potency", "pIC50"):
                if st == "pIC50" and 2.5 <= val <= 10.5:
                    pc = val - 0.20 if sr in ("<", "<=") else val
                else:
                    pc = _to_pconc(val, su or raw_units, sr, mw, cens_shift=0.20) if pch is None else float(pch)
                if pc is not None:
                    if sr == "=":
                        bucket[f"sel_{ptag}_pic50_exact"][ik14].append(pc)
                    bucket[f"sel_{ptag}_pic50_all"][ik14].append(pc)
                    if sr in ("=", "<", "<=") and pc >= 5.0:
                        bucket[f"sel_{ptag}_active_10uM_bin"][ik14].append(1.0)
                    elif sr in ("=", ">", ">=") and pc <= 4.8:
                        bucket[f"sel_{ptag}_active_10uM_bin"][ik14].append(0.0)
                    single_assay_bucket[f"sel_{assay_cid}_{ptag}_p"][ik14].append(pc)
            elif st in ("Inhibition", "INHIBITION", "Activity") and su == "%":
                if -40.0 <= val <= 130.0:
                    vh = float(np.clip(val, -25.0, 110.0))
                    bucket[f"sel_{ptag}_inh_pct"][ik14].append(vh)
                    single_assay_bucket[f"sel_{assay_cid}_{ptag}_pct"][ik14].append(vh)
            elif st in ("Ratio", "ER") and su == "" and 0.02 <= val <= 500.0:
                bucket[f"sel_{ptag}_er_log10"][ik14].append(float(np.log10(val)))

    # Add top homogeneous single-assay columns (>= 400 unique molecules)
    top_single = sorted(
        ((col, d) for col, d in single_assay_bucket.items() if len(d) >= 400),
        key=lambda x: -len(x[1]),
    )[:55]
    for col, d in top_single:
        bucket[col] = d

    keep_tasks = sorted(
        col for col, d in bucket.items()
        if len(d) >= (15 if (col.startswith("coadd_") or "rptec" in col) else 35)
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
        f"[done] Saved {OUT_PARQUET}: {len(out_df):,} unique nov35 molecules x {len(keep_tasks)} high-signal tasks "
        f"({n_labels:,} clean labels, {time.monotonic() - th:.1f}s harmonize, {time.monotonic() - t0:.1f}s total)",
        flush=True,
    )
    print("\nTop 40 high-signal tasks by molecule count:")
    counts = [(col, int(np.isfinite(out_df[col].to_numpy()).sum())) for col in keep_tasks]
    for col, cnt in sorted(counts, key=lambda x: -x[1])[:40]:
        print(f"  {col:42s}: {cnt:7,}", flush=True)


if __name__ == "__main__":
    main()
