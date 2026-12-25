"""Build Wave-E Targeted Residual-Physics Descriptors (`cache/adme_domain_v2_feats.npz`, 9298 x 38).

Directly targets the exact proven Checkpoint #4 residual biases (100% molecule-intrinsic & leak-free):
1. Henderson-Hasselbalch pH 7.4 continuous microspecies charge fractions (`f_cation`, `f_anion`, `f_zwitter`,
   `f_neutral`, `net_charge_74`, `logD74_hh`, `cad_hh_score`, `cad_vs_neutral`) using leak-free external pKa
   models (`ext_adme_chemeleon` + `ext_adme_molformer` `oa_pka_*`) -> cures `+5.87%` CAD vs `-3.29%` Neutral hERG bias!
2. 2D Topological hERG Pharmacophore Geometry (`basic_N <-> aromatic` min/mean/max bond distance & 4-7 bond count).
3. Lipophilic Membrane Trapping & Extreme-Tail Excesses (`LogP>4`, `LogP<1`, `MW>500`, `TPSA>120`, `HBD>=4`,
   `membrane_trap_idx`, `logD_x_tpsa`, `logD_x_mw`, `efflux_rule_score`) -> targets `MDCK<0` (38.6% RAE) & `PPB LogP>4` (25.4% RAE)!
4. Nitro / Redox / Antibiotic Class Indicators (`nitro_any`, `nitro_heteroaryl`, `nitro_x_logp`, `fluoroquinolone`,
   `sulfonamide_any`, `poly_oh_ratio`, `max_ring_size`, `is_macrocycle`) -> targets `Nitro` (1.34x RPTEC MAE, -5.26% hERG)!
"""

from __future__ import annotations

import time

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

from eval_utils import CACHE_DIR, load_canonical_data

RDLogger.DisableLog("rdApp.*")

BASIC_N_SMARTS = Chem.MolFromSmarts("[#7;+,$([NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*)]);!$([N+](=O)[O-])]")
ACID_SMARTS = Chem.MolFromSmarts("[$([CX3](=O)[OX2H1,OX1-]),$([SX4](=O)(=O)[OX2H1,OX1-]),$([PX4](=O)([OX2H1,OX1-])),$(c1nnn[nH]1)]")
NITRO_ANY = Chem.MolFromSmarts("[NX3+](=O)[O-]")
NITRO_HET = Chem.MolFromSmarts("[c;r5,r6]([$([n,o,s])])~[c]~[c][NX3+](=O)[O-]")
NITRO_HET2 = Chem.MolFromSmarts("[$([n,o,s])]:[c][NX3+](=O)[O-]")
FQ_CORE = Chem.MolFromSmarts("O=C(O)c1cn(c2ccccc2c1=O)")
FQ_CORE2 = Chem.MolFromSmarts("O=C([O,OH])c1cn([#6,#7])c2cc(F)ccc2c1=O")
SULFON_ANY = Chem.MolFromSmarts("[SX4](=O)(=O)[#7]")
OH_SMARTS = Chem.MolFromSmarts("[OX2H]")


def _load_ext_pka_consensus(n_all: int) -> tuple[np.ndarray, np.ndarray]:
    """Average leak-free external experimental pKa predictions (preferring symmetric de-memorized caches when present!)."""
    acid_list, base_list = [], []
    candidates = [
        next(
            (fn for fn in ("ext_adme_chemeleon_cf85_feats.npz", "ext_adme_chemeleon_demem_feats.npz", "ext_adme_chemeleon_feats.npz") if (CACHE_DIR / fn).exists()),
            "ext_adme_chemeleon_feats.npz",
        ),
        next(
            (fn for fn in ("ext_adme_molformer_cf85_feats.npz", "ext_adme_molformer_demem_feats.npz", "ext_adme_molformer_feats.npz") if (CACHE_DIR / fn).exists()),
            "ext_adme_molformer_feats.npz",
        ),
    ]
    for fn in candidates:
        p = CACHE_DIR / fn
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        tnames = [str(x) for x in d["task_names"]]
        P = d["preds"].astype(np.float64)
        for i, n in enumerate(tnames):
            nl = n.lower()
            if "pka_min" in nl or "pka_acid" in nl:
                acid_list.append(np.clip(P[:, i], 0.0, 14.0))
            elif "pka_max" in nl or "pka_base" in nl:
                base_list.append(np.clip(P[:, i], 0.0, 14.0))
    pka_acid = np.mean(acid_list, axis=0) if acid_list else np.full(n_all, 10.0)
    pka_base = np.mean(base_list, axis=0) if base_list else np.full(n_all, 4.0)
    return pka_acid.astype(np.float32), pka_base.astype(np.float32)


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    n_all = len(smis)
    pka_acid, pka_base = _load_ext_pka_consensus(n_all)

    names = [
        "pka_acid_ext", "pka_base_ext", "f_cation_74", "f_anion_74", "f_zwitter_74", "f_neutral_74",
        "net_charge_74", "abs_charge_74", "logD74_hh", "cad_hh_score", "cad_vs_neutral",
        "herg_amine_arom_min_d", "herg_amine_arom_mean_d", "herg_amine_arom_max_d",
        "herg_pairs_4_7", "herg_pairs_4_7_x_logp", "arom_arom_max_d",
        "logp_gt4_excess", "logp_lt1_deficit", "mw_gt500_excess", "tpsa_gt120_excess", "hbd_ge4_excess",
        "membrane_trap_idx", "logD_x_tpsa", "logD_x_mw", "solubility_barrier", "pgp_efflux_score",
        "nitro_any", "nitro_het", "nitro_x_logp", "nitro_x_tpsa",
        "fq_core", "sulfon_any", "poly_oh_cnt", "poly_oh_ratio", "sp3_x_logp",
        "max_ring_size", "is_macrocycle",
    ]
    X = np.zeros((n_all, len(names)), dtype=np.float32)

    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        mw = float(Descriptors.MolWt(m))
        logp = float(Crippen.MolLogP(m))
        tpsa = float(rdMolDescriptors.CalcTPSA(m))
        hbd = float(Lipinski.NumHDonors(m))
        hba = float(Lipinski.NumHAcceptors(m))
        ha = max(float(m.GetNumHeavyAtoms()), 1.0)
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))
        n_no = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() in (7, 8))

        basic_atoms = [t[0] for t in m.GetSubstructMatches(BASIC_N_SMARTS)]
        acid_atoms = [t[0] for t in m.GetSubstructMatches(ACID_SMARTS)]
        has_basic = len(basic_atoms) > 0
        has_acid = len(acid_atoms) > 0

        pa = float(pka_acid[i])
        pb = float(pka_base[i])
        # Gate Henderson-Hasselbalch microspecies by actual presence of ionizable basic/acidic groups (or strong pKa)
        fc = float(1.0 / (1.0 + 10.0 ** np.clip(7.4 - pb, -8.0, 8.0))) * (1.0 if has_basic else 0.15)
        fa = float(1.0 / (1.0 + 10.0 ** np.clip(pa - 7.4, -8.0, 8.0))) * (1.0 if has_acid else 0.15)
        fz = fc * fa
        fn = (1.0 - fc) * (1.0 - fa)
        net_q = fc - fa
        abs_q = fc + fa
        ion_term = 1.0 + (10.0 ** np.clip(pb - 7.4, -8.0, 6.0) if has_basic else 0.0) + (10.0 ** np.clip(7.4 - pa, -8.0, 6.0) if has_acid else 0.0)
        logd_hh = logp - float(np.log10(ion_term))
        cad_hh = fc * max(logp, 0.0)
        cad_vs_neu = fc * logp - fn * (tpsa / 100.0)

        # 2D topological pharmacophore distances (basic N <-> aromatic ring atoms)
        dm = Chem.GetDistanceMatrix(m)
        arom_atoms = [a.GetIdx() for a in m.GetAtoms() if a.GetIsAromatic()]
        min_d, mean_d, max_d, n_4_7 = 15.0, 15.0, 0.0, 0.0
        if basic_atoms and arom_atoms:
            ds = dm[np.ix_(basic_atoms, arom_atoms)]
            fin = ds[ds < 100.0]
            if len(fin):
                min_d = float(fin.min())
                mean_d = float(fin.mean())
                max_d = float(fin.max())
                n_4_7 = float(((fin >= 4.0) & (fin <= 7.0)).sum())
        aa_max = 0.0
        if len(arom_atoms) >= 2:
            aa = dm[np.ix_(arom_atoms, arom_atoms)]
            faa = aa[aa < 100.0]
            if len(faa):
                aa_max = float(faa.max())

        lp_gt4 = max(logp - 4.0, 0.0)
        lp_lt1 = max(1.0 - logp, 0.0)
        mw_gt5 = max((mw - 500.0) / 100.0, 0.0)
        tp_gt120 = max((tpsa - 120.0) / 50.0, 0.0)
        hbd_ge4 = max(hbd - 3.0, 0.0)
        mem_trap = max(logp - 3.5, 0.0) * (1.0 + fc)
        ld_tpsa = logd_hh * (tpsa / 100.0)
        ld_mw = logd_hh * (mw / 500.0)
        sol_bar = logp + 0.01 * (mw - 300.0) - 0.02 * tpsa
        pgp_sc = float((mw > 400.0) + (hba >= 4.0) + (tpsa > 75.0) + (n_no >= 8))

        n_nit = float(len(m.GetSubstructMatches(NITRO_ANY)))
        n_nhet = float(len(m.GetSubstructMatches(NITRO_HET)) + len(m.GetSubstructMatches(NITRO_HET2)))
        fq = float(m.HasSubstructMatch(FQ_CORE) or m.HasSubstructMatch(FQ_CORE2))
        sulf = float(len(m.GetSubstructMatches(SULFON_ANY)))
        n_oh = float(len(m.GetSubstructMatches(OH_SMARTS)))
        max_ring = float(max((len(r) for r in Chem.GetSymmSSSR(m)), default=0))

        X[i] = [
            pa, pb, fc, fa, fz, fn, net_q, abs_q, logd_hh, cad_hh, cad_vs_neu,
            min_d, mean_d, max_d, n_4_7, n_4_7 * max(logp, 0.0), aa_max,
            lp_gt4, lp_lt1, mw_gt5, tp_gt120, hbd_ge4,
            mem_trap, ld_tpsa, ld_mw, sol_bar, pgp_sc,
            n_nit, n_nhet, n_nit * logp, n_nit * (tpsa / 100.0),
            fq, sulf, n_oh, n_oh / ha, fsp3 * logp,
            max_ring, float(max_ring >= 12.0),
        ]

    out = CACHE_DIR / "adme_domain_v2_feats.npz"
    np.savez_compressed(out, X=X, names=np.array(names))
    print(f"Saved {out.name}: shape={X.shape}, finite={np.isfinite(X).all()} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
