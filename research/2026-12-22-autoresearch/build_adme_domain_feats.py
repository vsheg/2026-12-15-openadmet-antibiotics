"""Build zero-leakage ADME-Domain Chemistry, CYP Metabolic Site, Nephrotox/CAD, 3D Conformer Entropy & Pocket Selectivity Features.

Purely inductive molecular & precomputed physics features aligned to all_ids (9,298 rows), saved to
`cache/adme_domain_feats.npz`:
1. Protonation / Charge-State & CAD / Lysosomal-Trapping Proxies (drives PPB_fu, hERG, RPTEC, CYP2D6/2C9)
2. Explicit CYP3A4/2D6/2C9 Metabolically Labile Sites & Metabolic Blockers (drives HLM_CLint)
3. Reactive / Nephrotoxicity / Mitochondrial Alerts (PAINS + Brenk + SMARTS alerts -> drives RPTEC_Cytotoxicity)
4. Passive Permeability, P-gp Rule-of-4 & Intramolecular H-bond Proxies (drives MDCK-MDR1_Papp)
5. Gasteiger Partial Charge Distribution & Murcko Scaffold / Ring Topology
6. 3D ETKDGv3 Conformational Ensemble Entropy & Energy Dispersion (`etkdgv3/energies.parquet`)
7. 15-Pocket GNINA Selectivity Contrasts (pocket - mean_all15, CYP vs PPB vs hERG vs Pgp vs Renal OAT/OCT)
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, FilterCatalog, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from eval_utils import CACHE_DIR, load_canonical_data
from src.config import FEATURES_DIR

RDLogger.DisableLog("rdApp.*")
KT_300K = 0.596161

# Domain SMARTS library: (name, smarts)
SMARTS_PATTERNS: list[tuple[str, str]] = [
    # --- Protonation / Ionization state (major ADME/hERG/RPTEC driver) ---
    ("basic_aliphatic_amine", "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*)]"),
    ("basic_tertiary_amine", "[NX3;H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*)]"),
    ("basic_secondary_amine", "[NX3;H1;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)]"),
    ("basic_primary_amine", "[NX3;H2;!$(NC=O);!$(NS=O);!$(N[a])]"),
    ("amidine_guanidine", "[NX3][CX3](=[NX2])[#6,#7]"),
    ("quaternary_N", "[NX4+]"),
    ("carboxylic_acid", "[CX3](=O)[OX2H1,OX1-]"),
    ("sulfonamide_acidic", "[SX4](=O)(=O)[NX3H1,NX3H2]"),
    ("tetrazole", "c1nnn[nH]1"),
    ("phenol", "[OX2H][cX3]"),
    ("phosphonate_phosphate", "[PX4](=O)([OX2,OX1-])[OX2,OX1-]"),
    # --- CYP3A4/2D6/2C9 Metabolically Labile Sites & Blockers (HLM_CLint) ---
    ("n_methyl", "[#7][CH3]"),
    ("o_methyl", "[#8][CH3]"),
    ("s_methyl", "[#16][CH3]"),
    ("benzylic_ch", "[c][CH2,CH3,CH1;!$([C](=O))]"),
    ("allylic_ch", "[C]=[C][CH2,CH3,CH1]"),
    ("alpha_hetero_ch", "[#7,#8,#16][CH2,CH1][#6]"),
    ("para_unsub_phenyl", "c1([!#1])cc[cH1]cc1"),
    ("unsub_arom_ch", "[cH1]"),
    ("thioether", "[#6][SX2][#6]"),
    ("ester", "[#6][CX3](=O)[OX2][#6]"),
    ("amide", "[#6][CX3](=O)[NX3]"),
    ("lactone_lactam", "[C;R](=O)[O,N;R]"),
    ("beta_lactam", "O=C1[#7][#6][#6]1"),
    ("aryl_F", "[c][F]"),
    ("aliph_F", "[C][F]"),
    ("cf3", "[CX4](F)(F)F"),
    ("aryl_Cl_Br", "[c][Cl,Br]"),
    ("cyano", "[C]#[N]"),
    ("sulfone_sulfoxide", "[SX4,SX3](=O)"),
    ("piperazine", "C1CNCCN1"),
    ("morpholine", "C1COCCN1"),
    ("piperidine", "C1CCNCC1"),
    ("pyrrolidine", "C1CCNC1"),
    ("pyridine_ring", "n1ccccc1"),
    ("imidazole_triazole", "[$(c1nc[nH,n]c1),$(c1nn[nH,n]c1),$(c1n[nH,n]nc1)]"),
    # --- Nephrotoxicity / Cytotoxicity / Reactive Alerts (RPTEC_Cytotoxicity) ---
    ("nitro_arom", "[c][NX3+](=O)[O-]"),
    ("aniline", "[c][NX3;H2,H1;!$(NC=O)]"),
    ("michael_acceptor", "[CX3]=[CX3][CX3,CX2,SX4]=,#[O,N]"),
    ("quinone", "O=C1C=CC(=O)C=C1"),
    ("catechol_hydroquinone", "[$([OH]c1c([OH])cccc1),$([OH]c1ccc([OH])cc1)]"),
    ("furan_thiophene", "[o,s]1cccc1"),
    ("epoxide_aziridine", "[C]1[O,N][C]1"),
    ("alkyl_halide", "[CX4][Cl,Br,I]"),
    ("thiourea_thioamide", "[NX3][CX3](=[SX1])"),
    ("hydrazine_hydrazone", "[#7][#7]"),
    ("polyhalogenated_arom", "c1([Cl,Br,I])c([Cl,Br,I])cccc1"),
    # --- Antibiotic / Polar / Efflux motifs ---
    ("hydroxyl_aliph", "[CX4][OX2H]"),
    ("ether_aliph", "[CX4][OX2][CX4]"),
    ("urea_carbamate", "[NX3][CX3](=O)[NX3,OX2]"),
    ("macrocycle_ge12", "[r12,r13,r14,r15,r16,r17,r18,r19,r20]"),
]


def _worker_smis(smis: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    compiled = [(nm, Chem.MolFromSmarts(pat)) for nm, pat in SMARTS_PATTERNS]
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)
    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)

    n_smarts = len(compiled)
    n_extra = 26
    out = np.zeros((len(smis), n_smarts + n_extra), dtype=np.float32)

    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        counts = {}
        for j, (nm, pat) in enumerate(compiled):
            c = len(mol.GetSubstructMatches(pat)) if pat is not None else 0
            out[i, j] = float(c)
            counts[nm] = c

        mw = max(Descriptors.MolWt(mol), 1.0)
        logp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        asa = max(float(rdMolDescriptors.CalcLabuteASA(mol)), 1.0)
        hbd = float(Lipinski.NumHDonors(mol))
        hba = float(Lipinski.NumHAcceptors(mol))
        rot = float(Lipinski.NumRotatableBonds(mol))
        heavy = max(float(mol.GetNumHeavyAtoms()), 1.0)
        n_n = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
        n_o = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
        n_f = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)
        n_hal = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53))

        basic_n = counts["basic_aliphatic_amine"] + counts["amidine_guanidine"] + counts["quaternary_N"]
        acid_g = counts["carboxylic_acid"] + counts["tetrazole"] + counts["phosphonate_phosphate"] + 0.5 * counts["sulfonamide_acidic"]
        is_basic = float(basic_n > 0 and acid_g == 0)
        is_acidic = float(acid_g > 0 and basic_n == 0)
        is_zwitt = float(basic_n > 0 and acid_g > 0)
        is_neutral = float(basic_n == 0 and acid_g == 0)

        # Cationic Amphiphilic Drug (CAD) / Lysosomal trapping / hERG pharmacophore proxies
        cad_score = float(basic_n > 0) * max(logp, 0.0)
        logd74_proxy = logp - 1.5 * is_basic - 2.2 * is_acidic - 1.8 * is_zwitt
        lipo_eff = logp - 0.01 * tpsa
        polar_asa_ratio = tpsa / asa
        pgp_rule4 = float((n_n + n_o >= 8) and (mw >= 400.0))
        no_count = float(n_n + n_o)

        # CYP metabolic lability density (labile sites per heavy atom, minus F/CF3 blocking)
        labile = (
            counts["n_methyl"] + counts["o_methyl"] + counts["s_methyl"] + counts["benzylic_ch"]
            + counts["allylic_ch"] + 0.5 * counts["alpha_hetero_ch"] + counts["thioether"] + counts["ester"]
        )
        blockers = counts["aryl_F"] + counts["aliph_F"] + 2.0 * counts["cf3"] + counts["cyano"]
        metab_lability_density = (labile - 0.5 * blockers) / heavy

        # PAINS & Brenk alert counts
        n_pains = float(len(pains_cat.GetMatches(mol)))
        n_brenk = float(len(brenk_cat.GetMatches(mol)))

        # Murcko scaffold fraction
        try:
            scaf = MurckoScaffold.GetScaffoldForMol(mol)
            scaf_frac = float(scaf.GetNumHeavyAtoms()) / heavy if scaf is not None else 0.0
        except Exception:
            scaf_frac = 0.0

        # Intramolecular H-bond proxy: HBD & HBA pairs at topological distance 4 or 5 (5/6-membered ring closure)
        imhb = 0
        try:
            dm = Chem.GetDistanceMatrix(mol)
            donors = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8) and a.GetTotalNumHs() > 0]
            acc = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8)]
            for d_i in donors:
                for a_i in acc:
                    if d_i != a_i and dm[d_i, a_i] in (4.0, 5.0):
                        imhb += 1
        except Exception:
            imhb = 0

        # Gasteiger partial charge distribution
        q_min = q_max = q_std = q_span = q_abs_sum = 0.0
        try:
            AllChem.ComputeGasteigerCharges(mol)
            qs = [float(a.GetProp("_GasteigerCharge")) for a in mol.GetAtoms() if a.HasProp("_GasteigerCharge")]
            qs = [q for q in qs if np.isfinite(q)]
            if qs:
                qa = np.array(qs, dtype=np.float64)
                q_min, q_max, q_std = float(qa.min()), float(qa.max()), float(qa.std())
                q_span = q_max - q_min
                q_abs_sum = float(np.abs(qa).sum())
        except Exception:
            pass

        # Aromatic ring fraction & longest shortest-path diameter
        try:
            dm = Chem.GetDistanceMatrix(mol)
            diam = float(np.max(dm)) if dm.size else 0.0
        except Exception:
            diam = 0.0
        arom_frac = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / heavy

        extra = [
            float(basic_n), float(acid_g), is_basic, is_acidic, is_zwitt, is_neutral,
            cad_score, logd74_proxy, lipo_eff, polar_asa_ratio, pgp_rule4, no_count,
            labile, blockers, metab_lability_density, n_pains, n_brenk,
            scaf_frac, float(imhb), q_min, q_max, q_std, q_span, q_abs_sum,
            diam, arom_frac,
        ]
        out[i, n_smarts:] = np.array(extra, dtype=np.float32)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _build_etkdg_entropy_feats(all_ids: list[str], id_to_all: dict[str, int]) -> tuple[np.ndarray, list[str]]:
    et = pq.read_table(FEATURES_DIR / "etkdgv3" / "energies.parquet").to_pandas()
    n_all = len(all_ids)
    # 7 features: log1p(n_conf), boltz_entropy, eff_n_conf, rel_e_mean, rel_e_std, frac_lt_1kcal, frac_lt_3kcal, ff_e_min
    out = np.zeros((n_all, 8), dtype=np.float32)
    for lid, grp in et.groupby("ligand_id", sort=False):
        idx = id_to_all.get(lid)
        if idx is None:
            continue
        re = grp["rel_energy_kcal"].to_numpy(dtype=np.float64)
        fe = grp["ff_energy"].to_numpy(dtype=np.float64)
        w = np.exp(-np.clip(re, 0.0, 50.0) / KT_300K)
        p = w / max(w.sum(), 1e-12)
        ent = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
        out[idx] = [
            np.log1p(len(re)),
            ent,
            np.exp(ent),
            float(np.sum(p * re)),
            float(np.std(re)) if len(re) > 1 else 0.0,
            float(np.mean(re <= 1.0)),
            float(np.mean(re <= 3.0)),
            float(np.min(fe)),
        ]
    names = [
        "etkdg_log_nconf", "etkdg_boltz_entropy", "etkdg_eff_nconf", "etkdg_boltz_mean_rele",
        "etkdg_rele_std", "etkdg_frac_1kcal", "etkdg_frac_3kcal", "etkdg_min_ffe",
    ]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), names


def _build_gnina_selectivity_feats(all_ids: list[str], id_to_all: dict[str, int]) -> tuple[np.ndarray, list[str]]:
    df = pq.read_table(FEATURES_DIR / "gnina" / "scores.parquet").to_pandas()
    n_all = len(all_ids)
    # Pivot top-1 cnn_affinity & minimized_affinity + pose std per pocket_id
    df["pk"] = df["pdb_id"].astype(str) + "_" + df["pocket_id"].astype(str)
    pks = sorted(df["pk"].unique().tolist())
    pk_to_j = {pk: j for j, pk in enumerate(pks)}
    n_pk = len(pks)

    top_aff = np.full((n_all, n_pk), np.nan, dtype=np.float32)
    top_vs = np.full((n_all, n_pk), np.nan, dtype=np.float32)
    std_aff = np.zeros((n_all, n_pk), dtype=np.float32)

    g = df.groupby(["ligand_id", "pk"], sort=False).agg(
        aff_max=("cnn_affinity", "max"),
        vs_max=("cnn_vs", "max"),
        aff_std=("cnn_affinity", "std"),
    ).reset_index()
    for row in g.itertuples(index=False):
        idx = id_to_all.get(row.ligand_id)
        if idx is None:
            continue
        j = pk_to_j[row.pk]
        top_aff[idx, j] = float(row.aff_max)
        top_vs[idx, j] = float(row.vs_max)
        std_aff[idx, j] = float(row.aff_std) if np.isfinite(row.aff_std) else 0.0

    # Replace any missing pocket with row median
    rm_aff = np.nanmedian(top_aff, axis=1, keepdims=True)
    rm_aff = np.where(np.isfinite(rm_aff), rm_aff, 0.0)
    top_aff = np.where(np.isfinite(top_aff), top_aff, rm_aff)
    rm_vs = np.nanmedian(top_vs, axis=1, keepdims=True)
    rm_vs = np.where(np.isfinite(rm_vs), rm_vs, 0.0)
    top_vs = np.where(np.isfinite(top_vs), top_vs, rm_vs)

    # Row-centered pocket selectivity (removes generic MW/LogP docking size bias!)
    aff_mean = top_aff.mean(axis=1, keepdims=True)
    aff_std_row = np.maximum(top_aff.std(axis=1, keepdims=True), 1e-4)
    aff_z = (top_aff - aff_mean) / aff_std_row

    vs_mean = top_vs.mean(axis=1, keepdims=True)
    vs_z = (top_vs - vs_mean) / np.maximum(top_vs.std(axis=1, keepdims=True), 1e-4)

    # Group contrasts: CYP, PPB (HSA/AGP), hERG, Efflux (Pgp/BCRP), Renal (OAT/OCT/MATE)
    def _grp_max(substrs: tuple[str, ...]) -> np.ndarray:
        cols = [j for j, pk in enumerate(pks) if any(s in pk.lower() for s in substrs)]
        if not cols:
            return np.zeros(n_all, dtype=np.float32)
        return top_aff[:, cols].max(axis=1)

    cyp_max = _grp_max(("cyp",))
    ppb_max = _grp_max(("hsa", "agp", "alb"))
    herg_max = _grp_max(("herg", "kcnh2"))
    eff_max = _grp_max(("pgp", "mdr1", "bcrp", "abcg2"))
    ren_max = _grp_max(("oat", "oct", "mate"))
    contrasts = np.column_stack([
        cyp_max - aff_mean[:, 0],
        ppb_max - aff_mean[:, 0],
        herg_max - aff_mean[:, 0],
        eff_max - aff_mean[:, 0],
        ren_max - aff_mean[:, 0],
        cyp_max - ppb_max,
        herg_max - ppb_max,
        eff_max - cyp_max,
        ren_max - ppb_max,
        std_aff.mean(axis=1),
        std_aff.max(axis=1),
    ]).astype(np.float32)

    X = np.hstack([aff_z, vs_z, contrasts]).astype(np.float32)
    names = (
        [f"gnina_affz_{pk}" for pk in pks]
        + [f"gnina_vsz_{pk}" for pk in pks]
        + [
            "sel_cyp_vs_all", "sel_ppb_vs_all", "sel_herg_vs_all", "sel_eff_vs_all", "sel_ren_vs_all",
            "sel_cyp_vs_ppb", "sel_herg_vs_ppb", "sel_eff_vs_cyp", "sel_ren_vs_ppb",
            "gnina_pose_std_mean", "gnina_pose_std_max",
        ]
    )
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), names


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    all_ids = data["all_ids"]
    id_to_all = data["id_to_all"]
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()

    n_workers = 12
    chunks = [all_smis[i::n_workers] for i in range(n_workers)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_worker_smis, chunks))
    chem_X = np.zeros((len(all_smis), res[0].shape[1]), dtype=np.float32)
    for wi, block in enumerate(res):
        chem_X[wi::n_workers] = block
    chem_names = [nm for nm, _ in SMARTS_PATTERNS] + [
        "basic_n", "acid_g", "is_basic", "is_acidic", "is_zwitt", "is_neutral",
        "cad_score", "logd74_proxy", "lipo_eff", "polar_asa_ratio", "pgp_rule4", "no_count",
        "metab_labile", "metab_blockers", "metab_lability_density", "n_pains", "n_brenk",
        "scaf_frac", "imhb_count", "q_min", "q_max", "q_std", "q_span", "q_abs_sum",
        "mol_diam", "arom_frac",
    ]

    etk_X, etk_names = _build_etkdg_entropy_feats(all_ids, id_to_all)
    sel_X, sel_names = _build_gnina_selectivity_feats(all_ids, id_to_all)

    X = np.hstack([chem_X, etk_X, sel_X]).astype(np.float32)
    names = chem_names + etk_names + sel_names
    assert X.shape == (len(all_ids), len(names))
    assert np.isfinite(X).all()

    out_path = CACHE_DIR / "adme_domain_feats.npz"
    np.savez_compressed(out_path, X=X, names=np.array(names))
    print(f"Saved {out_path}: shape={X.shape} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Diagnostic Spearman |r| on non-novel training rows (never touching nov_824!)
    tr_non_nov = np.ones(len(data["train_ids"]), dtype=bool)
    tr_non_nov[data["novel_idx"]] = False
    idx_diag = np.flatnonzero(tr_non_nov)
    y_ev = data["y_eval"][idx_diag]
    targets = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_Inhibition"]
    for j, tname in enumerate(targets):
        mj = np.isfinite(y_ev[:, j])
        yv = y_ev[mj, j]
        corrs = []
        for f_i, fn in enumerate(names):
            xv = X[idx_diag[mj], f_i]
            if np.std(xv) > 1e-8:
                r = float(np.corrcoef(xv, yv)[0, 1])
                corrs.append((abs(r), r, fn))
        corrs.sort(reverse=True)
        top_s = ", ".join(f"{fn}={r:+.3f}" for _, r, fn in corrs[:6])
        print(f"  Top domain |r| on {tname:18s}: {top_s}", flush=True)


if __name__ == "__main__":
    main()
