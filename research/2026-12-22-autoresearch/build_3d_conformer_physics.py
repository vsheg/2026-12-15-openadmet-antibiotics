"""Build 3D Conformer-Ensemble & Chameleonic Physics Descriptors (`cache/adme_domain_3d_conf_feats.npz`, 9298 x 54).

100% molecule-intrinsic 3D physics computed strictly from precomputed MMFF94s ETKDGv3 multi-conformer SDFs
(`data/processed/etkdgv3/*.sdf` + `energies.parquet`, 96,668 conformers across all 9,298 molecules, ZERO labels!):
1. **3D FreeSASA & Chameleonic Polar Shielding (bRo5 Antibiotics & Macrocycles!):**
   - Exact Shrake-Rupley 3D SASA (`rdFreeSASA`): total SASA, **3D Polar SASA (`3D_PSA`: N/O + attached H)**,
     apolar SASA, aromatic SASA, halogen SASA, basic-N SASA, polar SASA fraction, **`3D_PSA / 2D_TPSA` burial ratio**,
     **Boltzmann mean / min / max / range (`delta_3D_PSA` = chameleonic shielding swing!)** across conformers!
2. **3D Intramolecular Hydrogen Bonds (IMHB -> Passive Permeability `MDCK` & P-gp Evasion!):**
   - Heavy-atom HBD–HBA pairs separated by >= 4 topological bonds with 3D distance `<= 3.2 A` (strong) & `<= 3.5 A` (weak):
     Boltzmann mean, min, max, std, **`exposed_HBD_3D = max(HBD - IMHB_32, 0)`**, and `IMHB_frac = IMHB_32 / max(HBD, 1)`!
3. **3D Cavalli/hERG Pharmacophore Geometry (True 3D Angstroms, not 2D bonds!):**
   - Boltzmann-weighted `basic_N <-> aromatic_centroid` 3D Euclidean min/mean/std distance, count & fraction in the
     canonical `4.5–7.5 A` hERG pore-blocking window, plus 3D `arom_centroid <-> arom_centroid` max span!
   - 3D **Amphiphilic Dipole Separation**: 3D Euclidean distance between polar (N,O) and lipophilic (C,S,halogens) centroids!
4. **3D Shape & Conformational Thermodynamics (`energies.parquet`, Boltzmann 300K):**
   - `Rg` (mean/min/max/std), `PBF` (3D non-planarity mean/max), `NPR1`, `NPR2`, `Asphericity`, `Eccentricity`,
     `SpherocityIndex`, `3D_max_span` (mean/min/max/range), `n_confs`, `min_ff_E`, `gap_E01`, `boltz_mean_relE`,
     `boltz_std_relE`, `conf_entropy_S`, `eff_n_confs = exp(S)`, `n_within_1kcal`, `n_within_3kcal`!
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Lipinski, rdFreeSASA, rdMolDescriptors

from eval_utils import CACHE_DIR, load_canonical_data
from src.config import CONFORMERS_DIR, FEATURES_DIR

RDLogger.DisableLog("rdApp.*")
KT_300K = 0.596161

BASIC_N_SMARTS = Chem.MolFromSmarts("[#7;+,$([NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*)]);!$([N+](=O)[O-])]")
HBD_SMARTS = Chem.MolFromSmarts("[!#6;!H0]")
HBA_SMARTS = Chem.MolFromSmarts("[$([O,S;H1;v2]-[!$(*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=!@[O,N,P,S])]),$([nH0,o,s;+0])]")

FEAT_NAMES = [
    # Thermodynamics (9)
    "n_confs", "min_ff_E", "gap_E01", "boltz_mean_relE", "boltz_std_relE",
    "conf_entropy_S", "eff_n_confs", "n_within_1kcal", "n_within_3kcal",
    # 3D SASA & Chameleonic Polar Shielding (15)
    "sasa_total_bmean", "sasa_total_std", "sasa_psa_bmean", "sasa_psa_min", "sasa_psa_max", "sasa_psa_swing",
    "sasa_apolar_bmean", "sasa_arom_bmean", "sasa_hal_bmean", "sasa_basicN_bmean",
    "sasa_psa_frac_bmean", "sasa_psa_frac_min", "psa3d_to_tpsa_bmean", "psa3d_to_tpsa_min", "sasa_apolar_to_psa",
    # 3D IMHB (6)
    "imhb32_bmean", "imhb32_max", "imhb32_std", "imhb35_bmean", "exposed_hbd_3d", "imhb_frac_hbd",
    # 3D Shape & Folding (15)
    "rg_bmean", "rg_min", "rg_max", "rg_range", "rg_std",
    "pbf_bmean", "pbf_max", "npr1_bmean", "npr2_bmean", "asphericity_bmean",
    "eccentricity_bmean", "spherocity_bmean", "span3d_bmean", "span3d_min", "span3d_swing",
    # 3D Amphiphilic & Cavalli hERG Pharmacophore Geometry (9)
    "amphiphile_dist_bmean", "amphiphile_dist_std", "amphiphile_rel_rg",
    "herg3d_min_d_bmean", "herg3d_mean_d_bmean", "herg3d_min_d_std",
    "herg3d_pairs_45_75_bmean", "herg3d_frac_45_75_bmean", "arom3d_max_span_bmean",
]


def _process_one(args: tuple[str, list[tuple[float, float]]]) -> np.ndarray:
    lid, e_list = args
    out = np.full(len(FEAT_NAMES), np.nan, dtype=np.float32)
    sdf = CONFORMERS_DIR / f"{lid}.sdf"
    if not sdf.exists():
        return out
    suppl = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=True)
    mols = [m for m in suppl if m is not None and m.GetNumConformers() > 0]
    if not mols:
        return out

    n_c = len(mols)
    # Match energies from energies.parquet (or uniform fallback if length mismatch)
    if len(e_list) >= n_c:
        ff_e = np.array([e_list[i][0] for i in range(n_c)], dtype=np.float64)
        rel_e = np.array([e_list[i][1] for i in range(n_c)], dtype=np.float64)
    else:
        ff_e = np.zeros(n_c, dtype=np.float64)
        rel_e = np.zeros(n_c, dtype=np.float64)

    ew = np.exp(-np.clip(rel_e, 0.0, 50.0) / KT_300K)
    bw = ew / max(float(ew.sum()), 1e-12)
    s_ent = float(-np.sum(bw * np.log(np.maximum(bw, 1e-12))))
    sr = np.sort(rel_e)
    gap01 = float(sr[1] - sr[0]) if n_c >= 2 else 0.0
    b_re = float(np.sum(bw * rel_e))
    b_re_std = float(np.sqrt(max(np.sum(bw * (rel_e - b_re) ** 2), 0.0)))

    # Precompute topology once on mol 0
    m0 = mols[0]
    m0_nh = Chem.RemoveHs(m0)
    tpsa_2d = max(float(rdMolDescriptors.CalcTPSA(m0_nh)), 1.0)
    hbd_2d = float(Lipinski.NumHDonors(m0_nh))

    # Atom classification on H-explicit mol0 (all conformers share exact atom ordering!)
    n_at = m0.GetNumAtoms()
    is_heavy = np.array([a.GetAtomicNum() > 1 for a in m0.GetAtoms()], dtype=bool)
    heavy_idx = np.flatnonzero(is_heavy)
    is_polar = np.zeros(n_at, dtype=bool)
    is_arom = np.zeros(n_at, dtype=bool)
    is_hal = np.zeros(n_at, dtype=bool)
    is_lipo = np.zeros(n_at, dtype=bool)
    for a in m0.GetAtoms():
        i = a.GetIdx()
        z = a.GetAtomicNum()
        if z in (7, 8):
            is_polar[i] = True
        elif z == 1:
            nbs = a.GetNeighbors()
            if nbs and nbs[0].GetAtomicNum() in (7, 8):
                is_polar[i] = True
        if a.GetIsAromatic():
            is_arom[i] = True
        if z in (9, 17, 35, 53):
            is_hal[i] = True
        if z in (6, 16, 9, 17, 35, 53):
            is_lipo[i] = True

    basic_set = {t[0] for t in m0.GetSubstructMatches(BASIC_N_SMARTS)}
    is_basic = np.array([i in basic_set for i in range(n_at)], dtype=bool)
    basic_idx = np.flatnonzero(is_basic)

    # Aromatic rings (heavy-atom indices) via polynomial SymmSSSR
    arom_rings = []
    for r in Chem.GetSymmSSSR(m0):
        ri = list(r)
        if all(m0.GetAtomWithIdx(idx).GetIsAromatic() for idx in ri):
            arom_rings.append(ri)

    # IMHB candidate heavy-atom pairs (HBD heavy atom <-> HBA heavy atom separated by >= 4 bonds)
    dm_top = Chem.GetDistanceMatrix(m0)
    hbd_atoms = [t[0] for t in m0.GetSubstructMatches(HBD_SMARTS) if m0.GetAtomWithIdx(t[0]).GetAtomicNum() in (7, 8)]
    hba_atoms = [t[0] for t in m0.GetSubstructMatches(HBA_SMARTS) if m0.GetAtomWithIdx(t[0]).GetAtomicNum() in (7, 8)]
    imhb_pairs = []
    seen_p = set()
    for d_i in hbd_atoms:
        for a_i in hba_atoms:
            if d_i == a_i:
                continue
            key = (min(d_i, a_i), max(d_i, a_i))
            if key not in seen_p and dm_top[d_i, a_i] >= 4.0:
                seen_p.add(key)
                imhb_pairs.append((d_i, a_i))

    radii = rdFreeSASA.classifyAtoms(m0)
    polar_heavy = np.array([a.GetAtomicNum() in (7, 8) for a in m0.GetAtoms()], dtype=bool)
    lipo_heavy = is_lipo & is_heavy

    # Per-conformer arrays
    sasa_tot = np.zeros(n_c, dtype=np.float64)
    sasa_psa = np.zeros(n_c, dtype=np.float64)
    sasa_apo = np.zeros(n_c, dtype=np.float64)
    sasa_aro = np.zeros(n_c, dtype=np.float64)
    sasa_hal = np.zeros(n_c, dtype=np.float64)
    sasa_bas = np.zeros(n_c, dtype=np.float64)
    imhb32 = np.zeros(n_c, dtype=np.float64)
    imhb35 = np.zeros(n_c, dtype=np.float64)
    rg = np.zeros(n_c, dtype=np.float64)
    pbf = np.zeros(n_c, dtype=np.float64)
    npr1 = np.zeros(n_c, dtype=np.float64)
    npr2 = np.zeros(n_c, dtype=np.float64)
    asph = np.zeros(n_c, dtype=np.float64)
    ecc = np.zeros(n_c, dtype=np.float64)
    sph = np.zeros(n_c, dtype=np.float64)
    span3d = np.zeros(n_c, dtype=np.float64)
    amph = np.zeros(n_c, dtype=np.float64)
    h_mind = np.full(n_c, 15.0, dtype=np.float64)
    h_meand = np.full(n_c, 15.0, dtype=np.float64)
    h_p45 = np.zeros(n_c, dtype=np.float64)
    h_f45 = np.zeros(n_c, dtype=np.float64)
    a_span = np.zeros(n_c, dtype=np.float64)

    for ci, mc in enumerate(mols):
        if mc.GetNumAtoms() != n_at:
            continue
        pos = mc.GetConformer().GetPositions()
        # 1. Exact 3D FreeSASA (fast C++ Shrake-Rupley!)
        tot_s = float(rdFreeSASA.CalcSASA(mc, radii))
        at_s = np.array([mc.GetAtomWithIdx(i).GetDoubleProp("SASA") for i in range(n_at)], dtype=np.float64)
        sasa_tot[ci] = tot_s
        sasa_psa[ci] = float(at_s[is_polar].sum())
        sasa_apo[ci] = max(tot_s - sasa_psa[ci], 0.0)
        sasa_aro[ci] = float(at_s[is_arom].sum())
        sasa_hal[ci] = float(at_s[is_hal].sum())
        sasa_bas[ci] = float(at_s[is_basic].sum())

        # 2. 3D IMHB counts
        if imhb_pairs:
            d3 = np.array([np.linalg.norm(pos[u] - pos[v]) for u, v in imhb_pairs], dtype=np.float64)
            imhb32[ci] = float((d3 <= 3.2).sum())
            imhb35[ci] = float((d3 <= 3.5).sum())

        # 3. 3D RDKit shape descriptors (on H-stripped copy? No, works directly on 3D mol!)
        try:
            rg[ci] = float(rdMolDescriptors.CalcRadiusOfGyration(mc))
            pbf[ci] = float(rdMolDescriptors.CalcPBF(mc))
            npr1[ci] = float(rdMolDescriptors.CalcNPR1(mc))
            npr2[ci] = float(rdMolDescriptors.CalcNPR2(mc))
            asph[ci] = float(rdMolDescriptors.CalcAsphericity(mc))
            ecc[ci] = float(rdMolDescriptors.CalcEccentricity(mc))
            sph[ci] = float(rdMolDescriptors.CalcSpherocityIndex(mc))
        except Exception:
            pass

        # 3D heavy-atom max span
        hp = pos[heavy_idx]
        if len(hp) >= 2:
            diff = hp[:, None, :] - hp[None, :, :]
            span3d[ci] = float(np.sqrt(np.max(np.sum(diff * diff, axis=-1))))

        # 4. 3D Amphiphilic centroid separation
        if polar_heavy.any() and lipo_heavy.any():
            amph[ci] = float(np.linalg.norm(pos[polar_heavy].mean(axis=0) - pos[lipo_heavy].mean(axis=0)))

        # 5. 3D Cavalli hERG pharmacophore geometry (basic_N <-> aromatic ring centroids)
        if arom_rings:
            cents = np.array([pos[r].mean(axis=0) for r in arom_rings], dtype=np.float64)
            if len(cents) >= 2:
                dc = cents[:, None, :] - cents[None, :, :]
                a_span[ci] = float(np.sqrt(np.max(np.sum(dc * dc, axis=-1))))
            if len(basic_idx) > 0:
                bp = pos[basic_idx]
                db = np.sqrt(np.sum((bp[:, None, :] - cents[None, :, :]) ** 2, axis=-1)).ravel()
                h_mind[ci] = float(db.min())
                h_meand[ci] = float(db.mean())
                in_win = (db >= 4.5) & (db <= 7.5)
                h_p45[ci] = float(in_win.sum())
                h_f45[ci] = float(in_win.mean())

    def _bm(x):
        return float(np.sum(bw * x))

    def _bstd(x):
        mu = _bm(x)
        return float(np.sqrt(max(np.sum(bw * (x - mu) ** 2), 0.0)))

    psa_bm = _bm(sasa_psa)
    psa_min = float(sasa_psa.min())
    psa_max = float(sasa_psa.max())
    tot_bm = max(_bm(sasa_tot), 1.0)
    psa_frac_arr = sasa_psa / np.maximum(sasa_tot, 1.0)
    imhb32_bm = _bm(imhb32)
    rg_bm = max(_bm(rg), 1e-3)

    vals = [
        float(n_c), float(ff_e.min()), gap01, b_re, b_re_std,
        s_ent, float(math.exp(s_ent)), float((rel_e <= 1.0).sum()), float((rel_e <= 3.0).sum()),
        tot_bm, _bstd(sasa_tot), psa_bm, psa_min, psa_max, psa_max - psa_min,
        _bm(sasa_apo), _bm(sasa_aro), _bm(sasa_hal), _bm(sasa_bas),
        _bm(psa_frac_arr), float(psa_frac_arr.min()), psa_bm / tpsa_2d, psa_min / tpsa_2d, _bm(sasa_apo) / max(psa_bm, 1.0),
        imhb32_bm, float(imhb32.max()), _bstd(imhb32), _bm(imhb35), max(hbd_2d - imhb32_bm, 0.0), imhb32_bm / max(hbd_2d, 1.0),
        rg_bm, float(rg.min()), float(rg.max()), float(rg.max() - rg.min()), _bstd(rg),
        _bm(pbf), float(pbf.max()), _bm(npr1), _bm(npr2), _bm(asph),
        _bm(ecc), _bm(sph), _bm(span3d), float(span3d.min()), float(span3d.max() - span3d.min()),
        _bm(amph), _bstd(amph), _bm(amph) / rg_bm,
        _bm(h_mind), _bm(h_meand), _bstd(h_mind),
        _bm(h_p45), _bm(h_f45), _bm(a_span),
    ]
    return np.asarray(vals, dtype=np.float32)


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    all_ids = data["all_ids"]

    et = pq.read_table(FEATURES_DIR / "etkdgv3" / "energies.parquet")
    e_map: dict[str, list[tuple[float, float]]] = {}
    for lid, fe, re_ in zip(et["ligand_id"].to_pylist(), et["ff_energy"].to_pylist(), et["rel_energy_kcal"].to_pylist(), strict=True):
        e_map.setdefault(lid, []).append((float(fe), float(re_)))

    tasks = [(lid, e_map.get(lid, [])) for lid in all_ids]
    print(f"Extracting 3D Conformer-Ensemble Physics (FreeSASA + 3D-PSA + IMHB + Cavalli hERG + Shape) for {len(tasks):,} mols on 16 cores...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        rows = list(ex.map(_process_one, tasks, chunksize=32))
    X = np.vstack(rows).astype(np.float32)
    n_ok = int(np.isfinite(X[:, 0]).sum())
    print(f"Done in {time.monotonic()-t0:.1f}s! shape={X.shape}, ok={n_ok}/{len(all_ids)}", flush=True)

    # Quick univariate Spearman correlation diagnostic on train_6509 (ZERO fitting!)
    from scipy.stats import spearmanr
    from eval_utils import ALL_REG_TARGETS
    n_tr = len(data["train_ids"])
    y = data["y_eval"]
    for j, tgt in enumerate(ALL_REG_TARGETS):
        m = np.isfinite(y[:, j])
        cs = []
        for fi, fn in enumerate(FEAT_NAMES):
            fv = X[:n_tr, fi]
            mf = m & np.isfinite(fv)
            if mf.sum() > 100 and np.std(fv[mf]) > 1e-6:
                r = float(spearmanr(fv[mf], y[mf, j]).statistic)
                if np.isfinite(r):
                    cs.append((r, fn))
        cs.sort(key=lambda z: -abs(z[0]))
        print(f"  3D-Conf top-4 {tgt:18s}: {', '.join(f'{n}={r:+.3f}' for r, n in cs[:4])}", flush=True)

    out = CACHE_DIR / "adme_domain_3d_conf_feats.npz"
    np.savez_compressed(out, X=X, names=np.array(FEAT_NAMES))
    print(f"Saved {out.name}", flush=True)


if __name__ == "__main__":
    main()
