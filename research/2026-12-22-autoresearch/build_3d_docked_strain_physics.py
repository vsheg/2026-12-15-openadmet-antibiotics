"""Build 3D Docked-Pose Strain & Bound-vs-Vacuum Induced-Fit Physics (`cache/adme_domain_3d_dock_feats.npz`, 9298 x 30).

For 5 key physiological pockets (CYP3A4, hERG_KCNH2, Pgp_ABCB1, HSA_ALB_Site1, MATE1_SLC47A1), computes
100% molecule+pose-intrinsic 3D physical quantities missing from docking scores (ZERO labels!):
1. `log1p_strain_kcal`: single-point MMFF94s energy of bound GNINA pose minus global minimum vacuum ETKDGv3 energy
   (clamped >= 0, log1p-compressed) — physical ligand conformational strain penalty upon pocket binding!
2. `d_rg`: `Rg(bound) - Rg(vac_bmean)` (conformational compaction vs unfolding in pocket)
3. `d_span3d`: `span3d(bound) - span3d(vac_bmean)` (elongation inside hERG pore / CYP3A4 / P-gp)
4. `d_pbf`: `PBF(bound) - PBF(vac_bmean)` (flattening for pi-stacking against hERG Tyr652/Phe656 or CYP3A4 heme!)
5. `d_imhb`: `IMHB_32(vac_bmean) - IMHB_32(bound)` (intramolecular H-bonds broken upon binding!)
6. `rg_dock`: raw bound-pose 3D radius of gyration.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

from eval_utils import ALL_REG_TARGETS, CACHE_DIR, load_canonical_data
from src.config import GNINA_POSES_DIR

RDLogger.DisableLog("rdApp.*")
POCKETS = ("CYP3A4", "hERG_KCNH2", "Pgp_ABCB1", "HSA_ALB_Site1", "MATE1_SLC47A1")
HBD_SMARTS = Chem.MolFromSmarts("[!#6;!H0]")
HBA_SMARTS = Chem.MolFromSmarts("[$([O,S;H1;v2]-[!$(*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=!@[O,N,P,S])]),$([nH0,o,s;+0])]")


def _one_mol(args: tuple[str, float, float, float, float, float]) -> np.ndarray:
    lid, vac_e, vac_rg, vac_span, vac_pbf, vac_imhb = args
    out = np.full(len(POCKETS) * 6, np.nan, dtype=np.float32)
    for pi, pk in enumerate(POCKETS):
        sdf = GNINA_POSES_DIR / pk / f"{lid}.sdf"
        if not sdf.exists():
            continue
        suppl = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=True)
        m = None
        for cand in suppl:
            if cand is not None and cand.GetNumConformers() > 0:
                m = cand
                break
        if m is None:
            continue
        # Unconditionally add all missing hydrogens with 3D coordinates (71% of GNINA SDFs contain polar-only Hs!)
        # so MMFF94s single-point energy, Rg, and PBF match all-H ETKDGv3 vacuum conformers apples-to-apples!
        mh = Chem.AddHs(m, addCoords=True)
        try:
            mp = AllChem.MMFFGetMoleculeProperties(mh, mmffVariant="MMFF94s")
            e_strain = np.nan
            if mp is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mh, mp)
                if ff is not None and np.isfinite(vac_e):
                    e_dock = float(ff.CalcEnergy())
                    if np.isfinite(e_dock) and abs(e_dock) < 1e5:
                        e_strain = float(np.log1p(max(e_dock - vac_e, 0.0)))
        except Exception:
            e_strain = np.nan

        try:
            rg_d = float(rdMolDescriptors.CalcRadiusOfGyration(mh))
            pbf_d = float(rdMolDescriptors.CalcPBF(mh))
        except Exception:
            rg_d, pbf_d = np.nan, np.nan

        pos = m.GetConformer().GetPositions()
        h_idx = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
        span_d = np.nan
        if len(h_idx) >= 2:
            hp = pos[h_idx]
            diff = hp[:, None, :] - hp[None, :, :]
            span_d = float(np.sqrt(np.max(np.sum(diff * diff, axis=-1))))

        # Bound-pose IMHB count
        dm_top = Chem.GetDistanceMatrix(m)
        hbds = [t[0] for t in m.GetSubstructMatches(HBD_SMARTS) if m.GetAtomWithIdx(t[0]).GetAtomicNum() in (7, 8)]
        hbas = [t[0] for t in m.GetSubstructMatches(HBA_SMARTS) if m.GetAtomWithIdx(t[0]).GetAtomicNum() in (7, 8)]
        imhb_d = 0.0
        seen = set()
        for u in hbds:
            for v in hbas:
                if u == v:
                    continue
                k_ = (min(u, v), max(u, v))
                if k_ not in seen and dm_top[u, v] >= 4.0:
                    seen.add(k_)
                    if float(np.linalg.norm(pos[u] - pos[v])) <= 3.2:
                        imhb_d += 1.0

        base = pi * 6
        out[base + 0] = e_strain
        out[base + 1] = rg_d - vac_rg if (np.isfinite(rg_d) and np.isfinite(vac_rg)) else np.nan
        out[base + 2] = span_d - vac_span if (np.isfinite(span_d) and np.isfinite(vac_span)) else np.nan
        out[base + 3] = pbf_d - vac_pbf if (np.isfinite(pbf_d) and np.isfinite(vac_pbf)) else np.nan
        out[base + 4] = vac_imhb - imhb_d if np.isfinite(vac_imhb) else np.nan
        out[base + 5] = rg_d
    return out


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    all_ids = data["all_ids"]
    c3 = np.load(CACHE_DIR / "adme_domain_3d_conf_feats.npz", allow_pickle=True)
    X3 = c3["X"]
    n3 = [str(x) for x in c3["names"]]
    idx_e = n3.index("min_ff_E")
    idx_rg = n3.index("rg_bmean")
    idx_sp = n3.index("span3d_bmean")
    idx_pbf = n3.index("pbf_bmean")
    idx_im = n3.index("imhb32_bmean")

    tasks = [
        (lid, float(X3[i, idx_e]), float(X3[i, idx_rg]), float(X3[i, idx_sp]), float(X3[i, idx_pbf]), float(X3[i, idx_im]))
        for i, lid in enumerate(all_ids)
    ]
    print(f"Extracting 3D Docked Strain & Induced-Fit Physics across {len(POCKETS)} pockets x {len(tasks):,} mols on 16 cores...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        rows = list(ex.map(_one_mol, tasks, chunksize=32))
    X = np.vstack(rows).astype(np.float32)

    names = []
    for pk in POCKETS:
        names.extend([f"{pk}_strain_log1p", f"{pk}_dRg", f"{pk}_dSpan", f"{pk}_dPBF", f"{pk}_dIMHB", f"{pk}_Rg_dock"])
    ok_frac = float(np.isfinite(X[:, 0]).mean())
    print(f"Done in {time.monotonic()-t0:.1f}s! shape={X.shape}, strain_finite={100*ok_frac:.1f}%", flush=True)

    from scipy.stats import spearmanr
    n_tr = len(data["train_ids"])
    y = data["y_eval"]
    for j, tgt in enumerate(ALL_REG_TARGETS):
        m = np.isfinite(y[:, j])
        cs = []
        for fi, fn in enumerate(names):
            fv = X[:n_tr, fi]
            mf = m & np.isfinite(fv)
            if mf.sum() > 100 and np.std(fv[mf]) > 1e-6:
                r = float(spearmanr(fv[mf], y[mf, j]).statistic)
                if np.isfinite(r):
                    cs.append((r, fn))
        cs.sort(key=lambda z: -abs(z[0]))
        print(f"  3D-Dock top-3 {tgt:18s}: {', '.join(f'{n}={r:+.3f}' for r, n in cs[:3])}", flush=True)

    out = CACHE_DIR / "adme_domain_3d_dock_feats.npz"
    np.savez_compressed(out, X=X, names=np.array(names))
    print(f"Saved {out.name}", flush=True)


if __name__ == "__main__":
    main()
