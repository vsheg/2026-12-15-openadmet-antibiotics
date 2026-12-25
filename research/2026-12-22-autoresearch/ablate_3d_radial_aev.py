"""Zero-Download 3D ANI-2x Protein-Ligand Radial AEV Extraction & Strict 7-Fold Ablation (100% CPU, 100% Offline).

Reuses the exact `oxpig/AEV-PLIG` radial AEV engine (`RcR=5.1 A`, `EtaR=19.7`, `16` ANI-2x shifts x `22` PDB protein
atom types = `352` continuous sub-Angstrom 3D contact dims per heavy atom) across ALL 15 docked ADME/Tox pockets,
pools `(sum, max)` per molecule (`704` dims/pocket), caches `cache/aev_radial_15pk.npz` (float16), and immediately runs
a controlled 7-fold UPGMA ablation vs `Boltz-2 + Chai-1 + 3D phys` to enforce our hard minimum-gain gate!
"""

from __future__ import annotations

import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
from rdkit import Chem, RDLogger
from sklearn.metrics import log_loss, matthews_corrcoef

import extract_aev_plig_features as aev_mod
from eval_utils import ALL_REG_TARGETS, CACHE_DIR
from feature_store import load_all_feature_blocks
from src.config import GNINA_POSES_DIR, RECEPTORS_DIR
from train_boltz2_specialists import B2_TARGET_PK, _svd_std_block
from wave_f_utils import evaluate_upgma7f_quad, format_quad_line, load_upgma7f_data, wave_f_invert_y, wave_f_transform_y

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

_P_XYZ: np.ndarray | None = None
_P_TYP: np.ndarray | None = None
_P_DIR: Path | None = None


def _aev_pool_one(lid: str):
    sdf = _P_DIR / f"{lid}.sdf"
    if not sdf.exists():
        return None
    suppl = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=True)
    lig = None
    for cand in suppl:
        if cand is not None and cand.GetNumConformers() > 0:
            lig = cand
            break
    if lig is None:
        return None
    conf = lig.GetConformer()
    heavy = [a.GetIdx() for a in lig.GetAtoms() if a.GetSymbol() != "H"]
    if not heavy:
        return None
    lig_xyz = np.empty((len(heavy), 3), dtype=np.float32)
    for ci, ai in enumerate(heavy):
        p = conf.GetAtomPosition(ai)
        lig_xyz[ci] = (p.x, p.y, p.z)
    cut_box = aev_mod.RCR + 0.1
    lo = lig_xyz.min(axis=0) - cut_box
    hi = lig_xyz.max(axis=0) + cut_box
    m_box = (
        (_P_XYZ[:, 0] > lo[0]) & (_P_XYZ[:, 0] < hi[0])
        & (_P_XYZ[:, 1] > lo[1]) & (_P_XYZ[:, 1] < hi[1])
        & (_P_XYZ[:, 2] > lo[2]) & (_P_XYZ[:, 2] < hi[2])
    )
    p_xyz = _P_XYZ[m_box]
    p_typ = _P_TYP[m_box]
    aevs = np.zeros((len(heavy), 22, 16), dtype=np.float32)
    if len(p_xyz) > 0:
        diff = lig_xyz[:, None, :] - p_xyz[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=-1))
        li, pj = np.nonzero((dists > 1e-6) & (dists <= aev_mod.RCR))
        if len(li) > 0:
            d_v = dists[li, pj][:, None]
            fc = 0.5 * np.cos(d_v * (np.pi / aev_mod.RCR)) + 0.5
            rad = (0.25 * np.exp(-aev_mod.ETA_R * (d_v - aev_mod.RS_R[None, :]) ** 2) * fc).astype(np.float32)
            np.add.at(aevs, (li, p_typ[pj]), rad)
    flat = aevs.reshape(len(heavy), 352)
    return np.concatenate([flat.sum(axis=0), flat.max(axis=0)]).astype(np.float16)


def extract_or_load_15pk(all_ids: list[str]) -> dict[str, np.ndarray]:
    global _P_XYZ, _P_TYP, _P_DIR
    out_p = CACHE_DIR / "aev_radial_15pk.npz"
    if out_p.exists():
        d = np.load(out_p)
        return {k: d[k].astype(np.float32) for k in d.files}

    t0 = time.monotonic()
    atom_keys = aev_mod.AEV_DIR / "data" / "PDB_Atom_Keys.csv"
    res_dict = {}
    for pk in aev_mod.ALL_15_POCKETS:
        tp = time.monotonic()
        pdb = RECEPTORS_DIR / pk / "receptor.pdb"
        pdir = GNINA_POSES_DIR / pk
        _P_XYZ, _P_TYP, _ = aev_mod._load_receptor_atoms(pdb, atom_keys)
        _P_DIR = pdir
        with ProcessPoolExecutor(max_workers=16) as ex:
            rows = list(ex.map(_aev_pool_one, all_ids, chunksize=128))
        mat = np.zeros((len(all_ids), 704), dtype=np.float16)
        ok = 0
        for i, r in enumerate(rows):
            if r is not None:
                mat[i] = r
                ok += 1
        res_dict[pk] = mat
        print(f"  [3D Radial-AEV {pk:14s}] ok={ok}/{len(all_ids)} ({time.monotonic()-tp:.1f}s)", flush=True)
    np.savez_compressed(out_p, **res_dict)
    print(f"Saved {out_p.name} across {len(res_dict)} pockets ({time.monotonic()-t0:.1f}s)", flush=True)
    return {k: v.astype(np.float32) for k, v in res_dict.items()}


def main() -> None:
    data = load_upgma7f_data()
    aev_pk = extract_or_load_15pk(data["all_ids"])
    feats = load_all_feature_blocks(data, include_oneadmet=False)

    # Controlled 7-fold ablation: Base (RDKit2D + adme_domain + Boltz2 + Chai1) vs + 3D Radial-AEV SVD!
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval = data["y_eval"]

    base_parts = [feats["rdkit_2d"], feats["adme_domain"], feats["boltz2_scores_all"]]
    if "chai1_scores_all" in feats:
        base_parts.append(feats["chai1_scores_all"])
    X_base = np.hstack(base_parts).astype(np.float32)
    b2_all_emb = np.hstack([feats[k] for k in sorted(feats) if k.startswith("boltz2_emb_")]).astype(np.float32)
    aev_all_mat = np.hstack([aev_pk[pk] for pk in aev_mod.ALL_15_POCKETS]).astype(np.float32)

    oof_base = np.full((n_tr, 5), np.nan, dtype=np.float32)
    oof_plus = np.full((n_tr, 5), np.nan, dtype=np.float32)

    for k in range(n_folds):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        b2_tr, b2_va, _ = _svd_std_block(b2_all_emb, tr_idx, va_idx, te_idx, nc=48, seed=101 + k)
        ae_tr, ae_va, _ = _svd_std_block(aev_all_mat, tr_idx, va_idx, te_idx, nc=48, seed=201 + k)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            t_pks = [pk for pk in B2_TARGET_PK[tgt] if pk in aev_pk]
            at_tr, at_va, _ = _svd_std_block(np.hstack([aev_pk[pk] for pk in t_pks]).astype(np.float32), tr_idx, va_idx, te_idx, nc=32, seed=301 + k + j)

            xb_tr = np.hstack([X_base[tr_idx], b2_tr])
            xb_va = np.hstack([X_base[va_idx], b2_va])
            xp_tr = np.hstack([xb_tr, ae_tr, at_tr])
            xp_va = np.hstack([xb_va, ae_va, at_va])

            mj = np.isfinite(y_eval[tr_idx, j])
            y_t, tfm = wave_f_transform_y(y_eval[tr_idx, j][mj], j=j, seed=401 + k + j)

            m0 = lgb.LGBMRegressor(objective="regression_l1", n_estimators=450, learning_rate=0.03, num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.4, n_jobs=16, random_state=42 + k + j, verbose=-1)
            m0.fit(xb_tr[mj], y_t)
            oof_base[va_idx, j] = wave_f_invert_y(m0.predict(xb_va), tfm, j)

            m1 = lgb.LGBMRegressor(objective="regression_l1", n_estimators=450, learning_rate=0.03, num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.4, n_jobs=16, random_state=42 + k + j, verbose=-1)
            m1.fit(xp_tr[mj], y_t)
            oof_plus[va_idx, j] = wave_f_invert_y(m1.predict(xp_va), tfm, j)

    q0 = evaluate_upgma7f_quad(oof_base, data)
    q1 = evaluate_upgma7f_quad(oof_plus, data)
    print("\n=== Controlled 7-Fold 3D Radial-AEV Ablation (Gate: >= -0.005 MA-RAE or >= -0.010 single endpoint!) ===", flush=True)
    print(format_quad_line("Base (Boltz2+Chai1+3D)", q0), flush=True)
    print(format_quad_line("+ 3D Radial-AEV (15pk)", q1), flush=True)
    d_tw = q1["TestIW"]["MA_RAE"] - q0["TestIW"]["MA_RAE"]
    d_hi = q1["HiIW"]["MA_RAE"] - q0["HiIW"]["MA_RAE"]
    d_nv = q1["Nov824"]["MA_RAE"] - q0["Nov824"]["MA_RAE"]
    print(f"  Delta: TestIW={d_tw:+.4f} | HiIW={d_hi:+.4f} | Nov824={d_nv:+.4f}", flush=True)


if __name__ == "__main__":
    main()
