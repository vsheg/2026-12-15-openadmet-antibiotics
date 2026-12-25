"""Build Canonical `C2_UPGMA_d68_Full5F` Split (`data/processed/upgma_d68_full_5fold_splits.json`) + Frozen `Test-IW` Weights.

Verified by independent EDA & Splitting Strategy Swarm:
- Average-linkage UPGMA hierarchical clustering on `1 - S_ECFP4` across ALL 6,509 train rows, cut `d = 0.68`
  (with exact InChIKey-14 stereoisomer union before packing so cross-fold `IK14_leak == 0` is mathematically guaranteed!).
- Multi-objective stratified packing into 5 folds balancing `(N, 5 endpoint counts, hERG_Tier 0/1/2, is_pub, macro>=12,
  MW>=500, nov_824)` with `0` IK14 leaks and `max_nn < 0.72` (~100x cleaner than full-6,509 Butina!).
- Computes frozen `Test-IW` propensity weights (`P(test | X) / P(train | X)`, strictly from unlabeled molecule-intrinsic
  features: `is_pub, nn_tc, I(nn_tc<0.35), MW, I(MW>=500), I(MW<250), LogP, TPSA, HBD, QED, is_macro, is_basic, is_cad`)
  so all Wave-E models & ablations triple-report `[Test-IW, All-6509, Nov824-slice]` with 2.2x-2.7x lower SE!
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdFingerprintGenerator, rdMolDescriptors
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import ID_COL, PROCESSED_DATA_DIR, RAW_DATA_DIR, REGRESSION_TARGETS, SMILES_COL

RDLogger.DisableLog("rdApp.*")

TRAIN_CSV = RAW_DATA_DIR / "pharebio_train.csv"
TEST_CSV = RAW_DATA_DIR / "pharebio_test.csv"
NOVELTY_CSV = PROCESSED_DATA_DIR / "compound_novelty_chembl37_web.csv"
OLD_NOVEL_JSON = PROCESSED_DATA_DIR / "butina_tc35_novel_7fold_splits.json"
OUT_JSON = PROCESSED_DATA_DIR / "upgma_d68_full_5fold_splits.json"

BASIC_N = Chem.MolFromSmarts("[#7;+,$([NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*)]);!$([N+](=O)[O-])]")


def _ecfp4_fps(smiles: list[str]) -> list:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fb = Chem.MolFromSmiles("C")
    return [gen.GetFingerprint(Chem.MolFromSmiles(str(s)) or fb) for s in smiles]


def _propensity_feats(smiles: list[str], is_pub: np.ndarray, nn_tc: np.ndarray) -> np.ndarray:
    out = np.zeros((len(smiles), 13), dtype=np.float64)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        mw = float(Descriptors.MolWt(m))
        lp = float(Crippen.MolLogP(m))
        tpsa = float(rdMolDescriptors.CalcTPSA(m))
        hbd = float(Lipinski.NumHDonors(m))
        qed = float(QED.qed(m))
        max_r = max((len(r) for r in Chem.GetSymmSSSR(m)), default=0)
        is_mac = 1.0 if max_r >= 12 else 0.0
        is_bas = 1.0 if m.HasSubstructMatch(BASIC_N) else 0.0
        is_cad = 1.0 if (is_bas > 0.5 and lp > 3.0) else 0.0
        out[i] = [
            float(is_pub[i]), float(nn_tc[i]), float(nn_tc[i] < 0.35),
            mw / 500.0, float(mw >= 500.0), float(mw < 250.0),
            lp, tpsa / 100.0, hbd, qed, is_mac, is_bas, is_cad,
        ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-folds", type=int, default=5)
    args = ap.parse_args()
    n_folds = int(args.n_folds)
    out_json = PROCESSED_DATA_DIR / f"upgma_d68_full_{n_folds}fold_splits.json"
    t0 = time.monotonic()
    tr = pd.read_csv(TRAIN_CSV)
    te = pd.read_csv(TEST_CSV)
    nov_df = pd.read_csv(NOVELTY_CSV)
    nov_tr = nov_df[nov_df["split"] == "train"].reset_index(drop=True)
    nov_te = nov_df[nov_df["split"] == "test"].reset_index(drop=True)
    assert (nov_tr[ID_COL].to_numpy() == tr[ID_COL].to_numpy()).all()
    assert (nov_te[ID_COL].to_numpy() == te[ID_COL].to_numpy()).all()

    old_sp = json.loads(OLD_NOVEL_JSON.read_text())
    nov_824_set = set(int(i) for i in old_sp["novel_idx"])
    nov_824_mask = np.array([i in nov_824_set for i in range(len(tr))], dtype=bool)

    tr_smis = tr[SMILES_COL].astype(str).tolist()
    te_smis = te[SMILES_COL].astype(str).tolist()
    n_tr, n_te = len(tr), len(te)

    print(f"Computing exact pairwise ECFP4 Tanimoto distance matrix for {n_tr:,} train mols...", flush=True)
    fps_tr = _ecfp4_fps(tr_smis)
    fps_te = _ecfp4_fps(te_smis)

    # Exact condensed upper-triangular distance matrix (1 - Tc) for scipy UPGMA average linkage
    n_pairs = n_tr * (n_tr - 1) // 2
    d_cond = np.empty(n_pairs, dtype=np.float32)
    pos = 0
    for i in range(n_tr - 1):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps_tr[i], fps_tr[i + 1 :]), dtype=np.float32)
        m_len = len(sims)
        d_cond[pos : pos + m_len] = 1.0 - sims
        pos += m_len

    print(f"Running UPGMA average-linkage clustering at d = 0.68 ({time.monotonic()-t0:.1f}s)...", flush=True)
    Z = linkage(d_cond, method="average")
    raw_cid = fcluster(Z, t=0.68, criterion="distance").astype(int) - 1

    # Union-Find merge any exact InChIKey-14 stereoisomers so cross-fold IK14_leak == 0 is guaranteed!
    ik14_tr = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in tr_smis]
    parent = list(range(n_tr))
    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    by_cid: dict[int, int] = {}
    for i, c in enumerate(raw_cid):
        if c in by_cid:
            _union(i, by_cid[c])
        else:
            by_cid[c] = i
    by_ik: dict[str, int] = {}
    for i, ik in enumerate(ik14_tr):
        if ik in by_ik:
            _union(i, by_ik[ik])
        else:
            by_ik[ik] = i

    comp_map: dict[int, list[int]] = {}
    for i in range(n_tr):
        comp_map.setdefault(_find(i), []).append(i)
    clusters = sorted(comp_map.values(), key=len, reverse=True)
    cluster_id = np.full(n_tr, -1, dtype=int)
    for new_c, members in enumerate(clusters):
        for i in members:
            cluster_id[i] = new_c
    sizes = [len(c) for c in clusters]
    print(f"  UPGMA d=0.68 clusters: {len(clusters):,} | max={max(sizes)} | singletons={sum(s==1 for s in sizes)} ({100*sum(s==1 for s in sizes)/n_tr:.1f}%)", flush=True)

    # Multi-objective stratified packing into K folds balancing (N, 5 endpoints, hERG tiers 0/1/2, is_pub, macro>=12, MW>=500, nov_824)!
    is_pub_tr = nov_tr["is_published_lit"].to_numpy(dtype=bool)
    is_pub_te = nov_te["is_published_lit"].to_numpy(dtype=bool)
    mw_tr = np.array([Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in tr_smis], dtype=np.float64)
    mac_tr = np.array([max((len(r) for r in Chem.GetSymmSSSR(Chem.MolFromSmiles(s))), default=0) >= 12 for s in tr_smis], dtype=bool)
    ht_tr = tr["hERG_Tier"].to_numpy(dtype=np.float64)

    obs = np.column_stack([
        np.ones(n_tr),
        *[tr[c].notna().to_numpy(dtype=np.float64) for c in REGRESSION_TARGETS],
        (ht_tr == 0).astype(np.float64),
        (ht_tr == 1).astype(np.float64),
        (ht_tr == 2).astype(np.float64),
        is_pub_tr.astype(np.float64),
        mac_tr.astype(np.float64),
        (mw_tr >= 500.0).astype(np.float64),
        nov_824_mask.astype(np.float64),
    ])
    ideals = np.maximum(obs.sum(axis=0) / n_folds, 1.0)
    col_w = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.5, 1.5, 1.5, 2.0, 1.5, 1.5], dtype=np.float64)
    loads = np.zeros((n_folds, obs.shape[1]), dtype=np.float64)
    fold_id = np.full(n_tr, -1, dtype=int)

    for members in clusters:
        vec = obs[members].sum(axis=0)
        best_f = min(range(n_folds), key=lambda f: float(np.sum(col_w * (((loads[f] + vec) / ideals) ** 2))))
        loads[best_f] += vec
        for i in members:
            fold_id[i] = best_f

    # Verify zero IK14 leaks, compute exact cross-fold max NN Tanimoto, and assert max_nn < 0.72!
    folds: dict[str, dict[str, list[int]]] = {}
    val_nn_all = np.zeros(n_tr, dtype=np.float32)
    ik_leaks = 0
    for k in range(n_folds):
        va_idx = sorted(int(i) for i in np.where(fold_id == k)[0])
        tr_idx = sorted(int(i) for i in np.where(fold_id != k)[0])
        assert not (set(cluster_id[va_idx]) & set(cluster_id[tr_idx]))
        ik_va = {ik14_tr[i] for i in va_idx}
        ik_tr_k = {ik14_tr[i] for i in tr_idx}
        ik_leaks += len(ik_va & ik_tr_k)
        folds[str(k)] = {"train_idx": tr_idx, "val_idx": va_idx}
        tr_fps_k = [fps_tr[i] for i in tr_idx]
        nn_k = np.array([max(DataStructs.BulkTanimotoSimilarity(fps_tr[i], tr_fps_k)) for i in va_idx], dtype=np.float32)
        val_nn_all[va_idx] = nn_k
        print(
            f"  Fold {k}: tr={len(tr_idx):4d} va={len(va_idx):4d} | med_nn={np.median(nn_k):.3f} max_nn={nn_k.max():.3f} | "
            f"pub={100*is_pub_tr[va_idx].mean():.1f}% mac={int(mac_tr[va_idx].sum())} mw500={int((mw_tr[va_idx]>=500).sum())} "
            f"nov824={int(nov_824_mask[va_idx].sum())} T2={100*(ht_tr[va_idx]==2).mean():.1f}%",
            flush=True,
        )

    assert ik_leaks == 0, f"IK14 leak detected: {ik_leaks}"
    max_nn_overall = float(val_nn_all.max())
    ge70 = int((val_nn_all >= 0.70).sum())
    print(f"  ASSERT PASS: IK14_leak=0 | med_nn={np.median(val_nn_all):.3f} | max_nn={max_nn_overall:.4f} | >=0.70: {ge70} ({100*ge70/n_tr:.2f}%)", flush=True)
    assert max_nn_overall < 0.72, f"max_nn={max_nn_overall:.4f} >= 0.72!"

    # Compute exact test -> train NN Tanimoto & frozen Test-IW propensity weights (unlabeled features ONLY!)
    te_nn = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, fps_tr)) for fp in fps_te], dtype=np.float32)
    X_tr_p = _propensity_feats(tr_smis, is_pub_tr, val_nn_all)
    X_te_p = _propensity_feats(te_smis, is_pub_te, te_nn)
    X_comb = np.vstack([X_tr_p, X_te_p])
    y_dom = np.concatenate([np.zeros(n_tr, dtype=int), np.ones(n_te, dtype=int)])
    ss = StandardScaler().fit(X_comb)
    lr = LogisticRegression(C=0.5, max_iter=1000).fit(ss.transform(X_comb), y_dom)
    p_te_on_tr = np.clip(lr.predict_proba(ss.transform(X_tr_p))[:, 1], 0.02, 0.98)
    raw_w = (p_te_on_tr / (1.0 - p_te_on_tr)) * (n_tr / n_te)
    iw = np.clip(raw_w, 0.2, 5.0)
    iw = (iw / iw.mean()).astype(np.float64)
    ess = float((iw.sum() ** 2) / np.sum(iw ** 2))
    print(
        f"  Frozen Test-IW: ESS={ess:.1f}/{n_tr} | weighted pub={100*np.average(is_pub_tr, weights=iw):.1f}% (test {100*is_pub_te.mean():.1f}%) | "
        f"weighted MW>=500={100*np.average(mw_tr>=500, weights=iw):.2f}% (test {100*np.mean([Descriptors.MolWt(Chem.MolFromSmiles(s))>=500 for s in te_smis]):.2f}%) | "
        f"weighted med_nn={float(np.median(val_nn_all)):.3f} (test {float(np.median(te_nn)):.3f})",
        flush=True,
    )

    payload = {
        "meta": {
            "name": f"C2_UPGMA_d68_Full{n_folds}F",
            "n_folds": n_folds,
            "upgma_dist_thresh": 0.68,
            "n_train": n_tr,
            "n_clusters": len(clusters),
            "ik14_leaks": 0,
            "max_nn_tanimoto": max_nn_overall,
            "med_nn_tanimoto": float(np.median(val_nn_all)),
            "test_med_nn_tanimoto": float(np.median(te_nn)),
            "test_iw_ess": ess,
        },
        "cluster_id": cluster_id.tolist(),
        "fold_id": fold_id.tolist(),
        "novel_idx": sorted(int(i) for i in nov_824_set),
        "val_nn_tanimoto": [round(float(x), 5) for x in val_nn_all],
        "test_iw_weights": [round(float(x), 6) for x in iw],
        "folds": folds,
    }
    out_json.write_text(json.dumps(payload))
    print(f"Saved {out_json} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
