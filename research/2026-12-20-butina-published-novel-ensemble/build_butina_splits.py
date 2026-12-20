"""Build Taylor-Butina (ECFP4, Tanimoto >= 0.35) cluster-disjoint 5-fold splits keeping literature clusters in train."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ID_COL, RAW_DATA_DIR, REGRESSION_TARGETS, SMILES_COL
from src.splits import load_splits

TRAIN_CSV = RAW_DATA_DIR / "pharebio_train.csv"
TEST_CSV = RAW_DATA_DIR / "pharebio_test.csv"

_THIS_DIR = Path(__file__).resolve().parent
NOVELTY_CSV = ROOT / "data" / "processed" / "compound_novelty_chembl37_web.csv"
SPLIT_JSON = ROOT / "data" / "processed" / "butina_tc35_novel_5fold_splits.json"
CLUSTER_CSV = _THIS_DIR / "butina_clusters_summary.csv"


def compute_ecfp4(smiles_list: list[str]) -> list:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        fps.append(gen.GetFingerprint(mol) if mol is not None else gen.GetFingerprint(Chem.MolFromSmiles("C")))
    return fps


def taylor_butina_cluster(fps: list, tanimoto_thresh: float = 0.35) -> list[tuple[int, ...]]:
    """Exact RDKit Taylor-Butina clustering at Tanimoto >= tanimoto_thresh (distThresh = 1 - thresh)."""
    n = len(fps)
    t0 = time.monotonic()
    dists: list[float] = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)
    clusters = Butina.ClusterData(dists, n, 1.0 - tanimoto_thresh, isDistData=True)
    print(
        f"Taylor-Butina clustering (N={n:,}, ECFP4 Tc>={tanimoto_thresh:.2f}): "
        f"{len(clusters):,} clusters in {time.monotonic() - t0:.1f}s "
        f"(largest={len(clusters[0])}, singletons={sum(len(c) == 1 for c in clusters):,}).",
        flush=True,
    )
    return [tuple(int(i) for i in c) for c in clusters]


def assign_novel_clusters_to_folds(
    novel_clusters: list[tuple[int, ...]],
    train_df: pd.DataFrame,
    n_folds: int = 5,
) -> dict[int, int]:
    """Greedy stratified bin-packing of novel clusters into 5 balanced cluster-disjoint folds."""
    cols = [*REGRESSION_TARGETS, "hERG_Tier"]
    obs = np.column_stack([train_df[c].notna().to_numpy(dtype=np.float64) for c in cols])
    obs_all = np.column_stack([np.ones((len(train_df), 1), dtype=np.float64), obs])
    # Target per-fold ideal counts
    novel_idx = [i for c in novel_clusters for i in c]
    totals = obs_all[novel_idx].sum(axis=0)
    ideals = np.maximum(totals / n_folds, 1.0)

    fold_loads = np.zeros((n_folds, obs_all.shape[1]), dtype=np.float64)
    cluster_to_fold: dict[int, int] = {}

    # Sort clusters largest first (classic LPT bin packing)
    order = sorted(range(len(novel_clusters)), key=lambda ci: len(novel_clusters[ci]), reverse=True)
    for ci in order:
        members = list(novel_clusters[ci])
        c_vec = obs_all[members].sum(axis=0)
        best_f, best_cost = 0, float("inf")
        for f in range(n_folds):
            cand = (fold_loads[f] + c_vec) / ideals
            # Standard L2 load-balancing: always place next largest cluster into least-loaded fold!
            cost = float(np.sum(cand**2)) + 0.5 * float(cand[0] ** 2)
            if cost < best_cost:
                best_cost = cost
                best_f = f
        fold_loads[best_f] += c_vec
        cluster_to_fold[ci] = best_f
    return cluster_to_fold


def max_nn_tanimoto(query_fps: list, ref_fps: list) -> np.ndarray:
    """Compute exact max ECFP4 Tanimoto similarity from each query molecule to ref_fps."""
    out = np.zeros(len(query_fps), dtype=np.float32)
    for i, fp in enumerate(query_fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
        out[i] = float(max(sims)) if sims else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresh", type=float, default=0.35, help="Taylor-Butina ECFP4 Tanimoto threshold")
    ap.add_argument(
        "--lit-rule",
        choices=("any", "majority", "pub25"),
        default="any",
        help="Rule for marking a Butina cluster as literature-known: 'any' (>=1 published), 'pub25' (>=25% published), 'majority' (>=50% published)",
    )
    args = ap.parse_args()

    tr = pd.read_csv(TRAIN_CSV)
    te = pd.read_csv(TEST_CSV)
    nov = pd.read_csv(NOVELTY_CSV)
    nov_tr = nov[nov["split"] == "train"].reset_index(drop=True)
    nov_te = nov[nov["split"] == "test"].reset_index(drop=True)
    assert (nov_tr[ID_COL].to_numpy() == tr[ID_COL].to_numpy()).all(), "Train ID alignment mismatch!"
    assert (nov_te[ID_COL].to_numpy() == te[ID_COL].to_numpy()).all(), "Test ID alignment mismatch!"

    print("Computing ECFP4 fingerprints for train (6,509) & test (2,789)...", flush=True)
    fps_tr = compute_ecfp4(tr[SMILES_COL].astype(str).tolist())
    fps_te = compute_ecfp4(te[SMILES_COL].astype(str).tolist())

    clusters = taylor_butina_cluster(fps_tr, tanimoto_thresh=args.thresh)
    is_pub = nov_tr["is_published_lit"].to_numpy(dtype=bool)
    is_ch = (nov_tr["in_chembl_exact"] | nov_tr["in_chembl_conn14"]).to_numpy(dtype=bool)

    # Diagnostic summary across candidate literature-cluster rules
    print("\n=== Cluster-Level Literature Composition Diagnostics ===", flush=True)
    for rname, fn in [
        ("any (>=1 published/lit)", lambda p, n: p >= 1),
        ("pub25 (>=25% published)", lambda p, n: (p / n) >= 0.25),
        ("majority (>=50% published)", lambda p, n: (p / n) >= 0.50),
    ]:
        n_lit_c, n_lit_m, n_nov_c, n_nov_m = 0, 0, 0, 0
        for c in clusters:
            p = int(is_pub[list(c)].sum())
            if fn(p, len(c)):
                n_lit_c += 1
                n_lit_m += len(c)
            else:
                n_nov_c += 1
                n_nov_m += len(c)
        print(
            f"  Rule {rname:28s}: lit_clusters={n_lit_c:4d} ({n_lit_m:4d} mols, {100*n_lit_m/len(tr):4.1f}%) | "
            f"novel_clusters={n_nov_c:4d} ({n_nov_m:4d} mols, {100*n_nov_m/len(tr):4.1f}%)",
            flush=True,
        )

    def _is_lit_cluster(c: tuple[int, ...]) -> bool:
        p = int(is_pub[list(c)].sum())
        if args.lit_rule == "any":
            return p >= 1
        if args.lit_rule == "pub25":
            return (p / len(c)) >= 0.25
        return (p / len(c)) >= 0.50

    lit_clusters: list[tuple[int, ...]] = []
    novel_clusters: list[tuple[int, ...]] = []
    cluster_id_arr = np.full(len(tr), -1, dtype=int)
    cluster_rows = []
    for cid, c in enumerate(clusters):
        for i in c:
            cluster_id_arr[i] = cid
        p = int(is_pub[list(c)].sum())
        ch = int(is_ch[list(c)].sum())
        is_lit = _is_lit_cluster(c)
        if is_lit:
            lit_clusters.append(c)
        else:
            novel_clusters.append(c)
        cluster_rows.append(
            {
                "cluster_id": cid,
                "size": len(c),
                "n_published_lit": p,
                "n_chembl": ch,
                "pub_frac": round(p / len(c), 4),
                "is_lit_cluster": is_lit,
            }
        )

    c2f = assign_novel_clusters_to_folds(novel_clusters, tr, n_folds=5)
    fold_id = np.full(len(tr), -1, dtype=int)  # -1 = literature-known cluster (ALWAYS in train!)
    for ci, c in enumerate(novel_clusters):
        f = c2f[ci]
        for i in c:
            fold_id[i] = f

    lit_idx = sorted(int(i) for i in np.where(fold_id == -1)[0])
    novel_idx = sorted(int(i) for i in np.where(fold_id >= 0)[0])

    splits: dict[str, dict] = {
        "meta": {
            "method": "taylor_butina_ecfp4_novel_val",
            "tanimoto_threshold": args.thresh,
            "lit_rule": args.lit_rule,
            "n_train_total": len(tr),
            "n_lit_train_only": len(lit_idx),
            "n_novel_oof_val": len(novel_idx),
            "n_clusters_total": len(clusters),
            "n_lit_clusters": len(lit_clusters),
            "n_novel_clusters": len(novel_clusters),
        },
        "lit_idx": lit_idx,
        "novel_idx": novel_idx,
        "fold_id": fold_id.tolist(),
        "cluster_id": cluster_id_arr.tolist(),
        "folds": {},
    }

    print(f"\n=== Final 5-Fold Butina Tc>={args.thresh:.2f} Splits (lit_rule={args.lit_rule}) ===", flush=True)
    val_nn_sims = []
    for k in range(5):
        va_idx = sorted(int(i) for i in np.where(fold_id == k)[0])
        tr_idx = sorted(int(i) for i in np.where(fold_id != k)[0])
        assert len(set(va_idx) & set(tr_idx)) == 0
        assert len(set(va_idx) & set(lit_idx)) == 0
        assert len(set(cluster_id_arr[va_idx]) & set(cluster_id_arr[tr_idx])) == 0
        splits["folds"][str(k)] = {"train_idx": tr_idx, "val_idx": va_idx}

        nn_k = max_nn_tanimoto([fps_tr[i] for i in va_idx], [fps_tr[i] for i in tr_idx])
        val_nn_sims.append(nn_k)
        ep_str = " | ".join(
            f"{c[:4]}={int(tr.iloc[va_idx][c].notna().sum())}"
            for c in ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_Tier"]
        )
        print(
            f"  Fold {k}: train={len(tr_idx):4d} (incl {len(lit_idx)} lit) | val={len(va_idx):4d} | "
            f"val->train maxTc med={np.median(nn_k):.3f} p90={np.percentile(nn_k, 90):.3f} | {ep_str}",
            flush=True,
        )

    all_val_nn = np.concatenate(val_nn_sims)
    test_nn = max_nn_tanimoto(fps_te, fps_tr)
    # Also compute Murcko 5-fold val->train maxTc for direct comparison!
    murcko_splits = load_splits()
    m_nns = []
    for s in murcko_splits:
        m_tr = s["train"] + s["val"]
        m_va = s["test"]
        m_nns.append(max_nn_tanimoto([fps_tr[i] for i in m_va], [fps_tr[i] for i in m_tr]))
    murcko_nn = np.concatenate(m_nns)

    print("\n=== Structural Extrapolation Audit (Nearest-Neighbor ECFP4 Tanimoto to Train) ===", flush=True)
    for label, arr in [
        ("Prior 5-Fold Murcko Scaffold Val -> Train", murcko_nn),
        ("NEW Butina Tc>=0.35 Novel Val   -> Train", all_val_nn),
        ("BLIND TEST SET (2,789)          -> Train", test_nn),
    ]:
        print(
            f"  {label:42s}: med={np.median(arr):.3f} | mean={np.mean(arr):.3f} | "
            f"p75={np.percentile(arr, 75):.3f} | p90={np.percentile(arr, 90):.3f} | frac<0.35={100*np.mean(arr < 0.35):4.1f}%",
            flush=True,
        )

    splits["nn_diagnostics"] = {
        "murcko_val_nn": murcko_nn.tolist(),
        "butina_val_nn": all_val_nn.tolist(),
        "test_nn": test_nn.tolist(),
    }
    SPLIT_JSON.write_text(json.dumps(splits))
    pd.DataFrame(cluster_rows).to_csv(CLUSTER_CSV, index=False)
    print(f"\nSaved {SPLIT_JSON} & {CLUSTER_CSV}.", flush=True)


if __name__ == "__main__":
    main()
