"""Build cluster-disjoint Taylor-Butina splits keeping literature clusters train-only.

Usage:
    redun run src/pipelines/splits.py save_butina_splits
    redun run src/pipelines/splits.py save_butina_splits --n-folds 7 --tanimoto-thresh 0.35
"""

import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from redun import File, task

from src.config import ID_COL, PROCESSED_DATA_DIR, RAW_DATA_DIR, REGRESSION_TARGETS, SMILES_COL

redun_namespace = "openadmet"

TRAIN_CSV = RAW_DATA_DIR / "pharebio_train.csv"
TEST_CSV = RAW_DATA_DIR / "pharebio_test.csv"
NOVELTY_CSV = PROCESSED_DATA_DIR / "compound_novelty_chembl37_web.csv"


def _ecfp4_fps(smiles: list[str]) -> list:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fallback = Chem.MolFromSmiles("C")
    return [gen.GetFingerprint(Chem.MolFromSmiles(str(s)) or fallback) for s in smiles]


def _max_nn_tanimoto(query_fps: list, ref_fps: list) -> np.ndarray:
    return np.array(
        [max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps), default=0.0) for fp in query_fps],
        dtype=np.float32,
    )


@task()
def _write_butina_splits(
    train_file: File,
    test_file: File,
    novelty_file: File,
    n_folds: int = 7,
    tanimoto_thresh: float = 0.35,
    lit_rule: str = "any",
) -> File:
    RDLogger.DisableLog("rdApp.*")
    tr = pd.read_csv(train_file.path)
    te = pd.read_csv(test_file.path)
    nov_tr = pd.read_csv(novelty_file.path)
    nov_tr = nov_tr[nov_tr["split"] == "train"].reset_index(drop=True)
    assert (nov_tr[ID_COL].to_numpy() == tr[ID_COL].to_numpy()).all(), "Train ID mismatch"

    fps_tr = _ecfp4_fps(tr[SMILES_COL].astype(str).tolist())
    fps_te = _ecfp4_fps(te[SMILES_COL].astype(str).tolist())

    dists: list[float] = []
    for i in range(1, len(fps_tr)):
        dists.extend(1.0 - s for s in DataStructs.BulkTanimotoSimilarity(fps_tr[i], fps_tr[:i]))
    clusters = [
        tuple(int(i) for i in c)
        for c in Butina.ClusterData(dists, len(fps_tr), 1.0 - tanimoto_thresh, isDistData=True)
    ]

    is_pub = nov_tr["is_published_lit"].to_numpy(dtype=bool)
    lit_thr = {"any": 1e-9, "pub25": 0.25, "majority": 0.50}[lit_rule]
    cluster_id = np.full(len(tr), -1, dtype=int)
    lit_clusters, novel_clusters = [], []
    for cid, c in enumerate(clusters):
        for i in c:
            cluster_id[i] = cid
        if (is_pub[list(c)].sum() / len(c)) >= lit_thr:
            lit_clusters.append(c)
        else:
            novel_clusters.append(c)

    cols = [*REGRESSION_TARGETS, "hERG_Tier"]
    obs = np.column_stack([np.ones(len(tr)), *[tr[c].notna().to_numpy(dtype=np.float64) for c in cols]])
    novel_flat = [i for c in novel_clusters for i in c]
    ideals = np.maximum(obs[novel_flat].sum(axis=0) / n_folds, 1.0)
    loads = np.zeros((n_folds, obs.shape[1]), dtype=np.float64)
    fold_id = np.full(len(tr), -1, dtype=int)
    for c in sorted(novel_clusters, key=len, reverse=True):
        vec = obs[list(c)].sum(axis=0)
        best_f = min(
            range(n_folds),
            key=lambda f: float(np.sum(((loads[f] + vec) / ideals) ** 2))
            + 0.5 * float(((loads[f, 0] + vec[0]) / ideals[0]) ** 2),
        )
        loads[best_f] += vec
        for i in c:
            fold_id[i] = best_f

    lit_idx = sorted(int(i) for i in np.where(fold_id == -1)[0])
    novel_idx = sorted(int(i) for i in np.where(fold_id >= 0)[0])
    folds: dict[str, dict[str, list[int]]] = {}
    val_nns = []
    for k in range(n_folds):
        va_idx = sorted(int(i) for i in np.where(fold_id == k)[0])
        tr_idx = sorted(int(i) for i in np.where(fold_id != k)[0])
        assert not (set(va_idx) & set(tr_idx)) and not (set(va_idx) & set(lit_idx))
        assert not (set(cluster_id[va_idx]) & set(cluster_id[tr_idx])), f"Cluster leak in fold {k}"
        folds[str(k)] = {"train_idx": tr_idx, "val_idx": va_idx}
        nn_k = _max_nn_tanimoto([fps_tr[i] for i in va_idx], [fps_tr[i] for i in tr_idx])
        val_nns.append(nn_k)
        ep_str = " | ".join(
            f"{c[:4]}={int(tr.iloc[va_idx][c].notna().sum())}"
            for c in ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_Tier"]
        )
        print(
            f"  Fold {k}: train={len(tr_idx):4d} | val={len(va_idx):3d} | med_maxTc={np.median(nn_k):.3f} | {ep_str}",
            flush=True,
        )

    all_val_nn = np.concatenate(val_nns)
    test_nn = _max_nn_tanimoto(fps_te, fps_tr)
    print(
        f"Summary: val->train med={np.median(all_val_nn):.3f} (<0.35: {100 * np.mean(all_val_nn < 0.35):.1f}%) | "
        f"test->train med={np.median(test_nn):.3f} (<0.35: {100 * np.mean(test_nn < 0.35):.1f}%)",
        flush=True,
    )
    payload = {
        "meta": {
            "method": "taylor_butina_ecfp4_novel_val",
            "n_folds": n_folds,
            "tanimoto_threshold": tanimoto_thresh,
            "lit_rule": lit_rule,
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
        "cluster_id": cluster_id.tolist(),
        "folds": folds,
        "nn_diagnostics": {"butina_val_nn": all_val_nn.tolist(), "test_nn": test_nn.tolist()},
    }
    dst = PROCESSED_DATA_DIR / f"butina_tc{round(tanimoto_thresh * 100)}_novel_{n_folds}fold_splits.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, dst)
    print(f"[DONE splits] {n_folds}-fold Butina Tc>={tanimoto_thresh:.2f} -> {dst}", flush=True)
    return File(str(dst))


@task()
def save_butina_splits(
    n_folds: int = 7,
    tanimoto_thresh: float = 0.35,
    lit_rule: str = "any",
) -> File:
    """Build and cache cluster-disjoint Butina splits (published clusters train-only)."""
    return _write_butina_splits(
        train_file=File(str(TRAIN_CSV)),
        test_file=File(str(TEST_CSV)),
        novelty_file=File(str(NOVELTY_CSV)),
        n_folds=n_folds,
        tanimoto_thresh=tanimoto_thresh,
        lit_rule=lit_rule,
    )
