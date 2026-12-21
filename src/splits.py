import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SMILES_COL

SPLITS_PATH = PROCESSED_DATA_DIR / "scaffold_5fold_splits.json"
BUTINA_7FOLD_PATH = PROCESSED_DATA_DIR / "butina_tc35_novel_7fold_splits.json"


def _scaffold_smiles(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaf if scaf else Chem.MolToSmiles(mol, canonical=True)


def _assign_groups_to_bins(groups: list[list[int]], n_bins: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    order = sorted(range(len(groups)), key=lambda i: (-len(groups[i]), float(rng.random())))
    bins: list[list[int]] = [[] for _ in range(n_bins)]
    for i in order:
        target_bin = min(range(n_bins), key=lambda b: len(bins[b]))
        bins[target_bin].extend(groups[i])
    return [sorted(b) for b in bins]


def build_scaffold_5fold_splits(
    train_csv: Path = RAW_DATA_DIR / "pharebio_train.csv",
    out_path: Path = SPLITS_PATH,
    n_folds: int = 5,
    seed: int = 42,
) -> list[dict[str, list[int]]]:
    df = pd.read_csv(train_csv)
    scaf_to_idx: dict[str, list[int]] = defaultdict(list)
    for idx, smi in enumerate(df[SMILES_COL]):
        scaf_to_idx[_scaffold_smiles(smi)].append(idx)

    groups = list(scaf_to_idx.values())
    folds = _assign_groups_to_bins(groups, n_folds, seed=seed)

    # Map each index to its scaffold so train/val split also respects scaffolds
    idx_to_scaf = {idx: scaf for scaf, idxs in scaf_to_idx.items() for idx in idxs}

    splits: list[dict[str, list[int]]] = []
    for k in range(n_folds):
        test_idx = folds[k]
        train_val_idx = [i for j in range(n_folds) if j != k for i in folds[j]]

        # Carve ~1/8 of train_val (~10% of total) as scaffold-disjoint validation set
        tv_scaf: dict[str, list[int]] = defaultdict(list)
        for i in train_val_idx:
            tv_scaf[idx_to_scaf[i]].append(i)
        sub_bins = _assign_groups_to_bins(list(tv_scaf.values()), 8, seed=seed + k + 1)
        val_idx = sorted(sub_bins[0])
        train_idx = sorted(i for b in sub_bins[1:] for i in b)

        splits.append({"train": train_idx, "val": val_idx, "test": test_idx})

    # Strict verification
    all_test = [i for s in splits for i in s["test"]]
    assert len(all_test) == len(df) and len(set(all_test)) == len(df), (
        "Non-partitioning test folds!"
    )
    for k, s in enumerate(splits):
        tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert len(tr) + len(va) + len(te) == len(df)
        assert not ({idx_to_scaf[i] for i in tr} & {idx_to_scaf[i] for i in te}), f"Leak fold {k}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(splits))
    print(f"Saved frozen {n_folds}-fold scaffold splits ({len(df)} mols) -> {out_path}")
    for k, s in enumerate(splits):
        print(f"  fold {k}: train={len(s['train'])}, val={len(s['val'])}, test={len(s['test'])}")
    return splits


def load_splits(path: Path = SPLITS_PATH) -> list[dict[str, list[int]]]:
    if not path.exists():
        return build_scaffold_5fold_splits(out_path=path)
    return json.loads(path.read_text())


def load_butina_splits(path: Path = BUTINA_7FOLD_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}; run `redun run src/pipelines/splits.py save_butina_splits`."
        )
    return json.loads(path.read_text())


if __name__ == "__main__":
    build_scaffold_5fold_splits()
