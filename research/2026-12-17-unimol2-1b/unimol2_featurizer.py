"""Composable AutoGluon AbstractFeatureGenerator for Uni-Mol2 1.1B 3D molecular representations."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from autogluon.features.generators import AbstractFeatureGenerator, AutoMLPipelineFeatureGenerator
from sklearn.decomposition import PCA
from unimol2_encoder import (
    EMBEDDING_CACHE_PATH,
    encode_features_unimol2,
    featurize_smiles_unimol2,
    load_unimol2_1b,
)

from src.ag_featurizers import (
    ChemBERTaFeatureGenerator,
    MACCSFeatureGenerator,
    MoLFormerFeatureGenerator,
    MorganBinaryFPFeatureGenerator,
    MorganCountFPFeatureGenerator,
    RDKit2DFeatureGenerator,
    SmilesPassthroughGenerator,
)
from src.config import RAW_DATA_DIR, SMILES_COL

_SAND_EXP_DIR = str(
    Path(__file__).resolve().parent.parent / "2026-12-16-protein-similarity-sand-drugclip"
)
if _SAND_EXP_DIR not in sys.path:
    sys.path.append(_SAND_EXP_DIR)

from protein_featurizers import (
    DrugCLIPEmbeddingFeatureGenerator,
    DrugCLIPSimilarityFeatureGenerator,
    SANDEmbeddingFeatureGenerator,
    SANDSimilarityFeatureGenerator,
)


class _UniMol2Cache:
    """Lazy SMILES-keyed cache for Uni-Mol2 1.1B (cls + atom_mean) embeddings with live GPU fallback."""

    def __init__(self) -> None:
        tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")[SMILES_COL].tolist()
        te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[SMILES_COL].tolist()
        smiles = tr + te
        self._pos = {s: i for i, s in enumerate(smiles)}

        z = np.load(EMBEDDING_CACHE_PATH)
        self._cls = np.vstack([z["train_cls"], z["test_cls"]]).astype(np.float32)
        self._mean = np.vstack([z["train_mean"], z["test_mean"]]).astype(np.float32)
        self._model: Any | None = None

    def _ensure_present(self, smiles: list[str]) -> np.ndarray:
        missing = [s for s in dict.fromkeys(smiles) if s not in self._pos]
        if missing:
            if self._model is None:
                self._model = load_unimol2_1b(device="cuda", dtype=torch.bfloat16)
            feats = featurize_smiles_unimol2(missing, n_workers=4)
            c_new, m_new = encode_features_unimol2(self._model, feats, batch_size=16)
            start = self._cls.shape[0]
            for i, s in enumerate(missing):
                self._pos[s] = start + i
            self._cls = np.vstack([self._cls, c_new.astype(np.float32)])
            self._mean = np.vstack([self._mean, m_new.astype(np.float32)])
        return np.fromiter((self._pos[s] for s in smiles), dtype=np.int64, count=len(smiles))

    def embeddings(self, smiles: list[str], mode: str = "both") -> np.ndarray:
        idx = self._ensure_present(smiles)
        if mode == "cls":
            return self._cls[idx]
        if mode == "mean":
            return self._mean[idx]
        return np.hstack([self._cls[idx], self._mean[idx]])


_UNIMOL2_CACHE: _UniMol2Cache | None = None


def get_unimol2_cache() -> _UniMol2Cache:
    global _UNIMOL2_CACHE
    if _UNIMOL2_CACHE is None:
        _UNIMOL2_CACHE = _UniMol2Cache()
    return _UNIMOL2_CACHE


class UniMol2EmbeddingFeatureGenerator(AbstractFeatureGenerator):
    """Separate PCA-compressed Uni-Mol2 1.1B atom_mean + cls 3D embeddings fit on train data."""

    def __init__(
        self,
        smiles_col: str = SMILES_COL,
        n_mean_components: int = 64,
        n_cls_components: int = 32,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.smiles_col = smiles_col
        self.n_mean_components = n_mean_components
        self.n_cls_components = n_cls_components
        self._pca_mean: PCA | None = None
        self._pca_cls: PCA | None = None

    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        return {"required_raw_special_pairs": [("object", [])]}

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        cache = get_unimol2_cache()
        smis = X[self.smiles_col].astype(str).tolist()
        emb_m = cache.embeddings(smis, "mean")
        emb_c = cache.embeddings(smis, "cls")
        km = min(self.n_mean_components, emb_m.shape[0], emb_m.shape[1])
        kc = min(self.n_cls_components, emb_c.shape[0], emb_c.shape[1])
        self._pca_mean = PCA(n_components=km, random_state=42).fit(emb_m)
        self._pca_cls = PCA(n_components=kc, random_state=42).fit(emb_c)
        out = np.hstack(
            [self._pca_mean.transform(emb_m), self._pca_cls.transform(emb_c)]
        ).astype(np.float32)
        cols = [f"unimol2_mean_pca_{i}" for i in range(km)] + [
            f"unimol2_cls_pca_{i}" for i in range(kc)
        ]
        return pd.DataFrame(out, index=X.index, columns=cols), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._pca_mean is not None and self._pca_cls is not None
        cache = get_unimol2_cache()
        smis = X[self.smiles_col].astype(str).tolist()
        emb_m = cache.embeddings(smis, "mean")
        emb_c = cache.embeddings(smis, "cls")
        out = np.hstack(
            [self._pca_mean.transform(emb_m), self._pca_cls.transform(emb_c)]
        ).astype(np.float32)
        cols = [f"unimol2_mean_pca_{i}" for i in range(self._pca_mean.n_components_)] + [
            f"unimol2_cls_pca_{i}" for i in range(self._pca_cls.n_components_)
        ]
        return pd.DataFrame(out, index=X.index, columns=cols)


def make_full_feature_generator(
    n_mean_components: int = 64, n_cls_components: int = 32
) -> AutoMLPipelineFeatureGenerator:
    """12 composable AutoGluon FeatureGenerators: 7 base + 4 SAND/DrugCLIP + Uni-Mol2 1.1B."""
    return AutoMLPipelineFeatureGenerator(
        custom_feature_generators=[
            SmilesPassthroughGenerator(),
            RDKit2DFeatureGenerator(),
            MACCSFeatureGenerator(),
            MorganBinaryFPFeatureGenerator(n_bits=128),
            MorganCountFPFeatureGenerator(n_bits=128),
            ChemBERTaFeatureGenerator(n_components=64),
            MoLFormerFeatureGenerator(n_components=64),
            SANDSimilarityFeatureGenerator(),
            SANDEmbeddingFeatureGenerator(n_components=64),
            DrugCLIPSimilarityFeatureGenerator(),
            DrugCLIPEmbeddingFeatureGenerator(n_components=48),
            UniMol2EmbeddingFeatureGenerator(
                n_mean_components=n_mean_components, n_cls_components=n_cls_components
            ),
        ],
        enable_categorical_features=False,
        enable_text_special_features=False,
        enable_text_ngram_features=False,
        enable_datetime_features=False,
    )
