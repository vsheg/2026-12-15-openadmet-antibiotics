"""Composable AutoGluon AbstractFeatureGenerator classes for GNINA docking + docked DrugCLIP/Uni-Mol2."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from autogluon.features.generators import AbstractFeatureGenerator, AutoMLPipelineFeatureGenerator
from sklearn.decomposition import PCA

_EXP_ROOT = Path(__file__).resolve().parent.parent
for _sub in (
    "2026-12-16-protein-similarity-sand-drugclip",
    "2026-12-17-unimol2-1b",
    "2026-12-17-autogluon-scaffold-cv-5h",
):
    _p = str(_EXP_ROOT / _sub)
    if _p not in sys.path:
        sys.path.append(_p)

from protein_featurizers import (
    DrugCLIPEmbeddingFeatureGenerator,
    DrugCLIPSimilarityFeatureGenerator,
    SANDEmbeddingFeatureGenerator,
    SANDSimilarityFeatureGenerator,
)
from unimol2_featurizer import UniMol2EmbeddingFeatureGenerator, get_unimol2_cache
from unimol2_mlp_model import UniMol2ResMLPModel

from src.ag_featurizers import (
    ChemBERTaFeatureGenerator,
    MACCSFeatureGenerator,
    MoLFormerFeatureGenerator,
    MorganBinaryFPFeatureGenerator,
    MorganCountFPFeatureGenerator,
    RDKit2DFeatureGenerator,
    SmilesPassthroughGenerator,
)
from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SMILES_COL

DOCK_ROOT = PROCESSED_DATA_DIR / "gnina"
GNINA_FEAT_PATH = DOCK_ROOT / "gnina_docking_features.npz"
DCLIP_DOCK_PATH = DOCK_ROOT / "drugclip_docked_fp.npz"
UNIMOL2_DOCK_PATH = DOCK_ROOT / "unimol2_docked_emb.npz"


class _DockingCache:
    """Lazy SMILES-keyed cache for GNINA features and docked-pose DrugCLIP/Uni-Mol2 embeddings."""

    def __init__(self) -> None:
        tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")[SMILES_COL].tolist()
        te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[SMILES_COL].tolist()
        self._pos = {s: i for i, s in enumerate(tr + te)}

        zg = np.load(GNINA_FEAT_PATH, allow_pickle=True)
        self.gnina_feat = np.vstack([zg["train_features"], zg["test_features"]]).astype(np.float32)
        self.gnina_names = [str(x) for x in zg["feature_names"].tolist()]
        self.gnina_med = np.nanmedian(self.gnina_feat, axis=0).astype(np.float32)

        zd = np.load(DCLIP_DOCK_PATH, allow_pickle=True)
        self.dc_sim = np.vstack([zd["train_sim"], zd["test_sim"]]).astype(np.float32)
        self.dc_sim_names = [str(x) for x in zd["sim_names"].tolist()]
        self.dc_emb = np.vstack([zd["train_emb"], zd["test_emb"]]).astype(np.float32)

        zu = np.load(UNIMOL2_DOCK_PATH, allow_pickle=True)
        self.u2_cls = np.vstack([zu["train_cls"], zu["test_cls"]]).astype(np.float32)
        self.u2_mean = np.vstack([zu["train_mean"], zu["test_mean"]]).astype(np.float32)
        self.u2_shifts = np.vstack([zu["train_shifts"], zu["test_shifts"]]).astype(np.float32)
        self.u2_shift_names = [str(x) for x in zu["shift_names"].tolist()]

    def _lookup(self, smiles: list[str], arr: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
        fb = np.zeros(arr.shape[1], dtype=np.float32) if fallback is None else fallback
        out = np.empty((len(smiles), arr.shape[1]), dtype=np.float32)
        for i, s in enumerate(smiles):
            idx = self._pos.get(s)
            out[i] = arr[idx] if idx is not None else fb
        return out

    def gnina(self, smiles: list[str]) -> np.ndarray:
        return self._lookup(smiles, self.gnina_feat, self.gnina_med)

    def dclip_sim(self, smiles: list[str]) -> np.ndarray:
        return self._lookup(smiles, self.dc_sim)

    def dclip_emb(self, smiles: list[str]) -> np.ndarray:
        return self._lookup(smiles, self.dc_emb)

    def unimol2_mean(self, smiles: list[str]) -> np.ndarray:
        return self._lookup(smiles, self.u2_mean)

    def unimol2_cls(self, smiles: list[str]) -> np.ndarray:
        return self._lookup(smiles, self.u2_cls)

    def unimol2_shifts(self, smiles: list[str]) -> np.ndarray:
        return self._lookup(smiles, self.u2_shifts)


_DOCK_CACHE: _DockingCache | None = None


def get_docking_cache() -> _DockingCache:
    global _DOCK_CACHE
    if _DOCK_CACHE is None:
        _DOCK_CACHE = _DockingCache()
    return _DOCK_CACHE


class _BaseDockSmilesGenerator(AbstractFeatureGenerator):
    def __init__(self, smiles_col: str = SMILES_COL, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.smiles_col = smiles_col

    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        return {"required_raw_special_pairs": [("object", [])]}


class GNINADockingFeatureGenerator(_BaseDockSmilesGenerator):
    """Physics-based GNINA 40-pose docking scores, Boltzmann ensembles, and 3D contact features."""

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        return self._transform(X), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cache = get_docking_cache()
        mat = cache.gnina(X[self.smiles_col].astype(str).tolist())
        return pd.DataFrame(mat, index=X.index, columns=cache.gnina_names)


class DrugCLIPDockedFeatureGenerator(_BaseDockSmilesGenerator):
    """DrugCLIP 3D similarities, vacuum deltas, and PCA embeddings computed on GNINA-docked poses."""

    def __init__(self, smiles_col: str = SMILES_COL, n_components: int = 32, **kwargs: Any) -> None:
        super().__init__(smiles_col=smiles_col, **kwargs)
        self.n_components = n_components
        self._pca: PCA | None = None

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        cache = get_docking_cache()
        smis = X[self.smiles_col].astype(str).tolist()
        sim = cache.dclip_sim(smis)
        emb = cache.dclip_emb(smis)
        k = min(self.n_components, emb.shape[0], emb.shape[1])
        self._pca = PCA(n_components=k, random_state=42).fit(emb)
        out = np.hstack([sim, self._pca.transform(emb)]).astype(np.float32)
        cols = cache.dc_sim_names + [f"dclip_dock_pca_{i}" for i in range(k)]
        return pd.DataFrame(out, index=X.index, columns=cols), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._pca is not None
        cache = get_docking_cache()
        smis = X[self.smiles_col].astype(str).tolist()
        sim = cache.dclip_sim(smis)
        emb = cache.dclip_emb(smis)
        out = np.hstack([sim, self._pca.transform(emb)]).astype(np.float32)
        cols = cache.dc_sim_names + [f"dclip_dock_pca_{i}" for i in range(self._pca.n_components_)]
        return pd.DataFrame(out, index=X.index, columns=cols)


class UniMol2DockedFeatureGenerator(_BaseDockSmilesGenerator):
    """Uni-Mol2 1.1B PCA embeddings and conformational shift stats on GNINA-docked 3D poses."""

    def __init__(
        self,
        smiles_col: str = SMILES_COL,
        n_mean_components: int = 48,
        n_cls_components: int = 24,
        **kwargs: Any,
    ) -> None:
        super().__init__(smiles_col=smiles_col, **kwargs)
        self.n_mean_components = n_mean_components
        self.n_cls_components = n_cls_components
        self._pca_mean: PCA | None = None
        self._pca_cls: PCA | None = None

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        cache = get_docking_cache()
        smis = X[self.smiles_col].astype(str).tolist()
        em = cache.unimol2_mean(smis)
        ec = cache.unimol2_cls(smis)
        sh = cache.unimol2_shifts(smis)
        km = min(self.n_mean_components, em.shape[0], em.shape[1])
        kc = min(self.n_cls_components, ec.shape[0], ec.shape[1])
        self._pca_mean = PCA(n_components=km, random_state=42).fit(em)
        self._pca_cls = PCA(n_components=kc, random_state=42).fit(ec)
        out = np.hstack([sh, self._pca_mean.transform(em), self._pca_cls.transform(ec)]).astype(
            np.float32
        )
        cols = (
            cache.u2_shift_names
            + [f"u2_dock_mean_pca_{i}" for i in range(km)]
            + [f"u2_dock_cls_pca_{i}" for i in range(kc)]
        )
        return pd.DataFrame(out, index=X.index, columns=cols), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._pca_mean is not None and self._pca_cls is not None
        cache = get_docking_cache()
        smis = X[self.smiles_col].astype(str).tolist()
        em = cache.unimol2_mean(smis)
        ec = cache.unimol2_cls(smis)
        sh = cache.unimol2_shifts(smis)
        out = np.hstack([sh, self._pca_mean.transform(em), self._pca_cls.transform(ec)]).astype(
            np.float32
        )
        cols = (
            cache.u2_shift_names
            + [f"u2_dock_mean_pca_{i}" for i in range(self._pca_mean.n_components_)]
            + [f"u2_dock_cls_pca_{i}" for i in range(self._pca_cls.n_components_)]
        )
        return pd.DataFrame(out, index=X.index, columns=cols)


def make_full_feature_generator() -> AutoMLPipelineFeatureGenerator:
    """15 composable AutoGluon FeatureGenerators: 12 prior + GNINA + Docked DrugCLIP + Docked Uni-Mol2."""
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
            UniMol2EmbeddingFeatureGenerator(n_mean_components=64, n_cls_components=32),
            GNINADockingFeatureGenerator(),
            DrugCLIPDockedFeatureGenerator(n_components=32),
            UniMol2DockedFeatureGenerator(n_mean_components=48, n_cls_components=24),
        ],
        enable_categorical_features=False,
        enable_text_special_features=False,
        enable_text_ngram_features=False,
        enable_datetime_features=False,
    )


class UniMol2DockedResMLPModel(UniMol2ResMLPModel):
    """Residual MLP on full 3072d vacuum + 3072d GNINA-docked Uni-Mol2 1.1B + docking & 2D features."""

    ag_key = "UNIMOL2_DOCK_MLP"
    ag_name = "UniMol2DockedResMLP"

    def _extract_matrix(self, X: pd.DataFrame) -> np.ndarray:
        smis = X["SMILES"].astype(str).tolist()
        u_vac = get_unimol2_cache().embeddings(smis, mode="both")
        dc = get_docking_cache()
        u_dock = np.hstack([dc.unimol2_mean(smis), dc.unimol2_cls(smis)])
        extra_cols = [
            c
            for c in X.columns
            if c.startswith(
                ("r2d_", "pred_", "sand_sim_", "dclip_sim_", "gnina_", "dclip_docked_", "u2_dock_")
            )
            and "_pca_" not in c
        ]
        blocks = [u_vac, u_dock]
        if extra_cols:
            extra = X[extra_cols].to_numpy(dtype=np.float32, copy=True)
            blocks.append(np.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0))
        return np.hstack(blocks).astype(np.float32)
