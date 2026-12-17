"""Composable AutoGluon AbstractFeatureGenerator classes for SAND (2D) and DrugCLIP (3D) protein similarity."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from autogluon.features.generators import AbstractFeatureGenerator, AutoMLPipelineFeatureGenerator
from drugclip_encoder import encode_smiles_drugclip, load_drugclip_model
from sand_encoder import encode_smiles_sand
from sklearn.decomposition import PCA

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

SAND_CACHE_PATH = PROCESSED_DATA_DIR / "sand_similarity_fp.npz"
DRUGCLIP_CACHE_PATH = PROCESSED_DATA_DIR / "drugclip_similarity_fp.npz"
MANIFEST_PATH = RAW_DATA_DIR / "pdb/proteins_manifest.json"


def _clean_col(name: str) -> str:
    return name.replace("-", "_")


class _ProteinSimCache:
    """Lazy SMILES-keyed cache for SAND (2D) and DrugCLIP (3D) embeddings & protein similarities."""

    def __init__(self) -> None:
        tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")[SMILES_COL].tolist()
        te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[SMILES_COL].tolist()
        smiles = tr + te
        self._pos = {s: i for i, s in enumerate(smiles)}

        z_sand = np.load(SAND_CACHE_PATH, allow_pickle=True)
        self._sand_emb = np.vstack([z_sand["train_emb"], z_sand["test_emb"]]).astype(np.float32)
        self._sand_prim_lig = z_sand["primary_lig_emb"].astype(np.float32)
        self.sand_primary_names = [_clean_col(str(x)) for x in z_sand["primary_names"].tolist()]
        self._sand_sim = np.vstack(
            [z_sand["train_sim_primary"], z_sand["test_sim_primary"]]
        ).astype(np.float32)

        z_dc = np.load(DRUGCLIP_CACHE_PATH, allow_pickle=True)
        self._dc_emb = np.vstack([z_dc["train_emb"], z_dc["test_emb"]]).astype(np.float32)
        self._dc_prim_pkt = z_dc["primary_pkt_emb"].astype(np.float32)
        self.dc_primary_names = [_clean_col(str(x)) for x in z_dc["primary_names"].tolist()]
        self._dc_sim = np.vstack([z_dc["train_sim_primary"], z_dc["test_sim_primary"]]).astype(
            np.float32
        )

        self._dc_model: Any | None = None

    def _ensure_present(self, smiles: list[str]) -> np.ndarray:
        missing = [s for s in dict.fromkeys(smiles) if s not in self._pos]
        if missing:
            s_emb = encode_smiles_sand(missing, batch_size=128).astype(np.float32)
            s_sim = (s_emb @ self._sand_prim_lig.T).astype(np.float32)

            if self._dc_model is None:
                self._dc_model = load_drugclip_model(device="cuda")
            d_emb = encode_smiles_drugclip(
                self._dc_model, missing, n_confs=3, batch_size=64, n_workers=4
            ).astype(np.float32)
            d_sim = (d_emb @ self._dc_prim_pkt.T).astype(np.float32)

            start = self._sand_emb.shape[0]
            for i, s in enumerate(missing):
                self._pos[s] = start + i
            self._sand_emb = np.vstack([self._sand_emb, s_emb])
            self._sand_sim = np.vstack([self._sand_sim, s_sim])
            self._dc_emb = np.vstack([self._dc_emb, d_emb])
            self._dc_sim = np.vstack([self._dc_sim, d_sim])
        return np.fromiter((self._pos[s] for s in smiles), dtype=np.int64, count=len(smiles))

    def sand_sim(self, smiles: list[str]) -> np.ndarray:
        idx = self._ensure_present(smiles)
        return self._sand_sim[idx]

    def sand_emb(self, smiles: list[str]) -> np.ndarray:
        idx = self._ensure_present(smiles)
        return self._sand_emb[idx]

    def dc_sim(self, smiles: list[str]) -> np.ndarray:
        idx = self._ensure_present(smiles)
        return self._dc_sim[idx]

    def dc_emb(self, smiles: list[str]) -> np.ndarray:
        idx = self._ensure_present(smiles)
        return self._dc_emb[idx]


_PROT_CACHE: _ProteinSimCache | None = None


def get_protein_sim_cache() -> _ProteinSimCache:
    global _PROT_CACHE
    if _PROT_CACHE is None:
        _PROT_CACHE = _ProteinSimCache()
    return _PROT_CACHE


class _BaseProteinSmilesGenerator(AbstractFeatureGenerator):
    def __init__(self, smiles_col: str = SMILES_COL, **kwargs: Any):
        super().__init__(**kwargs)
        self.smiles_col = smiles_col

    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        return {"required_raw_special_pairs": [("object", [])]}


class SANDSimilarityFeatureGenerator(_BaseProteinSmilesGenerator):
    """2D -> 3D shape similarity fingerprint (SAND) against the 15 selected assay protein ligands."""

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        return self._transform(X), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cache = get_protein_sim_cache()
        sim = cache.sand_sim(X[self.smiles_col].astype(str).tolist())
        stats = np.column_stack([sim.max(axis=1), sim.mean(axis=1), sim.std(axis=1)]).astype(
            np.float32
        )
        mat = np.hstack([sim, stats])
        cols = [f"sand_sim_{n}" for n in cache.sand_primary_names] + [
            "sand_sim_max",
            "sand_sim_mean",
            "sand_sim_std",
        ]
        return pd.DataFrame(mat, index=X.index, columns=cols)


class SANDEmbeddingFeatureGenerator(_BaseProteinSmilesGenerator):
    """PCA-compressed 512d SAND (2D -> 3D shape-aware) molecular embeddings fit on train data."""

    def __init__(self, smiles_col: str = SMILES_COL, n_components: int = 64, **kwargs: Any):
        super().__init__(smiles_col=smiles_col, **kwargs)
        self.n_components = n_components
        self._pca: PCA | None = None

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        emb = get_protein_sim_cache().sand_emb(X[self.smiles_col].astype(str).tolist())
        k = min(self.n_components, emb.shape[0], emb.shape[1])
        self._pca = PCA(n_components=k, random_state=42).fit(emb)
        out = self._pca.transform(emb).astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"sand_pca_{i}" for i in range(out.shape[1])]
        ), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._pca is not None
        emb = get_protein_sim_cache().sand_emb(X[self.smiles_col].astype(str).tolist())
        out = self._pca.transform(emb).astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"sand_pca_{i}" for i in range(out.shape[1])]
        )


class DrugCLIPSimilarityFeatureGenerator(_BaseProteinSmilesGenerator):
    """3D pocket <-> 3D ligand similarity fingerprint (DrugCLIP) against 15 selected assay pockets."""

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        return self._transform(X), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cache = get_protein_sim_cache()
        sim = cache.dc_sim(X[self.smiles_col].astype(str).tolist())
        stats = np.column_stack([sim.max(axis=1), sim.mean(axis=1), sim.std(axis=1)]).astype(
            np.float32
        )
        mat = np.hstack([sim, stats])
        cols = [f"dclip_sim_{n}" for n in cache.dc_primary_names] + [
            "dclip_sim_max",
            "dclip_sim_mean",
            "dclip_sim_std",
        ]
        return pd.DataFrame(mat, index=X.index, columns=cols)


class DrugCLIPEmbeddingFeatureGenerator(_BaseProteinSmilesGenerator):
    """PCA-compressed 128d DrugCLIP 3D molecular embeddings fit on train data."""

    def __init__(self, smiles_col: str = SMILES_COL, n_components: int = 48, **kwargs: Any):
        super().__init__(smiles_col=smiles_col, **kwargs)
        self.n_components = n_components
        self._pca: PCA | None = None

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        emb = get_protein_sim_cache().dc_emb(X[self.smiles_col].astype(str).tolist())
        k = min(self.n_components, emb.shape[0], emb.shape[1])
        self._pca = PCA(n_components=k, random_state=42).fit(emb)
        out = self._pca.transform(emb).astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"dclip_pca_{i}" for i in range(out.shape[1])]
        ), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._pca is not None
        emb = get_protein_sim_cache().dc_emb(X[self.smiles_col].astype(str).tolist())
        out = self._pca.transform(emb).astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"dclip_pca_{i}" for i in range(out.shape[1])]
        )


def make_full_feature_generator() -> AutoMLPipelineFeatureGenerator:
    """11 composable AutoGluon FeatureGenerators: 7 base molecular + 4 SAND/DrugCLIP generators."""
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
        ],
        enable_categorical_features=False,
        enable_text_special_features=False,
        enable_text_ngram_features=False,
        enable_datetime_features=False,
    )


def summarize_manifest_counts() -> dict[str, int]:
    m = json.loads(MANIFEST_PATH.read_text())
    return {
        "n_sites": len(m),
        "n_downloaded_pdbs": sum(len(x["all_downloaded"]) for x in m),
    }
