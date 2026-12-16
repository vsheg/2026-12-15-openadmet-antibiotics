"""Composable AutoGluon AbstractFeatureGenerator classes for general SMILES datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from autogluon.features.generators import AbstractFeatureGenerator, AutoMLPipelineFeatureGenerator
from chemprop import featurizers as cp_feat
from rdkit import Chem, RDLogger
from sklearn.decomposition import PCA
from transformers import AutoModel, AutoTokenizer

from src.config import ID_COL, MODELS_DIR, RAW_DATA_DIR, SMILES_COL, SUBMISSION_REGRESSION_TARGETS
from src.features import featurize_smiles, load_or_build_features

RDLogger.DisableLog("rdApp.*")

EMBEDDINGS_PATH = MODELS_DIR / "pretrained_mol_embeddings/embeddings.npz"
FOUNDATION_DIR = MODELS_DIR / "foundation"


def _extract_hf_embeddings(
    model_dir: str, smiles: list[str], trust_remote_code: bool = False, det_eval: bool = False
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=trust_remote_code, local_files_only=True
    )
    kw: dict[str, Any] = {"trust_remote_code": trust_remote_code, "local_files_only": True}
    if det_eval:
        kw["deterministic_eval"] = True
    mod = AutoModel.from_pretrained(model_dir, **kw).to(device).eval()
    chunks = []
    for i in range(0, len(smiles), 64):
        enc = tok(
            smiles[i : i + 64], padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            hidden = mod(**enc).last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        chunks.append(((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)).cpu().numpy())
    del mod, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(chunks).astype(np.float32)


class _SmilesCache:
    """Lazy SMILES-keyed cache with live RDKit/Chemprop/HF fallback for any unseen SMILES."""

    def __init__(self) -> None:
        tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
        te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
        smiles = tr[SMILES_COL].tolist() + te[SMILES_COL].tolist()
        self._pos = {s: i for i, s in enumerate(smiles)}

        feats = load_or_build_features()
        r2d_raw = np.vstack([feats["train_rdkit2d"], feats["test_rdkit2d"]]).astype(np.float32)
        self._r2d = (np.sign(r2d_raw) * np.log1p(np.abs(r2d_raw))).astype(np.float32)
        self._r2d_medians = np.median(feats["train_rdkit2d"], axis=0).astype(np.float32)
        self._r2d_valid_cols: np.ndarray | None = None
        self._ref_smiles = smiles[:5]
        self._ref_r2d = feats["train_rdkit2d"][:5]
        self._mb = np.vstack([feats["train_morgan_bin"], feats["test_morgan_bin"]]).astype(
            np.float32
        )
        self._mc = np.vstack([feats["train_morgan_cnt"], feats["test_morgan_cnt"]]).astype(
            np.float32
        )
        self._ma = np.vstack([feats["train_maccs"], feats["test_maccs"]]).astype(np.float32)

        embs = np.load(EMBEDDINGS_PATH)
        self._cb = np.vstack([embs["train_chemberta"], embs["test_chemberta"]]).astype(np.float32)
        self._mf = np.vstack([embs["train_molformer"], embs["test_molformer"]]).astype(np.float32)

        raw = (
            pd.read_csv(RAW_DATA_DIR / "pharebio_train_raw.csv").set_index(ID_COL).loc[tr[ID_COL]]
        )
        self._lt: dict[str, set[str]] = {}
        self._gt: dict[str, set[str]] = {}
        for col in SUBMISSION_REGRESSION_TARGETS:
            mod_col = f"{col}_modifier"
            if mod_col in raw.columns:
                mods = raw[mod_col].to_numpy()
                tr_smi = tr[SMILES_COL].to_numpy()
                self._lt[col] = set(tr_smi[mods == "<"].tolist())
                self._gt[col] = set(tr_smi[mods == ">"].tolist())
            else:
                self._lt[col], self._gt[col] = set(), set()

        self._cp_feat = cp_feat.SimpleMoleculeMolGraphFeaturizer()
        self._graphs: dict[str, Any] = {}

    def _resolve_valid_r2d_cols(self) -> np.ndarray:
        if self._r2d_valid_cols is None:
            _, _, _, full_ref = featurize_smiles(self._ref_smiles)
            keep, j = [], 0
            for k in range(full_ref.shape[1]):
                if j >= self._ref_r2d.shape[1]:
                    break
                col = np.where(np.isnan(full_ref[:, k]), self._r2d_medians[j], full_ref[:, k])
                if np.allclose(col, self._ref_r2d[:, j], atol=1e-4, rtol=1e-4):
                    keep.append(k)
                    j += 1
            self._r2d_valid_cols = np.asarray(keep, dtype=np.int64)
        return self._r2d_valid_cols

    def _ensure_present(self, smiles: list[str]) -> np.ndarray:
        missing = [s for s in dict.fromkeys(smiles) if s not in self._pos]
        if missing:
            mb, mc, ma, full_2d = featurize_smiles(missing)
            raw_2d = full_2d[:, self._resolve_valid_r2d_cols()]
            raw_2d = np.where(~np.isfinite(raw_2d), self._r2d_medians[None, :], raw_2d)
            r2d = (np.sign(raw_2d) * np.log1p(np.abs(raw_2d))).astype(np.float32)
            cb = _extract_hf_embeddings(str(FOUNDATION_DIR / "chemberta-77m-mtr"), missing)
            mf = _extract_hf_embeddings(
                str(FOUNDATION_DIR / "molformer-xl"),
                missing,
                trust_remote_code=True,
                det_eval=True,
            )
            start = self._r2d.shape[0]
            for i, s in enumerate(missing):
                self._pos[s] = start + i
            self._r2d = np.vstack([self._r2d, r2d])
            self._mb = np.vstack([self._mb, mb])
            self._mc = np.vstack([self._mc, mc])
            self._ma = np.vstack([self._ma, ma])
            self._cb = np.vstack([self._cb, cb])
            self._mf = np.vstack([self._mf, mf])
        return np.fromiter((self._pos[s] for s in smiles), dtype=np.int64, count=len(smiles))

    def rdkit2d(self, smiles: list[str]) -> np.ndarray:
        idx = self._ensure_present(smiles)
        return self._r2d[idx]

    def maccs(self, smiles: list[str]) -> np.ndarray:
        idx = self._ensure_present(smiles)
        return self._ma[idx]

    def morgan_bin(self, smiles: list[str]) -> np.ndarray:
        idx = self._ensure_present(smiles)
        return self._mb[idx]

    def morgan_cnt(self, smiles: list[str]) -> np.ndarray:
        idx = self._ensure_present(smiles)
        return self._mc[idx]

    def fp_pair(self, smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
        idx = self._ensure_present(smiles)
        return np.hstack([self._mb[idx], self._ma[idx]]), self._mc[idx]

    def chemberta(self, smiles: list[str]) -> np.ndarray:
        idx = self._ensure_present(smiles)
        return self._cb[idx]

    def molformer(self, smiles: list[str]) -> np.ndarray:
        idx = self._ensure_present(smiles)
        return self._mf[idx]

    def mol_graphs(self, smiles: list[str]) -> list[Any]:
        out = []
        for s in smiles:
            g = self._graphs.get(s)
            if g is None:
                g = self._cp_feat(Chem.MolFromSmiles(s))
                self._graphs[s] = g
            out.append(g)
        return out

    def censor_masks(self, target: str, smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
        lt_set, gt_set = self._lt.get(target, set()), self._gt.get(target, set())
        lt = np.fromiter((s in lt_set for s in smiles), dtype=bool, count=len(smiles))
        gt = np.fromiter((s in gt_set for s in smiles), dtype=bool, count=len(smiles))
        return lt, gt


_CACHE: _SmilesCache | None = None


def get_smiles_cache() -> _SmilesCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = _SmilesCache()
    return _CACHE


class _BaseSmilesFeatureGenerator(AbstractFeatureGenerator):
    def __init__(self, smiles_col: str = SMILES_COL, **kwargs: Any):
        super().__init__(**kwargs)
        self.smiles_col = smiles_col

    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        return {"required_raw_special_pairs": [("object", [])]}


class SmilesPassthroughGenerator(_BaseSmilesFeatureGenerator):
    """Preserves raw SMILES with special type `text` for graph/kernel AbstractModels."""

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        return self._transform(X), {"text": [self.smiles_col]}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({self.smiles_col: X[self.smiles_col].astype(str)}, index=X.index)


class RDKit2DFeatureGenerator(_BaseSmilesFeatureGenerator):
    """Generates signed-log1p RDKit 2D physicochemical descriptors from SMILES."""

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        return self._transform(X), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        arr = get_smiles_cache().rdkit2d(X[self.smiles_col].astype(str).tolist())
        return pd.DataFrame(arr, index=X.index, columns=[f"r2d_{i}" for i in range(arr.shape[1])])


class MACCSFeatureGenerator(_BaseSmilesFeatureGenerator):
    """Generates 167 MACCS structural key features from SMILES."""

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        return self._transform(X), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        arr = get_smiles_cache().maccs(X[self.smiles_col].astype(str).tolist())
        return pd.DataFrame(
            arr, index=X.index, columns=[f"maccs_{i}" for i in range(arr.shape[1])]
        )


class MorganBinaryFPFeatureGenerator(_BaseSmilesFeatureGenerator):
    """Generates top-variance binary Morgan fingerprint bits fit on train data."""

    def __init__(self, smiles_col: str = SMILES_COL, n_bits: int = 128, **kwargs: Any):
        super().__init__(smiles_col=smiles_col, **kwargs)
        self.n_bits = n_bits
        self._top_idx: np.ndarray | None = None

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        mb = get_smiles_cache().morgan_bin(X[self.smiles_col].astype(str).tolist())
        self._top_idx = np.argsort(mb.var(axis=0))[-self.n_bits :]
        out = mb[:, self._top_idx].astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"morgan_bin_{i}" for i in range(out.shape[1])]
        ), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._top_idx is not None
        mb = get_smiles_cache().morgan_bin(X[self.smiles_col].astype(str).tolist())
        out = mb[:, self._top_idx].astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"morgan_bin_{i}" for i in range(out.shape[1])]
        )


class MorganCountFPFeatureGenerator(_BaseSmilesFeatureGenerator):
    """Generates top-variance log1p Morgan count fingerprint features fit on train data."""

    def __init__(self, smiles_col: str = SMILES_COL, n_bits: int = 128, **kwargs: Any):
        super().__init__(smiles_col=smiles_col, **kwargs)
        self.n_bits = n_bits
        self._top_idx: np.ndarray | None = None

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        mc = np.log1p(get_smiles_cache().morgan_cnt(X[self.smiles_col].astype(str).tolist()))
        self._top_idx = np.argsort(mc.var(axis=0))[-self.n_bits :]
        out = mc[:, self._top_idx].astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"morgan_cnt_{i}" for i in range(out.shape[1])]
        ), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._top_idx is not None
        mc = np.log1p(get_smiles_cache().morgan_cnt(X[self.smiles_col].astype(str).tolist()))
        out = mc[:, self._top_idx].astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"morgan_cnt_{i}" for i in range(out.shape[1])]
        )


class ChemBERTaFeatureGenerator(_BaseSmilesFeatureGenerator):
    """Generates PCA-compressed ChemBERTa-77M-MTR embeddings fit on train data."""

    def __init__(self, smiles_col: str = SMILES_COL, n_components: int = 64, **kwargs: Any):
        super().__init__(smiles_col=smiles_col, **kwargs)
        self.n_components = n_components
        self._pca: PCA | None = None

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        cb = get_smiles_cache().chemberta(X[self.smiles_col].astype(str).tolist())
        k = min(self.n_components, cb.shape[0], cb.shape[1])
        self._pca = PCA(n_components=k, random_state=42).fit(cb)
        out = self._pca.transform(cb).astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"cb_pca_{i}" for i in range(out.shape[1])]
        ), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._pca is not None
        cb = get_smiles_cache().chemberta(X[self.smiles_col].astype(str).tolist())
        out = self._pca.transform(cb).astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"cb_pca_{i}" for i in range(out.shape[1])]
        )


class MoLFormerFeatureGenerator(_BaseSmilesFeatureGenerator):
    """Generates PCA-compressed MoLFormer-XL embeddings fit on train data."""

    def __init__(self, smiles_col: str = SMILES_COL, n_components: int = 64, **kwargs: Any):
        super().__init__(smiles_col=smiles_col, **kwargs)
        self.n_components = n_components
        self._pca: PCA | None = None

    def _fit_transform(self, X: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        mf = get_smiles_cache().molformer(X[self.smiles_col].astype(str).tolist())
        k = min(self.n_components, mf.shape[0], mf.shape[1])
        self._pca = PCA(n_components=k, random_state=42).fit(mf)
        out = self._pca.transform(mf).astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"mf_pca_{i}" for i in range(out.shape[1])]
        ), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._pca is not None
        mf = get_smiles_cache().molformer(X[self.smiles_col].astype(str).tolist())
        out = self._pca.transform(mf).astype(np.float32)
        return pd.DataFrame(
            out, index=X.index, columns=[f"mf_pca_{i}" for i in range(out.shape[1])]
        )


def make_mol_feature_generator() -> AutoMLPipelineFeatureGenerator:
    """Composable AutoMLPipelineFeatureGenerator plugging in all 7 molecular feature generators."""
    return AutoMLPipelineFeatureGenerator(
        custom_feature_generators=[
            SmilesPassthroughGenerator(),
            RDKit2DFeatureGenerator(),
            MACCSFeatureGenerator(),
            MorganBinaryFPFeatureGenerator(n_bits=128),
            MorganCountFPFeatureGenerator(n_bits=128),
            ChemBERTaFeatureGenerator(n_components=64),
            MoLFormerFeatureGenerator(n_components=64),
        ],
        enable_categorical_features=False,
        enable_text_special_features=False,
        enable_text_ngram_features=False,
        enable_datetime_features=False,
    )
