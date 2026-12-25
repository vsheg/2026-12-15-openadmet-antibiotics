"""Build Exact-Clone-Free (`cf85`: 0 IK14 & max Tc < 0.85 vs ALL 6,509 train mols) External Corpora!

Cures BOTH extremes uncovered by Wave-F forensics:
- Legacy `clean` had 29.1% exact `IK14` train overlap vs 0.1-2.8% test overlap (poisoning HLM/hERG slopes & starving 3D!).
- `sym50` (`Tc < 0.50`) threw away 40% of Tox21/ToxCast cytotoxicity (`7,257 -> 4,334`) AND omitted 506k Mega-OneADMET!
- **`cf85` (`IK14 == 0 & max(unch, lfc, raw) Tc < 0.85` vs ALL 6,509 train mols, ZERO test peeking!):**
  Eliminates 100% of verbatim/near-clone train memorization while keeping ~95% of Tox21/ToxCast cytotoxicity AND
  ~500,000 Mega-OneADMET proteome+ADMET molecules!

Outputs:
- `cache/oneadmet_mega_cf85.parquet` (~500k x 250)
- `cache/ext_adme_core_cf85.parquet` (~75k x 256, maom_hlm_stab deduplicated)
- `cache/ext_herg_central_cf85.parquet` (~287k x 5)
- `cache/oneadmet_clean_cf85.parquet` (~109k x 90)
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

from eval_utils import CACHE_DIR
from src.config import RAW_DATA_DIR, SMILES_COL

RDLogger.DisableLog("rdApp.*")

_TR_IK14: set[str] | None = None
_TR_FPS: list | None = None


def _std_views(smi: str):
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    lfc = rdMolStandardize.LargestFragmentChooser().choose(m)
    unch = rdMolStandardize.Uncharger().uncharge(lfc)
    ik = Chem.MolToInchiKey(unch)[:14]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return ik, gen.GetFingerprint(unch), gen.GetFingerprint(lfc), gen.GetFingerprint(m)


def _init_w(tr_ik14: set[str], tr_fps_bits: list[str]) -> None:
    global _TR_IK14, _TR_FPS
    RDLogger.DisableLog("rdApp.*")
    _TR_IK14 = tr_ik14
    _TR_FPS = [DataStructs.CreateFromBitString(b) for b in tr_fps_bits]


def _filter_chunk(smis: list[str]) -> list[tuple[bool, float]]:
    out = []
    for s in smis:
        v = _std_views(s)
        if v is None:
            out.append((False, 1.0))
            continue
        ik, f1, f2, f3 = v
        if ik in _TR_IK14:
            out.append((False, 1.0))
            continue
        m1 = max(DataStructs.BulkTanimotoSimilarity(f1, _TR_FPS))
        if m1 >= 0.85:
            out.append((False, float(m1)))
            continue
        m2 = max(DataStructs.BulkTanimotoSimilarity(f2, _TR_FPS))
        if m2 >= 0.85:
            out.append((False, float(m2)))
            continue
        m3 = max(DataStructs.BulkTanimotoSimilarity(f3, _TR_FPS))
        out.append((m3 < 0.85, float(max(m1, m2, m3))))
    return out


def _build_one(src_name: str, dst_name: str, tr_ik14: set[str], tr_fps_bytes: list[bytes], drop_cols: tuple[str, ...] = ()) -> None:
    src = CACHE_DIR / src_name
    dst = CACHE_DIR / dst_name
    if not src.exists():
        print(f"[SKIP missing] {src_name}", flush=True)
        return
    t0 = time.monotonic()
    df = pd.read_parquet(src)
    for dc in drop_cols:
        if dc in df.columns:
            df = df.drop(columns=[dc])
    smis = df["SMILES"].astype(str).tolist()
    chunks = [smis[i : i + 2048] for i in range(0, len(smis), 2048)]
    with ProcessPoolExecutor(max_workers=16, initializer=_init_w, initargs=(tr_ik14, tr_fps_bytes)) as ex:
        res = [x for sub in ex.map(_filter_chunk, chunks) for x in sub]
    keep = np.array([r[0] for r in res], dtype=bool)
    max_tc = float(max((r[1] for r in res if r[0]), default=0.0))
    df_out = df.loc[keep].reset_index(drop=True)
    df_out.to_parquet(dst, index=False)
    print(f"[cf85] {src_name:34s} -> {dst_name:34s} | {len(df):7,} -> {len(df_out):7,} ({100*len(df_out)/len(df):.1f}%) | max_tc={max_tc:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)


def main() -> None:
    t0 = time.monotonic()
    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    tr_ik14 = set()
    tr_fps_bytes = []
    for s in tr[SMILES_COL].astype(str):
        v = _std_views(s)
        if v is not None:
            tr_ik14.add(v[0])
            tr_fps_bytes.append(v[1].ToBitString())
    print(f"Loaded {len(tr_ik14):,} train IK14 & {len(tr_fps_bytes):,} ECFP4 fps (ZERO test peeking!)", flush=True)

    _build_one("ext_adme_core_clean.parquet", "ext_adme_core_cf85.parquet", tr_ik14, tr_fps_bytes, drop_cols=("maom_hlm_stab",))
    _build_one("ext_herg_central_clean.parquet", "ext_herg_central_cf85.parquet", tr_ik14, tr_fps_bytes)
    _build_one("oneadmet_clean.parquet", "oneadmet_clean_cf85.parquet", tr_ik14, tr_fps_bytes)
    _build_one("oneadmet_mega_clean.parquet", "oneadmet_mega_cf85.parquet", tr_ik14, tr_fps_bytes)
    print(f"All cf85 corpora built in {time.monotonic()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
