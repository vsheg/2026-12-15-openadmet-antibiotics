"""Download TDC ADME/Tox/hERG & OpenADMET HuggingFace mirrors into data/external/adme_tox_public/ (IPv4-forced)."""

from __future__ import annotations

import socket
from pathlib import Path

import urllib3.util.connection as urllib3_cn

urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

import requests

from src.config import DATA_DIR

OUT_DIR = DATA_DIR / "external" / "adme_tox_public"


def _dl(url: str, dst: Path, timeout: int = 180) -> bool:
    if dst.exists() and dst.stat().st_size > 1000:
        print(f"  [SKIP] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
        return True
    try:
        r = requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "python-requests/2.32"})
        r.raise_for_status()
        tmp = dst.with_suffix(dst.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        tmp.replace(dst)
        print(f"  [OK]   {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
        return True
    except Exception as e:
        print(f"  [FAIL] {dst.name}: {e}", flush=True)
        return False


def _download_hf_dataset_files(repo_id: str, prefix: str) -> int:
    try:
        items = requests.get(f"https://huggingface.co/api/datasets/{repo_id}/tree/main", timeout=30).json()
        if not isinstance(items, list):
            return 0
        got = 0
        for it in items:
            p = it.get("path", "")
            if p.endswith((".csv", ".parquet", ".tsv", ".tab", ".csv.gz")):
                url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{p}"
                if _dl(url, OUT_DIR / f"{prefix}_{Path(p).name}"):
                    got += 1
        # Also check data/ subfolder if standard HF parquet layout
        if got == 0:
            sub = requests.get(f"https://huggingface.co/api/datasets/{repo_id}/tree/main/data", timeout=30).json()
            if isinstance(sub, list):
                for it in sub:
                    p = it.get("path", "")
                    if p.endswith((".csv", ".parquet", ".tsv")):
                        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{p}"
                        if _dl(url, OUT_DIR / f"{prefix}_{Path(p).name}"):
                            got += 1
        return got
    except Exception as e:
        print(f"  [WARN] {repo_id}: {e}", flush=True)
        return 0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Discover & pull TDC ADME/Tox/hERG mirrors from scikit-fingerprints / HF
    repos = [
        ("scikit-fingerprints/TDC_clearance_microsome_az", "tdc_cl_microsome_az"),
        ("scikit-fingerprints/TDC_clearance_hepatocyte_az", "tdc_cl_hepatocyte_az"),
        ("scikit-fingerprints/TDC_ppbr_az", "tdc_ppbr_az"),
        ("scikit-fingerprints/TDC_caco2_wang", "tdc_caco2_wang"),
        ("scikit-fingerprints/TDC_pampa_ncats", "tdc_pampa_ncats"),
        ("scikit-fingerprints/TDC_pgp_broccatelli", "tdc_pgp_broccatelli"),
        ("scikit-fingerprints/TDC_herg_karim", "tdc_herg_karim"),
        ("scikit-fingerprints/TDC_herg", "tdc_herg"),
        ("scikit-fingerprints/TDC_herg_central", "tdc_herg_central"),
        ("scikit-fingerprints/TDC_dili", "tdc_dili"),
        ("scikit-fingerprints/TDC_ld50_zhu", "tdc_ld50_zhu"),
        ("scikit-fingerprints/TDC_cyp3a4_veith", "tdc_cyp3a4_veith"),
        ("scikit-fingerprints/TDC_cyp2d6_veith", "tdc_cyp2d6_veith"),
        ("scikit-fingerprints/TDC_cyp2c9_veith", "tdc_cyp2c9_veith"),
        ("scikit-fingerprints/TDC_cyp3a4_substrate_carbonmangels", "tdc_cyp3a4_sub"),
        ("scikit-fingerprints/TDC_cyp2d6_substrate_carbonmangels", "tdc_cyp2d6_sub"),
        ("scikit-fingerprints/TDC_cyp2c9_substrate_carbonmangels", "tdc_cyp2c9_sub"),
        ("scikit-fingerprints/TDC_half_life_obach", "tdc_half_life_obach"),
        ("scikit-fingerprints/TDC_vdss_lombardo", "tdc_vdss_lombardo"),
        ("scikit-fingerprints/TDC_solubility_aqsoldb", "tdc_aqsoldb"),
    ]
    print("=== Downloading TDC ADME/Tox/hERG HuggingFace Mirrors ===", flush=True)
    for rid, pref in repos:
        got = _download_hf_dataset_files(rid, pref)
        if got == 0:
            print(f"  [MISS] {rid}", flush=True)

    # 2. Also list any other openadmet HF datasets (excluding pharebio-challenge!)
    print("\n=== Checking other OpenADMET HuggingFace Datasets ===", flush=True)
    try:
        ds_list = requests.get("https://huggingface.co/api/datasets?author=openadmet&limit=50", timeout=30).json()
        for d in ds_list:
            rid = d.get("id", "")
            print(f"  openadmet repo: {rid}", flush=True)
    except Exception as e:
        print(f"  [WARN] openadmet list failed: {e}", flush=True)


if __name__ == "__main__":
    main()
