"""Download extra OpenADMET public ADME/CYP/pKa repos & TDC herg_central HF mirrors (IPv4-forced)."""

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


def _pull_hf_repo(repo_id: str, prefix: str) -> int:
    got = 0
    for subpath in ("", "data"):
        api = f"https://huggingface.co/api/datasets/{repo_id}/tree/main" + (f"/{subpath}" if subpath else "")
        try:
            items = requests.get(api, timeout=30).json()
            if not isinstance(items, list):
                continue
            for it in items:
                p = it.get("path", "")
                if p.endswith((".csv", ".parquet", ".tsv", ".csv.gz")) and "blinded" not in p.lower():
                    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{p}"
                    if _dl(url, OUT_DIR / f"{prefix}_{Path(p).name}"):
                        got += 1
        except Exception as e:
            print(f"  [WARN] {repo_id}/{subpath}: {e}", flush=True)
    return got


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    repos = [
        ("openadmet/ASAP_Polaris_OpenADMET_challenge", "oa_asap"),
        ("openadmet/cyp-challenge-train-test", "oa_cyp"),
        ("openadmet/Octant_CYP_inhibition_reactivity_blog_release", "oa_octant_cyp"),
        ("openadmet/pka-modeling-data", "oa_pka"),
        ("openadmet/pxr-challenge-train-test", "oa_pxr"),
        ("openadmet/ahr-induction", "oa_ahr"),
        ("scikit-fingerprints/TDC_clearance_hepatocyte_az", "tdc_cl_hep_az"),
        ("scikit-fingerprints/TDC_herg_central_at_10uM", "tdc_herg_c10"),
        ("scikit-fingerprints/TDC_herg_central_at_1uM", "tdc_herg_c1"),
        ("scikit-fingerprints/TDC_herg_central_inhib", "tdc_herg_cinhib"),
    ]
    for rid, pref in repos:
        got = _pull_hf_repo(rid, pref)
        if got == 0:
            print(f"  [MISS] {rid}", flush=True)


if __name__ == "__main__":
    main()
