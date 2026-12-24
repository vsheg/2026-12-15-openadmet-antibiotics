"""Download broad public ADME & Cytotoxicity datasets into data/external/adme_tox_public/ (IPv4-forced).

Sources:
1. OpenADMET-ExpansionRx Blind Challenge (HuggingFace: openadmet/openadmet-expansionrx-challenge-data)
   -> HLM CLint, MLM CLint, MPPB, Caco-2 Papp/ER, LogD, KSol
2. Biogen / Fang et al. 2023 JCIM ADME (GitHub: molecularinformatics/Computational-ADME)
   -> HLM CLint, RLM CLint, MDR1-MDCK ER, hPPB, rPPB, Solubility
3. MoleculeNet / DeepChem S3: ToxCast (617 in vitro cellular/stress/viability assays x 8.6k mols),
   Tox21 (12 pathways x 7.8k mols), ClinTox, SIDER (organ-level tox), Lipophilicity
4. Therapeutics Data Commons (Harvard Dataverse doi:10.7910/DVN/21LKWG):
   -> clearance_microsome_az, clearance_hepatocyte_az, ppbr_az, caco2_wang, pampa_ncats,
      pgp_broccatelli, herg_karim (13.4k), herg_central (307k % inhibition!), dili,
      cyp3a4/2d6/2c9_veith, cyp3a4/2d6/2c9_substrate_carbonmangels, ld50_zhu
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import urllib3.util.connection as urllib3_cn

urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

import requests

from src.config import DATA_DIR

OUT_DIR = DATA_DIR / "external" / "adme_tox_public"


def _dl(url: str, dst: Path, timeout: int = 90) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1000:
        print(f"  [SKIP] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
        return True
    try:
        r = requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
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
        print(f"  [FAIL] {dst.name} ({url}): {e}", flush=True)
        return False


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Direct high-signal public ADME & Cytotox CSVs
    direct = [
        ("biogen_fang_adme_3521.csv", "https://raw.githubusercontent.com/molecularinformatics/Computational-ADME/main/ADME_public_set_3521.csv"),
        ("toxcast_data.csv.gz", "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/toxcast_data.csv.gz"),
        ("tox21.csv.gz", "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"),
        ("clintox.csv.gz", "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/clintox.csv.gz"),
        ("sider.csv.gz", "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/sider.csv.gz"),
        ("lipophilicity.csv", "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv"),
    ]
    print("=== 1. Direct Public ADME & Cytotoxicity CSVs ===", flush=True)
    for fn, url in direct:
        _dl(url, OUT_DIR / fn)

    # 2. OpenADMET-ExpansionRx from HuggingFace API
    print("\n=== 2. OpenADMET-ExpansionRx (HuggingFace) ===", flush=True)
    try:
        api_url = "https://huggingface.co/api/datasets/openadmet/openadmet-expansionrx-challenge-data/tree/main"
        items = requests.get(api_url, timeout=30).json()
        for it in items:
            p = it.get("path", "")
            if p.endswith(".csv") or p.endswith(".parquet"):
                url = f"https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data/resolve/main/{p}"
                _dl(url, OUT_DIR / f"openadmet_exp_{Path(p).name}")
    except Exception as e:
        print(f"  [WARN] ExpansionRx HF list failed: {e}", flush=True)

    # 3. Harvard Dataverse TDC ADME + Tox + hERG_Central (doi:10.7910/DVN/21LKWG)
    print("\n=== 3. TDC ADME / Cytotox / hERG (Harvard Dataverse) ===", flush=True)
    wanted_tdc = {
        "clearance_microsome_az.tab",
        "clearance_hepatocyte_az.tab",
        "ppbr_az.tab",
        "caco2_wang.tab",
        "pampa_ncats.tab",
        "pgp_broccatelli.tab",
        "herg_karim.tab",
        "herg_central.tab",
        "herg.tab",
        "dili.tab",
        "ld50_zhu.tab",
        "cyp3a4_veith.tab",
        "cyp2d6_veith.tab",
        "cyp2c9_veith.tab",
        "cyp3a4_substrate_carbonmangels.tab",
        "cyp2d6_substrate_carbonmangels.tab",
        "cyp2c9_substrate_carbonmangels.tab",
        "half_life_obach.tab",
        "vdss_lombardo.tab",
        "bioavailability_ma.tab",
        "hia_hou.tab",
        "solubility_aqsoldb.tab",
    }
    try:
        dv = requests.get(
            "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/21LKWG",
            timeout=60,
        ).json()
        files = dv["data"]["latestVersion"]["files"]
        found = 0
        for fobj in files:
            df = fobj.get("dataFile", {})
            fname = str(df.get("filename", "")).lower()
            fid = df.get("id")
            if fname in wanted_tdc and fid is not None:
                found += 1
                _dl(f"https://dataverse.harvard.edu/api/access/datafile/{fid}", OUT_DIR / f"tdc_{fname}", timeout=180)
        print(f"  Matched {found}/{len(wanted_tdc)} TDC files from Dataverse.", flush=True)
    except Exception as e:
        print(f"  [WARN] Dataverse fetch failed: {e}", flush=True)


if __name__ == "__main__":
    main()
