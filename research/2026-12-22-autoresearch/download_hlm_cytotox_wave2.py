"""Download Wave-2 Public HLM Metabolic Stability & Human Cell-Line Cytotoxicity datasets (for strict Tc<0.35 filtering)."""

from __future__ import annotations

from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
import urllib.request

from src.config import DATA_DIR

OUT = DATA_DIR / "external" / "adme_tox_public"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    api = HfApi()

    # 1. Check & download maomlab/HLM_RLM and related HF HLM/cytotoxicity/ADME datasets
    repos = [
        "maomlab/HLM_RLM",
        "liuganghuggingface/moldata-hlm_ncats",
        "liuganghuggingface/moldata-clearance",
        "liuganghuggingface/moldata-dili_xu",
        "eve-bio/drug-target-activity",
    ]
    # Also discover all HLM / cytotox / HEK293 / HepG2 / RPTEC / nephro / renal datasets from trusted HF orgs
    for query in ("HLM", "cytotoxicity", "HEK293", "HepG2", "nephrotoxicity", "microsomal"):
        try:
            ds_list = list(api.list_datasets(search=query, limit=15))
            print(f"[HF search '{query}']: {[d.id for d in ds_list[:10]]}", flush=True)
        except Exception as e:
            print(f"[HF search '{query}' failed]: {e}", flush=True)

    for repo in repos:
        try:
            files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith((".csv", ".parquet", ".tsv", ".csv.gz"))]
            print(f"[REPO {repo}]: {files[:10]}", flush=True)
            for fn in files[:6]:
                dst = OUT / f"hf_{repo.replace('/', '_')}_{Path(fn).name}"
                if not dst.exists():
                    p = hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset")
                    dst.write_bytes(Path(p).read_bytes())
                    print(f"  saved {dst.name} ({dst.stat().st_size / 1e3:.1f} KB)", flush=True)
        except Exception as e:
            print(f"[REPO {repo} skip]: {e}", flush=True)

    # 2. NCATS PubChem BioAssays: HLM (AID 1963597), RLM (AID 1508591), Tox21 HEK293 viability/cytotox (AID 1224878, 1224880, 1224886)
    pubchem_aids = {
        "ncats_hlm_aid1963597.csv": "https://pubchem.ncbi.nlm.nih.gov/assay/pcget.cgi?query=download&record_type=datatable&actvty=all&response_type=save&aid=1963597",
        "ncats_rlm_aid1508591.csv": "https://pubchem.ncbi.nlm.nih.gov/assay/pcget.cgi?query=download&record_type=datatable&actvty=all&response_type=save&aid=1508591",
        "tox21_hek293_viab_aid1224878.csv": "https://pubchem.ncbi.nlm.nih.gov/assay/pcget.cgi?query=download&record_type=datatable&actvty=all&response_type=save&aid=1224878",
        "tox21_hek293_cyto_aid1224880.csv": "https://pubchem.ncbi.nlm.nih.gov/assay/pcget.cgi?query=download&record_type=datatable&actvty=all&response_type=save&aid=1224880",
    }
    for fn, url in pubchem_aids.items():
        dst = OUT / fn
        if dst.exists() and dst.stat().st_size > 5000:
            print(f"  [EXISTS] {fn} ({dst.stat().st_size / 1e3:.1f} KB)", flush=True)
            continue
        try:
            urllib.request.urlretrieve(url, dst)
            print(f"  [PUBCHEM] saved {fn} ({dst.stat().st_size / 1e3:.1f} KB)", flush=True)
        except Exception as e:
            print(f"  [PUBCHEM {fn} failed]: {e}", flush=True)


if __name__ == "__main__":
    main()
