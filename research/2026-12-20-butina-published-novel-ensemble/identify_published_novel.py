"""Identify every train (6,509) & test (2,789) compound as published vs new via local ChEMBL 37 + PubChem/web xrefs."""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Avoid 10s IPv6 connection fallback stalls against NCBI/EBI endpoints
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_getaddrinfo(*args, **kwargs):
    res = _ORIG_GETADDRINFO(*args, **kwargs)
    v4 = [r for r in res if r[0] == socket.AF_INET]
    return v4 or res


socket.getaddrinfo = _ipv4_getaddrinfo

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ID_COL, RAW_DATA_DIR, SMILES_COL

TRAIN_CSV = RAW_DATA_DIR / "pharebio_train.csv"
TEST_CSV = RAW_DATA_DIR / "pharebio_test.csv"

_THIS_DIR = Path(__file__).resolve().parent
CHEMBL_DIR = ROOT / "data" / "external" / "chembl"
CHEMBL_GZ = CHEMBL_DIR / "chembl_37_chemreps.txt.gz"
PUBCHEM_CIDS_CACHE = CHEMBL_DIR / "pubchem_inchikey_cids.json"
PUBCHEM_XREFS_CACHE = CHEMBL_DIR / "pubchem_cid_xrefs.json"
OUT_PROCESSED = ROOT / "data" / "processed" / "compound_novelty_chembl37_web.csv"
OUT_EXP = _THIS_DIR / "compound_novelty.csv"

LIT_SOURCE_KEYWORDS = (
    "chembl",
    "surechembl",
    "drugbank",
    "bindingdb",
    "kegg",
    "chebi",
    "hmdb",
    "wikipedia",
    "fda",
    "who ",
    "google patents",
    "ibm",
    "wipo",
    "uspto",
    "springer",
    "nature",
    "thieme",
    "pubmed",
    "europe pmc",
    "ncats",
    "guide to pharmacology",
    "iuphar",
    "broad institute",
    "harvard",
    "nih",
    "nci",
    "tox21",
    "clinicaltrials",
    "biocyc",
    "reactome",
    "patent",
    "literature",
)


def standardize_and_inchikey(smiles: str) -> tuple[str, str, str, str, str]:
    """Return (std_smiles, std_ik, std_ik14, raw_ik, raw_ik14)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", "", "", "", ""
    raw_ik = Chem.MolToInchiKey(mol) or ""
    raw_ik14 = raw_ik[:14]

    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    parent = lfc.choose(mol)
    try:
        parent = uncharger.uncharge(parent)
    except (RuntimeError, ValueError):
        pass
    std_smi = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True)
    std_ik = Chem.MolToInchiKey(parent) or raw_ik
    std_ik14 = std_ik[:14]
    return std_smi, std_ik, std_ik14, raw_ik, raw_ik14


def _http_post_json(url: str, form_data: dict[str, str], retries: int = 4, timeout: int = 40) -> dict | None:
    encoded = urllib.parse.urlencode(form_data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=encoded,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept-Encoding": "gzip",
            "User-Agent": "openadmet-antibiotics-research/1.0",
        },
        method="POST",
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(1.5 * (attempt + 1))
    return None


def _http_get_json(url: str, retries: int = 3, timeout: int = 30) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "openadmet-antibiotics-research/1.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(1.5 * (attempt + 1))
    return None


def query_pubchem_cids(inchikeys: list[str]) -> dict[str, int | None]:
    """Query PubChem PUG-REST (4 parallel threads, batch=25) for InChIKey -> CID mapping."""
    CHEMBL_DIR.mkdir(parents=True, exist_ok=True)
    cache: dict[str, int | None] = json.loads(PUBCHEM_CIDS_CACHE.read_text()) if PUBCHEM_CIDS_CACHE.exists() else {}
    todo = [ik for ik in sorted(set(inchikeys)) if ik and ik not in cache]
    if not todo:
        print(f"PubChem CID cache complete ({len(cache)} InChIKeys).", flush=True)
        return cache

    print(f"Querying PubChem PUG-REST for {len(todo)} non-ChEMBL InChIKeys (4 threads, batch=25)...", flush=True)
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/property/InChIKey/JSON"
    batch_size = 25
    batches = [todo[st : st + batch_size] for st in range(0, len(todo), batch_size)]
    lock = threading.Lock()
    t0 = time.monotonic()

    def _run_batch(batch: list[str]) -> dict[str, int | None]:
        res = _http_post_json(url, {"inchikey": ",".join(batch)}, retries=3, timeout=20)
        found: dict[str, int] = {}
        if res and "PropertyTable" in res:
            for row in res["PropertyTable"].get("Properties", []):
                ik, cid = row.get("InChIKey"), row.get("CID")
                if ik and cid:
                    found[ik] = int(cid)
        time.sleep(0.22)
        return {ik: found.get(ik) for ik in batch}

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res_map in ex.map(_run_batch, batches):
            with lock:
                cache.update(res_map)
                done += len(res_map)
                if done % 500 < batch_size or done >= len(todo):
                    PUBCHEM_CIDS_CACHE.write_text(json.dumps(cache))
                    n_hit = sum(1 for k in todo[:done] if cache.get(k) is not None)
                    print(f"  PubChem CIDs: {done}/{len(todo)} queried | {n_hit} hits ({time.monotonic() - t0:.1f}s)", flush=True)
    PUBCHEM_CIDS_CACHE.write_text(json.dumps(cache))
    return cache


def query_pubchem_xrefs(cids: list[int]) -> dict[str, dict]:
    """Query PubChem XRefs (PubMedID, PatentID, SourceName) via 4 parallel threads."""
    cache: dict[str, dict] = json.loads(PUBCHEM_XREFS_CACHE.read_text()) if PUBCHEM_XREFS_CACHE.exists() else {}
    todo = [c for c in sorted(set(cids)) if str(c) not in cache]
    if not todo:
        print(f"PubChem XRefs cache complete ({len(cache)} CIDs).", flush=True)
        return cache

    print(f"Querying PubChem XRefs (SourceName: patents/lit/drugs/vendors) for {len(todo)} CIDs (4 threads)...", flush=True)
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/xrefs/SourceName/JSON"
    batch_size = 50
    batches = [todo[st : st + batch_size] for st in range(0, len(todo), batch_size)]
    lock = threading.Lock()
    t0 = time.monotonic()

    def _run_batch(batch: list[int]) -> dict[str, dict]:
        res = _http_post_json(url, {"cid": ",".join(str(c) for c in batch)}, retries=3, timeout=20)
        out: dict[str, dict] = {}
        if res and "InformationList" in res:
            for info in res["InformationList"].get("Information", []):
                cid = int(info["CID"])
                srcs = info.get("SourceName", []) or []
                srcs_low = [s.lower() for s in srcs]
                has_pat = any(any(kw in s for kw in ("patent", "surechembl", "ibm", "wipo", "uspto")) for s in srcs_low)
                has_pub = any(any(kw in s for kw in ("pubmed", "springer", "nature", "thieme", "europe pmc", "literature", "bindingdb", "chembl", "drugbank", "kegg", "chebi", "hmdb", "wikipedia", "fda", "who ", "ncats", "tox21", "broad institute", "iuphar", "guide to pharmacology", "nih", "nci")) for s in srcs_low)
                out[str(cid)] = {
                    "n_pubmed": 1 if has_pub else 0,
                    "n_patents": 1 if has_pat else 0,
                    "n_sources": len(srcs),
                    "has_lit_source": has_pub or has_pat,
                    "has_chembl_xref": any("chembl" in s and "surechembl" not in s for s in srcs_low),
                    "sample_sources": srcs[:8],
                }
        for c in batch:
            if str(c) not in out:
                out[str(c)] = {
                    "n_pubmed": 0, "n_patents": 0, "n_sources": 0,
                    "has_lit_source": False, "has_chembl_xref": False, "sample_sources": [],
                }
        time.sleep(0.20)
        return out

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res_map in ex.map(_run_batch, batches):
            with lock:
                cache.update(res_map)
                done += len(res_map)
                if done % 600 < batch_size or done >= len(todo):
                    PUBCHEM_XREFS_CACHE.write_text(json.dumps(cache))
                    print(f"  PubChem XRefs: {done}/{len(todo)} queried ({time.monotonic() - t0:.1f}s)", flush=True)
    PUBCHEM_XREFS_CACHE.write_text(json.dumps(cache))
    return cache


def scan_local_chembl37(target_ik27: set[str], target_ik14: set[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Stream local chembl_37_chemreps.txt.gz and match exact InChIKey-27 & parent InChIKey-14."""
    exact_hits: dict[str, str] = {}
    conn14_hits: dict[str, str] = {}
    if not CHEMBL_GZ.exists():
        print(f"WARNING: {CHEMBL_GZ} not found yet; skipping local ChEMBL 37 scan.", flush=True)
        return exact_hits, conn14_hits

    t0 = time.monotonic()
    n_rows = 0
    with gzip.open(CHEMBL_GZ, "rt", encoding="utf-8", errors="ignore") as fh:
        header = fh.readline().strip().split("\t")
        ik_col = header.index("standard_inchi_key")
        id_col = header.index("chembl_id")
        for line in fh:
            n_rows += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= ik_col:
                continue
            ik = parts[ik_col]
            if not ik:
                continue
            ik14 = ik[:14]
            if ik14 in target_ik14:
                cid = parts[id_col]
                if ik14 not in conn14_hits:
                    conn14_hits[ik14] = cid
                if ik in target_ik27 and ik not in exact_hits:
                    exact_hits[ik] = cid
    print(
        f"Scanned ChEMBL 37 ({n_rows:,} compounds in {time.monotonic() - t0:.1f}s): "
        f"{len(exact_hits):,} exact InChIKey-27 hits, {len(conn14_hits):,} connectivity InChIKey-14 hits.",
        flush=True,
    )
    return exact_hits, conn14_hits


def main() -> None:
    tr = pd.read_csv(TRAIN_CSV)[[ID_COL, SMILES_COL]].copy()
    tr["split"] = "train"
    te = pd.read_csv(TEST_CSV)[[ID_COL, SMILES_COL]].copy()
    te["split"] = "test"
    df = pd.concat([tr, te], ignore_index=True)

    print(f"Standardizing & computing InChIKeys for {len(df):,} molecules...", flush=True)
    t0 = time.monotonic()
    std_smis, std_iks, std_ik14s, raw_iks, raw_ik14s = [], [], [], [], []
    for smi in df[SMILES_COL].astype(str):
        ss, sik, sik14, rik, rik14 = standardize_and_inchikey(smi)
        std_smis.append(ss)
        std_iks.append(sik)
        std_ik14s.append(sik14)
        raw_iks.append(rik)
        raw_ik14s.append(rik14)
    df["std_smiles"] = std_smis
    df["std_inchikey"] = std_iks
    df["std_inchikey14"] = std_ik14s
    df["raw_inchikey"] = raw_iks
    df["raw_inchikey14"] = raw_ik14s
    print(f"RDKit InChIKey computation done in {time.monotonic() - t0:.1f}s.", flush=True)

    # Pass 1: Local ChEMBL 37 scan (if download complete)
    all_ik27 = set(std_iks) | set(raw_iks)
    all_ik14 = set(std_ik14s) | set(raw_ik14s)
    exact_hits, conn14_hits = scan_local_chembl37(all_ik27, all_ik14)

    # Pass 2: PubChem PUG-REST + XRefs ONLY for molecules NOT already confirmed in local ChEMBL 37!
    non_chembl_iks = [
        ik
        for sik, sik14, rik, rik14 in zip(std_iks, std_ik14s, raw_iks, raw_ik14s, strict=True)
        if not (exact_hits.get(sik) or exact_hits.get(rik) or conn14_hits.get(sik14) or conn14_hits.get(rik14))
        for ik in (sik, rik)
        if ik
    ]
    cid_map = query_pubchem_cids(non_chembl_iks)
    matched_cids = [c for k, c in cid_map.items() if c is not None and k in set(non_chembl_iks)]
    xref_map = query_pubchem_xrefs(matched_cids)

    # Combine provenance for every compound
    records = []
    for _, r in df.iterrows():
        sik, sik14, rik, rik14 = r["std_inchikey"], r["std_inchikey14"], r["raw_inchikey"], r["raw_inchikey14"]
        ch_exact = exact_hits.get(sik) or exact_hits.get(rik) or ""
        ch_conn14 = conn14_hits.get(sik14) or conn14_hits.get(rik14) or ""
        pc_cid = cid_map.get(sik) or cid_map.get(rik)
        xr = xref_map.get(str(pc_cid), {}) if pc_cid is not None else {}

        n_pub = int(xr.get("n_pubmed", 0))
        n_pat = int(xr.get("n_patents", 0))
        n_src = int(xr.get("n_sources", 0))
        has_lit = bool(xr.get("has_lit_source", False))
        has_ch_xr = bool(xr.get("has_chembl_xref", False))

        in_chembl = bool(ch_exact or ch_conn14 or has_ch_xr)
        if in_chembl:
            status = "published_chembl"
            is_pub = True
        elif n_pub > 0 or n_pat > 0 or has_lit:
            status = "published_web_lit_patent"
            is_pub = True
        elif pc_cid is not None:
            status = "web_vendor_catalog_only"
            is_pub = False
        else:
            status = "novel_unpublished"
            is_pub = False

        records.append(
            {
                "in_chembl_exact": bool(ch_exact),
                "in_chembl_conn14": bool(ch_conn14),
                "chembl_id": ch_exact or ch_conn14,
                "pubchem_cid": pc_cid if pc_cid is not None else -1,
                "n_pubmed": n_pub,
                "n_patents": n_pat,
                "n_pubchem_sources": n_src,
                "has_lit_source": has_lit,
                "provenance_status": status,
                "is_published_lit": is_pub,
                "is_in_any_public_db": in_chembl or (pc_cid is not None),
            }
        )

    out_df = pd.concat([df, pd.DataFrame(records)], axis=1)
    OUT_PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PROCESSED, index=False)
    out_df.to_csv(OUT_EXP, index=False)

    print("\n=== Published vs New Compound Breakdown (ChEMBL 37 + PubChem/Web XRefs) ===", flush=True)
    for sp in ("train", "test"):
        sub = out_df[out_df["split"] == sp]
        print(f"\n--- {sp.upper()} (N={len(sub):,}) ---", flush=True)
        vc = sub["provenance_status"].value_counts()
        for k, v in vc.items():
            print(f"  {k:28s}: {v:5d} ({100 * v / len(sub):5.1f}%)", flush=True)
        print(f"  TOTAL Published/Literature  : {sub['is_published_lit'].sum():5d} ({100 * sub['is_published_lit'].mean():5.1f}%)", flush=True)
        print(f"  TOTAL In Any Public DB      : {sub['is_in_any_public_db'].sum():5d} ({100 * sub['is_in_any_public_db'].mean():5.1f}%)", flush=True)
        print(f"  TOTAL Novel (not in ChEMBL/Lit): {(~sub['is_published_lit']).sum():5d} ({100 * (~sub['is_published_lit']).mean():5.1f}%)", flush=True)


if __name__ == "__main__":
    main()
