"""Download multiple high-quality human holo PDB structures per assay protein and select the best primary structure."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

from src.config import RAW_DATA_DIR

PDB_ROOT = RAW_DATA_DIR / "pdb"
MANIFEST_PATH = PDB_ROOT / "proteins_manifest.json"

# Solvent/buffer/ion/cofactor CCD codes to ignore when identifying the primary drug/inhibitor ligand
IGNORE_COMP_IDS = {
    "HOH",
    "DOD",
    "SO4",
    "PO4",
    "GOL",
    "EDO",
    "PEG",
    "PGE",
    "1PE",
    "P6G",
    "PG4",
    "PE4",
    "PE8",
    "CL",
    "NA",
    "K",
    "MG",
    "CA",
    "ZN",
    "MN",
    "FE",
    "CU",
    "IOD",
    "BR",
    "F",
    "ACT",
    "ACY",
    "FMT",
    "DMS",
    "MES",
    "TRS",
    "EPE",
    "CIT",
    "TAR",
    "SUC",
    "GLC",
    "NAG",
    "NDG",
    "BMA",
    "MAN",
    "FUC",
    "HEM",
    "HEC",
    "HEA",
    "FAD",
    "FMN",
    "NAD",
    "NAP",
    "ATP",
    "ADP",
    "AMP",
    "GTP",
    "GDP",
    "AGS",
    "CLR",
    "Y01",
    "CHS",
    "PLM",
    "MYR",
    "OLA",
    "STE",
    "BOG",
    "LMG",
    "DDM",
    "LMT",
    "PC1",
    "PEE",
    "POP",
    "3PE",
    "9PE",
    "P1O",
    "D10",
    "D12",
    "UNL",
    "UNK",
    "MSE",
    "SEP",
    "TPO",
    "PTR",
    "CSO",
    "IMD",
    "BME",
    "DTT",
    "MPD",
    "IPA",
    "EOH",
    "MOH",
    "ACN",
    "BTB",
    "NHE",
    "FLC",
    "MLI",
    "OXM",
}

# Verified high-resolution human assay proteins across all 5 challenge endpoints.
# Each entry lists multiple candidate PDBs to download (first = selected primary high-quality structure).
ASSAY_PROTEINS: list[dict[str, Any]] = [
    {
        "key": "hERG_KCNH2",
        "assay": "hERG_Inhibition / hERG_Tier",
        "gene": "KCNH2",
        "uniprot": "Q12809",
        "role": "Cardiac hERG Kv11.1 potassium channel pore block",
        "primary_pdb": "8ZYP",
        "candidates": [
            "8ZYP",
            "8ZYQ",
            "8ZYO",
        ],  # E-4031 (3.19A), pimozide (3.18A), astemizole (3.29A)
    },
    {
        "key": "CYP3A4",
        "assay": "HLM_CLint",
        "gene": "CYP3A4",
        "uniprot": "P08684",
        "role": "Primary hepatic drug-metabolizing P450 (~30-50% of drugs)",
        "primary_pdb": "3NXU",
        "candidates": [
            "3NXU",
            "4D6Z",
            "2J0D",
            "5VC0",
        ],  # ritonavir (2.0A), inhibitor (1.93A), erythromycin (2.86A), ritonavir
    },
    {
        "key": "CYP2D6",
        "assay": "HLM_CLint",
        "gene": "CYP2D6",
        "uniprot": "P10635",
        "role": "Major hepatic P450 for basic/cationic drugs",
        "primary_pdb": "4WNU",
        "candidates": [
            "4WNU",
            "3TBG",
            "4WNV",
            "3QM4",
        ],  # quinidine (2.26A), thioridazine (2.10A), quinine (2.35A), prinomastat
    },
    {
        "key": "CYP2C9",
        "assay": "HLM_CLint",
        "gene": "CYP2C9",
        "uniprot": "P11712",
        "role": "Major hepatic P450 for acidic/neutral drugs",
        "primary_pdb": "1R9O",
        "candidates": [
            "1R9O",
            "5A5I",
            "5W0C",
            "1OG5",
        ],  # flurbiprofen (2.0A), inhibitor (2.0A), TCA007 (2.0A), warfarin (2.55A)
    },
    {
        "key": "CYP2C19",
        "assay": "HLM_CLint",
        "gene": "CYP2C19",
        "uniprot": "P33261",
        "role": "Hepatic P450 isoform",
        "primary_pdb": "4GQS",
        "candidates": ["4GQS"],  # 0XV selective inhibitor (2.87A)
    },
    {
        "key": "CYP1A2",
        "assay": "HLM_CLint",
        "gene": "CYP1A2",
        "uniprot": "P05177",
        "role": "Hepatic P450 for planar aromatic drugs",
        "primary_pdb": "2HI4",
        "candidates": ["2HI4"],  # alpha-naphthoflavone (1.95A)
    },
    {
        "key": "CYP2C8",
        "assay": "HLM_CLint",
        "gene": "CYP2C8",
        "uniprot": "P10632",
        "role": "Hepatic P450 for large/acidic drugs",
        "primary_pdb": "2NNJ",
        "candidates": [
            "2NNJ",
            "2VN0",
            "2NNI",
        ],  # felodipine (2.28A), troglitazone (2.70A), montelukast (2.80A)
    },
    {
        "key": "HSA_ALB_Site1",
        "assay": "PPB_fu",
        "gene": "ALB",
        "uniprot": "P02768",
        "role": "Human Serum Albumin Sudlow Site I (warfarin/acidic pocket)",
        "primary_pdb": "2BXD",
        "candidates": [
            "2BXD",
            "2BXC",
            "6YG9",
        ],  # warfarin (3.05A), phenylbutazone (3.1A), GN-07 (1.89A)
    },
    {
        "key": "HSA_ALB_Site2",
        "assay": "PPB_fu",
        "gene": "ALB",
        "uniprot": "P02768",
        "role": "Human Serum Albumin Sudlow Site II (ibuprofen/diazepam pocket)",
        "primary_pdb": "2BXG",
        "candidates": [
            "2BXG",
            "2BXF",
            "8RCO",
        ],  # ibuprofen (2.7A), diazepam (2.95A), aristolochic acid II (1.90A)
    },
    {
        "key": "AGP_ORM",
        "assay": "PPB_fu",
        "gene": "ORM1/ORM2",
        "uniprot": "P02763",
        "role": "Human alpha-1-acid glycoprotein (basic/neutral plasma protein binding)",
        "primary_pdb": "3APW",
        "candidates": [
            "3APW",
            "3APU",
            "3APV",
            "3KQ0",
        ],  # chlorpromazine, disopyramide, amitriptyline, ORM1 (1.80A)
    },
    {
        "key": "Pgp_ABCB1",
        "assay": "MDCK-MDR1_Papp",
        "gene": "ABCB1",
        "uniprot": "P08183",
        "role": "P-glycoprotein / MDR1 efflux transporter (assayed with elacridar)",
        "primary_pdb": "8Y6H",
        "candidates": [
            "8Y6H",
            "8Y6I",
            "7A69",
            "7A6F",
        ],  # elacridar (2.49A), elacridar nanodisc (2.54A), vincristine (3.2A), zosuquidar (3.5A)
    },
    {
        "key": "BCRP_ABCG2",
        "assay": "MDCK-MDR1_Papp",
        "gene": "ABCG2",
        "uniprot": "Q9UNQ0",
        "role": "Breast cancer resistance protein efflux transporter (elacridar-inhibited)",
        "primary_pdb": "8QCM",
        "candidates": ["8QCM", "8Q7B", "8PY4"],  # MZ82 (2.39A), MZ29 (2.56A), Ko143 (3.0A)
    },
    {
        "key": "OCT2_SLC22A2",
        "assay": "RPTEC_Cytotoxicity",
        "gene": "SLC22A2",
        "uniprot": "O15244",
        "role": "Renal proximal tubule organic cation uptake transporter",
        "primary_pdb": "8ET9",
        "candidates": ["8ET9"],  # MPP+ (3.61A)
    },
    {
        "key": "OAT1_SLC22A6",
        "assay": "RPTEC_Cytotoxicity",
        "gene": "SLC22A6",
        "uniprot": "Q4U2R8",
        "role": "Renal proximal tubule organic anion uptake transporter (antibiotic/nephrotoxin uptake)",
        "primary_pdb": "9M8Y",
        "candidates": [
            "9M8Y",
            "9J04",
            "9U55",
            "9M9V",
        ],  # cefazolin antibiotic (3.27A), cidofovir (3.15A), probenecid (3.17A), adefovir (3.31A)
    },
    {
        "key": "MATE1_SLC47A1",
        "assay": "RPTEC_Cytotoxicity",
        "gene": "SLC47A1",
        "uniprot": "Q96FL8",
        "role": "Renal proximal tubule apical cation efflux transporter",
        "primary_pdb": "9R1F",
        "candidates": [
            "9R1F",
            "9R1E",
            "9R10",
        ],  # metformin (2.31A), MPP+ (3.20A), cimetidine (3.30A)
    },
]


def fetch_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=20) as resp:
        return json.loads(resp.read().decode())


def download_structure(pdb_id: str, out_dir: Path) -> Path:
    """Download .pdb (or .cif fallback for large cryo-EM structures) from RCSB."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = out_dir / f"{pdb_id}.pdb"
    cif_path = out_dir / f"{pdb_id}.cif"
    if pdb_path.exists() and pdb_path.stat().st_size > 1000:
        return pdb_path
    if cif_path.exists() and cif_path.stat().st_size > 1000:
        return cif_path

    for ext, dst in [("pdb", pdb_path), ("cif", cif_path)]:
        url = f"https://files.rcsb.org/download/{pdb_id}.{ext}"
        try:
            urllib.request.urlretrieve(url, dst)
            if dst.exists() and dst.stat().st_size > 1000:
                return dst
        except OSError:
            if dst.exists():
                dst.unlink()
    raise RuntimeError(f"Failed to download {pdb_id} from RCSB")


def fetch_entry_ligands(pdb_id: str) -> tuple[float | None, str, list[dict[str, Any]]]:
    """Fetch resolution, method, and drug-like nonpolymer ligands + SMILES from RCSB Data API."""
    entry = fetch_json(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}")
    res = entry.get("rcsb_entry_info", {}).get("resolution_combined", [None])[0]
    meth = entry.get("exptl", [{}])[0].get("method", "unknown")
    nonpoly_ids = entry.get("rcsb_entry_container_identifiers", {}).get(
        "non_polymer_entity_ids", []
    )

    ligands: list[dict[str, Any]] = []
    for eid in nonpoly_ids:
        ent = fetch_json(f"https://data.rcsb.org/rest/v1/core/nonpolymer_entity/{pdb_id}/{eid}")
        comp_id = ent.get("pdbx_entity_nonpoly", {}).get("comp_id", "")
        if not comp_id or comp_id in IGNORE_COMP_IDS:
            continue
        chem = fetch_json(f"https://data.rcsb.org/rest/v1/core/chemcomp/{comp_id}")
        descs = chem.get("rcsb_chem_comp_descriptor", {})
        smi = (
            descs.get("SMILES_stereo")
            or descs.get("SMILES")
            or descs.get("smilesstereo")
            or descs.get("smiles")
            or ""
        )
        mol = Chem.MolFromSmiles(smi) if smi else None
        n_heavy = mol.GetNumHeavyAtoms() if mol is not None else 0
        if n_heavy < 6:
            continue
        can_smi = Chem.MolToSmiles(mol) if mol is not None else smi
        ligands.append(
            {
                "comp_id": comp_id,
                "name": ent.get("rcsb_nonpolymer_entity", {}).get("pdbx_description", ""),
                "n_heavy": n_heavy,
                "smiles": can_smi,
            }
        )
    ligands.sort(key=lambda x: -x["n_heavy"])
    return res, meth, ligands


def parse_atoms_pdb_or_cif(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse protein ATOM and ligand HETATM heavy atoms from .pdb or .cif without external deps."""
    prot: list[dict[str, Any]] = []
    het: list[dict[str, Any]] = []
    text = path.read_text(errors="replace")
    if path.suffix.lower() == ".pdb":
        for ln in text.splitlines():
            rec = ln[:6].strip()
            if rec not in ("ATOM", "HETATM") or len(ln) < 54:
                continue
            alt = ln[16].strip()
            if alt not in ("", "A", "1"):
                continue
            elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
            aname = ln[12:16].strip()
            if not elem:
                elem = "".join(c for c in aname if c.isalpha())[:2].upper()
            if elem in ("H", "D"):
                continue
            resname = ln[17:20].strip()
            chain = ln[21].strip()
            resseq = ln[22:26].strip()
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            item = {"elem": elem, "res": resname, "chain": chain, "resseq": resseq, "xyz": xyz}
            (prot if rec == "ATOM" else het).append(item)
    else:
        # Minimal mmCIF _atom_site parser
        lines = text.splitlines()
        cols: list[str] = []
        in_atom_site = False
        i = 0
        while i < len(lines):
            s = lines[i].strip()
            if s == "loop_":
                j = i + 1
                tmp_cols = []
                while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                    tmp_cols.append(lines[j].strip().split(".")[1])
                    j += 1
                if tmp_cols:
                    cols = tmp_cols
                    in_atom_site = True
                    i = j
                    continue
            if in_atom_site:
                if not s or s.startswith(("#", "_")) or s == "loop_":
                    break
                parts = s.split()
                if len(parts) < len(cols):
                    i += 1
                    continue
                row = dict(zip(cols, parts))
                rec = row.get("group_PDB", "")
                if rec not in ("ATOM", "HETATM"):
                    i += 1
                    continue
                alt = row.get("label_alt_id", ".")
                if alt not in (".", "?", "A", "1"):
                    i += 1
                    continue
                if row.get("pdbx_PDB_model_num", "1") != "1":
                    i += 1
                    continue
                elem = row.get("type_symbol", "").upper()
                if elem in ("H", "D"):
                    i += 1
                    continue
                xyz = (float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"]))
                item = {
                    "elem": elem,
                    "res": row.get("label_comp_id", ""),
                    "chain": row.get("auth_asym_id", row.get("label_asym_id", "")),
                    "resseq": row.get("auth_seq_id", row.get("label_seq_id", "")),
                    "xyz": xyz,
                }
                (prot if rec == "ATOM" else het).append(item)
            i += 1
    return prot, het


def count_pocket_atoms(path: Path, comp_id: str, cutoff: float = 6.0) -> int:
    """Count protein heavy atoms within `cutoff` Angstroms of the first instance of `comp_id`."""
    prot, het = parse_atoms_pdb_or_cif(path)
    lig_atoms = [a for a in het if a["res"] == comp_id]
    if not lig_atoms or not prot:
        return 0
    # Group by (chain, resseq) and pick the instance with the most atoms
    groups: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    for a in lig_atoms:
        groups.setdefault((a["chain"], a["resseq"]), []).append(a["xyz"])
    best_xyz = np.asarray(max(groups.values(), key=len), dtype=np.float32)
    prot_xyz = np.asarray([a["xyz"] for a in prot], dtype=np.float32)
    d2 = ((prot_xyz[:, None, :] - best_xyz[None, :, :]) ** 2).sum(axis=-1)
    return int((d2.min(axis=1) <= cutoff * cutoff).sum())


def main() -> None:
    PDB_ROOT.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    total_downloaded = 0

    for spec in ASSAY_PROTEINS:
        pdir = PDB_ROOT / spec["key"]
        entries = []
        for pid in spec["candidates"]:
            path = download_structure(pid, pdir)
            res, meth, ligs = fetch_entry_ligands(pid)
            primary_lig = ligs[0] if ligs else None
            pkt_n = count_pocket_atoms(path, primary_lig["comp_id"]) if primary_lig else 0
            entries.append(
                {
                    "pdb_id": pid,
                    "file": str(path.relative_to(PDB_ROOT.parents[1])),
                    "resolution_A": res,
                    "method": meth,
                    "primary_ligand": primary_lig,
                    "all_ligands": ligs,
                    "pocket_atoms_6A": pkt_n,
                }
            )
            total_downloaded += 1
            lig_str = (
                f"{primary_lig['comp_id']}({primary_lig['n_heavy']}ha, pkt6A={pkt_n})"
                if primary_lig
                else "NONE"
            )
            print(f"  [{spec['key']:15s}] {pid} | {res}A | {lig_str} -> {path.name}", flush=True)

        # Verify primary_pdb has a valid pocket & ligand; otherwise fall back to best holo candidate
        chosen = next((e for e in entries if e["pdb_id"] == spec["primary_pdb"]), entries[0])
        if chosen["pocket_atoms_6A"] < 15:
            holo = [e for e in entries if e["pocket_atoms_6A"] >= 15]
            if holo:
                chosen = min(holo, key=lambda e: e["resolution_A"] or 99.0)

        manifest.append(
            {
                **{k: v for k, v in spec.items() if k != "candidates"},
                "selected_pdb": chosen["pdb_id"],
                "selected_entry": chosen,
                "all_downloaded": entries,
            }
        )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(
        f"\nDownloaded {total_downloaded} structures across {len(manifest)} assay protein sites -> {MANIFEST_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
