"""Download RCSB PDB/mmCIF structures and prepare clean GNINA receptors + binding boxes."""

import json
import shlex
import urllib.request
from pathlib import Path

import numpy as np

from src.config import DATA_DIR, PDB_DIR, RECEPTORS_DIR

COFACTOR_RESNAMES = {"HEM", "HEC", "HEA"}

# All 15 ADMET targets ordered by assay coverage priority
PRIORITY_PROTEINS = [
    "hERG_KCNH2",     # Track 2 + aux: cardiac hERG pore (8ZYP)
    "CYP3A4",         # HLM_CLint: primary hepatic P450 (3NXU)
    "HSA_ALB_Site1",  # PPB_fu: serum albumin Sudlow Site I (2BXD)
    "Pgp_ABCB1",      # MDCK-MDR1_Papp: P-gp efflux transporter (8Y6H)
    "OAT1_SLC22A6",   # RPTEC_Cytotoxicity: renal anion uptake (9M8Y)
    "CYP2D6",         # HLM_CLint: basic/cationic P450 (4WNU)
    "HSA_ALB_Site2",  # PPB_fu: serum albumin Sudlow Site II (2BXG)
    "AGP_ORM",        # PPB_fu: basic/neutral plasma binding (3APW)
    "BCRP_ABCG2",     # MDCK-MDR1_Papp: BCRP efflux (8QCM)
    "OCT2_SLC22A2",   # RPTEC_Cytotoxicity: renal cation uptake (8ET9)
    "CYP2C9",         # HLM_CLint: acidic/neutral P450 (1R9O)
    "MATE1_SLC47A1",  # RPTEC_Cytotoxicity: renal apical efflux (9R1F)
    "CYP1A2",         # HLM_CLint: planar aromatic P450 (2HI4)
    "CYP2C8",         # HLM_CLint: large/acidic P450 (2NNJ)
    "CYP2C19",        # HLM_CLint: hepatic P450 (4GQS)
]


def _parse_cif_atoms(path: Path) -> list[dict]:
    """Minimal mmCIF _atom_site parser returning ATOM/HETATM records."""
    lines = path.read_text(errors="ignore").splitlines()
    cols: list[str] = []
    rows: list[dict] = []
    in_loop = False
    reading = False
    for line in lines:
        s = line.strip()
        if s == "loop_":
            in_loop = True
            cols = []
            reading = False
            continue
        if in_loop and s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1])
            continue
        if in_loop and cols and not s.startswith("_"):
            reading = True
        if reading:
            if not s or s.startswith(("#", "_")) or s == "loop_":
                if rows:
                    break
                in_loop = False
                reading = False
                continue
            try:
                parts = shlex.split(s)
            except ValueError:
                parts = s.split()
            if len(parts) < len(cols):
                continue
            rec = dict(zip(cols, parts, strict=False))
            if rec.get("pdbx_PDB_model_num", "1") not in ("1", ".", "?"):
                continue
            alt = rec.get("label_alt_id", ".")
            if alt not in (".", "?", "A", "1"):
                continue
            seq_raw = (
                rec.get("auth_seq_id", rec.get("label_seq_id", "1"))
                .replace("?", "1")
                .replace(".", "1")
            )
            chain_full = rec.get("auth_asym_id", rec.get("label_asym_id", "A"))
            rows.append(
                {
                    "record": rec.get("group_PDB", "ATOM"),
                    "atom_name": rec.get("label_atom_id", "C").strip("\"'"),
                    "resname": rec.get("label_comp_id", "UNK"),
                    "chain": chain_full[:1],
                    "chain_full": chain_full,
                    "resseq": int(float(seq_raw)),
                    "x": float(rec["Cartn_x"]),
                    "y": float(rec["Cartn_y"]),
                    "z": float(rec["Cartn_z"]),
                    "elem": rec.get("type_symbol", "C").upper()[:2],
                }
            )
    return rows


def _fmt_pdb_line(serial: int, r: dict) -> str:
    aname = r["atom_name"]
    aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname[:4]:<4s}"
    return (
        f"{r['record']:<6s}{serial:5d} {aname_fmt} {r['resname']:>3s} "
        f"{r['chain']:1s}{r['resseq']:4d}    "
        f"{r['x']:8.3f}{r['y']:8.3f}{r['z']:8.3f}  1.00  0.00          {r['elem']:>2s}\n"
    )


def download_pdbs(manifest_path: Path | None = None) -> Path:
    """Ensure every PDB/mmCIF listed in proteins_manifest.json exists in data/external/pdb/."""
    mp = manifest_path or (PDB_DIR / "proteins_manifest.json")
    if not mp.exists():
        raise FileNotFoundError(f"Missing PDB manifest: {mp}")

    PDB_DIR.mkdir(parents=True, exist_ok=True)
    entries = json.loads(mp.read_text())
    missing: set[str] = set()
    for entry in entries:
        for item in [entry["selected_entry"], *entry.get("all_downloaded", [])]:
            fn = Path(item["file"]).name
            if not (PDB_DIR / fn).exists():
                missing.add(fn)

    for fn in sorted(missing):
        url = f"https://files.rcsb.org/download/{fn}"
        dst = PDB_DIR / fn
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
        print(f"Downloaded {fn} -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)

    return mp


def prepare_receptor(pocket_id: str, manifest_path: Path | None = None, force: bool = False) -> dict:
    """Prepare data/processed/receptors/{pocket_id}/{receptor.pdb, reflig.pdb, box.json}."""
    mp = manifest_path or (PDB_DIR / "proteins_manifest.json")
    entries = {e["key"]: e for e in json.loads(mp.read_text())}
    if pocket_id not in entries:
        raise ValueError(f"Unknown pocket_id={pocket_id!r}. Available: {sorted(entries)}")

    out_dir = RECEPTORS_DIR / pocket_id
    rec_out = out_dir / "receptor.pdb"
    lig_out = out_dir / "reflig.pdb"
    box_out = out_dir / "box.json"

    if (
        not force
        and rec_out.exists()
        and lig_out.exists()
        and box_out.exists()
        and rec_out.stat().st_size > 1000
    ):
        return json.loads(box_out.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    entry = entries[pocket_id]
    sel = entry["selected_entry"]
    src_path = PDB_DIR / Path(sel["file"]).name
    if not src_path.exists():
        src_path = DATA_DIR / sel["file"]
    if not src_path.exists():
        raise FileNotFoundError(f"Missing raw structure for {pocket_id}: {src_path}")

    lig_comp = sel["primary_ligand"]["comp_id"]

    if src_path.suffix == ".cif":
        atoms = _parse_cif_atoms(src_path)
        lig_groups_cif: dict[tuple[str, int], list[dict]] = {}
        for a in atoms:
            if a["record"] == "HETATM" and a["resname"] == lig_comp and a["elem"] not in ("H", "D"):
                lig_groups_cif.setdefault((a["chain_full"], a["resseq"]), []).append(a)
        lig_atoms = max(lig_groups_cif.values(), key=len) if lig_groups_cif else []
        rec_atoms = [
            a
            for a in atoms
            if a["record"] == "ATOM"
            or (a["record"] == "HETATM" and a["resname"] in COFACTOR_RESNAMES)
        ]
        with rec_out.open("w") as f:
            for i, a in enumerate(rec_atoms, 1):
                f.write(_fmt_pdb_line(min(i, 99999), a))
            f.write("END\n")
        with lig_out.open("w") as f:
            for i, a in enumerate(lig_atoms, 1):
                f.write(_fmt_pdb_line(min(i, 99999), a))
            f.write("END\n")
        lig_coords = np.array([[a["x"], a["y"], a["z"]] for a in lig_atoms], dtype=float)
    else:
        rec_lines: list[str] = []
        lig_groups: dict[tuple[str, str], list[str]] = {}
        for line in src_path.read_text(errors="ignore").splitlines():
            if line.startswith("MODEL ") and rec_lines:
                break
            if line.startswith(("ATOM  ", "HETATM")):
                if line[16:17] not in (" ", "A"):
                    continue
                resname = line[17:20].strip()
                if line.startswith("ATOM  ") or resname in COFACTOR_RESNAMES:
                    rec_lines.append(line[:16] + " " + line[17:] + "\n")
                elif resname == lig_comp:
                    gid = (line[21:22], line[22:26].strip())
                    lig_groups.setdefault(gid, []).append(line[:16] + " " + line[17:] + "\n")
        best_lig = max(lig_groups.values(), key=len) if lig_groups else []
        rec_out.write_text("".join(rec_lines) + "END\n")
        lig_out.write_text("".join(best_lig) + "END\n")
        lig_coords = np.array(
            [[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in best_lig],
            dtype=float,
        )

    if len(lig_coords) < 5:
        raise RuntimeError(f"Missing reference ligand {lig_comp} in {src_path}!")

    center = lig_coords.mean(axis=0)
    span = lig_coords.max(axis=0) - lig_coords.min(axis=0)
    box = np.clip(span + 8.0, 18.0, 30.0)
    meta = {
        "pocket_id": pocket_id,
        "assay": entry["assay"],
        "pdb_id": sel["pdb_id"],
        "lig_comp": lig_comp,
        "n_lig_atoms": len(lig_coords),
        "center": [round(float(x), 3) for x in center],
        "box_size": [round(float(x), 3) for x in box],
    }
    box_out.write_text(json.dumps(meta, indent=2))
    return meta


def prepare_all_receptors(
    pocket_ids: list[str] | None = None,
    manifest_path: Path | None = None,
    force: bool = False,
) -> Path:
    """Prepare all target receptors and write data/processed/receptors/manifest.json."""
    targets = pocket_ids or PRIORITY_PROTEINS
    RECEPTORS_DIR.mkdir(parents=True, exist_ok=True)
    metas = [prepare_receptor(pid, manifest_path=manifest_path, force=force) for pid in targets]
    out_manifest = RECEPTORS_DIR / "manifest.json"
    payload = json.dumps(metas, indent=2)
    if not out_manifest.exists() or out_manifest.read_text() != payload:
        out_manifest.write_text(payload)
    print(f"Prepared {len(metas)} receptors -> {RECEPTORS_DIR}", flush=True)
    return out_manifest
