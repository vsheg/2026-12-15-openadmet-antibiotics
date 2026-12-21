import os
from pathlib import Path


def _resolve_assets_root(proj_root: Path) -> Path:
    """Resolve canonical root for gitignored data/ and models/ across worktrees."""
    if env := os.environ.get("OPENADMET_ASSETS_DIR"):
        return Path(env).expanduser().resolve()
    if (proj_root / "data").exists() or (proj_root / "models").exists():
        return proj_root
    dot_git = proj_root / ".git"
    if dot_git.is_file():
        first = dot_git.read_text().splitlines()[0].strip()
        if first.startswith("gitdir:"):
            gitdir = Path(first.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (proj_root / gitdir).resolve()
            commondir_file = gitdir / "commondir"
            if commondir_file.is_file():
                common = (gitdir / commondir_file.read_text().strip()).resolve()
                return common.parent
    return proj_root


PROJ_ROOT = Path(__file__).resolve().parents[1]
ASSETS_ROOT = _resolve_assets_root(PROJ_ROOT)

DATA_DIR = ASSETS_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ASSETS_ROOT / "models"

PDB_DIR = EXTERNAL_DATA_DIR / "pdb"
RECEPTORS_DIR = PROCESSED_DATA_DIR / "receptors"
CONFORMERS_DIR = PROCESSED_DATA_DIR / "etkdgv3"
FEATURES_DIR = PROCESSED_DATA_DIR / "features"
GNINA_DIR = PROCESSED_DATA_DIR / "gnina"
GNINA_POSES_DIR = GNINA_DIR / "poses"

HF_DATASET_REPO = "openadmet/pharebio-challenge-train-test"
ID_COL = "Molecule_Name"
SMILES_COL = "SMILES"

LOG10_TARGETS = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu"]
LINEAR_TARGETS = ["RPTEC_Cytotoxicity", "hERG_Inhibition"]
SUBMISSION_REGRESSION_TARGETS = [*LOG10_TARGETS, "RPTEC_Cytotoxicity"]
REGRESSION_TARGETS = LINEAR_TARGETS + LOG10_TARGETS
CLASSIFICATION_TARGETS = ["hERG_Tier"]
