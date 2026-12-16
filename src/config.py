from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJ_ROOT / "models"

HF_DATASET_REPO = "openadmet/pharebio-challenge-train-test"
ID_COL = "Molecule_Name"
SMILES_COL = "SMILES"

LOG10_TARGETS = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu"]
LINEAR_TARGETS = ["RPTEC_Cytotoxicity", "hERG_Inhibition"]
SUBMISSION_REGRESSION_TARGETS = [*LOG10_TARGETS, "RPTEC_Cytotoxicity"]
REGRESSION_TARGETS = LINEAR_TARGETS + LOG10_TARGETS
CLASSIFICATION_TARGETS = ["hERG_Tier"]
