"""End-to-end entrypoint: ChEMBL 37 + PubChem novelty ID -> Butina Tc>=0.35 splits -> Base zoo -> Ensemble."""

from __future__ import annotations

import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


def main() -> None:
    import build_butina_splits
    import eval_butina_ensemble
    import identify_published_novel
    import train_butina_base_zoo

    identify_published_novel.main()
    build_butina_splits.main()
    train_butina_base_zoo.main()
    eval_butina_ensemble.main()


if __name__ == "__main__":
    main()
