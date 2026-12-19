"""Full end-to-end training pipeline entrypoint for the Positive Linear Ensemble & Censoring experiment."""

from __future__ import annotations

import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


def main() -> None:
    import censoring_benchmark
    import eval_simple_ensembles
    import plot_stage3_results
    import run_censoring_ablation
    import train_base_zoo
    import train_base_zoo_round2

    censoring_benchmark.main()
    train_base_zoo.main()
    train_base_zoo_round2.main()
    eval_simple_ensembles.main()
    run_censoring_ablation.main()
    plot_stage3_results.plot_fig3()
    plot_stage3_results.plot_fig4(_THIS_DIR / "censoring_ablation.json")


if __name__ == "__main__":
    main()
