"""One-click VS Code benchmark runner for LogisticRegression (1, 2, and 3 workers)."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import ensure_repo_on_syspath, run_benchmark_suite  # noqa: E402
from train import SPEC, evaluate_model, prepare_dataset  # noqa: E402

ensure_repo_on_syspath(HERE)


if __name__ == "__main__":
    run_benchmark_suite(SPEC, prepare_dataset, evaluate_model, worker_counts=(1, 2, 3))
