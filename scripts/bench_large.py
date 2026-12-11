"""Complexity benchmark including the 8M and 16M sizes, kept out of run_all.py for its runtime budget.

    python scripts/bench_large.py --config config.yaml

Writes results/tv3/large/: the same tables as run_all's benchmark, over complexity_sizes + complexity_sizes_large.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.complexity import ComplexityBenchmark  # noqa: E402
from src.config import Config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    config = Config.load(parser.parse_args().config)
    analysis = config["analysis"]
    folder = config.path("results") / "tv3" / "large"
    ComplexityBenchmark(config).run(analysis["complexity_sizes"] + analysis["complexity_sizes_large"], folder)
    print(folder)


if __name__ == "__main__":
    main()
