#!/usr/bin/env python3
"""CLI runner for the Pure PrO-EFP & Out-of-Distribution (OOD) Experiment Suite (Runs P1, P2, P3).

Usage:
  uv run python scripts/run_pure_pro_ood.py --run p1
  uv run python scripts/run_pure_pro_ood.py --run p2
  uv run python scripts/run_pure_pro_ood.py --run p3
  uv run python scripts/run_pure_pro_ood.py --run all
"""

from __future__ import annotations

import argparse
import sys

from pro_efp.nn.pure_pro_ood import (
    run_p1_pure_pro_fmnist,
    run_p2_ood_suite_fmnist,
    run_p3_cifar10_resnet20_confirmation,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Pure PrO-EFP & OOD Evaluation Suite (P1, P2, P3).")
    parser.add_argument(
        "--run",
        type=str,
        default="all",
        choices=["p1", "p2", "p3", "all"],
        help="Which experiment run to execute.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[11, 22, 33],
        help="Seeds to run (default: 11 22 33).",
    )
    args = parser.parse_args()
    seeds = tuple(int(s) for s in args.seeds)

    if args.run in ("p1", "all"):
        run_p1_pure_pro_fmnist(seeds=seeds)
    if args.run in ("p2", "all"):
        run_p2_ood_suite_fmnist(seeds=seeds)
    if args.run in ("p3", "all"):
        run_p3_cifar10_resnet20_confirmation(seeds=seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
