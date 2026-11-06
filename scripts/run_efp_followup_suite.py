#!/usr/bin/env python3
"""Execute the decisive follow-up diagnostic and repair suite for two-stream raw log-score PrO-EFP
(markdowns/EFP-run-analysis.md §1–§4).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import pro_efp.config  # noqa: F401
from pro_efp.nn.followup_analysis import (
    DEFAULT_FIGURES_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SNAPSHOTS_DIR,
    run_part1_reconciliations,
    run_part2_tracker_replay_and_repair,
    run_part3_short_paired_causal_forks,
    run_part4_repaired_coupled_and_frozen_kernel,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EFP Follow-up Analysis & Repair Suite")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--force", action="store_true", help="Recompute even if cached JSON exists")
    parser.add_argument("--part", type=int, default=0, help="0=all, or 1, 2, 3, 4")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.part in (0, 1):
        run_part1_reconciliations(
            results_dir=DEFAULT_RESULTS_DIR,
            snapshots_dir=DEFAULT_SNAPSHOTS_DIR,
            seed=args.seed,
            force=args.force,
        )
    if args.part in (0, 2):
        run_part2_tracker_replay_and_repair(
            results_dir=DEFAULT_RESULTS_DIR,
            snapshots_dir=DEFAULT_SNAPSHOTS_DIR,
            seed=args.seed,
            force=args.force,
        )
    if args.part in (0, 3):
        run_part3_short_paired_causal_forks(
            results_dir=DEFAULT_RESULTS_DIR,
            snapshots_dir=DEFAULT_SNAPSHOTS_DIR,
            seed=args.seed,
            n_passes=4,
            force=args.force,
        )
    if args.part in (0, 4):
        run_part4_repaired_coupled_and_frozen_kernel(
            results_dir=DEFAULT_RESULTS_DIR,
            snapshots_dir=DEFAULT_SNAPSHOTS_DIR,
            seed=args.seed,
            total_passes=24,
            frozen_passes=8,
            force=args.force,
        )
    print(f"\n=== Follow-up Suite Completed in {time.perf_counter() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
