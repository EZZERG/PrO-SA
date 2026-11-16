#!/usr/bin/env python3
"""Resumable CLI runner for the Single-Seed 300-Epoch High-Dimensional PrO-EFP
Kernel & Exploration Screening Suite (`ResNet-20-FRN-2x` on CIFAR-100, `seed = 11`).

Usage:
  # Stage 1 (Runs Stages 1A -> 1B -> 1C -> 1D on seed=11, writes report & JSON, then HALTS):
  .venv/bin/python scripts/run_cifar100_kernel_screen.py --stage 1

  # Optional: run ep251..300 tail on all 5 Log-PrO arms instead of K0 + top-2:
  .venv/bin/python scripts/run_cifar100_kernel_screen.py --stage 1 --tail-all-arms

  # Optional: resume or run a single specific arm:
  .venv/bin/python scripts/run_cifar100_kernel_screen.py --stage 1 --arm K2_RMS_BAOAB

  # Stage 2 (Authorized per-track only AFTER Stage 1 review):
  .venv/bin/python scripts/run_cifar100_kernel_screen.py --stage 2 --run-log-cold
  .venv/bin/python scripts/run_cifar100_kernel_screen.py --stage 2 --run-brier-cold
"""

from __future__ import annotations

import argparse
import sys

from pro_efp.nn.resnet_cifar100_screen import (
    run_stage1_screening,
    run_stage2_screening,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ResNet-20-FRN-2x CIFAR-100 300-Epoch PrO-EFP Kernel Screening Suite (seed=11)."
    )
    parser.add_argument(
        "--stage",
        type=int,
        required=True,
        choices=[1, 2],
        help="Execution stage: 1 (Stages 1A-1D + Hard Stop) or 2 (Cold-start & Method C follow-ups).",
    )
    parser.add_argument(
        "--arm",
        type=str,
        default=None,
        help="Optional single arm name to run/resume.",
    )
    parser.add_argument(
        "--tail-all-arms",
        action="store_true",
        help="In Stage 1C, run the ep251..300 frozen-Q_z250 tail on all 5 arms (K0..K4) instead of K0 + top 2.",
    )
    parser.add_argument(
        "--run-log-cold",
        action="store_true",
        help="In Stage 2, execute Stage 2A (Cold-Start Pure Log-PrO-EFP & Method C).",
    )
    parser.add_argument(
        "--run-brier-cold",
        action="store_true",
        help="In Stage 2, execute Stage 2B (Cold-Start Pure Brier-PrO-EFP, DE_Base_Brier, & Method C).",
    )

    args = parser.parse_args()
    if args.stage == 1:
        run_stage1_screening(
            tail_all_arms=bool(args.tail_all_arms),
            only_arm=args.arm,
        )
        return 0

    if not args.run_log_cold and not args.run_brier_cold:
        parser.error("Stage 2 requires at least one of --run-log-cold or --run-brier-cold.")
    run_stage2_screening(
        run_log_cold=bool(args.run_log_cold),
        run_brier_cold=bool(args.run_brier_cold),
        only_arm=args.arm,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
