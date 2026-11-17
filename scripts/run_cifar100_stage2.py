#!/usr/bin/env python3
"""Resumable Staged CLI Runner for CIFAR-100 `ResNet-20-FRN-2x` Stage 2 Follow-Ups (`seed = 11`).

Execution Order (OOD-First -> High-Yield Training Follow-Ups):
  1. Phase 2A (`~12 min`, inference-only, RUN FIRST):
     .venv/bin/python scripts/run_cifar100_stage2.py --phase 2a_ood
  2. Full remaining pipeline (resumes past completed phases; auto-skips K5 if Phase 2A wins OOD):
     .venv/bin/python scripts/run_cifar100_stage2.py --phase all --run-k5 auto

Individual phases / arms can also be run or resumed independently:
  .venv/bin/python scripts/run_cifar100_stage2.py --phase 2b --arm EFP_Log_Cold
  .venv/bin/python scripts/run_cifar100_stage2.py --phase 2c --run-k5 always
  .venv/bin/python scripts/run_cifar100_stage2.py --phase 2d
  .venv/bin/python scripts/run_cifar100_stage2.py --phase 2e
"""

from __future__ import annotations

import argparse
import sys

from pro_efp.nn.resnet_cifar100_stage2 import run_stage2_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run CIFAR-100 ResNet-20-FRN-2x Stage 2 OOD-First, Cold-Start, Method C, & N=4 Suite (seed=11)."
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["2a_ood", "2b", "2c", "2d", "2e", "all"],
        help="Execution phase: 2a_ood (Stage 1 OOD first), 2b (Cold + Method C), 2c (K5), 2d (N=4), 2e (Final OOD + Master Report), or all.",
    )
    parser.add_argument(
        "--run-k5",
        type=str,
        default="auto",
        choices=["auto", "always", "never"],
        help="Gating mode for Phase 2C K5_CleanGHMC_4x: auto (skip if ood_gate_passed in Phase 2A), always, or never.",
    )
    parser.add_argument(
        "--also-run-k4-cold",
        action="store_true",
        help="Optional bonus in Phase 2B: also train EFP_K4_Log_Cold (6 cycles x 35 epochs over ep041..250).",
    )
    parser.add_argument(
        "--arm",
        type=str,
        default=None,
        help="Optional single arm name to run/resume within Phase 2B, 2C, or 2D.",
    )
    parser.add_argument(
        "--k5-microbatch-128",
        action="store_true",
        help="Accumulate each b_theta=256 K5 slice as the exact mean of two 128-example microbatches.",
    )

    args = parser.parse_args()
    run_stage2_pipeline(
        phase=args.phase,
        run_k5=args.run_k5,
        also_run_k4_cold=bool(args.also_run_k4_cold),
        only_arm=args.arm,
        k5_microbatch_128=bool(args.k5_microbatch_128),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
