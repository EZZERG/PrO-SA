#!/usr/bin/env python3
"""Staged Resumable CLI Runner for 1.10M Cold-Start PrO-EFP (`ResNet-20-FRN-2x`, `seed = 11`).

Implements `scripts/run_cifar100_cold_debug.py` from:
  `markdowns/cifar_100_1_1m_cold_start_pro_efp_agent_spec.md`

Usage:
  1. Stage D0 Forensic Post-Mortem (`~3 min`, zero training):
     .venv/bin/python scripts/run_cifar100_cold_debug.py --stage d0
  2. Stages D0 + D1 + D2 + Stage D1 Report (`d0_d2_summary.json` & `cifar100_cold_debug_stage_d1_report.md`):
     .venv/bin/python scripts/run_cifar100_cold_debug.py --stage d2
  3. Stage D3 Full 300-Epoch Confirmation + Certificate + OOD Suite:
     .venv/bin/python scripts/run_cifar100_cold_debug.py --stage d3
  4. Full end-to-end resumable pipeline (`D0 -> D1 -> D2 -> D3`):
     .venv/bin/python scripts/run_cifar100_cold_debug.py --stage all
"""

from __future__ import annotations

import argparse
import sys

from pro_efp.nn.resnet_cold_debug import run_cold_debug_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run 1.10M Cold-Start PrO-EFP Debug & Exact-Theory Suite (ResNet-20-FRN-2x, seed=11)."
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["d0", "d1", "d2", "d3", "ood", "all"],
        help="Stage to run/resume: d0 (forensics), d1 (60-ep kernel matrix), d2 (D0+D1+D2+report), d3/ood (ep060 OOD + 300-ep gate), or all.",
    )
    parser.add_argument(
        "--arm",
        type=str,
        default=None,
        help="Optional single Stage D1 arm name to run/resume.",
    )

    args = parser.parse_args()
    run_cold_debug_pipeline(stage=args.stage, only_arm=args.arm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
