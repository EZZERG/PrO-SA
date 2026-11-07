#!/usr/bin/env python3
"""Run the Neural-Network PrO-EFP v7 post-mortem follow-up experiment suite (F0–F4)."""

from __future__ import annotations

import argparse
from pro_efp.nn.followup_v7 import run_all_followup_v7


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Neural-Network PrO-EFP v7 follow-up suite (F0-F4).")
    parser.add_argument("--force", action="store_true", help="Re-run all experiments from scratch.")
    args = parser.parse_args()
    run_all_followup_v7(force=args.force)


if __name__ == "__main__":
    main()
