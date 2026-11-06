#!/usr/bin/env python3
"""Run the Final EFP vs Continued Deep Ensembling experiment suite (markdowns/EFP-final-DE-experiment.md)."""

from __future__ import annotations

import argparse
from pro_efp.nn.final_de_experiment import run_full_final_de_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Final EFP vs Continued DE experiment suite.")
    parser.add_argument("--force", action="store_true", help="Re-run all stages from scratch.")
    args = parser.parse_args()
    run_full_final_de_experiment(force=args.force)


if __name__ == "__main__":
    main()
