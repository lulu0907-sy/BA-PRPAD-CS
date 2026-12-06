# -*- coding: utf-8 -*-
"""Command-line wrapper around ``pycharm_run.py``.

Examples
--------
python run_pipeline_cli.py --task verify --years 2019 --regions TCG TCF TDG --deep-check
python run_pipeline_cli.py --task stage1 --years 2019 --regions TCG
python run_pipeline_cli.py --task stage3 --years 2019 --regions TCG --allow-large
python run_pipeline_cli.py --dataset ai4boundaries --task all
"""
from __future__ import annotations

import argparse
import pycharm_run as runner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BA-PRPAD complete NPY pipeline")
    parser.add_argument("--dataset", choices=["sen4agrinet", "ai4boundaries"], default="sen4agrinet")
    parser.add_argument("--task", required=True)
    parser.add_argument("--years", nargs="+", default=["2019"])
    parser.add_argument("--regions", nargs="+", default=["TCG", "TCF", "TDG"])
    parser.add_argument("--deep-check", action="store_true")
    parser.add_argument("--allow-large", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--k", type=float, default=2.0)
    parser.add_argument("--tau", type=float, default=0.40)
    parser.add_argument("--boundary-weight", type=float, default=1.5)
    parser.add_argument("--center-weight", type=float, default=1.0)
    parser.add_argument("--iforest-contamination", type=float, default=0.10)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runner.DATASET = args.dataset
    runner.TASK = args.task
    runner.YEARS = tuple(args.years)
    runner.REGIONS = tuple(x.upper() for x in args.regions)
    runner.DEEP_CHECK = bool(args.deep_check)
    runner.ALLOW_LARGE = bool(args.allow_large)
    runner.FORCE = bool(args.force)
    runner.K = float(args.k)
    runner.TAU = float(args.tau)
    runner.BOUNDARY_WEIGHT = float(args.boundary_weight)
    runner.CENTER_WEIGHT = float(args.center_weight)
    runner.IFOREST_CONTAMINATION = float(args.iforest_contamination)
    runner.RANDOM_STATE = int(args.random_state)
    runner.main()


if __name__ == "__main__":
    main()
