#!/usr/bin/env python3
"""Run the feature ablation (RF and/or U-Net x feature sets) on every test split.

Re-running resumes: finished cells (with results.json) are skipped unless --force.
Run scripts/prepare.py first so stats.json covers every feature family.
"""

import argparse

from marida.experiments import MODELS, run_ablation
from marida.report import build_report
from marida.utils import apply_overrides, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--workdir", default="outputs/ablation")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--splits", nargs="+", default=["test", "test_wafrica"])
    parser.add_argument("--force", action="store_true", help="Re-evaluate finished cells (RF is refit; trained U-Nets are reused)")
    parser.add_argument("--retrain", action="store_true", help="With --force, also retrain finished U-Nets")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="Override a config value, e.g. train.epochs=5")
    args = parser.parse_args()

    config = apply_overrides(load_config(args.config), args.overrides)
    run_ablation(config, args.workdir, models=args.models, splits=args.splits,
                 force=args.force, retrain=args.retrain)
    report = build_report(args.workdir)
    print(report["markdown"])


if __name__ == "__main__":
    main()
