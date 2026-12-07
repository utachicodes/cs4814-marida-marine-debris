#!/usr/bin/env python3
"""Train and evaluate the per-pixel Random Forest baseline."""

import argparse

from marida.rf import run
from marida.utils import apply_overrides, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--workdir", default="outputs/rf")
    parser.add_argument("--splits", nargs="+", default=["test", "test_wafrica"],
                        help="Splits to evaluate besides val")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="Override a config value, e.g. model.features=[bands,indices,pca]")
    args = parser.parse_args()
    run(apply_overrides(load_config(args.config), args.overrides), args.workdir,
        splits=args.splits)


if __name__ == "__main__":
    main()
