#!/usr/bin/env python3
"""Train and evaluate the per-pixel Random Forest baseline."""

import argparse

from marida.rf import run_from_config
from marida.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--workdir", default="outputs/rf")
    args = parser.parse_args()
    run_from_config(args.config, args.workdir)


if __name__ == "__main__":
    main()
