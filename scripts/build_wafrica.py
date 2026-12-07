#!/usr/bin/env python3
"""Download Sentinel-2 patches for the West African coast test set."""

import argparse

from marida import testset
from marida.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--workdir", default="outputs/testset")
    args = parser.parse_args()
    testset.run_from_config(args.config, args.workdir)


if __name__ == "__main__":
    main()
