#!/usr/bin/env python3
"""Train the U-Net with engineered spectral channels."""

import argparse

from marida.training import train_from_config
from marida.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--workdir", default="outputs/unet")
    args = parser.parse_args()
    train_from_config(args.config, args.workdir)


if __name__ == "__main__":
    main()
