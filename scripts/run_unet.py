#!/usr/bin/env python3
"""Train the U-Net with engineered spectral channels."""

import argparse

from marida.training import train
from marida.utils import apply_overrides, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--workdir", default="outputs/unet")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="Override a config value, e.g. model.features=[bands,indices,pca]")
    args = parser.parse_args()
    train(apply_overrides(load_config(args.config), args.overrides), args.workdir)


if __name__ == "__main__":
    main()
