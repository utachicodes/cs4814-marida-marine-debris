#!/usr/bin/env python3
"""Rasterise GeoJSON polygon annotations into MARIDA label/confidence masks."""

import argparse

from marida import testset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geojson", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    testset.label_from_geojson(args.geojson, args.data, args.output_dir)


if __name__ == "__main__":
    main()
