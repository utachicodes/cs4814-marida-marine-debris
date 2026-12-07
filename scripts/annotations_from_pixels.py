#!/usr/bin/env python3
"""Convert pixel-coordinate annotations into the GeoJSON that label_patches.py reads.

Polygons are drawn in patch pixel coordinates (x right, y down) read straight
from the quick-look axes, which is far easier than georeferencing by hand.
Each vertex is mapped through the patch's affine transform and reprojected to
WGS84; every feature carries ``properties.patch`` so it lands in the right file.
"""

import argparse
import json
from pathlib import Path

from marida import io
from marida.testset import pixel_polygons_to_geojson


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", default="annotations/west_africa_pixels.json")
    parser.add_argument("--out", default="annotations/west_africa.geojson")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()

    spec = json.loads(Path(args.pixels).read_text(encoding="utf-8"))
    patches = io.patch_by_stem(io.discover_patches(args.data))
    geo = pixel_polygons_to_geojson(spec["annotations"], patches)
    Path(args.out).write_text(json.dumps(geo, indent=1), encoding="utf-8")
    print(f"Wrote {len(geo['features'])} features to {args.out}")


if __name__ == "__main__":
    main()
