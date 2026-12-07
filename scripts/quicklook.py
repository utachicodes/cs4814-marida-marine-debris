#!/usr/bin/env python3
"""Render RGB and FDI quick-looks of patches to guide manual labelling.

Each PNG shows a true-colour composite next to the Floating Debris Index,
both with a pixel grid, so candidate debris filaments can be located and
traced as GeoJSON polygons for scripts/label_patches.py. No model output is
used, so the labels stay independent of the models they will evaluate.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from marida import assets, io, spectral  # noqa: E402


def _band(image: np.ndarray, name: str) -> np.ndarray:
    return image[assets.BANDS.index(name)]


def _stretch(rgb: np.ndarray, low: float = 2, high: float = 98) -> np.ndarray:
    valid = rgb[rgb > 0]
    if valid.size == 0:
        return rgb
    lo, hi = np.percentile(valid, [low, high])
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)


def render(patch: io.Patch, out_dir: Path) -> Path:
    image, _, _ = io.read_patch(patch)
    rgb = np.stack([_band(image, b) for b in ("nm665", "nm560", "nm490")], -1)
    fdi = spectral.fdi(_band(image, "nm740"), _band(image, "nm842"),
                       _band(image, "nm1600"))
    water = (_band(image, "nm560") - _band(image, "nm842")) > 0

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), dpi=110)
    axes[0].imshow(_stretch(rgb))
    axes[0].set_title("True colour (B04, B03, B02)")
    # Scale FDI over water only so land does not swamp the colour range.
    over_water = fdi[water] if water.any() else fdi.ravel()
    vmax = max(float(np.percentile(over_water, 99.5)), 1e-3)
    shown = axes[1].imshow(np.where(water, fdi, np.nan), cmap="magma",
                           vmin=0, vmax=vmax)
    axes[1].set_title("FDI over water (bright = floating material)")
    fig.colorbar(shown, ax=axes[1], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.set_xticks(range(0, 257, 32))
        ax.set_yticks(range(0, 257, 32))
        ax.grid(color="white", alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=7)
    fig.suptitle(patch.stem)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{patch.stem}.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", default="data/patches/west_africa")
    parser.add_argument("--output-dir", default="outputs/testset/quicklooks")
    args = parser.parse_args()
    for patch in io.discover_patches(args.patches):
        print(render(patch, Path(args.output_dir)))


if __name__ == "__main__":
    main()
