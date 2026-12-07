"""Static MARIDA vocabulary: classes, bands, colours, and split helpers.

Class ids follow the official MARIDA *_cl GeoTIFF digital numbers (1-15);
0 is reserved for "unlabelled" and is always excluded from training/loss.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

# Sentinel-2 band order used in MARIDA patch GeoTIFFs (11 bands, 1-indexed).
BANDS: List[str] = [
    "nm440",   # B01, 60 m
    "nm490",   # B02, 10 m
    "nm560",   # B03, 10 m
    "nm665",   # B04, 10 m
    "nm705",   # B05, 20 m
    "nm740",   # B06, 20 m
    "nm783",   # B07, 20 m
    "nm842",   # B08, 10 m
    "nm865",   # B8A, 20 m
    "nm1600",  # B11, 20 m
    "nm2200",  # B12, 20 m
]

# Wavelength centres in nm, used for spectral-angle interpolation.
BAND_WAVELENGTHS: List[float] = [440, 490, 560, 665, 705, 740, 783, 842, 865, 1600, 2200]

CLASSES: List[str] = [
    "Marine Debris",              # 1
    "Dense Sargassum",            # 2
    "Sparse Sargassum",           # 3
    "Natural Organic Material",   # 4
    "Ship",                       # 5
    "Clouds",                     # 6
    "Marine Water",               # 7
    "Sediment-Laden Water",       # 8
    "Foam",                       # 9
    "Turbid Water",               # 10
    "Shallow Water",              # 11
    "Waves",                      # 12
    "Cloud Shadows",              # 13
    "Wakes",                      # 14
    "Mixed Water",                # 15
]

CLASS_TO_ID: Dict[str, int] = {name: i + 1 for i, name in enumerate(CLASSES)}
ID_TO_CLASS: Dict[int, str] = {i + 1: name for i, name in enumerate(CLASSES)}

COLORS: Dict[int, str] = {
    1: "red", 2: "green", 3: "limegreen", 4: "brown", 5: "orange",
    6: "silver", 7: "navy", 8: "gold", 9: "purple", 10: "darkkhaki",
    11: "darkturquoise", 12: "seashell", 13: "gray", 14: "yellow", 15: "rosybrown",
}

# Classes commonly folded into "Marine Water" by the MARIDA baselines.
WATER_AGGREGATION: List[str] = ["Mixed Water", "Wakes", "Cloud Shadows", "Waves"]

DEBRIS_IDS: List[int] = [CLASS_TO_ID["Marine Debris"]]
FLOATING_IDS: List[int] = [
    CLASS_TO_ID[n] for n in (
        "Marine Debris", "Dense Sargassum", "Sparse Sargassum",
        "Natural Organic Material", "Ship", "Foam",
    )
]

# Confidence level 1 = High, 2 = Moderate, 3 = Low.
CONFIDENCE_NAMES = {1: "High", 2: "Moderate", 3: "Low"}

# West African UTM zone / latitude-band prefixes (zones 28N-32N).
# Used as a first-pass geographic screen before footprint-based filtering.
WEST_AFRICA_UTM_TILES = (
    "28P", "28Q", "29P", "29Q", "30P", "30Q", "31P", "31Q", "32P", "32Q",
)


def class_array(names: Iterable[str]) -> List[int]:
    """Map class names to their MARIDA digital numbers."""
    return [CLASS_TO_ID[n] for n in names]


def target_ids(classes: Optional[Iterable[str]] = None,
               aggregate_water: bool = False,
               binary_debris: bool = False) -> List[int]:
    """Return the class ids the model should predict (sorted).

    ``binary_debris`` keeps only Marine Debris (id 1). ``aggregate_water``
    folds Mixed Water / Wakes / Cloud Shadows / Waves into Marine Water.
    """
    if binary_debris:
        return list(DEBRIS_IDS)
    if classes is not None:
        ids = class_array(classes)
    else:
        ids = list(range(1, len(CLASSES) + 1))
    if aggregate_water:
        keep = set(ids) - set(class_array(WATER_AGGREGATION))
        keep.add(CLASS_TO_ID["Marine Water"])
        ids = sorted(keep)
    return sorted(ids)


def fold_water(mask):
    """Fold Mixed Water, Wakes, Cloud Shadows and Waves into Marine Water.

    Returns a copy; 0 (unlabelled) is untouched. Without this step those
    pixels would silently become "unlabelled" under ``aggregate_water``.
    """
    import numpy as np

    out = np.array(mask, copy=True)
    out[np.isin(out, class_array(WATER_AGGREGATION))] = CLASS_TO_ID["Marine Water"]
    return out


def remap_labels(mask, source_ids: Iterable[int]):
    """Remap MARIDA ids to contiguous 1..K training ids, keeping 0 as ignore.

    When Marine Water is a target but the water sub-classes in
    ``WATER_AGGREGATION`` are not (the ``aggregate_water`` setting), those
    pixels are folded into Marine Water instead of being dropped. Any other
    id outside ``source_ids`` maps to 0 (ignored). Returns int64.
    """
    import numpy as np

    source_ids = list(source_ids)
    lookup = np.zeros(256, dtype=np.int64)
    for new_id, old_id in enumerate(source_ids, start=1):
        lookup[old_id] = new_id
    water = CLASS_TO_ID["Marine Water"]
    if water in source_ids:
        for old_id in class_array(WATER_AGGREGATION):
            if old_id not in source_ids:
                lookup[old_id] = lookup[water]
    return lookup[np.asarray(mask).astype(np.int64)]


def parse_split_file(path: Path) -> List[str]:
    """Read a MARIDA split file into a list of patch stems.

    Split files sometimes contain full relative paths or bare stems, and
    sometimes carry a `.tif`/`_cl` suffix. This normalises all of those.
    """
    stems: List[str] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name = Path(line).name
        for suffix in (".tif", "_cl", "_conf", "_si", "_glcm"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
        # Official MARIDA split files drop the "S2_" prefix that every patch
        # file name carries (``1-12-19_48MYU_0`` vs ``S2_1-12-19_48MYU_0.tif``).
        if not name.startswith("S2_"):
            name = "S2_" + name
        stems.append(name)
    return stems
