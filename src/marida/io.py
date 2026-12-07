"""Discovery and reading of MARIDA GeoTIFF patches."""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .utils import get_logger

log = get_logger(__name__)

_PATCH_RE = re.compile(r"^S2_(\d{1,2}-\d{1,2}-\d{2})_([0-9A-Za-z]+)", re.IGNORECASE)


@dataclass(frozen=True)
class Patch:
    """One MARIDA 256x256 patch and its optional annotation rasters."""

    stem: str
    image: Path
    labels: Optional[Path] = None
    confidence: Optional[Path] = None
    date: Optional[str] = None
    tile: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: str(v) if isinstance(v, Path) else v for k, v in d.items()}


def _sidecar(path: Path, suffix: str) -> Optional[Path]:
    candidate = path.with_name(path.stem + suffix + path.suffix)
    return candidate if candidate.exists() else None


def discover_patches(data_dir: str | Path,
                     require_labels: bool = False) -> List[Patch]:
    """Recursively find all MARIDA image patches under ``data_dir/patches``.

    Sidecar ``*_cl.tif`` and ``*_conf.tif`` files are attached automatically.
    """
    root = Path(data_dir)
    search_root = root / "patches" if (root / "patches").is_dir() else root
    patches: List[Patch] = []
    for path in sorted(search_root.rglob("*.tif")):
        name = path.name
        if name.endswith(("_cl.tif", "_conf.tif", "_si.tif", "_glcm.tif")):
            continue
        match = _PATCH_RE.match(path.stem)
        labels = _sidecar(path, "_cl")
        conf = _sidecar(path, "_conf")
        if require_labels and (labels is None or conf is None):
            continue
        patches.append(
            Patch(
                stem=path.stem,
                image=path,
                labels=labels,
                confidence=conf,
                date=match.group(1) if match else None,
                tile=match.group(2).upper() if match else None,
            )
        )
    log.info("Discovered %d patches in %s", len(patches), search_root)
    if not patches:
        raise FileNotFoundError(f"No MARIDA .tif patches found under {search_root}")
    return patches


def read_patch(patch: Patch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one patch. Returns ``(image, labels, confidence)``.

    Image: ``float32 (11, H, W)`` reflectance. Labels/confidence: ``int64
    (H, W)``; missing annotation files produce all-zero arrays.
    """
    import rasterio

    with rasterio.open(patch.image) as src:
        image = src.read().astype(np.float32)
        h, w = src.height, src.width
    if image.shape[0] < 11:
        raise ValueError(f"{patch.image} has only {image.shape[0]} bands (need 11)")
    if patch.labels is not None:
        with rasterio.open(patch.labels) as src:
            labels = src.read(1).astype(np.int64)
    else:
        labels = np.zeros((h, w), dtype=np.int64)
    if patch.confidence is not None:
        with rasterio.open(patch.confidence) as src:
            conf = src.read(1).astype(np.int64)
    else:
        conf = np.ones((h, w), dtype=np.int64)
    image = image[:11]
    # A few MARIDA patches hold NaN pixels. Left in, one NaN turns the PCA
    # fit, the normalisation statistics and the U-Net loss into NaN. Treat
    # them as nodata and drop any label there so they are never scored.
    bad = ~np.isfinite(image).all(axis=0)
    if bad.any():
        image = np.where(bad[None], 0.0, image).astype(np.float32)
        labels = np.where(bad, 0, labels)
    return image, labels, conf


def labelled_mask(labels: np.ndarray, conf: np.ndarray,
                  max_confidence: int = 2) -> np.ndarray:
    """Pixels usable as supervision: labelled and of sufficient confidence."""
    return (labels > 0) & (conf > 0) & (conf <= max_confidence)


def build_split_index(data_dir: str | Path,
                      splits: Sequence[str] = ("train", "val", "test")) -> Dict[str, List[str]]:
    """Load the official split files into a ``{split: [patch stems]}`` map."""
    from .assets import parse_split_file

    root = Path(data_dir)
    split_dir = root / "splits"
    if not split_dir.is_dir() and splits:
        # Some archives extract into a nested MARIDA/ folder.
        found = sorted(root.rglob(f"{splits[0]}_X.txt"))
        if not found:
            found = sorted(root.rglob(f"{splits[0]}.txt"))
        if found:
            split_dir = found[0].parent
    result: Dict[str, List[str]] = {}
    for name in splits:
        # Exact match only: MARIDA ships ``train_X.txt``; a loose ``test*``
        # glob would also swallow ``test_wafrica.txt`` into the official test.
        candidates = [f for f in (split_dir / f"{name}.txt", split_dir / f"{name}_X.txt")
                      if f.exists()]
        if not candidates:
            log.warning("No %s split file found in %s", name, split_dir)
            result[name] = []
            continue
        stems: List[str] = []
        for file in candidates:
            stems.extend(parse_split_file(file))
        result[name] = list(dict.fromkeys(stems))
        log.info("Split %-5s: %d patches", name, len(result[name]))
    return result


def write_split_file(path: str | Path, stems: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sorted(set(stems))) + "\n", encoding="utf-8")


def patch_by_stem(patches: Iterable[Patch]) -> Dict[str, Patch]:
    return {p.stem: p for p in patches}
