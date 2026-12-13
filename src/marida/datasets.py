"""PyTorch dataset for sparsely labelled MARIDA patches with feature channels."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from . import assets, imageproc, io, spectral
from .utils import get_logger

log = get_logger(__name__)


class MARIDAPatchDataset(Dataset):
    """Load patches and stack engineered feature channels.

    Feature families (controlled by ``features``) are appended in this order:
    ``bands`` (11), ``indices`` (8), ``pca`` (k), ``sam`` (number of classes).
    Normalisation uses the ``mean``/``std`` vectors produced by
    ``scripts/prepare.py``; unknown channels fall back to fixed scaling.

    Labels are remapped to contiguous 1..K ids; unlabelled and low-confidence
    pixels stay 0 and are excluded from the loss (training maps them to -1).
    """

    def __init__(self, patches: Sequence[io.Patch],
                 features: Sequence[str] = ("bands", "indices"),
                 stats: Optional[Dict] = None,
                 target_ids: Optional[Sequence[int]] = None,
                 max_confidence: int = 2,
                 crop_size: int = 0,
                 augment: bool = False,
                 seed: int = 42,
                 prefilter: Optional[Dict] = None):
        self.patches = list(patches)
        self.features = list(features)
        self.stats = stats or {}
        self.target_ids = list(target_ids) or list(range(1, 16))
        self.max_confidence = max_confidence
        self.crop_size = crop_size
        self.augment = augment
        self.seed = seed
        # Optional spatial smoothing of the bands before any feature is
        # computed, e.g. {"method": "median", "size": 3} (imageproc.denoise).
        self.prefilter = dict(prefilter) if prefilter else None
        self._rng = np.random.default_rng(seed)

        self.pca = None
        if "pca" in self.features:
            n = int(self.stats.get("pca_components", 3))
            self.pca = spectral.PCAFeatures(n_components=n)
            if "pca_mean" in self.stats:
                self.pca.mean_ = np.asarray(self.stats["pca_mean"], dtype=np.float32)
                self.pca.components_ = np.asarray(self.stats["pca_components_matrix"], dtype=np.float32)
                self.pca.std_ = np.asarray(self.stats["pca_std"], dtype=np.float32)
            else:
                raise ValueError("PCA features requested but stats.json has no PCA fit")

        self.refs = None
        if "sam" in self.features:
            if "reference_spectra" not in self.stats:
                raise ValueError("SAM features requested but stats.json has no reference_spectra")
            self.refs = np.asarray(self.stats["reference_spectra"], dtype=np.float32)

        self.channel_names = self._channel_names()
        self.mean, self.std = self._normalisation()

    def _channel_names(self) -> List[str]:
        names: List[str] = []
        for feat in self.features:
            if feat == "bands":
                names.extend(assets.BANDS)
            elif feat == "indices":
                names.extend(spectral.INDEX_NAMES)
            elif feat == "pca":
                n = self.pca.n_components if self.pca else 3
                names.extend([f"PC{i+1}" for i in range(n)])
            elif feat == "sam":
                names.extend([f"SAM_{assets.ID_TO_CLASS[c]}" for c in self.target_ids])
            else:
                raise ValueError(f"Unknown feature family: {feat!r}")
        return names

    def _normalisation(self) -> Tuple[np.ndarray, np.ndarray]:
        """Per-channel mean/std, looked up by channel name.

        ``prepare.py`` fits statistics once for the union of every feature
        family used in the ablation, so a model trained on a subset (e.g.
        bands only) still picks the exact statistics for its own channels.
        """
        mean = np.zeros(len(self.channel_names), dtype=np.float32)
        std = np.ones(len(self.channel_names), dtype=np.float32)
        for i, name in enumerate(self.channel_names):
            if name in assets.BANDS:
                mean[i], std[i] = 0.15, 0.15
        m, s = self.stats.get("feature_mean"), self.stats.get("feature_std")
        if m is None or s is None:
            return mean, std
        names = self.stats.get("feature_names")
        if names is None:  # legacy stats without names: positional match only
            if len(m) != len(mean):
                raise ValueError(f"stats.json has {len(m)} channels, dataset has "
                                 f"{len(mean)}; re-run scripts/prepare.py")
            return np.asarray(m, np.float32), np.maximum(np.asarray(s, np.float32), 1e-6)
        lookup = {n: i for i, n in enumerate(names)}
        missing = [n for n in self.channel_names if n not in lookup]
        if missing:
            raise ValueError(f"stats.json lacks normalisation for {missing}; re-run "
                             "scripts/prepare.py with these features enabled")
        idx = [lookup[n] for n in self.channel_names]
        mean = np.asarray(m, np.float32)[idx]
        std = np.maximum(np.asarray(s, np.float32)[idx], 1e-6)
        return mean, std

    def __len__(self) -> int:
        return len(self.patches)

    def _features(self, image: np.ndarray) -> np.ndarray:
        if self.prefilter:
            image = imageproc.denoise(image, self.prefilter.get("method", "median"),
                                      self.prefilter.get("size", 3))
        parts: List[np.ndarray] = []
        for feat in self.features:
            if feat == "bands":
                parts.append(image)
            elif feat == "indices":
                parts.append(spectral.compute_indices(image))
            elif feat == "pca":
                parts.append(self.pca.transform(image))
            elif feat == "sam":
                parts.append(spectral.spectral_angle(image, self.refs))
        return np.concatenate(parts, axis=0).astype(np.float32)

    def __getitem__(self, index: int):
        patch = self.patches[index]
        image, label, conf = io.read_patch(patch)

        h, w = label.shape
        if self.crop_size and self.crop_size < min(h, w):
            top = int(self._rng.integers(0, h - self.crop_size + 1))
            left = int(self._rng.integers(0, w - self.crop_size + 1))
            c = self.crop_size
            image = image[:, top:top + c, left:left + c]
            label = label[top:top + c, left:left + c]
            conf = conf[top:top + c, left:left + c]

        if self.augment:
            k = int(self._rng.integers(0, 4))
            image = np.rot90(image, k, axes=(1, 2)).copy()
            label = np.rot90(label, k).copy()
            conf = np.rot90(conf, k).copy()
            if self._rng.random() < 0.5:
                image = image[:, :, ::-1].copy()
                label = label[:, ::-1].copy()
                conf = conf[:, ::-1].copy()

        x = self._features(image)
        x = (x - self.mean[:, None, None]) / self.std[:, None, None]
        x = torch.from_numpy(np.clip(x, -8, 8)).float()

        valid = io.labelled_mask(label, conf, self.max_confidence)
        target = assets.remap_labels(label, self.target_ids)
        target = np.where(valid, target, 0).astype(np.int64)
        return x, torch.from_numpy(target), torch.from_numpy(valid)


def split_patches(patches: Sequence[io.Patch],
                  split_index: Dict[str, List[str]],
                  include_unlisted: Optional[str] = None) -> Dict[str, List[io.Patch]]:
    """Partition patches using the split files.

    Patches missing from every requested split are dropped by default. They
    are typically held-out data (e.g. ``patches/west_africa``) whose split was
    not requested, and silently folding them into ``train`` would leak the
    test set into training. Pass ``include_unlisted`` to opt in explicitly.
    """
    by_stem = io.patch_by_stem(patches)
    result: Dict[str, List[io.Patch]] = {}
    used = set()
    for name, stems in split_index.items():
        result[name] = [by_stem[s] for s in stems if s in by_stem]
        used.update(p.stem for p in result[name])
    leftovers = [p for p in patches if p.stem not in used]
    if leftovers and include_unlisted:
        result.setdefault(include_unlisted, []).extend(leftovers)
        log.info("Assigned %d unlisted patches to %s", len(leftovers), include_unlisted)
    elif leftovers:
        log.info("Ignoring %d patches not listed in splits %s",
                 len(leftovers), sorted(split_index))
    return result
