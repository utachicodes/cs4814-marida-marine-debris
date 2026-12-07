"""Spectral feature engineering on MARIDA Sentinel-2 patches.

Functions accept images shaped ``(C, H, W)`` in MARIDA band order (see
``assets.BANDS``) and reflectance values in [0, 1] (the official dataset
convention). All outputs are float32 and spatially aligned with the input.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .assets import BAND_WAVELENGTHS
from .utils import safe_divide

INDEX_NAMES: List[str] = ["NDVI", "FAI", "FDI", "SI", "NDWI", "NRD", "NDMI", "BSI"]


def ndvi(b4: np.ndarray, b8: np.ndarray) -> np.ndarray:
    """Normalised Difference Vegetation Index: (B08 - B04) / (B08 + B04)."""
    return safe_divide(b8 - b4, b8 + b4)


def fai(b4: np.ndarray, b8: np.ndarray, b10: np.ndarray) -> np.ndarray:
    """Floating Algae Index: B08 minus a red/SWIR baseline at 833 nm.

    Mirrors the official MARIDA baseline formulas (band numbers are 1-based:
    b4=nm665, b8=nm842, b10=nm1600).
    """
    l_nir, l_red, l_swir = 833.0, 665.0, 1614.0
    baseline = b4 + (b10 - b4) * (l_nir - l_red) / (l_swir - l_red)
    return b8 - baseline


def fdi(b6: np.ndarray, b8: np.ndarray, b10: np.ndarray) -> np.ndarray:
    """Floating Debris Index: B08 minus a red-edge/SWIR baseline at 833 nm."""
    l_nir, l_redge, l_swir = 833.0, 740.0, 1614.0
    baseline = b6 + 10.0 * (b10 - b6) * (l_nir - l_redge) / (l_swir - l_redge)
    return b8 - baseline


def si(b2: np.ndarray, b3: np.ndarray, b4: np.ndarray) -> np.ndarray:
    """Sentinel-2 Index for plastic: cube root of (1-B02)(1-B03)(1-B04).

    Reflectance is clipped to [0, 1] first so the geometric mean is real.
    """
    b2 = np.clip(b2, 0.0, 1.0)
    b3 = np.clip(b3, 0.0, 1.0)
    b4 = np.clip(b4, 0.0, 1.0)
    return np.cbrt((1.0 - b2) * (1.0 - b3) * (1.0 - b4)).astype(np.float32)


def ndwi(b3: np.ndarray, b8: np.ndarray) -> np.ndarray:
    """Normalised Difference Water Index: (B03 - B08) / (B03 + B08)."""
    return safe_divide(b3 - b8, b3 + b8)


def nrd(b4: np.ndarray, b8: np.ndarray) -> np.ndarray:
    """Normalised Red Difference: B08 - B04."""
    return b8 - b4


def ndmi(b8: np.ndarray, b10: np.ndarray) -> np.ndarray:
    """Normalised Difference Moisture Index: (B08 - B11) / (B08 + B11)."""
    return safe_divide(b8 - b10, b8 + b10)


def bsi(b2: np.ndarray, b4: np.ndarray, b8: np.ndarray,
        b10: np.ndarray) -> np.ndarray:
    """Bare Soil Index: ((B11+B04)-(B08+B02)) / ((B11+B04)+(B08+B02))."""
    a = b10 + b4
    b = b8 + b2
    return safe_divide(a - b, a + b)


def compute_indices(image: np.ndarray) -> np.ndarray:
    """Stack all eight spectral indices into ``(8, H, W)``.

    Order is ``INDEX_NAMES``: NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 3 or img.shape[0] < 11:
        raise ValueError(f"Expected (C>=11, H, W) image, got {img.shape}")
    b = lambda i: img[i - 1]  # noqa: E731 - 1-based MARIDA band numbers
    stack = np.stack(
        [
            ndvi(b(4), b(8)),
            fai(b(4), b(8), b(10)),
            fdi(b(6), b(8), b(10)),
            si(b(2), b(3), b(4)),
            ndwi(b(3), b(8)),
            nrd(b(4), b(8)),
            ndmi(b(8), b(10)),
            bsi(b(2), b(4), b(8), b(10)),
        ],
        axis=0,
    )
    return np.nan_to_num(stack, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class PCAFeatures:
    """PCA fitted on sampled pixels, applicable to any patch of the same bands.

    Uses SVD on the (band x pixel) matrix. ``transform`` returns the first
    ``n_components`` component maps, standardised to zero mean / unit variance
    using the statistics of the full training sample.
    """

    def __init__(self, n_components: int = 3, max_samples: int = 200_000,
                 seed: int = 42):
        self.n_components = n_components
        self.max_samples = max_samples
        self.seed = seed
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None

    def fit(self, images: Sequence[np.ndarray]) -> "PCAFeatures":
        rng = np.random.default_rng(self.seed)
        chunks: List[np.ndarray] = []
        for img in images:
            arr = np.asarray(img, dtype=np.float32)
            if arr.ndim == 4:  # (B, C, H, W) input from a loader
                arr = arr.reshape(arr.shape[0], arr.shape[1], -1)
            else:
                arr = arr.reshape(arr.shape[0], -1)
            chunks.append(arr.T)  # (pixels, bands)
        data = np.concatenate(chunks, axis=0)
        if data.shape[0] > self.max_samples:
            idx = rng.choice(data.shape[0], self.max_samples, replace=False)
            data = data[idx]
        self.mean_ = data.mean(axis=0)
        centered = data - self.mean_
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        self.components_ = vt[: self.n_components]  # (k, bands)
        variance = (s**2) / max(data.shape[0] - 1, 1)
        self.explained_variance_ratio_ = variance[: self.n_components] / max(variance.sum(), 1e-12)
        scores = centered @ self.components_.T
        self.std_ = scores.std(axis=0)
        self.std_[self.std_ < 1e-6] = 1.0
        return self

    def transform(self, image: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("PCAFeatures must be fitted before transform()")
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected (C, H, W), got {arr.shape}")
        flat = (arr.reshape(arr.shape[0], -1).T - self.mean_) @ self.components_.T
        maps = (flat / self.std_).T.reshape(self.n_components, *arr.shape[1:])
        return maps.astype(np.float32)


def spectral_angle(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Spectral Angle Mapper distance (radians) to one or more references.

    Args:
        image: ``(C, H, W)`` reflectance.
        reference: ``(R, C)`` or ``(C,)`` reference spectra.

    Returns:
        ``(R, H, W)`` angle map (or ``(1, H, W)`` for a single spectrum).
    """
    arr = np.asarray(image, dtype=np.float32)
    ref = np.atleast_2d(np.asarray(reference, dtype=np.float32))
    if ref.shape[1] != arr.shape[0]:
        raise ValueError(f"Reference has {ref.shape[1]} bands, image has {arr.shape[0]}")
    flat = arr.reshape(arr.shape[0], -1).T  # (pixels, bands)
    ref_norm = np.linalg.norm(ref, axis=1, keepdims=True)
    ref_norm[ref_norm < 1e-8] = 1e-8
    pix_norm = np.linalg.norm(flat, axis=1, keepdims=True)
    pix_norm[pix_norm < 1e-8] = 1e-8
    cosine = (flat @ ref.T) / (pix_norm * ref_norm.T)  # (pixels, R)
    cosine = np.clip(cosine, -1.0, 1.0)
    # arccos is very steep near +/-1: snap float32 rounding noise to the
    # exact endpoints so an identical spectrum gets an angle of exactly 0.
    cosine = np.where(cosine > 1.0 - 1e-6, 1.0, cosine)
    cosine = np.where(cosine < -1.0 + 1e-6, -1.0, cosine)
    angles = np.arccos(cosine).T.reshape(ref.shape[0], *arr.shape[1:])
    return angles.astype(np.float32)


def class_reference_spectra(images: Iterable[np.ndarray],
                            masks: Iterable[np.ndarray],
                            class_ids: Sequence[int],
                            max_pixels_per_class: int = 5_000) -> np.ndarray:
    """Compute mean reflectance spectrum for each class from labelled pixels.

    Unlabelled pixels (0) are ignored. Returns ``(K, C)``; classes with no
    labelled pixels get the global mean spectrum as a safe fallback.
    """
    sums = np.zeros((len(class_ids), 11), dtype=np.float64)
    counts = np.zeros(len(class_ids), dtype=np.int64)
    global_sum = np.zeros(11, dtype=np.float64)
    global_count = 0
    lookup = {int(cid): i for i, cid in enumerate(class_ids)}
    rng = np.random.default_rng(42)
    for image, mask in zip(images, masks):
        arr = np.asarray(image, dtype=np.float32)
        lab = np.asarray(mask)
        valid = lab > 0
        pixels = arr[:, valid].T  # (n, 11)
        global_sum += pixels.sum(axis=0)
        global_count += pixels.shape[0]
        for cid, pos in lookup.items():
            vals = arr[:, lab == cid].T
            if vals.shape[0] == 0:
                continue
            if vals.shape[0] > max_pixels_per_class:
                vals = vals[rng.choice(vals.shape[0], max_pixels_per_class, replace=False)]
            sums[pos] += vals.sum(axis=0)
            counts[pos] += vals.shape[0]
    global_mean = global_sum / max(global_count, 1)
    refs = np.empty((len(class_ids), 11), dtype=np.float32)
    for i in range(len(class_ids)):
        refs[i] = sums[i] / counts[i] if counts[i] > 0 else global_mean
    return refs
