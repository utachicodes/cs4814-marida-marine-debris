"""Classical image processing applied before (and after) the learned models.

Everything here works on plain numpy arrays so each step can be shown and
explained on its own:

* point operations: percentile contrast stretch and gamma for display,
  contrast-limited adaptive histogram equalisation (CLAHE);
* neighbourhood filters: median and Gaussian smoothing of the band stack,
  Sobel gradient magnitude;
* segmentation by thresholding: an NDWI water mask and a Floating Debris
  Index (FDI) threshold, either fixed or chosen per image with Otsu's method;
* mathematical morphology: binary opening and removal of small connected
  components, used to clean both the threshold mask and model predictions.

Images are ``(C, H, W)`` reflectance in MARIDA band order (``assets.BANDS``).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from . import assets, spectral


def band(image: np.ndarray, name: str) -> np.ndarray:
    """One band of a MARIDA image by wavelength name, e.g. ``"nm842"``."""
    return image[assets.BANDS.index(name)]


# --- point operations (display) -----------------------------------------------

def percentile_stretch(image: np.ndarray, low: float = 2.0, high: float = 98.0,
                       gamma: float = 1.0) -> np.ndarray:
    """Linear stretch between two percentiles, then optional gamma correction.

    Water reflectance sits around 0.02-0.08, so a plain ``/ max`` display is
    almost black. Mapping the ``low``..``high`` percentile range of the valid
    (non-zero) pixels to 0..1 spreads the useful values over the full range;
    ``gamma < 1`` brightens dark water further. Works on any shape.
    """
    arr = np.asarray(image, dtype=np.float32)
    valid = arr[np.isfinite(arr) & (arr > 0)]
    if valid.size == 0:
        return np.zeros_like(arr)
    lo, hi = np.percentile(valid, [low, high])
    out = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    if gamma != 1.0:
        out = out ** gamma
    return out.astype(np.float32)


def true_colour(image: np.ndarray, low: float = 2.0, high: float = 98.0,
                gamma: float = 1.0) -> np.ndarray:
    """``(H, W, 3)`` RGB composite from B04, B03, B02 with a joint stretch."""
    rgb = np.stack([band(image, b) for b in ("nm665", "nm560", "nm490")], axis=-1)
    return percentile_stretch(rgb, low, high, gamma)


def clahe(rgb: np.ndarray, clip_limit: float = 0.01, kernel_size: int = 32) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation of a 0..1 RGB image.

    Histogram equalisation is done per ``kernel_size`` tile and the histogram
    is clipped at ``clip_limit`` so flat water is not turned into noise.
    """
    from skimage import exposure

    return exposure.equalize_adapthist(np.clip(rgb, 0, 1), kernel_size=kernel_size,
                                       clip_limit=clip_limit).astype(np.float32)


# --- neighbourhood filters ---------------------------------------------------

def denoise(image: np.ndarray, method: Optional[str] = "median", size: float = 3) -> np.ndarray:
    """Smooth every band of a ``(C, H, W)`` image independently.

    ``method="median"`` replaces each pixel by the median of its ``size`` x
    ``size`` neighbourhood: it removes isolated speckle but keeps edges.
    ``method="gaussian"`` convolves with a Gaussian of standard deviation
    ``size`` pixels: smoother, but it blurs thin features. ``None``/``"none"``
    or ``size <= 1`` (median) / ``size <= 0`` (Gaussian) return the input.
    """
    arr = np.asarray(image, dtype=np.float32)
    if method in (None, "none") or size is None:
        return arr
    if method == "median":
        k = int(size)
        if k <= 1:
            return arr
        return ndimage.median_filter(arr, size=(1, k, k), mode="reflect")
    if method == "gaussian":
        if size <= 0:
            return arr
        return ndimage.gaussian_filter(arr, sigma=(0, float(size), float(size)), mode="reflect")
    raise ValueError(f"Unknown denoise method {method!r} (median, gaussian, none)")


def sobel_magnitude(channel: np.ndarray) -> np.ndarray:
    """Gradient magnitude ``sqrt(Gx^2 + Gy^2)`` with 3x3 Sobel kernels."""
    arr = np.asarray(channel, dtype=np.float32)
    gx = ndimage.sobel(arr, axis=1, mode="reflect")
    gy = ndimage.sobel(arr, axis=0, mode="reflect")
    return np.hypot(gx, gy).astype(np.float32)


# --- thresholding ------------------------------------------------------------

def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold: the cut that maximises between-class variance.

    For every candidate cut ``t`` on a ``bins``-bin histogram, split the
    values into a low class (weight w0, mean m0) and a high class (w1, m1)
    and compute ``w0 * w1 * (m0 - m1)^2``. The cut with the largest value
    separates the two modes best. Written out here instead of calling
    ``skimage.filters.threshold_otsu`` so each step can be explained; the
    unit tests check that both agree.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError("otsu_threshold needs at least one finite value")
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return lo
    hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
    centres = (edges[:-1] + edges[1:]) / 2
    p = hist / hist.sum()
    w0 = np.cumsum(p)                      # weight of the class below each cut
    w1 = 1.0 - w0
    cum_mean = np.cumsum(p * centres)
    total_mean = cum_mean[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        m0 = cum_mean / w0
        m1 = (total_mean - cum_mean) / w1
        between = w0 * w1 * (m0 - m1) ** 2
    between = np.nan_to_num(between, nan=-1.0)
    return float(centres[int(np.argmax(between))])


def water_mask(image: np.ndarray, ndwi_threshold: float = 0.0,
               erode: int = 1) -> np.ndarray:
    """Water pixels from NDWI = (B03 - B08) / (B03 + B08) > ``ndwi_threshold``.

    Floating material reflects strongly in the NIR, so its own NDWI is often
    negative and it would be cut out of the mask it should be searched in.
    Such objects are enclosed by water, i.e. holes in the mask, so holes are
    filled (land touching the image border is not a hole and stays out).
    ``erode`` binary erosions (3x3) then pull the mask back from the
    shoreline, where mixed land/water pixels have a high FDI and would look
    like debris.
    """
    ndwi = spectral.ndwi(band(image, "nm560"), band(image, "nm842"))
    mask = ndimage.binary_fill_holes(ndwi > ndwi_threshold)
    if erode > 0:
        mask = ndimage.binary_erosion(mask, structure=np.ones((3, 3), bool),
                                      iterations=erode)
    return mask


def fdi_map(image: np.ndarray) -> np.ndarray:
    """Floating Debris Index (Biermann et al., 2020) for a MARIDA image."""
    return spectral.fdi(band(image, "nm740"), band(image, "nm842"), band(image, "nm1600"))


def threshold_debris(image: np.ndarray, threshold: float | str = "otsu",
                     ndwi_threshold: float = 0.0, erode: int = 1,
                     min_threshold: float = 0.0) -> Tuple[np.ndarray, float]:
    """Classical debris mask: FDI above a threshold, inside the water mask.

    ``threshold`` is a number or ``"otsu"`` (computed on the FDI of water
    pixels of this image only). Otsu always finds *some* cut, even in a clean
    scene with one mode, so ``min_threshold`` puts a floor under it.
    Returns ``(mask, threshold_used)``.
    """
    fdi = fdi_map(image)
    water = water_mask(image, ndwi_threshold, erode)
    if isinstance(threshold, str):
        if threshold != "otsu":
            raise ValueError(f"threshold must be a number or 'otsu', got {threshold!r}")
        t = otsu_threshold(fdi[water]) if water.sum() > 16 else np.inf
        t = max(t, min_threshold)
    else:
        t = float(threshold)
    return (fdi > t) & water, float(t)


# --- morphology --------------------------------------------------------------

def remove_small_objects(mask: np.ndarray, min_area: int = 1,
                         connectivity: int = 2) -> np.ndarray:
    """Drop connected components smaller than ``min_area`` pixels.

    ``connectivity=2`` treats diagonal neighbours as connected (8-connectivity),
    which keeps thin diagonal debris filaments in one piece.
    """
    mask = np.asarray(mask, dtype=bool)
    if min_area <= 1 or not mask.any():
        return mask
    structure = ndimage.generate_binary_structure(2, connectivity)
    labels, n = ndimage.label(mask, structure=structure)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = sizes >= min_area
    keep[0] = False
    return keep[labels]


def clean_mask(mask: np.ndarray, opening: int = 0, min_area: int = 1) -> np.ndarray:
    """Binary opening with an ``opening`` x ``opening`` square, then small-object removal."""
    out = np.asarray(mask, dtype=bool)
    if opening and opening > 1:
        out = ndimage.binary_opening(out, structure=np.ones((opening, opening), bool))
    return remove_small_objects(out, min_area)


def postprocess_prediction(pred: np.ndarray, debris_id: int = 1, opening: int = 0,
                           min_area: int = 1, fill_id: int = 7) -> np.ndarray:
    """Clean the debris class of a label map; removed pixels become ``fill_id``.

    ``fill_id`` defaults to Marine Water (7), the class that surrounds almost
    every debris pixel. Other classes are left untouched.
    """
    pred = np.asarray(pred).copy()
    debris = pred == debris_id
    kept = clean_mask(debris, opening, min_area)
    pred[debris & ~kept] = fill_id
    return pred


def binary_scores(truth: np.ndarray, pred: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    """Precision / recall / F1 / IoU of a binary mask over ``valid`` pixels."""
    t = np.asarray(truth, bool)[valid]
    p = np.asarray(pred, bool)[valid]
    tp = int((t & p).sum())
    fp = int((~t & p).sum())
    fn = int((t & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1, "iou": iou}
