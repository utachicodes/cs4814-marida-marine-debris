"""MARIDA marine-debris segmentation project package.

Pipeline: Sentinel-2 band math and spectral indices -> PCA/SAM features ->
per-pixel Random Forest baseline -> U-Net with engineered channels ->
evaluation with per-class F1 / IoU on a geographically held-out
West African coast test set.
"""

__all__ = [
    "assets", "datasets", "evaluation", "io", "metrics", "models",
    "rf", "spectral", "testset", "training", "utils",
]
