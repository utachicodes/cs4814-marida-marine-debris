"""Segmentation metrics for sparsely labelled MARIDA patches.

Only pixels with a ground-truth label contribute. Predictions on unlabelled
pixels are ignored entirely, which matches the weakly supervised evaluation
protocol of the MARIDA benchmark.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     num_classes: int, ignore_index: int = 0) -> np.ndarray:
    """Count ``(num_classes, num_classes)`` pairs over labelled pixels only.

    Class ids are assumed contiguous in ``1..num_classes``; 0 means unlabelled.
    """
    true = np.asarray(y_true).ravel()
    pred = np.asarray(y_pred).ravel()
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {true.shape} vs {pred.shape}")
    valid = true != ignore_index
    true, pred = true[valid], pred[valid]
    mask = (true >= 1) & (true <= num_classes)
    true, pred = true[mask], pred[mask]
    flat = (true - 1).astype(np.int64) * num_classes + (pred - 1).astype(np.int64)
    bincount = np.bincount(flat, minlength=num_classes**2)
    return bincount[: num_classes**2].reshape(num_classes, num_classes)


def per_class_scores(cm: np.ndarray) -> Dict[str, np.ndarray]:
    """Derive per-class F1, IoU, precision, recall and pixel support from a CM."""
    tp = np.diag(cm).astype(np.float64)
    gt = cm.sum(axis=1).astype(np.float64)   # actual pixels of each class
    pred = cm.sum(axis=0).astype(np.float64)  # predicted pixels of each class
    precision = safe(tp, pred)
    recall = safe(tp, gt)
    f1 = safe(2 * precision * recall, precision + recall)
    union = gt + pred - tp
    iou = safe(tp, union)
    return {
        "f1": f1,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "support": gt,
        "frequency": gt / max(gt.sum(), 1.0),
    }


def safe(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64),
                     where=den > 0)


def summarise(cm: np.ndarray, class_names: Sequence[str],
              ignore_empty: bool = True) -> Dict[str, float]:
    """Return scalar summary metrics plus per-class arrays.

    ``mean_*_present`` averages only over classes with ground-truth support,
    which is essential when some MARIDA classes are absent from a test patch.
    """
    scores = per_class_scores(cm)
    present = scores["support"] > 0
    if not ignore_empty:
        present = np.ones_like(present)
    result: Dict[str, float] = {
        "overall_accuracy": float(np.diag(cm).sum() / max(cm.sum(), 1.0)),
        "mean_f1_present": float(scores["f1"][present].mean()) if present.any() else 0.0,
        "mean_iou_present": float(scores["iou"][present].mean()) if present.any() else 0.0,
        "frequency_weighted_iou": float(
            (scores["frequency"][present] * scores["iou"][present]).sum()
        ),
        "mean_f1_all": float(scores["f1"].mean()),
        "mean_iou_all": float(scores["iou"].mean()),
    }
    for i, name in enumerate(class_names):
        result[f"f1/{name}"] = float(scores["f1"][i])
        result[f"iou/{name}"] = float(scores["iou"][i])
        result[f"support/{name}"] = int(scores["support"][i])
    if "Marine Debris" in class_names:
        d = list(class_names).index("Marine Debris")
        non_debris = float(cm.sum() - cm[d].sum())
        false_alarms = float(cm[:, d].sum() - cm[d, d])
        result["debris_false_alarm_pixels"] = int(false_alarms)
        result["non_debris_pixels"] = int(non_debris)
        result["debris_false_alarm_rate"] = (
            false_alarms / non_debris if non_debris > 0 else 0.0)
    result["_scores"] = scores  # type: ignore[assignment]
    return result


def accumulate(pairs: Iterable[tuple]) -> np.ndarray:
    """Sum confusion matrices from an iterable of ``(true, pred, K)`` tuples."""
    out: np.ndarray | None = None
    for y_true, y_pred, k in pairs:
        cm = confusion_matrix(y_true, y_pred, k)
        out = cm if out is None else out + cm
    if out is None:
        raise ValueError("No pairs provided")
    return out


def format_table(cm: np.ndarray, class_names: Sequence[str]) -> str:
    """Compact per-class F1/Iou table suitable for logs and the report."""
    s = per_class_scores(cm)
    lines = [f"{'Class':<26}{'F1':>8}{'IoU':>8}{'Support':>10}"]
    lines.append("-" * 52)
    for i, name in enumerate(class_names):
        lines.append(f"{name:<26}{s['f1'][i]:>8.3f}{s['iou'][i]:>8.3f}{int(s['support'][i]):>10}")
    lines.append("-" * 52)
    present = s["support"] > 0
    if present.any():
        lines.append(f"{'MEAN (present)':<26}{s['f1'][present].mean():>8.3f}"
                     f"{s['iou'][present].mean():>8.3f}")
    return "\n".join(lines)


def binary_debris_scores(y_true: np.ndarray, y_pred: np.ndarray,
                         debris_id: int = 1) -> Dict[str, float]:
    """Focused metrics for the Marine Debris class alone (positive = id)."""
    true = (np.asarray(y_true) == debris_id)
    pred = (np.asarray(y_pred) == debris_id)
    labelled = np.asarray(y_true) > 0
    tp = int((true & pred & labelled).sum())
    fp = int((~true & pred & labelled).sum())
    fn = int((true & ~pred & labelled).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou,
            "tp": tp, "fp": fp, "fn": fn}
