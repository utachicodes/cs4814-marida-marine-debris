"""Feature ablation: train RF / U-Net per feature set, evaluate every test split.

Each run lives in ``<workdir>/<model>__<features>/`` and ends with a
``results.json`` that :mod:`marida.report` aggregates. Finished runs are
skipped, so an interrupted ablation resumes where it stopped.
"""

from __future__ import annotations

import time
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from . import rf, training
from .evaluation import evaluate_checkpoint
from .utils import apply_overrides, feature_tag, get_logger, write_json

log = get_logger("marida.ablation")

DEFAULT_FEATURE_SETS: List[List[str]] = [
    ["bands"],
    ["bands", "indices"],
    ["bands", "indices", "pca"],
    ["bands", "indices", "pca", "sam"],
]
DEFAULT_SPLITS = ("test", "test_wafrica")
MODELS = ("rf", "unet")

# Keys that are per-patch or matrix payloads rather than scalar results.
_HEAVY = {"_scores", "per_patch", "predicted_debris_pixels"}


def compact(summary: Dict) -> Dict:
    """Drop bulky per-patch payloads; keep scalars and the confusion matrix."""
    return {k: v for k, v in summary.items() if k not in _HEAVY}


def run_dir(workdir: str | Path, model: str, features: Sequence[str]) -> Path:
    return Path(workdir) / f"{model}__{feature_tag(features)}"


def run_one(config: Dict, model: str, features: Sequence[str], workdir: str | Path,
            splits: Iterable[str] = DEFAULT_SPLITS, force: bool = False,
            retrain: bool = False) -> Optional[Dict]:
    """Train + evaluate one (model, feature set) cell of the ablation grid.

    ``force`` re-evaluates a finished cell; a finished U-Net keeps its trained
    checkpoint unless ``retrain`` is also set.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {MODELS}")
    out = run_dir(workdir, model, features)
    done = out / "results.json"
    if done.exists() and not force:
        log.info("Skipping %s (already has results.json)", out.name)
        return None

    cfg = apply_overrides(config, [f"model.features=[{','.join(features)}]"])
    log.info("=== %s with %s ===", model.upper(), feature_tag(features))
    t0 = time.time()
    results: Dict[str, Dict] = {}
    if model == "rf":
        metrics = rf.run(cfg, out, splits=list(splits))
        results = {s: compact(metrics[s]) for s in splits if s in metrics}
        if "val" in metrics:
            results["val"] = compact(metrics["val"])
    else:
        ckpt = out / "best.pt"
        hist_file = out / "history.json"
        if ckpt.exists() and hist_file.exists() and not retrain:
            # Finished training: only re-evaluate (e.g. on a new split or metric).
            log.info("Reusing trained checkpoint in %s", out.name)
            history = json.loads(hist_file.read_text())
        else:
            history = training.train(cfg, out)
        if not ckpt.exists():
            raise RuntimeError(f"Training produced no checkpoint in {out}")
        for split in splits:
            summary = evaluate_checkpoint(ckpt, split, cfg, out / "eval",
                                          save_predictions=cfg.get("ablation", {})
                                          .get("save_predictions", False))
            if summary is not None:
                results[split] = compact(summary)
        results["val"] = {"mean_iou_present": history["best_miou"]}

    record = {
        "model": model,
        "features": list(features),
        "tag": feature_tag(features),
        "seconds": round(time.time() - t0, 1),
        "splits": results,
    }
    write_json(record, done)
    return record


def run_ablation(config: Dict, workdir: str | Path,
                 models: Sequence[str] = MODELS,
                 feature_sets: Optional[Sequence[Sequence[str]]] = None,
                 splits: Iterable[str] = DEFAULT_SPLITS,
                 force: bool = False, retrain: bool = False) -> List[Dict]:
    """Run the full grid. Feature sets default to ``config['ablation']``."""
    feature_sets = feature_sets or config.get("ablation", {}).get("feature_sets") \
        or DEFAULT_FEATURE_SETS
    splits = list(splits)
    records = []
    for model in models:
        for features in feature_sets:
            rec = run_one(config, model, features, workdir, splits, force, retrain)
            if rec is not None:
                records.append(rec)
    return records
