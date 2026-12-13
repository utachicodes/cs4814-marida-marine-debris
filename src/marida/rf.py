"""Per-pixel Random Forest baseline on spectral bands + engineered channels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from . import assets, datasets, io, metrics
from .utils import get_logger, load_config, write_json

log = get_logger("marida.rf")


def extract_training_set(patches: Sequence[io.Patch],
                         builder: datasets.MARIDAPatchDataset,
                         max_per_class_per_patch: int = 256,
                         max_total: int = 200_000,
                         seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Sample labelled pixels for the per-pixel classifier.

    A per-patch, per-class cap plus a global cap keeps memory bounded on the
    full MARIDA archive, which has very uneven class frequencies.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(patches))
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    total = 0
    for i in order:
        if total >= max_total:
            break
        image, label, conf = io.read_patch(patches[i])
        feats = builder._features(image)
        feats = (feats - builder.mean[:, None, None]) / builder.std[:, None, None]
        flat = np.nan_to_num(feats).reshape(feats.shape[0], -1).T
        valid = io.labelled_mask(label, conf, builder.max_confidence)
        target = assets.remap_labels(label, builder.target_ids)
        for new_id in range(1, len(builder.target_ids) + 1):
            idx = np.flatnonzero(valid & (target == new_id))
            if idx.size == 0:
                continue
            if idx.size > max_per_class_per_patch:
                idx = rng.choice(idx, max_per_class_per_patch, replace=False)
            if total + idx.size > max_total:
                idx = idx[: max_total - total]
            xs.append(flat[idx])
            ys.append(np.full(idx.size, new_id, dtype=np.int64))
            total += idx.size
    if not xs:
        raise RuntimeError("No labelled pixels found for the Random Forest")
    return np.concatenate(xs), np.concatenate(ys)


def train_rf(x: np.ndarray, y: np.ndarray, config: Dict) -> RandomForestClassifier:
    params = config.get("rf", {})
    model = RandomForestClassifier(
        n_estimators=params.get("n_estimators", 150),
        max_depth=params.get("max_depth", None),
        min_samples_leaf=params.get("min_samples_leaf", 1),
        max_features=params.get("max_features", "sqrt"),
        class_weight=params.get("class_weight", "balanced_subsample"),
        n_jobs=params.get("n_jobs", -1),
        random_state=config.get("seed", 42),
        verbose=0,
    )
    log.info("Fitting Random Forest on %d pixels, %d features", *x.shape)
    model.fit(x, y)
    return model


def predict_patch(model: RandomForestClassifier, builder: datasets.MARIDAPatchDataset,
                  patch: io.Patch) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(prediction_marida_ids, contiguous_ids)`` for one patch."""
    image, _, _ = io.read_patch(patch)
    feats = builder._features(image)
    feats = (feats - builder.mean[:, None, None]) / builder.std[:, None, None]
    flat = np.nan_to_num(feats).reshape(feats.shape[0], -1).T
    pred = model.predict(flat).reshape(feats.shape[1], feats.shape[2]).astype(np.int64)
    marida = np.zeros_like(pred, dtype=np.uint8)
    for new_id, old_id in enumerate(builder.target_ids, start=1):
        marida[pred == new_id] = old_id
    return marida, pred


def evaluate_split(model: RandomForestClassifier, builder: datasets.MARIDAPatchDataset,
                   patches: Sequence[io.Patch], out_dir: Path,
                   class_names: Sequence[str], save: bool = True) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    k = len(builder.target_ids)
    cm = np.zeros((k, k), dtype=np.int64)
    per_patch = {}
    for patch in patches:
        marida, pred = predict_patch(model, builder, patch)
        _, label, conf = io.read_patch(patch)
        mapped = assets.remap_labels(label, builder.target_ids)
        valid = io.labelled_mask(label, conf, builder.max_confidence)
        mapped = np.where(valid, mapped, 0)
        cm += metrics.confusion_matrix(mapped, pred, k)
        per_patch[patch.stem] = int((marida == 1).sum())
        if save:
            _save_prediction(out_dir / f"{patch.stem}_pred.tif", marida, patch)
    summary = metrics.summarise(cm, class_names)
    summary["patches"] = len(patches)
    summary["predicted_debris_pixels"] = per_patch
    summary["confusion_matrix"] = cm.tolist()
    return summary


def _save_prediction(path: Path, pred: np.ndarray, patch: io.Patch) -> None:
    import rasterio

    with rasterio.open(patch.image) as src:
        profile = src.profile.copy()
    profile.update(dtype="uint8", count=1, nodata=0, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(pred.astype(np.uint8), 1)


def save_model(model: RandomForestClassifier, builder: datasets.MARIDAPatchDataset,
               config: Dict, path: Path) -> None:
    """Store the fitted forest with everything needed to rebuild its inputs."""
    import joblib

    joblib.dump({"model": model, "features": builder.features,
                 "target_ids": builder.target_ids, "prefilter": builder.prefilter,
                 "config": config}, path, compress=3)
    log.info("Saved Random Forest to %s", path)


def load_model(path: str | Path, stats: Dict) -> tuple[RandomForestClassifier, datasets.MARIDAPatchDataset]:
    """Load a forest saved by ``save_model`` and a matching feature builder."""
    import joblib

    blob = joblib.load(path)
    builder = datasets.MARIDAPatchDataset([], features=blob["features"], stats=stats,
                                          target_ids=blob["target_ids"],
                                          prefilter=blob.get("prefilter"))
    return blob["model"], builder


def run(config: Dict, workdir: str | Path,
        splits: Sequence[str] = ("test", "test_wafrica")) -> Dict:
    """Full baseline: sample pixels -> fit forest -> evaluate ``val`` and ``splits``.

    Only the requested splits are read, so an unfinished or relabelled
    ``test_wafrica`` cannot break (or slow down) an experiment that does not
    ask for it.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(config["data"]["root"])
    patches = io.discover_patches(data_dir)
    eval_splits = ["val"] + [n for n in splits if n != "val"]
    split_names = list(dict.fromkeys(["train"] + eval_splits))
    split_index = io.build_split_index(data_dir, split_names)
    groups = datasets.split_patches(patches, split_index)
    stats = json.loads(Path(config["data"]["stats"]).read_text()) if config["data"].get("stats") else {}

    target_ids = assets.target_ids(
        config["data"].get("classes"),
        aggregate_water=config["data"].get("aggregate_water", False),
        binary_debris=config["data"].get("binary_debris", False),
    )
    builder = datasets.MARIDAPatchDataset(
        groups["train"], features=config["model"].get("features", ["bands", "indices"]),
        stats=stats, target_ids=target_ids,
        max_confidence=config["data"].get("max_confidence", 2),
        prefilter=config["data"].get("prefilter"),
    )
    x, y = extract_training_set(groups["train"], builder,
                                max_per_class_per_patch=config["rf"].get("max_per_class_per_patch", 256),
                                max_total=config["rf"].get("max_total", 200_000),
                                seed=config.get("seed", 42))
    model = train_rf(x, y, config)
    if config["rf"].get("save_model", False):
        save_model(model, builder, config, workdir / "rf_model.joblib")

    class_names = [assets.ID_TO_CLASS[c] for c in target_ids]
    results: Dict[str, Dict] = {}
    for name in eval_splits:
        if not groups.get(name):
            continue
        log.info("Evaluating Random Forest on %s (%d patches)", name, len(groups[name]))
        results[name] = evaluate_split(model, builder, groups[name],
                                       workdir / name, class_names)
        log.info("%s mIoU=%.3f mF1=%.3f", name, results[name]["mean_iou_present"],
                 results[name]["mean_f1_present"])

    write_json(results, workdir / "rf_metrics.json")
    return results


def run_from_config(config_path: str | Path, workdir: str | Path) -> Dict:
    return run(load_config(config_path), workdir)
