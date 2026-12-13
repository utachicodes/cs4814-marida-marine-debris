"""Inference, per-class metrics, prediction rasters and quick-look figures."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import assets, io, metrics
from .utils import get_logger

log = get_logger("marida.eval")


@torch.no_grad()
def predict_dataset(model: torch.nn.Module,
                    dataset: Iterable,
                    device: torch.device,
                    prediction_dir: str | Path | None = None,
                    figures_dir: str | Path | None = None,
                    save_predictions: bool = False) -> Tuple[np.ndarray, Dict]:
    """Run the model over every patch and accumulate a confusion matrix.

    Prediction rasters use the original MARIDA class ids (1-15); the returned
    confusion matrix uses contiguous ids in ``dataset.target_ids`` order.
    """
    was_training = model.training
    model.eval()
    prediction_dir = Path(prediction_dir) if prediction_dir else None
    figures_dir = Path(figures_dir) if figures_dir else None
    if save_predictions:
        for d in (prediction_dir, figures_dir):
            if d:
                d.mkdir(parents=True, exist_ok=True)

    cm = np.zeros((len(dataset.target_ids), len(dataset.target_ids)), dtype=np.int64)
    details: Dict[str, Dict] = {}
    for idx in range(len(dataset)):
        x, y, valid = dataset[idx]
        patch = dataset.patches[idx]
        x = x.unsqueeze(0).to(device)
        # Logit j is class j+1 (contiguous ids 1..K), matching training.
        pred_contiguous = model(x).argmax(dim=1)[0].cpu().numpy().astype(np.int64) + 1
        cm += metrics.confusion_matrix(y.numpy(), pred_contiguous, len(dataset.target_ids))

        pred_marida = np.zeros_like(pred_contiguous, dtype=np.uint8)
        for new_id, old_id in enumerate(dataset.target_ids, start=1):
            pred_marida[pred_contiguous == new_id] = old_id

        image, label, conf = io.read_patch(patch)
        details[patch.stem] = {
            "labelled_pixels": int((label > 0).sum()),
            "usable_pixels": int(valid.numpy().sum()),
            "predicted_debris_pixels": int((pred_marida == 1).sum()),
        }

        if save_predictions and prediction_dir:
            out = prediction_dir / f"{patch.stem}_pred.tif"
            _write_raster(out, pred_marida, patch)
        if save_predictions and figures_dir:
            _quicklook(image, pred_marida, figures_dir / f"{patch.stem}.png",
                       label=label)

    if was_training:
        model.train()
    return cm, details


def evaluate_model(model: torch.nn.Module,
                   dataset,
                   device: torch.device | str = "cpu",
                   class_names: Optional[Sequence[str]] = None,
                   **kwargs) -> Dict:
    """Convenience wrapper returning scalar and per-class metrics."""
    device = torch.device(device)
    cm, details = predict_dataset(model, dataset, device, **kwargs)
    names = list(class_names) if class_names else [assets.ID_TO_CLASS[c] for c in dataset.target_ids]
    summary = metrics.summarise(cm, names)
    summary["patches"] = len(dataset)
    summary["confusion_matrix"] = cm.tolist()
    summary["per_patch"] = details
    return summary


def _write_raster(path: Path, array: np.ndarray, patch: io.Patch) -> None:
    import rasterio

    with rasterio.open(patch.image) as src:
        profile = src.profile.copy()
    profile.update(dtype="uint8", count=1, nodata=0, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(np.uint8), 1)


def _quicklook(image: np.ndarray, pred: np.ndarray, path: Path,
               label: Optional[np.ndarray] = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    rgb = np.stack([image[3], image[2], image[1]], axis=-1)
    rgb = np.clip(rgb / 0.15, 0, 1)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(rgb)
    colour = np.array([1, 0, 0, 0.55])
    overlay = np.zeros((*pred.shape, 4), dtype=np.float32)
    overlay[pred == 1] = colour
    ax.imshow(overlay)
    ax.set_title(patch_title(path, label))
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def patch_title(path: Path, label: Optional[np.ndarray]) -> str:
    n = int((label == 1).sum()) if label is not None else 0
    suffix = f" | GT debris: {n} px" if label is not None else ""
    return path.stem + suffix


def confusion_report(summary: Dict, class_names: Sequence[str]) -> str:
    cm = np.asarray(summary["confusion_matrix"], dtype=np.int64)
    return metrics.format_table(cm, class_names)


def write_metrics(summary: Dict, path: str | Path) -> None:
    from .utils import write_json

    write_json(summary, path)


def evaluate_checkpoint(checkpoint_path: str | Path, split: str, config: Dict,
                        workdir: str | Path | None = None,
                        save_predictions: bool = True,
                        device: str | None = None) -> Optional[Dict]:
    """Evaluate a saved U-Net on one split; returns ``None`` if the split is empty.

    Architecture, features and target classes come from the checkpoint's own
    config, so a checkpoint loads correctly whatever the current YAML says.
    Data location and statistics come from ``config``.
    """
    import json

    from . import datasets, models

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    trained = ckpt.get("config", config)
    target_ids = assets.target_ids(
        trained["data"].get("classes"),
        aggregate_water=trained["data"].get("aggregate_water", False),
        binary_debris=trained["data"].get("binary_debris", False),
    )
    features = trained["model"].get("features", ["bands", "indices"])

    data_dir = Path(config["data"]["root"])
    groups = datasets.split_patches(io.discover_patches(data_dir),
                                    io.build_split_index(data_dir, [split]))
    selected = groups.get(split, [])
    if not selected:
        log.warning("No patches in split %r; skipping", split)
        return None
    stats_path = config["data"].get("stats")
    stats = json.loads(Path(stats_path).read_text()) if stats_path else {}
    dataset = datasets.MARIDAPatchDataset(
        selected, features=features, stats=stats, target_ids=target_ids,
        max_confidence=trained["data"].get("max_confidence", 2),
        prefilter=trained["data"].get("prefilter"),
    )
    model = models.UNet(in_channels=len(dataset.channel_names), num_classes=len(target_ids),
                        base_channels=trained["model"].get("base_channels", 32),
                        dropout=trained["model"].get("dropout", 0.0))
    model.load_state_dict(ckpt["model_state_dict"])
    dev = torch.device(device or config.get("device", "cpu"))
    model.to(dev)

    names = [assets.ID_TO_CLASS[c] for c in target_ids]
    out = Path(workdir) / split if workdir else None
    summary = evaluate_model(
        model, dataset, dev, class_names=names,
        prediction_dir=out / "masks" if out else None,
        figures_dir=out / "figures" if out else None,
        save_predictions=save_predictions and out is not None,
    )
    summary["class_names"] = names
    summary["features"] = features
    if out:
        write_metrics(summary, out / "metrics.json")
    return summary


class UNetPredictor:
    """Load a checkpoint once and predict MARIDA class ids for single patches.

    Features, classes and architecture come from the checkpoint's own config,
    exactly as in ``evaluate_checkpoint``.
    """

    def __init__(self, checkpoint_path: str | Path, stats: Dict, device: str = "cpu"):
        from . import datasets, models

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        self.target_ids = assets.target_ids(
            cfg["data"].get("classes"),
            aggregate_water=cfg["data"].get("aggregate_water", False),
            binary_debris=cfg["data"].get("binary_debris", False),
        )
        self.features = cfg["model"].get("features", ["bands", "indices"])
        self.stats = stats
        self.prefilter = cfg["data"].get("prefilter")
        probe = datasets.MARIDAPatchDataset([], features=self.features, stats=stats,
                                            target_ids=self.target_ids)
        self.model = models.UNet(len(probe.channel_names), len(self.target_ids),
                                 base_channels=cfg["model"].get("base_channels", 32),
                                 dropout=cfg["model"].get("dropout", 0.0))
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.device = torch.device(device)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, patch: io.Patch) -> np.ndarray:
        from . import datasets

        ds = datasets.MARIDAPatchDataset([patch], features=self.features, stats=self.stats,
                                         target_ids=self.target_ids, prefilter=self.prefilter)
        x, _, _ = ds[0]
        logits = self.model(x.unsqueeze(0).to(self.device))
        pred = logits.argmax(1)[0].cpu().numpy() + 1
        return np.asarray(self.target_ids, dtype=np.uint8)[pred - 1]
