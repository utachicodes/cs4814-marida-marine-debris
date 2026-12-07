#!/usr/bin/env python3
"""Evaluate a trained U-Net checkpoint on any split (including West Africa)."""

import argparse
import json
from pathlib import Path

import torch

from marida import assets, datasets, io, models
from marida.evaluation import evaluate_model, confusion_report, write_metrics
from marida.utils import get_logger, load_config

log = get_logger("marida.evaluate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="outputs/unet/best.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--workdir", default="outputs/evaluation")
    args = parser.parse_args()

    config = load_config(args.config)
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    target_ids = checkpoint.get("config", config)["data"]
    target_ids = assets.target_ids(
        target_ids.get("classes"), target_ids.get("aggregate_water", False),
        target_ids.get("binary_debris", False),
    )
    features = checkpoint.get("config", config)["model"].get("features", ["bands", "indices"])

    data_dir = Path(config["data"]["root"])
    patches = io.discover_patches(data_dir)
    split_index = io.build_split_index(data_dir, [args.split])
    groups = datasets.split_patches(patches, split_index)
    selected = groups.get(args.split, [])
    if not selected:
        raise SystemExit(f"No patches in split {args.split!r}")
    stats = json.loads(Path(config["data"]["stats"]).read_text()) if config["data"].get("stats") else {}
    dataset = datasets.MARIDAPatchDataset(
        selected, features=features, stats=stats, target_ids=target_ids,
        max_confidence=config["data"].get("max_confidence", 2),
    )
    model = models.UNet(in_channels=len(dataset.channel_names), num_classes=len(target_ids),
                        base_channels=config["model"].get("base_channels", 32))
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device(config.get("device", "cpu"))
    model.to(device)

    names = [assets.ID_TO_CLASS[c] for c in target_ids]
    summary = evaluate_model(model, dataset, device, class_names=names,
                             prediction_dir=workdir / args.split / "masks",
                             figures_dir=workdir / args.split / "figures",
                             save_predictions=True)
    print(confusion_report(summary, names))
    print(f"\nmIoU (present classes): {summary['mean_iou_present']:.4f}")
    print(f"mF1  (present classes): {summary['mean_f1_present']:.4f}")
    print(f"Overall pixel accuracy: {summary['overall_accuracy']:.4f}")
    write_metrics(summary, workdir / args.split / "metrics.json")


if __name__ == "__main__":
    main()
