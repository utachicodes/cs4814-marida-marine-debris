"""Training loop for the U-Net with engineered spectral channels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import assets, datasets, io, models
from .evaluation import evaluate_model
from .utils import get_logger, load_config, seed_everything, write_json

log = get_logger("marida.train")


def class_weights(support: np.ndarray, num_classes: int,
                  mode: str = "inverse_sqrt") -> torch.Tensor:
    """Class weights from labelled pixel counts (must sum to num_classes)."""
    counts = np.asarray(support, dtype=np.float64)
    counts[counts == 0] = 1.0
    if mode == "inverse":
        w = counts.sum() / (num_classes * counts)
    elif mode == "inverse_sqrt":
        w = np.sqrt(counts.sum() / (num_classes * counts))
    elif mode == "none":
        w = np.ones(num_classes)
    else:
        raise ValueError(f"Unknown weighting mode: {mode}")
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def to_logit_target(y: torch.Tensor) -> torch.Tensor:
    """Map dataset targets (1..K, 0 = ignore) to logit indices (0..K-1, -1 = ignore)."""
    return y - 1


def train(config: Dict, workdir: str | Path) -> Dict:
    """Train, validate and checkpoint a U-Net according to ``config``."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.get("seed", 42))
    device = torch.device(config.get("device", "cpu"))

    data_dir = Path(config["data"]["root"])
    patches = io.discover_patches(data_dir)
    split_index = io.build_split_index(data_dir, config["data"].get("splits", ["train", "val", "test"]))
    groups = datasets.split_patches(patches, split_index)
    stats = json.loads(Path(config["data"]["stats"]).read_text()) if config["data"].get("stats") else {}

    target_ids = assets.target_ids(
        config["data"].get("classes"),
        aggregate_water=config["data"].get("aggregate_water", False),
        binary_debris=config["data"].get("binary_debris", False),
    )
    features = config["model"].get("features", ["bands", "indices"])
    common = dict(
        features=features, stats=stats, target_ids=target_ids,
        max_confidence=config["data"].get("max_confidence", 2),
        prefilter=config["data"].get("prefilter"),
    )
    train_ds = datasets.MARIDAPatchDataset(
        groups["train"], crop_size=config["train"].get("crop_size", 128), augment=True, **common
    )
    val_ds = datasets.MARIDAPatchDataset(groups["val"], **common)
    log.info("Train patches: %d | val patches: %d | channels: %d | classes: %d",
             len(train_ds), len(val_ds), len(train_ds.channel_names), len(target_ids))

    loader = DataLoader(train_ds, batch_size=config["train"].get("batch_size", 4),
                        shuffle=True, num_workers=config["train"].get("num_workers", 0),
                        pin_memory=(device.type == "cuda"))
    model = models.UNet(
        in_channels=len(train_ds.channel_names),
        num_classes=len(target_ids),
        base_channels=config["model"].get("base_channels", 32),
        dropout=config["model"].get("dropout", 0.0),
    ).to(device)
    log.info("Model parameters: %s", f"{models.count_parameters(model):,}")

    support = np.asarray(stats.get("class_support", [0] * len(target_ids)), dtype=np.float64)[:len(target_ids)]
    weights = class_weights(support, len(target_ids), config["train"].get("weight_mode", "inverse_sqrt")).to(device)
    # Dataset targets are 1..K with 0 = unlabelled; logit j predicts class j+1.
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["train"].get("lr", 1e-3),
                                  weight_decay=config["train"].get("weight_decay", 1e-4))
    epochs = config["train"].get("epochs", 30)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    start_epoch = 0
    best = -1.0
    resume = config["train"].get("resume")
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best = ckpt.get("best_miou", -1.0)
        log.info("Resumed from %s at epoch %d (best mIoU %.3f)", resume, start_epoch, best)

    history = []
    class_names = [assets.ID_TO_CLASS[c] for c in target_ids]
    for epoch in range(start_epoch, epochs):
        model.train()
        running, nb = 0.0, 0
        for x, y, valid in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), to_logit_target(y))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.item())
            nb += 1
        scheduler.step()
        val = evaluate_model(model, val_ds, device, class_names)
        mean_iou = val["mean_iou_present"]
        record = {"epoch": epoch + 1, "train_loss": running / max(nb, 1),
                  "val_miou": mean_iou, "val_f1": val["mean_f1_present"],
                  "val_pa": val["overall_accuracy"], "lr": scheduler.get_last_lr()[0]}
        history.append(record)
        log.info("Epoch %02d/%02d loss=%.4f mIoU=%.3f mF1=%.3f PA=%.3f",
                 record["epoch"], epochs, record["train_loss"], mean_iou,
                 record["val_f1"], record["val_pa"])
        if mean_iou > best:
            best = mean_iou
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "best_miou": best, "config": config}, workdir / "best.pt")
            log.info("Saved new best checkpoint (mIoU %.4f)", best)

    write_json({"history": history, "best_miou": best, "target_ids": target_ids,
                "features": features}, workdir / "history.json")
    return {"best_miou": best, "history": history}


def train_from_config(config_path: str | Path, workdir: str | Path) -> Dict:
    return train(load_config(config_path), workdir)
