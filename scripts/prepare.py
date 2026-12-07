#!/usr/bin/env python3
"""Compute dataset statistics required by the models: feature normalisation,
PCA basis, class reference spectra for SAM, class support for loss weights.
"""

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np

from marida import assets, datasets, io, spectral
from marida.utils import get_logger, load_config, write_json

log = get_logger("marida.prepare")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--samples-per-patch", type=int, default=4096)
    parser.add_argument("--max-patches", type=int, default=0,
                        help="Limit patches for a fast smoke test (0 = all)")
    parser.add_argument("--max-reference-patches", type=int, default=150)
    args = parser.parse_args()

    config = load_config(args.config)
    data_dir = Path(config["data"]["root"])
    patches = io.discover_patches(data_dir)
    split_index = io.build_split_index(data_dir, config["data"].get("splits", ["train", "val", "test"]))
    groups = datasets.split_patches(patches, split_index)
    train = groups["train"]
    if args.max_patches:
        train = train[: args.max_patches]
    log.info("Preparing statistics from %d training patches", len(train))

    target_ids = assets.target_ids(
        config["data"].get("classes"),
        aggregate_water=config["data"].get("aggregate_water", False),
        binary_debris=config["data"].get("binary_debris", False),
    )
    features = config["model"].get("features", ["bands", "indices"])

    # PCA basis and class reference spectra are fitted on training data only.
    pca = None
    if "pca" in features:
        pca = spectral.PCAFeatures(n_components=config["data"].get("pca_components", 3))
        pca.fit([io.read_patch(p)[0] for p in train[:300]])
    refs = None
    if "sam" in features:
        sample = train[: args.max_reference_patches]
        refs = spectral.class_reference_spectra(
            (io.read_patch(p)[0] for p in sample),
            (io.read_patch(p)[1] for p in sample),
            target_ids,
        )

    stats: dict = {
        "target_ids": target_ids,
        "features": features,
        "patch_counts": {name: len(group) for name, group in groups.items()},
        "pca_components": pca.n_components if pca else 0,
    }
    if pca is not None:
        stats.update(
            pca_mean=pca.mean_.tolist(),
            pca_components_matrix=pca.components_.tolist(),
            pca_std=pca.std_.tolist(),
            explained_variance=pca.explained_variance_ratio_.tolist(),
        )
    if refs is not None:
        stats["reference_spectra"] = refs.tolist()

    # Build a temporary dataset with the fitted transforms to get channel names
    # and matching normalisation statistics.
    builder = datasets.MARIDAPatchDataset(train, features=features, stats=stats,
                                          target_ids=target_ids,
                                          max_confidence=config["data"].get("max_confidence", 2))
    rng = np.random.default_rng(config.get("seed", 42))
    samples: List[np.ndarray] = []
    support = np.zeros(len(target_ids), dtype=np.int64)
    for patch in train:
        image, label, conf = io.read_patch(patch)
        feats = builder._features(image)
        flat = feats.reshape(feats.shape[0], -1).T
        idx = rng.choice(flat.shape[0], min(args.samples_per_patch, flat.shape[0]), replace=False)
        samples.append(flat[idx])
        valid = io.labelled_mask(label, conf, builder.max_confidence)
        for new_id, old_id in enumerate(target_ids, start=1):
            support[new_id - 1] += int((valid & (label == old_id)).sum())
        if len(samples) * args.samples_per_patch >= 250_000:
            break

    all_samples = np.concatenate(samples, axis=0)
    all_samples = np.clip(all_samples, -8, 8)
    stats["feature_names"] = builder.channel_names
    stats["feature_mean"] = all_samples.mean(axis=0).tolist()
    stats["feature_std"] = np.maximum(all_samples.std(axis=0), 1e-6).tolist()
    stats["class_support"] = support.tolist()
    stats["pixels_sampled"] = int(all_samples.shape[0])

    out = Path(config["data"]["stats"])
    write_json(stats, out)
    log.info("Wrote %s (%d channels, %d sampled pixels)", out,
             len(builder.channel_names), all_samples.shape[0])
    log.info("Class support: %s", dict(zip(target_ids, support.tolist())))


if __name__ == "__main__":
    main()
