#!/usr/bin/env python3
"""Evaluate a trained U-Net checkpoint on any split (including West Africa)."""

import argparse

from marida.evaluation import confusion_report, evaluate_checkpoint
from marida.utils import apply_overrides, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="outputs/unet/best.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--workdir", default="outputs/evaluation")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip prediction rasters and quick-look figures")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="Override a config value")
    args = parser.parse_args()

    config = apply_overrides(load_config(args.config), args.overrides)
    summary = evaluate_checkpoint(args.checkpoint, args.split, config, args.workdir,
                                  save_predictions=not args.no_save)
    if summary is None:
        raise SystemExit(f"No patches in split {args.split!r}")
    print(confusion_report(summary, summary["class_names"]))
    print(f"\nmIoU (present classes): {summary['mean_iou_present']:.4f}")
    print(f"mF1  (present classes): {summary['mean_f1_present']:.4f}")
    print(f"Overall pixel accuracy: {summary['overall_accuracy']:.4f}")
    print(f"Metrics written to {args.workdir}/{args.split}/metrics.json")


if __name__ == "__main__":
    main()
