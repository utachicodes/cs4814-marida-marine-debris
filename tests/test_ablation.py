"""End-to-end: prepare -> RF + U-Net ablation -> report, on synthetic patches."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from marida import datasets, experiments, io, report
from marida.utils import apply_overrides, feature_union, load_config

ROOT = Path(__file__).resolve().parents[1]
SIZE = 32


def _write(path, array, dtype="float32"):
    data = array if array.ndim == 3 else array[None]
    profile = dict(driver="GTiff", height=SIZE, width=SIZE, count=data.shape[0],
                   dtype=dtype, crs="EPSG:32630", transform=from_origin(0, 320, 10, 10))
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype(dtype))


def _patch(folder: Path, stem: str, rng, debris_bright: float):
    """Water background with a bright NIR debris square (separable by FDI/FAI)."""
    image = rng.normal(0.03, 0.005, (11, SIZE, SIZE)).astype(np.float32)
    labels = np.zeros((SIZE, SIZE), np.uint8)
    labels[2:10, 2:10] = 1
    image[5:9, 2:10, 2:10] += debris_bright      # red-edge/NIR bump
    labels[16:30, 16:30] = 7
    _write(folder / f"{stem}.tif", image)
    _write(folder / f"{stem}_cl.tif", labels, "uint8")
    _write(folder / f"{stem}_conf.tif", np.ones((SIZE, SIZE)), "uint8")


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    marida = root / "patches" / "S2_1-1-24_30PQR"
    wa = root / "patches" / "west_africa"
    marida.mkdir(parents=True)
    wa.mkdir(parents=True)
    splits = {"train": 4, "val": 2, "test": 2}
    (root / "splits").mkdir()
    for split, n in splits.items():
        stems = [f"S2_1-1-24_30PQR_{split}{i}" for i in range(n)]
        for s in stems:
            _patch(marida, s, rng, 0.08)
        (root / "splits" / f"{split}_X.txt").write_text("\n".join(stems) + "\n")
    wa_stems = [f"S2_2-2-24_28PCC_{i}" for i in range(2)]
    for s in wa_stems:  # weaker debris signal = simulated domain shift
        _patch(wa, s, rng, 0.04)
    (root / "splits" / "test_wafrica.txt").write_text("\n".join(wa_stems) + "\n")

    config = apply_overrides(load_config(ROOT / "configs" / "default.yaml"), [
        f"data.root={root}", f"data.stats={root / 'stats.json'}",
        "train.epochs=1", "train.crop_size=16", "train.batch_size=2",
        "model.base_channels=4", "rf.n_estimators=5", "rf.n_jobs=1", "device=cpu",
    ])
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(config))
    return root, config, cfg_path


def test_prepare_fits_union_and_subsets_reuse_it(dataset):
    root, config, cfg_path = dataset
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare.py"),
                    "--config", str(cfg_path)], check=True, cwd=ROOT,
                   env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    stats = json.loads((root / "stats.json").read_text())
    assert stats["features"] == ["bands", "indices", "pca", "sam"]
    # West Africa patches must not contribute to training statistics.
    assert stats["patch_counts"].get("train") == 4
    assert "test_wafrica" not in stats["patch_counts"]

    patches = io.discover_patches(root)
    full = datasets.MARIDAPatchDataset(patches, features=stats["features"], stats=stats,
                                       target_ids=stats["target_ids"])
    bands = datasets.MARIDAPatchDataset(patches, features=["bands"], stats=stats,
                                        target_ids=stats["target_ids"])
    np.testing.assert_allclose(bands.mean, full.mean[:11])
    np.testing.assert_allclose(bands.std, full.std[:11])


def test_ablation_and_report_end_to_end(dataset, tmp_path):
    root, config, cfg_path = dataset
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare.py"),
                    "--config", str(cfg_path)], check=True, cwd=ROOT,
                   env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    work = tmp_path / "ablation"
    sets = [["bands"], ["bands", "indices", "pca", "sam"]]
    records = experiments.run_ablation(config, work, feature_sets=sets)
    assert len(records) == 4
    for rec in records:
        assert set(rec["splits"]) >= {"test", "test_wafrica"}
        assert "_scores" not in rec["splits"]["test"]
        assert rec["splits"]["test"]["support/Marine Debris"] > 0

    # Resume: a second call skips every finished cell.
    assert experiments.run_ablation(config, work, feature_sets=sets) == []

    out = report.build_report(work)
    rows = out["rows"]
    assert [(r["model"], r["features"]) for r in rows] == [
        ("rf", "bands"), ("rf", "bands+indices+pca+sam"),
        ("unet", "bands"), ("unet", "bands+indices+pca+sam")]
    for r in rows:
        assert r["gap/debris_f1"] == pytest.approx(
            r["test_wafrica/debris_f1"] - r["test/debris_f1"])
        assert r["delta_vs_bands/test"] is not None
    assert (work / "report" / "results.csv").exists()
    assert "| RF | bands |" in (work / "report" / "results.md").read_text()
    assert out["figure"] is not None and out["figure"].stat().st_size > 0


def test_report_distinguishes_missing_from_zero():
    rec = {"model": "rf", "features": ["bands"], "tag": "bands", "splits": {
        "test": {"f1/Marine Debris": 0.0, "iou/Marine Debris": 0.0,
                 "support/Marine Debris": 10, "mean_iou_present": 0.5,
                 "mean_f1_present": 0.5, "overall_accuracy": 0.9},
        "test_wafrica": {"f1/Marine Debris": 0.0, "support/Marine Debris": 0,
                         "mean_iou_present": 0.4},
    }}
    row = report.to_rows([rec])[0]
    assert row["test/debris_f1"] == 0.0           # real zero: debris missed
    assert row["test_wafrica/debris_f1"] is None  # no debris labelled yet
    assert row["gap/debris_f1"] is None
    assert row["gap/miou"] == pytest.approx(-0.1)


def test_overrides_and_feature_union():
    cfg = {"model": {"features": ["bands"]}, "train": {"epochs": 30}}
    out = apply_overrides(cfg, ["model.features=[bands,pca]", "train.epochs=2",
                                "data.binary_debris=true"])
    assert out["model"]["features"] == ["bands", "pca"]
    assert out["train"]["epochs"] == 2 and out["data"]["binary_debris"] is True
    assert cfg["train"]["epochs"] == 30  # original untouched
    assert feature_union(["sam", "bands"], ["indices"]) == ["bands", "indices", "sam"]
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["no_equals_sign"])


def test_rf_only_reads_requested_splits(dataset, tmp_path):
    """--splits must be honoured: an unrequested West Africa split is never touched."""
    root, config, cfg_path = dataset
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare.py"),
                    "--config", str(cfg_path)], check=True, cwd=ROOT,
                   env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    # Simulate a half-built test set: split file lists patches whose files are gone.
    (root / "splits" / "test_wafrica.txt").write_text("S2_9-9-24_28PCC_missing\n")
    rec = experiments.run_one(config, "rf", ["bands"], tmp_path / "w", splits=["test"])
    assert set(rec["splits"]) == {"test", "val"}


def test_seed_summary_pools_runs_and_skips_unsupported(tmp_path):
    def write(wd, model, tag, f1, support=10):
        d = tmp_path / wd / f"{model}__{tag}"
        d.mkdir(parents=True)
        (d / "results.json").write_text(json.dumps({
            "model": model, "features": tag.split("+"), "tag": tag,
            "splits": {"test": {"f1/Marine Debris": f1, "support/Marine Debris": support}}}))

    for wd, f1 in (("s1", 0.70), ("s2", 0.80), ("s3", 0.90)):
        write(wd, "rf", "bands", f1)
    write("s1", "rf", "bands+indices", 0.85)
    write("s2", "rf", "bands+indices", 0.0, support=0)   # no debris labelled: not a real 0
    rows = report.seed_summary([tmp_path / w for w in ("s1", "s2", "s3")])
    bands, idx = rows
    assert (bands["features"], bands["n"]) == ("bands", 3)
    assert bands["mean"] == pytest.approx(0.80) and bands["sd"] == pytest.approx(0.10)
    assert (idx["n"], idx["sd"]) == (1, None) and idx["mean"] == pytest.approx(0.85)
    assert "0.800 ± 0.100" in report.seed_table(rows)
