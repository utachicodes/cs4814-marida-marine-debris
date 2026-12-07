import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from marida import assets, datasets, io


def _write(path, array, count=None, dtype="float32"):
    data = array if array.ndim == 3 else array[None]
    profile = dict(driver="GTiff", height=data.shape[1], width=data.shape[2],
                   count=count or data.shape[0], dtype=dtype,
                   crs="EPSG:32630", transform=from_origin(0, 256, 10, 10))
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype(dtype))


@pytest.fixture
def patch_dir(tmp_path):
    root = tmp_path / "data"
    group = root / "patches" / "S2_01-01-24_30PQR"
    group.mkdir(parents=True)
    stem = "S2_01-01-24_30PQR_01"
    _write(group / f"{stem}.tif", np.full((11, 32, 32), 0.1))
    labels = np.zeros((32, 32), dtype=np.uint8)
    labels[:8, :8] = 1
    labels[8:, 8:] = 7
    conf = np.ones((32, 32), dtype=np.uint8)
    conf[0, 0] = 3  # low-confidence pixel should be ignored
    _write(group / f"{stem}_cl.tif", labels, dtype="uint8")
    _write(group / f"{stem}_conf.tif", conf, dtype="uint8")
    (root / "splits").mkdir()
    (root / "splits" / "train.txt").write_text(stem + "\n")
    return root, stem


def test_discover_and_read(patch_dir):
    root, stem = patch_dir
    patches = io.discover_patches(root)
    assert len(patches) == 1
    assert patches[0].stem == stem
    image, label, conf = io.read_patch(patches[0])
    assert image.shape == (11, 32, 32)
    assert label.shape == (32, 32)
    assert int(label.sum()) > 0
    valid = io.labelled_mask(label, conf, max_confidence=2)
    assert not valid[0, 0]
    assert valid[4, 4]


def test_dataset_remaps_labels_and_ignores_unlabelled(patch_dir):
    root, stem = patch_dir
    patches = io.discover_patches(root)
    target = assets.target_ids(aggregate_water=True)
    ds = datasets.MARIDAPatchDataset(patches, features=["bands", "indices"],
                                     target_ids=target, crop_size=16)
    x, y, valid = ds[0]
    assert x.shape[0] == 19
    assert y.shape == (16, 16)
    assert set(y.unique().tolist()).issubset(set(range(0, len(target) + 1)))
    assert int((y == 0).sum()) == int((~valid).sum())


def test_split_index(patch_dir):
    root, stem = patch_dir
    splits = io.build_split_index(root, ["train", "val", "test"])
    assert splits["train"] == [stem]
    groups = datasets.split_patches(io.discover_patches(root), splits)
    assert [p.stem for p in groups["train"]] == [stem]
