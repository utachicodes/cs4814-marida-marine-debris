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


def test_held_out_split_never_leaks(patch_dir):
    """West Africa patches must stay out of train and out of the official test."""
    root, stem = patch_dir
    wa = root / "patches" / "west_africa"
    wa.mkdir(parents=True)
    wa_stem = "S2_05-03-24_28PCC_0"
    _write(wa / f"{wa_stem}.tif", np.full((11, 32, 32), 0.05))
    (root / "splits" / "test.txt").write_text("")
    (root / "splits" / "test_wafrica.txt").write_text(wa_stem + "\n")

    splits = io.build_split_index(root, ["train", "val", "test"])
    assert wa_stem not in splits["test"]
    groups = datasets.split_patches(io.discover_patches(root), splits)
    assert [p.stem for p in groups["train"]] == [stem]
    assert wa_stem not in {p.stem for g in groups.values() for p in g}

    wa_only = io.build_split_index(root, ["test_wafrica"])
    assert wa_only["test_wafrica"] == [wa_stem]


@pytest.mark.parametrize("stem,date,tile", [
    ("S2_1-12-19_48MYU_0", "1-12-19", "48MYU"),     # real MARIDA name
    ("S2_14-9-18_16PCC_29", "14-9-18", "16PCC"),
    ("S2_05-03-24_28PCC_0", "05-03-24", "28PCC"),   # West Africa naming
])
def test_patch_name_metadata(stem, date, tile):
    m = io._PATCH_RE.match(stem)
    assert m and m.group(1) == date and m.group(2).upper() == tile


def test_official_split_names_match_patch_files(tmp_path):
    split = tmp_path / "train_X.txt"
    split.write_text("1-12-19_48MYU_0\nS2_14-9-18_16PCC_29\n27-1-19_16PCC_15.tif\n")
    assert assets.parse_split_file(split) == [
        "S2_1-12-19_48MYU_0", "S2_14-9-18_16PCC_29", "S2_27-1-19_16PCC_15"]


def test_non_finite_pixels_become_unlabelled_nodata(tmp_path):
    root = tmp_path / "data" / "patches" / "S2_1-1-24_30PQR"
    root.mkdir(parents=True)
    stem = "S2_1-1-24_30PQR_0"
    img = np.full((11, 32, 32), 0.05, dtype=np.float32)
    img[3, 0, 0] = np.nan
    img[:, 1, 1] = np.inf
    _write(root / f"{stem}.tif", img)
    _write(root / f"{stem}_cl.tif", np.ones((32, 32)), dtype="uint8")
    _write(root / f"{stem}_conf.tif", np.ones((32, 32)), dtype="uint8")
    image, labels, _ = io.read_patch(io.discover_patches(tmp_path / "data")[0])
    assert np.isfinite(image).all()
    assert image[:, 0, 0].sum() == 0 and labels[0, 0] == 0 and labels[1, 1] == 0
    assert labels[5, 5] == 1


def test_aggregate_water_folds_instead_of_dropping():
    ids = assets.target_ids(aggregate_water=True)
    water_new = ids.index(assets.CLASS_TO_ID["Marine Water"]) + 1
    raw = np.array([0, 1, 7, 12, 13, 14, 15, 11])
    out = assets.remap_labels(raw, ids)
    assert out[0] == 0 and out[1] == 1
    assert (out[2:7] == water_new).all()          # Waves/Shadows/Wakes/Mixed -> water
    assert out[7] == ids.index(11) + 1
    # Without aggregation every class keeps its own id.
    full = assets.target_ids(aggregate_water=False)
    assert assets.remap_labels(raw, full).tolist() == [0, 1, 7, 12, 13, 14, 15, 11]
