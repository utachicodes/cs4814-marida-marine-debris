import numpy as np
import pytest

from marida import assets, imageproc


def _scene(h=32, w=32):
    """Synthetic water scene with one bright floating 3x3 square."""
    img = np.full((11, h, w), 0.03, dtype=np.float32)
    img[assets.BANDS.index("nm560")] = 0.06   # green > NIR -> water (NDWI > 0)
    img[assets.BANDS.index("nm842")] = 0.02
    img[assets.BANDS.index("nm842"), 10:13, 10:13] = 0.20  # floating material
    return img


def test_otsu_matches_skimage_on_bimodal_data():
    from skimage.filters import threshold_otsu

    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(0.0, 1.0, 5000), rng.normal(6.0, 1.0, 2000)])
    ours = imageproc.otsu_threshold(v)
    ref = threshold_otsu(v)
    assert abs(ours - ref) < 0.1
    assert 1.5 < ours < 4.5


def test_otsu_constant_input_returns_value():
    assert imageproc.otsu_threshold(np.full(10, 2.0)) == 2.0


def test_threshold_debris_finds_square_inside_water():
    img = _scene()
    mask, t = imageproc.threshold_debris(img, threshold="otsu", erode=0)
    assert mask[10:13, 10:13].all()
    assert mask.sum() == 9
    assert 0 <= t < 0.17   # between water (FDI -0.01) and the square (0.17)


def test_fixed_threshold_and_land_excluded():
    img = _scene()
    img[assets.BANDS.index("nm842"), :, :4] = 0.4   # land strip: NIR > green
    mask, t = imageproc.threshold_debris(img, threshold=0.05, erode=0)
    assert t == 0.05
    assert not mask[:, :4].any()
    assert mask[10:13, 10:13].all()


def test_remove_small_objects_and_opening():
    m = np.zeros((20, 20), bool)
    m[2, 2] = True                 # single pixel
    m[10:14, 10:14] = True         # 16-pixel blob
    m[5, 15] = m[6, 16] = True     # diagonal pair (8-connected)
    out = imageproc.remove_small_objects(m, min_area=2)
    assert not out[2, 2] and out[10:14, 10:14].all() and out[5, 15] and out[6, 16]
    opened = imageproc.clean_mask(m, opening=3)
    assert opened.sum() == 16


def test_postprocess_prediction_refills_with_water():
    pred = np.full((10, 10), 7, np.uint8)
    pred[1, 1] = 1
    pred[5:8, 5:8] = 1
    pred[0, 9] = 5
    out = imageproc.postprocess_prediction(pred, min_area=3)
    assert out[1, 1] == 7 and (out[5:8, 5:8] == 1).all() and out[0, 9] == 5


def test_denoise_median_removes_speckle_and_keeps_shape():
    img = np.zeros((11, 9, 9), np.float32)
    img[:, 4, 4] = 1.0
    out = imageproc.denoise(img, "median", 3)
    assert out.shape == img.shape and out.max() == 0.0
    assert imageproc.denoise(img, "none", 3) is not None
    g = imageproc.denoise(img, "gaussian", 1.0)
    assert g[0, 4, 4] < 1.0 and g[0].sum() == pytest.approx(1.0, rel=1e-3)
    with pytest.raises(ValueError):
        imageproc.denoise(img, "bilateral", 3)


def test_stretch_and_binary_scores():
    rgb = imageproc.true_colour(_scene())
    assert rgb.shape == (32, 32, 3) and 0 <= rgb.min() and rgb.max() <= 1
    truth = np.array([1, 1, 0, 0], bool)
    pred = np.array([1, 0, 1, 0], bool)
    s = imageproc.binary_scores(truth, pred, np.ones(4, bool))
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["iou"] == pytest.approx(1 / 3)


def test_dataset_prefilter_changes_features(tmp_path):
    from marida import datasets

    img = _scene()
    plain = datasets.MARIDAPatchDataset([], features=["bands"], target_ids=[1, 7])
    smooth = datasets.MARIDAPatchDataset([], features=["bands"], target_ids=[1, 7],
                                         prefilter={"method": "median", "size": 5})
    assert np.allclose(plain._features(img), img)
    assert not np.allclose(smooth._features(img), img)
