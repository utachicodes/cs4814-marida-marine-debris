import numpy as np

from marida import spectral


def test_index_shapes_and_neutral_values():
    img = np.full((11, 8, 8), 0.1, dtype=np.float32)
    out = spectral.compute_indices(img)
    assert out.shape == (8, 8, 8)
    assert spectral.INDEX_NAMES == ["NDVI", "FAI", "FDI", "SI", "NDWI", "NRD", "NDMI", "BSI"]
    np.testing.assert_allclose(out[[0, 1, 2, 4, 5, 6, 7]], 0.0, atol=1e-6)
    np.testing.assert_allclose(out[3], 0.9, atol=1e-6)


def test_fai_detects_bright_nir_target():
    img = np.full((11, 4, 4), 0.1, dtype=np.float32)
    img[7] = 0.4  # nm842 (B08)
    out = spectral.compute_indices(img)
    assert out[1].mean() > 0.2
    assert out[2].mean() > 0.2
    assert out[0].mean() > 0


def test_pca_fit_transform():
    rng = np.random.default_rng(0)
    imgs = [rng.random((11, 16, 16)).astype(np.float32) for _ in range(4)]
    pca = spectral.PCAFeatures(n_components=3, max_samples=500).fit(imgs)
    maps = pca.transform(imgs[0])
    assert maps.shape == (3, 16, 16)
    assert 0 < pca.explained_variance_ratio_.sum() <= 1.0
    assert np.all(np.isfinite(maps))


def test_spectral_angle_and_reference_spectra():
    img = np.zeros((11, 4, 4), dtype=np.float32)
    img[:, 1, 1] = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.4, 0.08, 0.1, 0.09]
    img[:, 2, 2] = 0.2
    ref = np.asarray([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.4, 0.08, 0.1, 0.09])
    angles = spectral.spectral_angle(img, ref)
    assert angles.shape == (1, 4, 4)
    np.testing.assert_allclose(angles[0, 1, 1], 0.0, atol=1e-5)
    assert 0 <= angles.min() and angles.max() <= np.pi + 1e-5

    mask = np.zeros((4, 4), dtype=np.int64)
    mask[1, 1] = 1
    mask[2, 2] = 7
    refs = spectral.class_reference_spectra([img], [mask], [1, 7])
    assert refs.shape == (2, 11)
    np.testing.assert_allclose(refs[0], ref, atol=1e-6)
