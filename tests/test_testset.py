import json

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform as reproject

from marida import assets, io, testset


def test_label_from_geojson_reprojects_wgs84(tmp_path):
    root = tmp_path / "data"
    group = root / "patches" / "group"
    group.mkdir(parents=True)
    stem = "S2_01-01-24_30PQR_01"
    transform = from_origin(500000, 5100000, 10, 10)
    profile = dict(driver="GTiff", height=32, width=32, count=1,
                   dtype="uint8", crs="EPSG:32630", transform=transform)
    with rasterio.open(group / f"{stem}.tif", "w", **profile) as dst:
        dst.write(np.ones((32, 32), dtype=np.uint8), 1)

    easting, northing = 500050.0, 5099950.0
    lon, lat = [float(v[0]) for v in reproject("EPSG:32630", "EPSG:4326",
                                               [easting], [northing])]
    geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"patch": stem, "class": "Marine Debris", "confidence": "High"},
            "geometry": {"type": "Polygon", "coordinates": [[
                [lon - 0.001, lat - 0.001], [lon + 0.001, lat - 0.001],
                [lon + 0.001, lat + 0.001], [lon - 0.001, lat + 0.001],
                [lon - 0.001, lat - 0.001],
            ]]},
        }],
    }
    geo_path = tmp_path / "labels.geojson"
    geo_path.write_text(json.dumps(geojson))

    out = testset.label_from_geojson(geo_path, root)
    assert out["labelled_patches"] == [stem]
    with rasterio.open(group / f"{stem}_cl.tif") as src:
        labels = src.read(1)
    with rasterio.open(group / f"{stem}_conf.tif") as src:
        conf = src.read(1)
    assert int((labels == assets.CLASS_TO_ID["Marine Debris"]).sum()) > 0
    assert int((conf == 1).sum()) == int((labels > 0).sum())



def test_offset_decided_from_pixels_not_metadata():
    from marida import testset

    # Harmonised COG (what Earth Search serves): open ocean B08 ~ 50 DN.
    water = np.full((8, 8), 50, dtype=np.uint16)
    land = np.full((8, 8), 2300, dtype=np.uint16)
    harmonised = [np.concatenate([water, land])] * 11
    assert not testset.data_has_offset(harmonised)
    # Raw ESA product with BOA_ADD_OFFSET: the same scene reads +1000.
    assert testset.data_has_offset([b + 1000 for b in harmonised])
    # Nodata (0) is ignored when deciding.
    assert testset.data_has_offset([np.where(b > 0, b + 1000, 0) for b in harmonised])

    # Conversion: harmonised water stays positive instead of clipping to 0.
    refl = testset._to_reflectance(water, 1e-4, 0.0)
    np.testing.assert_allclose(refl, 0.005, atol=1e-6)
    np.testing.assert_allclose(testset._to_reflectance(water + 1000, 1e-4, -0.1), 0.005, atol=1e-6)
    assert testset._to_reflectance(np.zeros((2, 2), np.uint16), 1e-4, -0.1).max() == 0


def test_empty_fraction_counts_only_all_band_nodata():
    a = np.ones((11, 10, 10), dtype=np.float32)
    assert testset.empty_fraction(a) == 0.0
    a[:, :, :3] = 0.0                      # a strip outside the footprint
    assert testset.empty_fraction(a) == 0.3
    b = np.ones((11, 10, 10), dtype=np.float32)
    b[0] = 0.0                             # one dark band is not nodata
    assert testset.empty_fraction(b) == 0.0


def test_pick_coastal_window_moves_off_land():
    # 100x100 grid: land (bright NIR) on the left 60 columns, sea on the right.
    nir = np.full((100, 100), 2500, dtype=np.uint16)
    nir[:, 60:] = 60
    r, c, wfrac = testset.pick_coastal_window(nir, window=32, water_dn=300)
    assert 0.4 <= wfrac <= 0.9          # mostly sea, with a strip of coast
    assert c > 50                       # moved from the land-locked centre
    # Nodata everywhere: nothing to pick.
    assert testset.pick_coastal_window(np.zeros((50, 50), np.uint16), 32, 300) is None
    # All land: falls back to the least-bad valid window instead of failing.
    assert testset.pick_coastal_window(np.full((50, 50), 2500, np.uint16), 32, 300) is not None
