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
