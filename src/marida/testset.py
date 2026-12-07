"""Build a geographically independent test set on the West African coast.

MARIDA's patches cover other regions, so this module creates new Sentinel-2
patches from a STAC catalogue, writes them in MARIDA's 11-band GeoTIFF format
with empty annotation masks, and provides a GeoJSON rasterisation helper for
the manual labelling step. The resulting ``splits/test_wafrica.txt`` keeps
these scenes out of training and gives an honest domain-shift evaluation.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import assets, io
from .utils import get_logger, load_config, write_json

log = get_logger("marida.testset")

# Coastal sites chosen to cover different water types and debris sources.
WEST_AFRICA_SITES: List[Dict] = [
    {"name": "Dakar, Senegal", "lon": -17.45, "lat": 14.72},
    {"name": "Saloum Delta, Senegal", "lon": -16.75, "lat": 13.68},
    {"name": "Gambia estuary", "lon": -16.58, "lat": 13.42},
    {"name": "Abidjan, Cote d'Ivoire", "lon": -4.02, "lat": 5.26},
    {"name": "Accra, Ghana", "lon": -0.12, "lat": 5.54},
    {"name": "Lagos, Nigeria", "lon": 3.36, "lat": 6.40},
]

# MARIDA band order -> asset key in the STAC sentinel-2-l2a collection.
STAC_ASSETS: Dict[str, str] = {
    "nm440": "coastal", "nm490": "blue", "nm560": "green", "nm665": "red",
    "nm705": "rededge1", "nm740": "rededge2", "nm783": "rededge3",
    "nm842": "nir", "nm865": "nir08", "nm1600": "swir16", "nm2200": "swir22",
}


def query_scenes(site: Dict, stac_config: Dict, start: str, end: str,
                 max_cloud: float, limit: int) -> List:
    """Query the STAC API for low-cloud scenes covering one coastal site."""
    try:
        from pystac_client import Client
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("pip install pystac-client to download new test scenes") from exc

    client = Client.open(stac_config["url"])
    eps = stac_config.get("bbox_buffer_deg", 0.02)
    bbox = [site["lon"] - eps, site["lat"] - eps,
            site["lon"] + eps, site["lat"] + eps]
    search = client.search(
        collections=[stac_config.get("collection", "sentinel-2-l2a")],
        bbox=bbox, datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
        max_items=limit * 3,
    )
    items = list(search.items())
    items = sorted(items, key=lambda it: it.properties.get("eo:cloud_cover", 100))[:limit]
    return items


# GDAL settings for reading cloud-optimised GeoTIFFs over HTTP.
COG_ENV: Dict[str, str] = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "VSI_CACHE": "TRUE",
}


def asset_scale(asset) -> float:
    """Digital-number scale from ``raster:bands`` (default 1e-4)."""
    bands = asset.to_dict().get("raster:bands") or []
    return float(bands[0].get("scale", 1e-4)) if bands else 1e-4


def data_has_offset(raw_bands: Sequence[np.ndarray], threshold: int = 1000) -> bool:
    """Decide from the pixels whether DNs carry the +1000 L2A offset.

    Since processing baseline 04.00, ESA stores ``DN = 10000 * rho + 1000``,
    but Earth Search's COGs are already harmonised: open ocean reads ~50 in
    B08, not ~1050, even though ``raster:bands`` still advertises
    ``offset=-0.1``. Trusting that metadata would clip dark water to zero.
    Every coastal patch holds dark water or shadow, so if even the darkest
    1% of valid pixels across all bands sit at or above 1000, the offset is
    present; otherwise it is not.
    """
    valid = np.concatenate([b[b > 0].ravel() for b in raw_bands])
    return bool(valid.size) and float(np.percentile(valid, 1)) >= threshold


def _to_reflectance(array: np.ndarray, scale: float = 1e-4,
                    offset: float = 0.0) -> np.ndarray:
    """Convert Sentinel-2 digital numbers to [0, 1] reflectance; 0 stays nodata."""
    arr = array.astype(np.float32)
    nodata = ~np.isfinite(arr) | (arr == 0)
    arr = arr * scale + offset
    arr[nodata] = 0.0
    return np.clip(arr, 0.0, 1.0)


def empty_fraction(bands: Sequence[np.ndarray]) -> float:
    """Share of pixels that are nodata (zero) in every band.

    A patch centred near a tile edge can extend past the scene footprint;
    that area is nodata, which wastes labelling effort and feeds meaningless
    spectra into the indices.
    """
    stack = np.stack(list(bands))
    return float((stack == 0).all(axis=0).mean())


def pick_coastal_window(water: np.ndarray, valid: np.ndarray, window: int,
                        target: tuple = (0.4, 0.9), step: int = 2) -> Optional[tuple]:
    """Choose the window to centre a patch on, from a coarse NIR grid.

    Site coordinates are city or estuary centres, so a patch centred on them
    can be all land. Among fully ``valid`` windows whose ``water``
    fraction lies in ``target`` (sea plus a
    stretch of coast), return the one nearest the grid centre as
    ``(row, col, water_fraction)`` of its centre; else the most coastal
    window available; ``None`` if nothing is valid.
    """
    nir_shape = water.shape
    valid = np.asarray(valid, dtype=np.float64)
    water = (np.asarray(water, dtype=bool) & (valid > 0)).astype(np.float64)

    def window_sums(a):
        ii = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return ii[window:, window:] - ii[:-window, window:] - ii[window:, :-window] + ii[:-window, :-window]

    area = float(window * window)
    vfrac = window_sums(valid)[::step, ::step] / area
    wfrac = window_sums(water)[::step, ::step] / area
    ok = vfrac > 0.98
    if not ok.any():
        return None
    rows, cols = np.indices(wfrac.shape)
    centre_r = rows * step + window / 2
    centre_c = cols * step + window / 2
    mid = nir_shape[0] / 2, nir_shape[1] / 2
    dist = np.hypot(centre_r - mid[0], centre_c - mid[1])
    good = ok & (wfrac >= target[0]) & (wfrac <= target[1])
    if good.any():
        score = np.where(good, dist, np.inf)
    else:  # no window in range: take the one closest to the middle of it
        score = np.where(ok, np.abs(wfrac - sum(target) / 2) * 1e6 + dist, np.inf)
    i, j = np.unravel_index(np.argmin(score), score.shape)
    return float(centre_r[i, j]), float(centre_c[i, j]), float(wfrac[i, j])


def coastal_centre(item, site: Dict, search_m: float = 8000.0, patch_m: float = 2560.0,
                   coarse: float = 80.0) -> Dict:
    """Move a site point to nearby coastal water using a coarse NIR overview."""
    import rasterio
    from rasterio.warp import transform as reproject_coords
    from rasterio.windows import from_bounds

    def overview(key, crs=None):
        with rasterio.open(item.assets[key].href) as src:
            x, y = reproject_coords("EPSG:4326", src.crs, [site["lon"]], [site["lat"]])
            x, y = float(x[0]), float(y[0])
            n = int(round(2 * search_m / coarse))
            win = from_bounds(x - search_m, y - search_m, x + search_m, y + search_m, src.transform)
            arr = src.read(1, window=win, out_shape=(n, n), boundless=True, fill_value=0)
            return arr.astype(np.float32), src.crs, x, y

    with rasterio.Env(**COG_ENV):
        nir, crs, x, y = overview("nir")
        green, _, _, _ = overview("green")
        # NDWI = (green - NIR) / (green + NIR) > 0 marks water. Unlike a fixed
        # NIR threshold it survives Harmattan dust haze, which lifts water's
        # NIR above 0.03 over the Gulf of Guinea in December-January.
        # (A common +1000 DN offset would bias it, so remove it if present.)
        off = 1000.0 if data_has_offset([nir, green]) else 0.0
        valid = (nir > 0) & (green > 0)
        g, r = green - off, nir - off
        ndwi = np.divide(g - r, g + r, out=np.full_like(g, -1.0), where=np.abs(g + r) > 1e-6)
        pick = pick_coastal_window(ndwi > 0.0, valid, int(round(patch_m / coarse)))
        if pick is None:
            return dict(site, water_fraction=None)
        r, c, wfrac = pick
        cx, cy = x - search_m + c * coarse, y + search_m - r * coarse
        lon, lat = reproject_coords(crs, "EPSG:4326", [cx], [cy])
    return dict(site, lon=float(lon[0]), lat=float(lat[0]), water_fraction=round(wfrac, 3),
                anchor_lon=site["lon"], anchor_lat=site["lat"])


def download_patch(item, site: Dict, out_dir: Path, size: int = 256,
                   resolution: float = 10.0, prefix: str = "",
                   max_empty: float = 0.02) -> Path:
    """Clip one STAC scene to a 256x256 patch centred on the site coordinate.

    All 11 MARIDA-equivalent bands are resampled to ``resolution`` metres
    and written with the same band order as the original archive. Raises if
    more than ``max_empty`` of the patch lies outside the scene footprint.
    """
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import Resampling, transform as reproject_coords

    missing = [b for b, key in STAC_ASSETS.items() if key not in item.assets]
    if missing:
        raise RuntimeError(f"Scene {item.id} is missing assets: {missing}")

    def read_band(band_name: str):
        key = STAC_ASSETS[band_name]
        with rasterio.open(item.assets[key].href) as src:
            x, y = reproject_coords("EPSG:4326", src.crs, [site["lon"]], [site["lat"]])
            cx, cy = float(x[0]), float(y[0])
            dst_transform = from_origin(cx - size * resolution / 2,
                                        cy + size * resolution / 2,
                                        resolution, resolution)
            with WarpedVRT(src, crs=src.crs, transform=dst_transform,
                           width=size, height=size, resampling=Resampling.bilinear,
                           nodata=0) as vrt:
                band = vrt.read(1)
            profile = {
                "driver": "GTiff", "height": size, "width": size,
                "count": 11, "dtype": "float32", "crs": src.crs,
                "transform": dst_transform, "nodata": 0.0, "compress": "deflate",
            }
        return band, profile

    # Remote COG reads are latency-bound: fetch the 11 bands concurrently and
    # stop GDAL listing the S3 "directory" or issuing one request per block.
    from concurrent.futures import ThreadPoolExecutor

    with rasterio.Env(**COG_ENV), ThreadPoolExecutor(max_workers=len(assets.BANDS)) as pool:
        results = list(pool.map(read_band, assets.BANDS))
    raw = [band for band, _ in results]
    profile = results[0][1]
    offset = -0.1 if data_has_offset(raw) else 0.0
    scale = asset_scale(item.assets[STAC_ASSETS[assets.BANDS[0]]])
    bands = [_to_reflectance(b, scale, offset) for b in raw]
    assert profile is not None
    empty = empty_fraction(bands)
    if empty > max_empty:
        raise RuntimeError(f"{empty:.0%} of the patch is outside the scene footprint")
    out_dir.mkdir(parents=True, exist_ok=True)
    date = item.datetime or datetime.now()
    tile = item.id.split("_")[1] if "_" in item.id else "WA000"
    tile = tile.lstrip("T")[:5]
    suffix = f"_{prefix}" if prefix else ""
    stem = f"S2_{date:%d-%m-%y}_{tile}{suffix}"
    image_path = out_dir / f"{stem}.tif"
    with rasterio.open(image_path, "w", **profile) as dst:
        for i, band in enumerate(bands, start=1):
            dst.write(band.astype(np.float32), i)

    zeros = np.zeros((size, size), dtype=np.uint8)
    mask_profile = profile.copy()
    mask_profile.update(dtype="uint8", count=1, nodata=0)
    for tag in ("_cl", "_conf"):
        with rasterio.open(out_dir / f"{stem}{tag}.tif", "w", **mask_profile) as dst:
            dst.write(zeros, 1)
    return image_path


def build(config: Dict, workdir: str | Path) -> Dict:
    """Download the West African patches and register them as a test split."""
    workdir = Path(workdir)
    data_dir = Path(config["data"]["root"])
    patch_dir = data_dir / "patches" / "west_africa"
    split_dir = data_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    stac = config.get("west_africa", {}).get("stac", {})
    tc = config["west_africa"]["time_range"]
    sites = config["west_africa"].get("sites", WEST_AFRICA_SITES)
    per_site = config["west_africa"].get("scenes_per_site", 2)
    size = config["west_africa"].get("patch_size", 256)
    min_water = config["west_africa"].get("min_water_fraction", 0.3)
    records: List[Dict] = []
    stems: List[str] = []

    for site in sites:
        log.info("Querying %s (%.2f, %.2f)", site["name"], site["lon"], site["lat"])
        # Over-fetch candidates: some scenes will be rejected (footprint gaps).
        items = query_scenes(site, stac, tc["start"], tc["end"],
                             stac.get("max_cloud_cover", 10), per_site * 4)
        if not items:
            log.warning("No scenes found for %s", site["name"])
        kept = 0
        for i, item in enumerate(items):
            if kept >= per_site:
                break
            try:
                centre = coastal_centre(item, site)
                wf = centre.get("water_fraction")
                if wf is None or wf < min_water:
                    raise RuntimeError(f"best window is {wf} water (< {min_water})")
                path = download_patch(item, centre, patch_dir, size=size, prefix=f"{i:02d}")
            except Exception as exc:  # keep going: one bad scene should not kill the build
                log.warning("Skipping %s: %s", item.id, exc)
                continue
            kept += 1
            stem = path.stem
            stems.append(stem)
            records.append({
                "stem": stem, "site": site["name"], "lon": centre["lon"], "lat": centre["lat"],
                "anchor_lon": site["lon"], "anchor_lat": site["lat"],
                "water_fraction": centre.get("water_fraction"),
                "scene": item.id, "datetime": str(item.datetime),
                "cloud_cover": item.properties.get("eo:cloud_cover"),
                "image": str(path), "labelled": False,
            })
            log.info("Downloaded %s", stem)

    existing = split_dir / "test_wafrica.txt"
    previous = existing.read_text().splitlines() if existing.exists() else []
    io.write_split_file(existing, list(dict.fromkeys(previous + stems)))
    manifest = workdir / "west_africa_manifest.json"
    write_json({"sites": sites, "patches": records}, manifest)
    log.info("Wrote %d patches to %s and %s", len(stems), existing, manifest)
    return {"patches": stems, "manifest": str(manifest)}


def label_from_geojson(geojson_path: str | Path, data_dir: str | Path,
                       output_dir: str | Path | None = None) -> Dict:
    """Rasterise polygon annotations into MARIDA ``_cl`` / ``_conf`` masks.

    Each GeoJSON feature needs ``properties.class`` (name or id 1-15) and
    optionally ``properties.confidence`` (1/2/3 or High/Moderate/Low).
    If a feature has ``properties.patch`` its target is explicit; otherwise
    the first patch whose footprint contains the polygon centroid is used.
    """
    import rasterio
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom

    geojson_path = Path(geojson_path)
    data_dir = Path(data_dir)
    patches = io.discover_patches(data_dir)
    by_stem = io.patch_by_stem(patches)
    geo = json.loads(geojson_path.read_text(encoding="utf-8"))
    features = geo.get("features", [])
    grouped: Dict[str, List[tuple]] = {}
    for feature in features:
        props = feature.get("properties", {}) or {}
        raw = props.get("class", props.get("class_id"))
        if isinstance(raw, str) and raw not in assets.CLASS_TO_ID:
            raise ValueError(f"Unknown class name: {raw}")
        cid = assets.CLASS_TO_ID[raw] if isinstance(raw, str) else int(raw)
        conf = props.get("confidence", 1)
        if isinstance(conf, str):
            conf = {v: k for k, v in assets.CONFIDENCE_NAMES.items()}[conf]
        geom = feature["geometry"]
        stem = props.get("patch")
        if stem is None:
            coords = np.asarray(geom["coordinates"][0], dtype=float)
            centroid = coords.mean(axis=0)
            stem = next((p.stem for p in patches
                         if _contains(p, centroid[0], centroid[1])), None)
        if stem is None or stem not in by_stem:
            log.warning("Could not match annotation to a patch; skipping")
            continue
        grouped.setdefault(stem, []).append((geom, cid, int(conf)))

    written = []
    for stem, shapes in grouped.items():
        patch = by_stem[stem]
        with rasterio.open(patch.image) as src:
            meta = src.profile.copy()
            transform, crs = src.transform, src.crs
        meta.update(dtype="uint8", count=1, nodata=0)
        out_dir = Path(output_dir) if output_dir else patch.image.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        # GeoJSON is WGS84; patch rasters are UTM. Reproject before rasterising.
        projected = [(transform_geom("EPSG:4326", crs, g), c, cf)
                     for g, c, cf in shapes]
        label = rasterize([(g, c) for g, c, _ in projected],
                          out_shape=(meta["height"], meta["width"]),
                          transform=transform, fill=0, dtype="uint8")
        conf_map = rasterize([(g, cf) for g, _, cf in projected],
                             out_shape=(meta["height"], meta["width"]),
                             transform=transform, fill=0, dtype="uint8")
        for name, arr in (("_cl", label), ("_conf", conf_map)):
            dest = out_dir / f"{stem}{name}.tif"
            with rasterio.open(dest, "w", **meta) as dst:
                dst.write(arr, 1)
        written.append(stem)
    log.info("Rasterised annotations for %d patches", len(written))
    return {"labelled_patches": written}


def pixel_polygons_to_geojson(annotations: Sequence[Dict], patches: Dict[str, "io.Patch"]) -> Dict:
    """Pixel-coordinate polygons -> WGS84 GeoJSON features for :func:`label_from_geojson`.

    ``annotations`` items: ``patch`` (stem), ``class``, optional ``confidence``
    and ``polygon`` as ``[[x, y], ...]`` in pixel coordinates (x right, y down).
    """
    import rasterio
    from rasterio.warp import transform as reproject_coords

    features = []
    for ann in annotations:
        stem = ann["patch"]
        if stem not in patches:
            raise KeyError(f"Unknown patch {stem!r}")
        with rasterio.open(patches[stem].image) as src:
            transform, crs = src.transform, src.crs
        ring = [list(transform * (float(x), float(y))) for x, y in ann["polygon"]]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        xs, ys = reproject_coords(crs, "EPSG:4326", [p[0] for p in ring], [p[1] for p in ring])
        features.append({
            "type": "Feature",
            "properties": {"patch": stem, "class": ann["class"],
                           "confidence": ann.get("confidence", 1),
                           "note": ann.get("note", "")},
            "geometry": {"type": "Polygon", "coordinates": [list(zip(xs, ys))]},
        })
    return {"type": "FeatureCollection", "features": features}


def _contains(patch: io.Patch, lon: float, lat: float) -> bool:
    import rasterio
    from rasterio.warp import transform

    with rasterio.open(patch.image) as src:
        x, y = transform("EPSG:4326", src.crs, [lon], [lat])
        px, py = float(x[0]), float(y[0])
        left, bottom, right, top = src.bounds
    return left <= px <= right and bottom <= py <= top


def run_from_config(config_path: str | Path, workdir: str | Path) -> Dict:
    return build(load_config(config_path), workdir)
