"""Permanent-water reference layers aligned to the SAR raster grid."""
import logging
import math

import numpy as np
import planetary_computer as pc
import rasterio
from pystac_client import Client
from rasterio.vrt import WarpedVRT

logger = logging.getLogger(__name__)

WORLD_COVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
WORLD_COVER_LAND_CLASSES = (10, 20, 30, 40, 50, 60, 70, 90, 95, 100)
PERMANENT_WATER_CLASS = 80
JRC_PERMANENT_OCCURRENCE = 0.90


def _read_on_grid(url, crs, transform, shape, nodata):
    height, width = shape
    with rasterio.Env(GDAL_HTTP_TIMEOUT="8", GDAL_HTTP_MAX_RETRY="0"):
        with rasterio.open(url) as source, WarpedVRT(
            source, crs=crs, transform=transform, width=width, height=height, nodata=nodata
        ) as aligned:
            return aligned.read(1)


def _worldcover_urls(bbox):
    west, south, east, north = bbox
    for lat in range(3 * math.floor(south / 3), 3 * math.ceil(north / 3), 3):
        for lon in range(3 * math.floor(west / 3), 3 * math.ceil(east / 3), 3):
            tile = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
            yield f"{WORLD_COVER}/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"


def fetch_worldcover(bbox, crs, transform, shape):
    """Read categorical land cover with nearest-neighbor resampling. Zero stays unknown."""
    classes = np.zeros(shape, dtype=np.uint8)
    for url in _worldcover_urls(bbox):
        try:
            tile = _read_on_grid(url, crs, transform, shape, nodata=0)
            np.copyto(classes, tile, where=tile != 0)
        except (OSError, rasterio.errors.RasterioError) as exc:
            logger.warning("WorldCover tile unavailable (%s): %s", url.rsplit("/", 1)[-1], type(exc).__name__)
    return classes


def fetch_jrc_occurrence(bbox, crs, transform, shape):
    """Read all intersecting JRC tiles; nodata is never interpreted as water occurrence."""
    try:
        catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", timeout=8)
        items = list(catalog.search(collections=["jrc-gsw"], bbox=bbox).items())
    except Exception as exc:
        logger.warning("JRC water catalog unavailable: %s", type(exc).__name__)
        return None

    occurrence = np.full(shape, np.nan, dtype=np.float32)
    for item in items:
        asset = item.assets.get("occurrence")
        if asset is None:
            continue
        try:
            tile = _read_on_grid(pc.sign(asset.href), crs, transform, shape, nodata=255)
            known = (tile >= 0) & (tile <= 100)
            occurrence[known] = tile[known] / 100.0
        except Exception as exc:
            logger.warning("JRC water occurrence tile unavailable: %s", type(exc).__name__)
    return occurrence if np.isfinite(occurrence).any() else None


def filter_flood_pixels(prediction, radar_valid, land_cover, occurrence):
    """Keep detections on mapped land and remove permanent water before polygonization."""
    mapped_land = np.isin(land_cover, WORLD_COVER_LAND_CLASSES)
    permanent_water = land_cover == PERMANENT_WATER_CLASS
    baseline_available = bool(np.any(radar_valid & (mapped_land | permanent_water)))
    if occurrence is not None:
        permanent_water |= occurrence >= JRC_PERMANENT_OCCURRENCE

    detected = prediction.astype(bool) & radar_valid
    unknown = ~(mapped_land | permanent_water)
    flood_mask = detected & mapped_land & ~permanent_water
    return flood_mask.astype("uint8"), {
        "baseline_available": baseline_available,
        "permanent_water_pixels_excluded": int(np.count_nonzero(detected & permanent_water)),
        "unclassified_pixels_excluded": int(np.count_nonzero(detected & unknown)),
        "jrc_occurrence_available": occurrence is not None,
    }
