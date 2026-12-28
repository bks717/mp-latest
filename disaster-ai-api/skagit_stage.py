"""Stage inputs and a local terrain-connectivity experiment for Mount Vernon."""
from collections import deque
from datetime import datetime, timedelta
import math

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import rowcol
from rasterio.warp import reproject, transform
import requests

STATION = "12200500"
NOAA_GAUGE = "MVEW1"
LAT, LON = 48.445, -122.334
# Station datum conversion published by USGS for 12200500.
NAVD88_OFFSET_FT = 3.80
METRES_PER_FOOT = .3048
NOAA_API = f"https://api.water.noaa.gov/nwps/v1/gauges/{NOAA_GAUGE}/stageflow"
USGS_API = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/latest-continuous/items"
TERRAIN_API = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"


def covers_gauge(bbox):
    west, south, east, north = bbox
    return west < LON < east and south < LAT < north and east - west <= .15 and north - south <= .11


def _time(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Gauge timestamp lacks a timezone")
    return stamp


def _number(value):
    number = float(value)
    if isinstance(value, bool) or not math.isfinite(number) or number < -10 or number > 55:
        raise ValueError("Invalid Mount Vernon gauge stage")
    return number


def live_stage(bbox, reference, requested_at, horizons):
    if not covers_gauge(bbox):
        return {"status": "outside_coverage"}
    result = {"status": "unavailable", "station": STATION, "name": "Skagit River near Mount Vernon"}
    try:
        response = requests.get(USGS_API, params={"monitoring_location_id": f"USGS-{STATION}",
                                "parameter_code": "00065", "limit": 20, "f": "json"}, timeout=7)
        response.raise_for_status()
        readings = []
        for item in response.json()["features"]:
            p = item["properties"]
            if (p.get("monitoring_location_id") != f"USGS-{STATION}" or p.get("unit_of_measure") != "ft"
                    or p.get("parameter_code") != "00065" or p.get("qualifier")):
                continue
            time = _time(p["time"])
            if timedelta(0) <= requested_at - time <= timedelta(hours=3):
                readings.append((time, _number(p["value"]), p.get("approval_status")))
        if not readings:
            return result
        observed_at, stage, approval = max(readings, key=lambda row: row[0])
        result.update(status="observation_only", observed_stage_ft=stage, observed_at=observed_at.isoformat(), approval=approval)
        response = requests.get(NOAA_API, timeout=7)
        response.raise_for_status()
        forecast = response.json()["forecast"]
        issued = _time(forecast["issuedTime"])
        if forecast["primaryUnits"] != "ft" or not timedelta(0) <= requested_at - issued <= timedelta(hours=30):
            return result
        points = sorted((_time(row["validTime"]), _number(row["primary"])) for row in forecast["data"]
                        if _time(row["generatedTime"]) <= requested_at)
        stages = interpolate_stages(points, reference, horizons)
        if stages:
            result.update(status="available" if len(stages) == len(horizons) else "partial",
                          forecast_issued_at=issued.isoformat(), forecast_stage_ft=stages)
    except (requests.RequestException, ValueError, TypeError, KeyError):
        pass
    return result


def interpolate_stages(points, reference, horizons):
    stages = {}
    for hour in horizons:
        at = reference + timedelta(hours=hour)
        for (first, low), (second, high) in zip(points, points[1:]):
            if first <= at <= second and timedelta(0) < second - first <= timedelta(hours=6):
                stages[hour] = round(low + (high - low) * ((at - first) / (second - first)), 2)
                break
    return stages


def terrain_navd88(bbox, crs, grid_transform, shape):
    height, width = shape
    response = requests.get(TERRAIN_API, params={
        "bbox": ",".join(map(str, bbox)), "bboxSR": 4326, "imageSR": 4326,
        "size": f"{width * 3},{height * 3}", "format": "tiff", "pixelType": "F32", "f": "image",
    }, timeout=25)
    response.raise_for_status()
    with MemoryFile(response.content) as memory, memory.open() as source:
        values = np.full(shape, np.nan, dtype=np.float32)
        reproject(rasterio.band(source, 1), values, dst_crs=crs, dst_transform=grid_transform,
                  dst_nodata=np.nan, resampling=Resampling.max)
    return values


def connected_stage(terrain, land, domain, channel, stage_ft):
    """Flood only cells connected to the gauge across shared, low-enough edges."""
    level = (stage_ft + NAVD88_OFFSET_FT) * METRES_PER_FOOT
    passable = domain & np.isfinite(terrain) & (terrain <= level)
    y, x = channel
    reached = np.zeros(terrain.shape, dtype=bool)
    if not passable[y, x]:
        return reached
    reached[y, x] = True
    pending = deque([(y, x)])
    height, width = terrain.shape
    while pending:
        row, col = pending.popleft()
        for ny, nx in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= ny < height and 0 <= nx < width and passable[ny, nx] and not reached[ny, nx]:
                reached[ny, nx] = True
                pending.append((ny, nx))
    return reached & land


def gauge_cell(crs, grid_transform, terrain, land, domain):
    x, y = transform("EPSG:4326", crs, [LON], [LAT])
    row, col = rowcol(grid_transform, x[0], y[0])
    # Prefer a nearby mapped water cell. Stay within 150 m of the documented site.
    ys, xs = np.nonzero(domain & ~land & np.isfinite(terrain))
    distances = (ys - row) ** 2 + (xs - col) ** 2
    if not len(distances) or distances.min() > 25:
        raise ValueError("No mapped channel cell within 150 m of the Skagit gauge")
    nearest = distances.argmin()
    return int(ys[nearest]), int(xs[nearest])
