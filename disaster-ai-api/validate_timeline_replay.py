"""Replay the terrain scenario and compare with independently acquired radar and gauge data."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import planetary_computer as pc
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
import requests
from shapely.geometry import shape

from terrain_spread import CELL_KM2, CELL_M, build_scenario, _load_grid
from skagit_stage import covers_gauge, STATION

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items"
USGS = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items"


def get_json(url, **params):
    response = requests.get(url, params=params, timeout=35)
    response.raise_for_status()
    return response.json()


def scene(identifier):
    item = get_json(f"{STAC}/{identifier}")
    props = item["properties"]
    return {
        "status": "AVAILABLE", "scene_id": identifier,
        "acquisition_time": props["datetime"], "relative_orbit": props.get("sat:relative_orbit"),
        "orbit_state": props.get("sat:orbit_state"),
        **{f"{band}_href": pc.sign(item["assets"][band]["href"]) for band in ("vv", "vh")},
    }


def archived_weather(lat, lng, origin, horizon):
    # Global guidance normally arrives several hours after initialization.
    # Use the latest six-hour cycle at least eight hours before the first capture.
    ready = origin - timedelta(hours=8)
    run = ready.replace(hour=(ready.hour // 6) * 6, minute=0)
    raw = get_json(
        "https://single-runs-api.open-meteo.com/v1/forecast", latitude=lat, longitude=lng,
        models="ecmwf_ifs", run=run.strftime("%Y-%m-%dT%H:%M"),
        hourly="precipitation,soil_moisture_0_to_1cm", timezone="GMT",
    )
    if raw.get("utc_offset_seconds") != 0 or raw.get("hourly_units", {}).get("precipitation") != "mm":
        raise ValueError("Archived weather timestamps or precipitation units are invalid.")
    hourly = raw["hourly"]
    stamps = hourly["time"]
    if len(stamps) != len(set(stamps)):
        raise ValueError("Duplicate hours in archived forecast.")
    lookup = {time: index for index, time in enumerate(stamps)}
    indices = [lookup[(origin + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M")] for i in range(horizon + 1)]
    soil = hourly["soil_moisture_0_to_1cm"][indices[0]]
    rain = [hourly["precipitation"][i] for i in indices[1:]]
    if soil is None or not 0 <= soil <= 1 or any(value is None or not math.isfinite(value) or value < 0 for value in rain):
        raise ValueError("Archived weather lacks valid soil moisture or a complete precipitation window.")
    return rain, soil, run.isoformat()


def gauge_stage(station, first, later):
    margin = timedelta(hours=1)
    params = {
        "monitoring_location_id": f"USGS-{station}", "parameter_code": "00065", "limit": 5000,
        "datetime": f"{(first-margin).isoformat()}/{(later+margin).isoformat()}", "f": "json",
    }
    data, samples = get_json(USGS, **params), []
    for feature in data["features"]:
        p = feature["properties"]
        if p.get("unit_of_measure") != "ft" or p.get("value") is None:
            continue
        value = float(p["value"])
        if math.isfinite(value):
            samples.append((datetime.fromisoformat(p["time"]), value, p.get("approval_status")))
    if any(link.get("rel") == "next" for link in data["links"]):
        raise ValueError("Gauge response was truncated.")
    if not samples:
        raise ValueError("No measured USGS stage samples in the replay window.")

    def reading(sample):
        at, value, approval = sample
        return {"time": at.isoformat(), "stage_ft": value, "approval": approval}

    observations = {}
    for key, capture in (("first", first), ("later", later)):
        sample = min(samples, key=lambda row: abs(row[0] - capture))
        observations[key] = reading(sample) if abs(sample[0] - capture) <= margin else None
    interval = [row for row in samples if first <= row[0] <= later]
    return {"station": station, **observations, "peak_between": reading(max(interval, key=lambda row: row[1])) if interval else None,
            "sample_count_between": len(interval)}


def compare_maps(bbox, earlier, later, forecast, recordings):
    west, south, east, north = bbox
    lat, lng = (south + north) / 2, (west + east) / 2
    crs = rasterio.crs.CRS.from_proj4(f"+proj=laea +lat_0={lat} +lon_0={lng} +datum=WGS84 +units=m +no_defs")
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bbox)
    height, width = math.ceil((top - bottom) / CELL_M), math.ceil((right - left) / CELL_M)
    transform = from_origin(left, top, CELL_M, CELL_M)
    grid = height, width
    elevation, land, _ = _load_grid(bbox, crs, transform, grid)
    common = land & np.isfinite(elevation)
    possible_cells = common.sum()
    if not possible_cells:
        raise ValueError("There is no mapped land with adequate terrain coverage.")
    for entry in recordings:
        for band in ("vv", "vh"):
            with rasterio.Env(GDAL_HTTP_TIMEOUT="12", GDAL_HTTP_MAX_RETRY="1"):
                with rasterio.open(entry[f"{band}_href"]) as asset, WarpedVRT(
                    asset, crs=crs, transform=transform, height=height, width=width, nodata=0,
                ) as aligned:
                    data = aligned.read(1)
                    common &= np.isfinite(data) & (data > 0)
    fraction = float(common.sum() / possible_cells)
    if fraction < .95:
        raise ValueError(f"Only {fraction:.1%} of eligible land has radar coverage in both scenes.")

    def mask(geoms):
        if not geoms:
            return np.zeros(grid, dtype=bool)
        projected = gpd.GeoSeries(geoms, crs="EPSG:4326").to_crs(crs)
        return rasterize(projected, out_shape=grid, transform=transform).astype(bool) & common

    predecessor = mask([shape(feature["geometry"]) for feature in earlier])
    reference = mask([shape(feature["geometry"]) for feature in later])
    prediction = mask([shape(forecast)] if forecast else [])

    def iou(x, y):
        union = (x | y).sum()
        return round(float((x & y).sum() / union), 4) if union else None

    def area(x):
        return round(float(x.sum() * CELL_KM2), 3)

    return {
        "common_radar_coverage_fraction": round(fraction, 4),
        "baseline_km2": area(predecessor), "predicted_km2": area(prediction), "later_sar_km2": area(reference),
        "predicted_expansion_km2": area(prediction & ~predecessor),
        "later_sar_expansion_km2": area(reference & ~predecessor),
        "predicted_recession_km2": area(predecessor & ~prediction),
        "later_sar_recession_km2": area(predecessor & ~reference),
        "forecast_iou": iou(prediction, reference), "persistence_iou": iou(predecessor, reference),
        "expansion_iou": iou(prediction & ~predecessor, reference & ~predecessor),
        "recession_iou": iou(predecessor & ~prediction, predecessor & ~reference),
    }


def replay(case):
    from main import get_geodesic_stage_info, run_live_sentinel1_inference

    earlier, later = [scene(key) for key in case["scenes"]]
    first_at, later_at = (datetime.fromisoformat(entry["acquisition_time"]).astimezone(timezone.utc)
                          for entry in (earlier, later))
    origin = first_at.replace(minute=0, second=0, microsecond=0)
    hour = round((later_at - origin).total_seconds() / 3600)
    if not 1 <= hour <= 72:
        raise ValueError("The later SAR capture falls outside the 72-hour verification window.")
    lat, lng = case["lat"], case["lng"]
    bbox = get_geodesic_stage_info(lat, lng, case.get("extent_km", 5))["bbox"]
    rain, soil, run = archived_weather((bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2, origin, hour)
    gauge = gauge_stage(case["station"], first_at, later_at)
    scans = [run_live_sentinel1_inference(bbox, entry) for entry in (earlier, later)]
    if any(scan["status"] != "AVAILABLE" for scan in scans) or not scans[0]["features"]:
        raise ValueError("A radar scan was unavailable or the earlier scan contained no seed detections.")
    features = gpd.GeoDataFrame.from_features(scans[0]["features"], crs="EPSG:4326")
    river_stage = None
    if case["station"] == STATION and covers_gauge(bbox) and gauge["first"] and gauge["later"]:
        river_stage = {"observed_stage_ft": gauge["first"]["stage_ft"],
                       "forecast_stage_ft": {hour: gauge["later"]["stage_ft"]}}
    river_error = None
    try:
        forecasts, _ = build_scenario(features.geometry, bbox, rain, soil, [hour], river_stage=river_stage)
    except (ValueError, requests.RequestException, rasterio.errors.RasterioError) as error:
        if river_stage is None:
            raise
        river_error = str(error).split("?")[0]
        forecasts, _ = build_scenario(features.geometry, bbox, rain, soil, [hour])
    scores = compare_maps(bbox, *(scan["features"] for scan in scans),
                          forecasts[hour]["extent_geometry"], (earlier, later))
    result = {
        "name": case["name"], "status": "scored", "bbox": bbox, "forecast_horizon_hours": hour,
        "hours_between_captures": round((later_at - first_at).total_seconds() / 3600, 3),
        "first_capture": first_at.isoformat(), "later_capture": later_at.isoformat(),
        "orbits": [entry["relative_orbit"] for entry in (earlier, later)],
        "same_viewing_geometry": (earlier["relative_orbit"], earlier["orbit_state"]) == (later["relative_orbit"], later["orbit_state"]),
        "archived_weather_model": "ECMWF IFS (ecmwf_ifs)", "model_run_initialized_at": run,
        "assumed_start": origin.isoformat(), "rain_mm": round(sum(rain), 2), "soil_m3m3": soil,
        "gauge": gauge, **scores,
    }
    if river_error:
        result["observed_stage_sensitivity_error"] = river_error
    elif river_stage:
        sensitivity = forecasts[hour]["river_sensitivity"]
        result["observed_stage_sensitivity"] = compare_maps(
            bbox, *(scan["features"] for scan in scans), sensitivity["extent_geometry"], (earlier, later),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="JSON list of named replay cases and Sentinel‑1 scene IDs")
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    results = []
    for case in json.loads(args.cases.read_text(encoding="utf-8-sig")):
        try:
            result = replay(case)
        except (ValueError, KeyError, OSError, RuntimeError, requests.RequestException, rasterio.errors.RasterioError) as error:
            result = {"name": case["name"], "status": "unscored", "error": str(error).split("?")[0]}
        results.append({**result, "configured_case": case})
        args.results.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
