"""Screen a scan-seeded rainfall scenario against connected terrain."""
from concurrent.futures import ThreadPoolExecutor
import heapq
import logging
import math

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds, transform_geom
from shapely.geometry import box

from sar_water_mask import (
    JRC_PERMANENT_OCCURRENCE,
    WORLD_COVER_LAND_CLASSES,
    fetch_jrc_occurrence,
    fetch_worldcover,
)
from skagit_stage import connected_stage, gauge_cell, terrain_navd88

logger = logging.getLogger(__name__)
CELL_M = 30
CELL_KM2 = CELL_M ** 2 / 1_000_000
DEM_NODATA = -9999
MAX_CELLS = 3_000_000
INITIAL_STORAGE_M = 0.08
MIN_STORAGE_M = 0.025
STEP_LOSS_M = CELL_M * 0.0005


class TerrainUnavailable(ValueError):
    pass


def _read_dem(bbox, crs, transform, shape):
    west, south, east, north = bbox
    dem = np.full(shape, np.nan, dtype=np.float32)
    with rasterio.Env(GDAL_HTTP_TIMEOUT="8", GDAL_HTTP_MAX_RETRY="0"):
        for lat in range(math.floor(south), math.ceil(north)):
            for lon in range(math.floor(west), math.ceil(east)):
                ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
                tile = f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"
                url = f"https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif"
                try:
                    with rasterio.open(url) as source, WarpedVRT(
                        source, crs=crs, transform=transform, width=shape[1], height=shape[0],
                        dtype="float32", nodata=DEM_NODATA, resampling=Resampling.bilinear,
                    ) as aligned:
                        values = aligned.read(1)
                        np.copyto(dem, values, where=np.isfinite(values) & (values != DEM_NODATA))
                except (OSError, rasterio.errors.RasterioError) as exc:
                    logger.warning("Terrain scenario tile unavailable (%s): %s", tile, type(exc).__name__)
    return dem


def _load_grid(bbox, crs, transform, shape):
    # Require mapped land across the 30 m cell, including at the shoreline.
    fine_transform = transform @ transform.scale(1 / 3, 1 / 3)
    height, width = shape
    with ThreadPoolExecutor(max_workers=3) as pool:
        dem = pool.submit(_read_dem, bbox, crs, transform, shape)
        cover = pool.submit(fetch_worldcover, bbox, crs, fine_transform, (height * 3, width * 3))
        jrc = pool.submit(fetch_jrc_occurrence, bbox, crs, transform, shape)
        land = np.isin(cover.result(), WORLD_COVER_LAND_CLASSES).reshape(height, 3, width, 3).all(axis=(1, 3))
        occurrence = jrc.result()
        elevation = dem.result()
    if not land.any():
        raise TerrainUnavailable("No mapped land is available in the scan area to screen flood spread.")
    if occurrence is not None:
        land &= ~(occurrence >= JRC_PERMANENT_OCCURRENCE)
    if not (land & np.isfinite(elevation)).any():
        raise TerrainUnavailable("Copernicus elevation coverage is unavailable over the mapped land in this scan.")
    return elevation, land, occurrence is not None


def _drainage_half_life(elevation, allowed, soil):
    # Steeper local outlets drain faster. A masked cell cannot act as an outlet.
    outlet = elevation.copy()
    for target, neighbor in (
        (np.s_[1:, :], np.s_[:-1, :]), (np.s_[:-1, :], np.s_[1:, :]),
        (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:]),
    ):
        np.minimum(outlet[target], elevation[neighbor], out=outlet[target], where=allowed[neighbor])
    with np.errstate(invalid="ignore"):
        slope = np.clip((elevation - outlet) / CELL_M, 0, 0.08)
    wetness = min(1.0, soil / 0.45)
    return (18 + 24 * wetness) / (1 + 15 * slope)


def _connected_rain_extent(elevation, allowed, head, seed_rows, seed_cols):
    # Propagate remaining rainfall storage across shared edges. Terrain rises and
    # distance consume the budget. A downhill step cannot create more storage.
    best = np.zeros(elevation.shape, dtype=np.float64)
    best[seed_rows, seed_cols] = head
    queue = [(-float(value), int(row), int(col)) for value, row, col in zip(head, seed_rows, seed_cols)
             if value >= MIN_STORAGE_M + STEP_LOSS_M]
    heapq.heapify(queue)
    height, width = elevation.shape
    while queue:
        negative, row, col = heapq.heappop(queue)
        remaining = -negative
        if remaining < best[row, col]:
            continue
        for y, x in ((row-1, col), (row+1, col), (row, col-1), (row, col+1)):
            if not (0 <= y < height and 0 <= x < width and allowed[y, x]):
                continue
            rise = max(0.0, float(elevation[y, x] - elevation[row, col]))
            candidate = remaining - rise - STEP_LOSS_M
            if candidate >= MIN_STORAGE_M and candidate > best[y, x]:
                best[y, x] = candidate
                heapq.heappush(queue, (-candidate, y, x))
    return best >= MIN_STORAGE_M


def screened_masks(elevation, allowed, seed, rainfall, soil, horizons):
    """Yield footprint, expansion and recession masks at selected future hours."""
    rows, cols = np.nonzero(seed)
    half_life = _drainage_half_life(elevation, allowed, soil)[rows, cols]
    retention = 0.15 + 0.50 * min(1.0, soil / 0.45)
    decay = np.exp2(-1 / half_life)
    scan_storage = np.full(len(rows), INITIAL_STORAGE_M)
    rain_storage = np.zeros(len(rows))
    selected = set(horizons)
    for hour, rain_mm in enumerate(rainfall, 1):
        scan_storage *= decay
        rain_storage = rain_storage * decay + retention * rain_mm / 1000
        if hour not in selected:
            continue
        remaining_seed = np.zeros(seed.shape, dtype=bool)
        remaining_seed[rows, cols] = scan_storage + rain_storage >= MIN_STORAGE_M
        reached = _connected_rain_extent(elevation, allowed, rain_storage, rows, cols)
        extent = remaining_seed | reached
        yield hour, extent, extent & ~seed, seed & ~extent


def build_scenario(geometries, bbox, rainfall, soil, horizons, *, river_stage=None, alternate_rainfall=None):
    west, south, east, north = bbox
    lat, lon = (south + north) / 2, (west + east) / 2
    # Use a local equal-area projection so cells have comparable square-metre areas.
    if east - west > 2 or north - south > 2:
        raise TerrainUnavailable("This scan is too large for a 30 m spread scenario. Use a smaller local scan.")
    crs = rasterio.crs.CRS.from_proj4(f"+proj=laea +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs")
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bbox)
    shape = (math.ceil((top - bottom) / CELL_M), math.ceil((right - left) / CELL_M))
    if math.prod(shape) > MAX_CELLS:
        raise TerrainUnavailable("This scan is too large for a 30 m spread scenario. Use a smaller local scan.")
    transform = from_origin(left, top, CELL_M, CELL_M)
    projected = geometries.to_crs(crs)
    source = rasterize(projected, out_shape=shape, transform=transform).astype(bool)
    domain_outline = transform_geom("EPSG:4326", crs, box(*bbox).__geo_interface__)
    domain = rasterize([domain_outline], out_shape=shape, transform=transform).astype(bool)
    elevation, land, jrc_used = _load_grid(bbox, crs, transform, shape)
    allowed = land & domain & np.isfinite(elevation)
    seed = allowed & source
    if not seed.any():
        raise TerrainUnavailable("No scan detections overlap mapped land with valid elevation at 30 m resolution.")
    river_grid = None
    if river_stage is not None:
        cells = terrain_navd88(bbox, crs, transform, shape)
        channel = gauge_cell(crs, transform, cells, land, domain)
        river_grid = cells, channel

    def geometry(mask):
        polygons = [polygon["coordinates"] for polygon, _ in shapes(
            mask.astype(np.uint8), mask=mask, transform=transform
        )]
        if not polygons:
            return None
        result = transform_geom(crs, "EPSG:4326", {"type": "MultiPolygon", "coordinates": polygons})
        return {"type": result["type"], "coordinates": result["coordinates"]}

    def area(mask):
        return round(np.count_nonzero(mask) * CELL_KM2, 3)

    # Flag a projected footprint alongside the model domain edge.
    interior = np.zeros(shape, dtype=bool)
    interior[1:-1, 1:-1] = (domain[1:-1, 1:-1] & domain[:-2, 1:-1] & domain[2:, 1:-1]
                             & domain[1:-1, :-2] & domain[1:-1, 2:])
    def footprint(extent, expansion, recession):
        return {
            "extent_geometry": geometry(extent),
            "expansion_geometry": geometry(expansion),
            "recession_geometry": geometry(recession),
            "projected_area_km2": area(extent),
            "expansion_area_km2": area(expansion),
            "recession_area_km2": area(recession),
            "clipped_to_analysis_area": bool(np.any(extent & ~interior)),
        }

    forecasts = {}
    primary = screened_masks(elevation, allowed, seed, rainfall, soil, horizons)
    alternate = iter(()) if alternate_rainfall is None else screened_masks(
        elevation, allowed, seed, alternate_rainfall, soil, horizons,
    )
    for hour, extent, expansion, recession in primary:
        result = footprint(extent, expansion, recession)
        other = next(alternate, None)
        if river_grid is not None and hour in river_stage["forecast_stage_ft"]:
            cells, channel = river_grid
            stage = river_stage["forecast_stage_ft"][hour]
            baseline_river = connected_stage(cells, allowed, domain, channel, river_stage["observed_stage_ft"])
            stage_extent = connected_stage(cells, allowed, domain, channel, stage)
            # Add newly connected land from river rise. Retain radar/rain evidence independently.
            added = stage_extent & ~baseline_river
            combined = extent | added
            result["river_sensitivity"] = {
                **footprint(combined, combined & ~seed, seed & ~combined),
                "river_added_km2": area(added & ~extent),
                "river_stage_ft": stage,
            }
        if other is not None:
            _, other_extent, other_expansion, other_recession = other
            shared = extent & other_extent
            primary_only = extent & ~other_extent
            alternate_only = other_extent & ~extent
            shared_recession = recession & other_recession
            result["alternate"] = footprint(other_extent, other_expansion, other_recession)
            result["agreement"] = {
                "shared_geometry": geometry(shared),
                "primary_only_geometry": geometry(primary_only),
                "alternate_only_geometry": geometry(alternate_only),
                "shared_recession_geometry": geometry(shared_recession),
                "shared_area_km2": area(shared),
                "disagreement_area_km2": area(primary_only | alternate_only),
                "shared_recession_km2": area(shared_recession),
            }
        forecasts[hour] = result
    return forecasts, {
        "base_area_km2": area(seed),
        "excluded_scan_grid_km2": area(source & domain & ~allowed),
        "grid_resolution_m": CELL_M,
        "jrc_water_occurrence_used": jrc_used,
        "terrain_source": "Copernicus DEM GLO-30 digital surface model",
        "land_cover_source": "ESA WorldCover 2021" + (" and JRC Global Surface Water" if jrc_used else ""),
    }
