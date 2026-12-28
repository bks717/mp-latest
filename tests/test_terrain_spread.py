"""Check scan-anchored spread, dry recession, and conservative water screening."""
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import box, shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "disaster-ai-api"))
import terrain_spread as spread


def test_dry_forecast_recedes_and_steep_outlet_drains_first():
    elevation = np.array([[3., 0., 0., 0.]])
    land = np.ones_like(elevation, dtype=bool)
    seed = np.array([[True, False, False, True]])
    first, day_one, end = list(spread.screened_masks(elevation, land, seed, [0] * 72, 0.25, [1, 24, 72]))
    np.testing.assert_array_equal(first[1], seed)
    assert not day_one[1][0, 0]
    assert day_one[1][0, 3]
    assert not end[1].any()
    assert not any(frame[2].any() for frame in (first, day_one, end))
    np.testing.assert_array_equal(end[3], seed)


def test_heavy_rain_spreads_only_over_reachable_low_land():
    elevation = np.array([[0., 0., 0., 0., 0.], [0., 0., 0., 2., 0.], [0., 0., 0., 0., 0.]])
    land = np.array([[True, False, True, False, True], [True, True, False, True, True],
                     [False, False, True, False, True]])
    seed = np.zeros_like(land)
    seed[1, 0] = True
    wet, late = list(spread.screened_masks(elevation, land, seed, [120] + [0] * 71, 0.45, [1, 72]))
    np.testing.assert_array_equal(wet[2], [[True, False, False, False, False],
                                           [False, True, False, False, False],
                                           [False, False, False, False, False]])
    assert not wet[3].any()
    assert not late[2].any()

    # A directly adjacent high cell, even if mapped land, blocks this scenario.
    hill = np.array([[0., 2., 0.]])
    hill_seed = np.array([[True, False, False]])
    _, footprint, _, _ = next(spread.screened_masks(hill, np.ones_like(hill_seed), hill_seed, [120], .45, [1]))
    np.testing.assert_array_equal(footprint, hill_seed)


def test_terrain_inputs_mask_partial_shore_and_reference_water(monkeypatch):
    cover = np.full((3, 12), 40, dtype=np.uint8)
    cover[0, 0] = 80
    cover[0, 3] = 0
    monkeypatch.setattr(spread, "fetch_worldcover", lambda *args: cover)
    monkeypatch.setattr(spread, "fetch_jrc_occurrence", lambda *args: np.array([[0., 0., .95, np.nan]]))
    monkeypatch.setattr(spread, "_read_dem", lambda *args: np.array([[0., 1., 0., 0.]]))
    bbox, crs, transform = (0, 0, .01, .01), CRS.from_epsg(32631), from_origin(0, 0, 30, 30)
    _, land, jrc_used = spread._load_grid(bbox, crs, transform, (1, 4))
    np.testing.assert_array_equal(land, [[False, False, False, True]])
    assert jrc_used

    monkeypatch.setattr(spread, "_read_dem", lambda *args: np.full((1, 4), np.nan))
    with pytest.raises(spread.TerrainUnavailable, match="elevation coverage"):
        spread._load_grid(bbox, crs, transform, (1, 4))


def test_scenario_exports_real_geometry_and_allows_dry_end(monkeypatch):
    monkeypatch.setattr(spread, "_load_grid", lambda bbox, crs, transform, dims: (
        np.zeros(dims), np.ones(dims, dtype=bool), False,
    ))
    scan = gpd.GeoSeries([box(-79.654, .959, -79.653, .960)], crs="EPSG:4326")
    forecast, info = spread.build_scenario(scan, [-79.66, .95, -79.64, .97], [120] + [0] * 71, 0.2, [1, 72])
    wet, dry = forecast[1], forecast[72]
    assert shape(wet["expansion_geometry"]).is_valid
    assert wet["projected_area_km2"] > info["base_area_km2"]
    assert not wet["clipped_to_analysis_area"]
    assert dry["extent_geometry"] is None and dry["projected_area_km2"] == 0
    assert shape(dry["recession_geometry"]).is_valid
    assert dry["recession_area_km2"] == info["base_area_km2"]


def test_two_forecasts_partition_the_map_without_inventing_agreement(monkeypatch):
    monkeypatch.setattr(spread, "_load_grid", lambda bbox, crs, transform, dims: (
        np.zeros(dims), np.ones(dims, dtype=bool), False,
    ))
    scan = gpd.GeoSeries([box(-79.654, .959, -79.653, .960)], crs="EPSG:4326")
    forecast, _ = spread.build_scenario(scan, [-79.66, .95, -79.64, .97],
                                       [120], 0.45, [1], alternate_rainfall=[0])
    result = forecast[1]
    agreement = result["agreement"]
    assert agreement["shared_area_km2"] == result["alternate"]["projected_area_km2"]
    assert agreement["disagreement_area_km2"] == result["expansion_area_km2"] > 0
    assert agreement["alternate_only_geometry"] is None
    assert shape(agreement["primary_only_geometry"]).intersection(shape(agreement["shared_geometry"])).area == 0
