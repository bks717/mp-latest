"""Regression coverage for permanent-water exclusion before SAR polygonization."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "disaster-ai-api"))
import sar_water_mask as water


def test_mixed_coast_keeps_only_valid_detections_on_mapped_land():
    land_cover = np.array([[80, 80, 50, 50], [30, 30, 80, 0]], dtype=np.uint8)
    occurrence = np.array([[0.0, np.nan, 0.15, np.nan], [0.90, 0.89, 0.2, np.nan]])
    valid = np.array([[True, True, True, False], [True, True, True, True]])
    mask, screening = water.filter_flood_pixels(np.ones_like(land_cover), valid, land_cover, occurrence)

    np.testing.assert_array_equal(mask, [[0, 0, 1, 0], [0, 1, 0, 0]])
    assert screening == {
        "baseline_available": True,
        "permanent_water_pixels_excluded": 4,
        "unclassified_pixels_excluded": 1,
        "jrc_occurrence_available": True,
    }


def test_all_water_remains_empty_after_filtering():
    valid = np.ones((2, 2), dtype=bool)
    mask, screening = water.filter_flood_pixels(valid, valid, np.full((2, 2), 80), None)

    assert not mask.any()
    assert screening["baseline_available"]
    assert screening["permanent_water_pixels_excluded"] == 4


def test_missing_land_baseline_cannot_produce_an_available_result():
    valid = np.ones((1, 2), dtype=bool)
    mask, screening = water.filter_flood_pixels(valid, valid, np.zeros((1, 2)), np.array([[1.0, np.nan]]))

    assert not mask.any()
    assert not screening["baseline_available"]


def test_water_baseline_aligns_to_the_radar_footprint_and_preserves_nodata(tmp_path):
    source = tmp_path / "baseline.tif"
    transform = from_origin(500000, 110000, 10, 10)
    with rasterio.open(
        source, "w", driver="GTiff", width=3, height=2, count=1, dtype="uint8",
        crs="EPSG:32617", transform=transform, nodata=0,
    ) as dataset:
        dataset.write(np.array([[80, 50, 30], [80, 0, 10]], dtype=np.uint8), 1)

    aligned = water._read_on_grid(source, "EPSG:32617", from_origin(500010, 110000, 10, 10), (2, 3), 0)

    np.testing.assert_array_equal(aligned, [[50, 30, 0], [0, 10, 0]])


def test_jrc_combines_intersecting_tiles_without_counting_nodata(monkeypatch):
    tiles = {
        "west": np.array([[255, 90, 0]], dtype=np.uint8),
        "east": np.array([[100, 255, 255]], dtype=np.uint8),
    }
    items = [SimpleNamespace(assets={"occurrence": SimpleNamespace(href=url)}) for url in tiles]
    catalog = SimpleNamespace(search=lambda **kwargs: SimpleNamespace(items=lambda: iter(items)))
    monkeypatch.setattr(water.Client, "open", lambda *args, **kwargs: catalog)
    monkeypatch.setattr(water.pc, "sign", lambda url: url)
    monkeypatch.setattr(water, "_read_on_grid", lambda url, *args, **kwargs: tiles[url])

    occurrence = water.fetch_jrc_occurrence([-1, 0, 1, 1], "EPSG:4326", None, (1, 3))

    np.testing.assert_allclose(occurrence, [[1.0, 0.9, 0.0]])
