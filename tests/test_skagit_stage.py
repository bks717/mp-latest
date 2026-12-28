"""Check gauge units, stale or missing forecasts, and terrain barriers."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "disaster-ai-api"))
import skagit_stage as stage

BOX = [-122.36786, 48.4225, -122.30014, 48.4675]
NOW = datetime(2026, 12, 28, 14, tzinfo=timezone.utc)


def test_water_level_expands_along_connected_land_without_crossing_a_barrier():
    terrain = np.array([[4., 6., 9., 5.], [12., 12., 12., 5.]])
    land = np.ones(terrain.shape, dtype=bool)
    land[0, 0] = False
    domain = np.ones_like(land)
    low = stage.connected_stage(terrain, land, domain, (0, 0), 14)
    high = stage.connected_stage(terrain, land, domain, (0, 0), 22)
    assert not low.any()
    assert high.sum() == 1 and high[0, 1]
    assert not high[0, 0] and not high[0, 3]


def test_no_extrapolation_across_missing_noaa_hours():
    points = [(NOW, 20), (NOW + timedelta(hours=6), 22), (NOW + timedelta(hours=18), 32)]
    assert stage.interpolate_stages(points, NOW, [3, 6, 12, 24]) == {3: 21, 6: 22}


def test_live_reads_both_sources_and_leaves_ungauged_locations_untouched(monkeypatch):
    class Reply:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    def get(url, **kwargs):
        if url == stage.USGS_API:
            return Reply({"features": [{"properties": {
                "monitoring_location_id": "USGS-12200500", "parameter_code": "00065",
                "unit_of_measure": "ft", "time": NOW.isoformat(), "value": "20", "approval_status": "Approved",
            }}]})
        return Reply({"forecast": {"issuedTime": NOW.isoformat(), "primaryUnits": "ft", "data": [
            {"validTime": (NOW + timedelta(hours=h)).isoformat(), "generatedTime": NOW.isoformat(), "primary": 20 + h}
            for h in (0, 6, 12)
        ]}})

    monkeypatch.setattr(stage.requests, "get", get)
    assert stage.live_stage([-10, -10, -9, -9], NOW, NOW, [6]) == {"status": "outside_coverage"}
    context = stage.live_stage(BOX, NOW, NOW, [6, 72])
    assert context["status"] == "partial"
    assert context["observed_stage_ft"] == 20
    assert context["forecast_stage_ft"] == {6: 26}
    assert stage.live_stage(BOX, NOW, NOW + timedelta(hours=4), [6])["status"] == "unavailable"
