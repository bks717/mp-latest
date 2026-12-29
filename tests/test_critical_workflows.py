
"""Run with python -B -m pytest -q tests/test_critical_workflows.py.
Requires the API dependencies, Node dependencies, and mongod on PATH.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from xml.etree import ElementTree

from pymongo import MongoClient
import pytest
import requests

REPO = Path(__file__).resolve().parents[1]
POINT = {"lat": 26, "lng": 91}
TOKEN = "fixture-operator-" + "a" * 32
AUTH = {"Authorization": f"Bearer {TOKEN}"}
CAP = {"cap": "urn:oasis:names:tc:emergency:cap:1.2"}

# Provider doubles are installed at the HTTP-client boundary. The servers,
# scoring code, policy checks, MongoDB writes, and API responses are real.
AI_FIXTURE = """
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit
import requests
import uvicorn

def fetch(self, method, url, **kwargs):
    parts = urlsplit(url)
    params = kwargs.get('params') or {}
    lat = float(str(params.get('latitude', parse_qs(parts.query).get('latitude', ['0'])[0])).split(',')[0])
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    dates = [(now.date() + timedelta(days=i)).isoformat() for i in range(7)]
    response = requests.Response()
    response.status_code = 200
    if 'gdacs.org' in parts.netloc and method == 'GET':
        data = {'features': []}
    elif lat < 27:
        raise requests.ConnectionError('fixture outage')
    elif parts.path == '/v1/flood':
        if params.get('start_date'):
            if lat == 37:
                raise requests.ConnectionError('archive unavailable')
            start = datetime.fromisoformat(params['start_date']).date()
            end = datetime.fromisoformat(params['end_date']).date()
            days = (end - start).days + 1
            data = {'daily': {'time': [(start + timedelta(days=i)).isoformat() for i in range(days)], 'river_discharge': [20] * days}}
        else:
            if lat == 28:
                dates[0] = (now.date() - timedelta(days=3)).isoformat()
            data = {'daily': {'time': dates, 'river_discharge': list(range(7)) if lat == 30 else [0]*7, 'river_discharge_mean': [10]*7}}
    elif parts.path in ('/v1/forecast', '/v1/gfs'):
        if params.get('start_hour'):
            start = datetime.fromisoformat(params['start_hour'])
            times = [(start + timedelta(hours=i)).isoformat(timespec='minutes') for i in range(73)]
            ecmwf = params.get('models') == 'ecmwf_ifs025'
            if lat == 36:
                raise requests.ConnectionError('both comparison feeds unavailable')
            if lat == 35 and ecmwf:
                raise requests.ConnectionError('ECMWF unavailable')
            data = {'utc_offset_seconds': 0, 'hourly_units': {'precipitation': 'mm'},
                    'hourly': {'time': times, 'precipitation': [99] + [2 if ecmwf else 1] * 72}}
            response._content = __import__('json').dumps(data).encode()
            return response
        params = parse_qs(parts.query)
        if 'forecast_hours' in params:
            count = int(params['forecast_hours'][0])
            ecmwf = 'ecmwf' in params['models'][0]
            amounts = [99] + [2 if ecmwf else 1] * (count - 1)
            if lat == 36 or (lat == 35 and ecmwf):
                amounts[-1] = None
            response._content = __import__('json').dumps({
                'utc_offset_seconds': 0, 'hourly_units': {'precipitation': 'mm'},
                'hourly': {'time': [(now + timedelta(hours=i)).strftime('%Y-%m-%dT%H:%M') for i in range(count)], 'precipitation': amounts},
            }).encode()
            return response
        hours = [(now + timedelta(hours=i)).strftime('%Y-%m-%dT%H:%M') for i in range(-72, 96)]
        hourly = {key: [value] * len(hours) for key, value in {
            'precipitation': 0, 'temperature_2m': 19, 'relative_humidity_2m': 60,
            'surface_pressure': 1013, 'wind_speed_10m': 2, 'cape': 0, 'soil_moisture_0_to_1cm': 0,
            'soil_moisture_1_to_3cm': 0, 'soil_moisture_3_to_9cm': .30, 'soil_moisture_9_to_27cm': .30
        }.items()}
        if lat == 29:
            hourly['precipitation'][72] = None
        if lat == 35:
            hourly['cape'] = []
            hourly['soil_moisture_9_to_27cm'] = []
        data = {'utc_offset_seconds': 0, 'hourly': {'time': hours, **hourly},
                'current': {'time': now.strftime('%Y-%m-%dT%H:%M'), 'soil_moisture_0_to_1cm': 0}}
    elif parts.path == '/v1/elevation':
        data = {'elevation': [0, 1, 2, 3, 4]}
    else:
        raise requests.ConnectionError('unconfigured fixture provider')
    import json
    response._content = json.dumps(data).encode()
    return response

requests.Session.request = fetch
import main
import numpy as np
import terrain_spread

def terrain_grid(bbox, crs, transform, dims):
    if bbox[1] > 36:
        raise terrain_spread.TerrainUnavailable("Copernicus elevation coverage is unavailable in fixture.")
    return np.zeros(dims), np.ones(dims, dtype=bool), False
terrain_spread._load_grid = terrain_grid

def osm(lat, lon, radius):
    return {'status': 'AVAILABLE', 'estimated_impervious_pct': 0}, None
main.temporal_engine._fetch_osm_features = osm

from shapely.geometry import box, mapping

def sar_scene(lat, lng, extent_km):
    if lat == 34:
        return {'status': 'UNAVAILABLE', 'status_description': 'Fixture SAR unavailable'}
    return {'status': 'AVAILABLE', 'scene_id': f'fixture-sar-{lat:g}',
            'acquisition_time': (datetime.now(timezone.utc) - timedelta(hours=72 if lat == 35 else 12)).isoformat(),
            'data_freshness': 'RECENT'}

def sar_inference(bbox, stac):
    lat = round((bbox[1] + bbox[3]) / 2)
    lng = (bbox[0] + bbox[2]) / 2
    features = []
    if lat != 32:
        for offset in (0.001, 0.010):
            geometry = box(lng + offset, lat + offset, lng + offset + 0.0001, lat + offset + 0.0001)
            features.append({'type': 'Feature', 'geometry': mapping(geometry),
                             'properties': {'area_km2': 0.0001, 'danger_level': 'Low', 'type': 'Flood'}})
    return {'status': 'AVAILABLE', 'message': 'Fixture SAR analyzed', 'features': features,
            'summary': {'total_flood_zones': len(features)}, 'flooded_area_km2': len(features) * 0.0001}

def impact_osm(bbox, *, impact_matrix=False):
    assert impact_matrix
    lat = round((bbox[1] + bbox[3]) / 2)
    lng = (bbox[0] + bbox[2]) / 2
    offset = 0.00102 if lat == 30 else 0.014
    building = box(lng + offset, lat + offset, lng + offset + 0.00006, lat + offset + 0.00006)
    elements = [{'type': 'way', 'id': 1, 'tags': {'building': 'house'},
                 'geometry': [{'lon': x, 'lat': y} for x, y in building.exterior.coords]}]
    buildings, infra, places, roads = main.impact_assessor._parse_osm_elements([] if lat == 33 else elements)
    return buildings, infra, places, lat != 33, 0 if lat == 33 else len(elements), roads

main.fetch_sentinel1_stac_scene = sar_scene
main.run_live_sentinel1_inference = sar_inference
main.impact_assessor._fetch_live_osm = impact_osm

from flood_action_engine import FloodActionEngine
import networkx as nx

original_action_assessment = FloodActionEngine._fetch_latest_assessment
def action_assessment(self, lat, lng, radius_km=6, sar_features=None):
    if lat != 40:
        return original_action_assessment(self, lat, lng, radius_km=radius_km, sar_features=sar_features)
    facilities = [
        {'id': 501, 'lat': 40.002, 'lon': 91.002, 'tags': {'amenity': 'school', 'name': 'East School'}},
        {'id': 502, 'lat': 40.011, 'lon': 91.012, 'tags': {'amenity': 'hospital', 'name': 'West Hospital'}},
    ]
    return {'flow_ratio': 1.3, 'elevation': 20, 'elements': facilities, 'hazard_zones': {'features': sar_features or []}}

def action_network(bounds, profile, *, preserve_road_vertices=False):
    graph = nx.MultiDiGraph()
    for node, (x, y) in enumerate(((91.0013, 40.00105), (91.002, 40.002), (91.0103, 40.01005), (91.012, 40.011),
                                  (91.00105, 40.00115), (91.00105, 40.00135))):
        graph.add_node(node, x=x, y=y)
    for a, b in ((0, 1), (2, 3), (4, 5)):
        graph.add_edge(a, b, length=175, travel_time=2)
    # The nearest mapped departure only reaches the school via a flooded shortcut.
    from shapely.geometry import LineString
    graph.add_edge(4, 1, length=180, travel_time=2, geometry=LineString([
        (91.00105, 40.00115), (91.00105, 40.00105), (91.002, 40.002),
    ]))
    return graph

FloodActionEngine._fetch_latest_assessment = action_assessment
main.flood_action_engine.router.load_road_network = action_network
import spatial_hazard_generator
spatial_hazard_generator.sample_elevation_along_route = lambda *args, **kwargs: {
    'elevation_gain_m': 4.2, 'max_grade_pct': 2.1,
    'elevation_profile': [{'distance_km': 0, 'elevation_m': 14}, {'distance_km': .175, 'elevation_m': 18.2}],
}

def hazard(*args, **kwargs):
    return {'geojson': {'type': 'FeatureCollection', 'features': []}}
main.hazard_generator.generate_spatial_hazard = hazard
for method in ('_fetch_usgs_gauge_telemetry', '_fetch_cwc_india_telemetry',
               '_fetch_nasa_gpm_precipitation', '_fetch_soilgrids_data', '_fetch_worldpop_demographics'):
    setattr(main.data_collector, method, lambda *a, **kw: None)

from global_mesh.data_ingestion import CellObservation
def unavailable_cells(cells, **kwargs):
    now = datetime.now(timezone.utc).isoformat()
    return [
        CellObservation(cell_id=cell_id, lat=lat, lon=lon, retrieved_at_utc=now)
        for cell_id, lat, lon in cells
    ]
main.global_engine.ingestion.fetch_gdacs_alerts = lambda: []
main.global_engine.ingestion.observe_cells = unavailable_cells

uvicorn.run(main.app, host='127.0.0.1', port=int(__import__('os').environ['TEST_API_PORT']))
"""

NODE_FIXTURE = """
const axios = require('axios');
axios.interceptors.request.use(config => {
  const url = new URL(config.url);
  if (url.hostname === 'api.waterdata.usgs.gov') {
    const [west, south] = config.params.bbox.split(',').map(Number);
    const lat = south + 10 / 111.2;
    const lng = west + 10 / 111.2 / Math.cos(lat * Math.PI / 180);
    config.adapter = async () => ({status: 200, data: {features: [
      {geometry: {coordinates: [lng,lat]}, properties: {monitoring_location_id:'USGS-00001', parameter_code:'00060', unit_of_measure:'ft^3/s', value:'100', time:new Date().toISOString(), approval_status:'Provisional'}},
      {geometry: {coordinates: [lng,lat]}, properties: {monitoring_location_id:'USGS-00002', parameter_code:'00060', unit_of_measure:'ft^3/s', value:'4242', time:new Date(Date.now()-86400000).toISOString()}}
    ]}});
    return config;
  }
  if (!url.hostname.endsWith('open-meteo.com')) return config;
  const lat = Number(url.searchParams.get('latitude'));
  config.adapter = async () => {
    if (lat < 27 || lat === 39.1 || !url.hostname.startsWith('flood-api.')) throw new Error('fixture outage');
    const dates = Array.from({length:7}, (_, i) => new Date(Date.now() + (i-(lat === 28 ? 3 : 0))*86400000).toISOString().slice(0,10));
    return {status:200, data:{latitude:lat+0.01, longitude:Number(url.searchParams.get('longitude'))+0.02, utc_offset_seconds:0,
      daily_units:{river_discharge:'m³/s'}, daily:{time:lat === 28 ? dates.slice(0,1) : dates, river_discharge:[0,1,2,null,4,5,6],
      river_discharge_mean:[10], river_discharge_p25:[4], river_discharge_p75:[15]}}};
  };
  return config;
});
"""


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def wait_for(process, port, log):
    deadline = time.monotonic() + 55
    while time.monotonic() < deadline and process.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                return
        except OSError:
            time.sleep(0.2)
    pytest.fail(f"Port {port} did not start.\n{log.read_text(encoding='utf-8', errors='replace')[-5000:]}")


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    for executable in ("mongod", "node"):
        if not shutil.which(executable):
            pytest.skip(f"{executable} is required for the integration test")
    scratch = tmp_path_factory.mktemp("floodwatch-critical")
    api = scratch / "ai"
    dashboard = scratch / "dashboard"
    api.mkdir()
    dashboard.mkdir()
    for pattern in ("*.py", "*.pth"):
        for file in (REPO / "disaster-ai-api").glob(pattern):
            shutil.copy2(file, api)
    shutil.copytree(
        REPO / "disaster-ai-api" / "global_mesh", api / "global_mesh",
        ignore=shutil.ignore_patterns("__pycache__", "cache"),
    )
    for file in (REPO / "disaster-dashboard").glob("*.js"):
        shutil.copy2(file, dashboard)
    for directory in ("alerts", "public"):
        shutil.copytree(REPO / "disaster-dashboard" / directory, dashboard / directory)
    with ExitStack() as sqlite_cleanup:
        old_db = sqlite3.connect(dashboard / "management.db")
        sqlite_cleanup.callback(old_db.close)
        old_db.executescript("""
            CREATE TABLE inventory (
                id INTEGER PRIMARY KEY AUTOINCREMENT, item_name TEXT NOT NULL, quantity INTEGER NOT NULL DEFAULT 0,
                location TEXT NOT NULL, last_updated TEXT NOT NULL
            );
            INSERT INTO inventory (item_name, quantity, location, last_updated)
                VALUES ('Legacy fixture stock', 7, 'Legacy store', '2026-12-28T08:00:00Z');
        """)
    (api / "test_provider_launcher.py").write_text(AI_FIXTURE, encoding="utf-8")
    (dashboard / "test_providers.cjs").write_text(NODE_FIXTURE, encoding="utf-8")
    mongo_port, api_port, web_port, closed_web_port = [free_port() for _ in range(4)]
    mongo_uri = f"mongodb://127.0.0.1:{mongo_port}"
    env = {
        **os.environ,
        "MONGO_URI": mongo_uri, "MONGODB_URI": mongo_uri, "MONGODB_DB": "floodwatch",
        "API_URL": f"http://127.0.0.1:{api_port}", "TEST_API_PORT": str(api_port),
        "PORT": str(web_port), "OMP_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8",
        "NODE_PATH": str(REPO / "disaster-dashboard" / "node_modules"),
        "ALERT_OPERATOR_TOKENS": json.dumps({"exercise-reviewer": TOKEN}), "ALERT_MODE": "dry_run",
    }
    db_dir = scratch / "mongo"
    db_dir.mkdir()
    with ExitStack() as cleanup:
        def launch(name, command, cwd, port, settings=env):
            log = scratch / f"{name}.log"
            stream = cleanup.enter_context(log.open("wb"))
            child = subprocess.Popen(command, cwd=cwd, env=settings, stdout=stream, stderr=subprocess.STDOUT)
            cleanup.callback(stop, child)
            wait_for(child, port, log)

        launch("mongo", ["mongod", "--bind_ip", "127.0.0.1", "--port", str(mongo_port), "--dbpath", str(db_dir)], scratch, mongo_port)
        launch("api", [sys.executable, "-B", "test_provider_launcher.py"], api, api_port)
        launch("dashboard", ["node", "--require", "./test_providers.cjs", "server.js"], dashboard, web_port)
        launch("closed-dashboard", ["node", "--require", "./test_providers.cjs", "server.js"], dashboard,
               closed_web_port, {**env, "PORT": str(closed_web_port), "ALERT_OPERATOR_TOKENS": ""})
        client = cleanup.enter_context(MongoClient(mongo_uri, serverSelectionTimeoutMS=3000))
        yield f"http://127.0.0.1:{web_port}", f"http://127.0.0.1:{closed_web_port}", client.floodwatch


def post(base, path, body, **kwargs):
    return requests.post(base + "/api/" + path, json=body, timeout=20, **kwargs)


def test_missing_inputs_withhold_predictions_and_plans(stack):
    base, _, db = stack
    previous = db.predictions.count_documents({})
    for path in ("unified-prediction", "predict-disaster", "action/multiscale", "action-plan/generate"):
        result = post(base, path, POINT)
        assert result.status_code == 503, (path, result.text)
        assert result.json()["status"] == "unavailable"
        assert not {"prediction", "actions", "tcn_attention_forecast", "deep_ensemble_uncertainty"} & result.json().keys()
    factors = requests.get(base + "/api/live-factors", params=POINT, timeout=20)
    assert factors.status_code == 503 and "factors" not in factors.json()
    assert db.predictions.count_documents({}) == previous

    for lat in (28, 29):
        result = post(base, "unified-prediction", {**POINT, "lat": lat})
        assert result.status_code == 503, result.text
    good = post(base, "unified-prediction", {**POINT, "lat": 27})
    assert good.status_code == 200, good.text
    assert good.json()["factors"]["rainfall_24h"]["value"] == 0
    assert good.json()["factors"]["river_discharge"]["value"] == 0
    assert good.json()["factors"]["elevation"]["value"] == 0
    assert good.json()["factors"]["river_discharge"]["status"] == "MODEL_FORECAST"
    assert good.json()["factors"]["historical_mean_discharge"]["value"] == 20
    assert "historical_return_period" not in good.json()["factors"]
    assert db.predictions.count_documents({}) == previous + 1


def test_action_plan_routes_each_sar_part_without_substituting_the_scan_center(stack):
    from shapely.geometry import MultiPolygon, Point, box, mapping, shape

    base, _, _ = stack
    scan = post(base, "sar/multiscale", {"lat": 40, "lng": 91}).json()
    detections = list(scan["geojson"]["features"])
    extra = [box(91.02 + k * .001, 40.02, 91.0201 + k * .001, 40.0201) for k in range(6)]
    detections.append({"type": "Feature", "properties": {}, "geometry": mapping(MultiPolygon(extra))})
    body = {"lat": 40, "lng": 91, "sar_features": detections}

    for zone, expected, facility in (("sar-1-1", [40.00105, 91.0013], "East School"),
                                     ("sar-2-1", [40.01005, 91.0103], "West Hospital")):
        response = post(base, "action/multiscale", {**body, "sar_zone_id": zone})
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["scan_center"] == {"lat": 40, "lng": 91}
        assert report["route_coverage"]["zone_count"] == 8
        assert report["route_coverage"]["selected_zone_id"] == zone
        assert report["route_coverage"]["road_access"] == expected
        assert len(report["all_flood_origins"]) == 8
        flood_polygon = next(f for f in report["geojson"]["features"] if f["properties"].get("action_zone_id") == zone)
        origin = report["flood_origin"]["location"]
        assert shape(flood_polygon["geometry"]).contains(Point(origin[1], origin[0]))
        destination, = report["destinations"]
        assert destination["name"] == facility
        assert destination["verified"] is True
        route = destination["primary_route"]
        assert route["safety_score"] == 98
        assert route["elevation_gain_m"] == 4.2
        assert route["coordinates"][0] == expected[::-1]
        assert len(report["tiers"]) == 4 and report["resource_allocation"]["budget_total_usd"] == 100000

    remote = post(base, "action/multiscale", {**body, "sar_zone_id": "sar-3-6"})
    assert remote.status_code == 200, remote.text
    assert remote.json()["route_coverage"]["status"] == "no_mapped_route"
    assert remote.json()["route_coverage"]["reason"] == "no_dry_departure"
    assert remote.json()["destinations"] == []
    assert len(remote.json()["institution_candidates"]) == 2
    clicked = post(base, "action/multiscale", {**body, "sar_point": [40.01005, 91.01005]})
    assert clicked.json()["route_coverage"]["selected_zone_id"] == "sar-2-1"
    assert post(base, "action/multiscale", {**body, "sar_zone_id": "sar-99-1"}).status_code == 422


def test_predict_live_sources_sar_optional_history_replay_and_input_validation(stack):
    base, _, db = stack
    for body in ({"lat": 91, "lng": 1}, {**POINT, "radius_km": 0}, {**POINT, "run_sar_inference": "false"}):
        assert post(base, "unified-prediction", body).status_code == 400
    previous = db.predictions.count_documents({})
    assert post(base, "unified-prediction", {**POINT, "lat": 37}).status_code == 503
    assert db.predictions.count_documents({}) == previous
    for lat, enabled, satellite, spatial in (
        (30, False, "NOT_REQUESTED", "AWAITING_SAR_EVIDENCE"), (30, True, "AVAILABLE", "ASSESSED"),
        (32, True, "AVAILABLE", "NO_SAR_DETECTIONS"), (34, True, "UNAVAILABLE", "AWAITING_SAR_EVIDENCE"),
        (35, True, "STALE", "AWAITING_SAR_EVIDENCE"),
    ):
        response = post(base, "unified-prediction", {**POINT, "lat": lat, "run_sar_inference": enabled})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["satellite_evidence"]["status"] == satellite
        assert body["spatial_impact"]["status"] == spatial
        assert body["storage"] == "mongodb"
        timeline = body["prediction"]["risk_timeline"]
        assert [point["hours"] for point in timeline] == [0, 6, 12, 24, 48, 72]
        assert body["prediction"]["risk_score"] == timeline[0]["risk_score"]
        assert body["prediction"]["peak_risk_score"] == max(point["risk_score"] for point in timeline)
        if lat == 30:
            today = datetime.fromisoformat(timeline[0]["timestamp"]).date()
            assert [point["river_discharge_m3s"] for point in timeline] == [
                (datetime.fromisoformat(point["timestamp"]).date() - today).days for point in timeline
            ]
        assert not any("confidence_interval" in point for point in timeline)
        assert body["data_sources"]["baseline"]["mean_m3s"] == 20
        assert body["model_metadata"]["risk_score_type"] == "COMPOSITE_INDEX"
        assert len(body["geojson"]["features"]) == (2 if spatial == "ASSESSED" else 0)
        assert body["spatial_impact"]["mapped_building_overlaps"] == (1 if spatial == "ASSESSED" else None)
        replay = requests.get(f"{base}/api/prediction-history/{body['_id']}", timeout=10)
        assert replay.status_code == 200
        saved = replay.json()
        assert saved["geojson"] == body["geojson"] and saved["data_sources"] == body["data_sources"]
        assert saved["gauge_evidence"] == body["gauge_evidence"]
        if spatial == "ASSESSED":
            evidence = body["satellite_evidence"]
            assert evidence["status"] == "AVAILABLE" and len(evidence["bbox"]) == 4
            assert len(evidence["features"]) == 2
        if satellite == "STALE":
            evidence = body["satellite_evidence"]
            assert evidence["data_freshness_hours"] >= 48
            assert len(evidence["archived_footprint"]["features"]) == 2
            assert "features" not in evidence
            assert body["spatial_impact"]["estimated_affected_area_km2"] is None
            assert saved["satellite_evidence"] == evidence
    history = requests.get(f"{base}/api/prediction-history", params={"lat": 30, "lng": 91}, timeout=10).json()["history"]
    assert history and all(record["report_version"] == 2 for record in history)
    assert requests.get(f"{base}/api/prediction-history", params={"lat": 30}, timeout=10).status_code == 400
    assert requests.get(f"{base}/api/prediction-history/not-an-id", timeout=10).status_code == 404


def test_predict_compares_live_models_and_keeps_optional_outages_separate(stack):
    base, _, _ = stack
    for lat, state in ((30, 'AVAILABLE'), (35, 'PARTIAL'), (36, 'UNAVAILABLE')):
        response = post(base, 'unified-prediction', {'lat': lat, 'lng': 91})
        assert response.status_code == 200, response.text
        data = response.json()
        comparison = data['rainfall_comparison']
        assert comparison['status'] == state
        assert [item['hours'] for item in comparison['horizons']] == [6, 12, 24, 48, 72]
        models = comparison['horizons'][-1]['models']
        if state != 'UNAVAILABLE':
            assert models['NOAA GFS']['precipitation_mm'] == 72
        if state == 'AVAILABLE':
            assert models['ECMWF IFS']['precipitation_mm'] == 144
            assert models['ECMWF IFS']['risk_score'] > models['NOAA GFS']['risk_score']
        elif state == 'PARTIAL':
            assert 'ECMWF IFS' not in models
            assert data['factors']['atmospheric_instability_cape']['value'] is None
            assert data['factors']['soil_moisture_root']['status'] == 'UNAVAILABLE'
        else:
            assert models == {}
        stored = requests.get(f"{base}/api/prediction-history/{data['_id']}", timeout=10)
        assert stored.json()['rainfall_comparison'] == comparison

    # Nearby observations are independent evidence and never substitute for GloFAS.
    response = post(base, "unified-prediction", {"lat": 39, "lng": -77})
    assert response.status_code == 200, response.text
    report = response.json()
    observation = report["gauge_evidence"]["observation"]
    assert observation["station_id"] == "USGS-00001"
    assert observation["discharge_m3s"] == pytest.approx(2.832)
    assert report["prediction"]["risk_timeline"][0]["river_discharge_m3s"] == 0


def test_gauge_outage_stale_and_real_zero(stack):
    base, _, _ = stack
    for path in ("hydrology-station", "drone-recon"):
        for lat in (26, 28):
            response = requests.get(f"{base}/api/{path}", params={**POINT, "lat": lat}, timeout=10)
            assert response.status_code == 503 and "hydrology" not in response.json()
        response = requests.get(f"{base}/api/{path}", params={**POINT, "lat": 27}, timeout=10)
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "partial"
        assert body["hydrology"]["current_discharge_m3s"] == 0
        assert body["hydrology"]["soil_moisture_m3m3"] is None
        assert body["station"]["elevation_m"] is None
        assert body["data_source"]["river_data_class"] == "MODEL_FORECAST"
        assert body["station"]["lat"] == 27.01
        assert body["hydrology"]["ensemble_mean_m3s"] == 10
        assert body["hydrology"]["ensemble_p25_m3s"] == 4
        assert "historical_mean_m3s" not in body["hydrology"]
        assert "alert_stage" not in body["hydrology"]
        assert body["forecast_7day"][3]["discharge_m3s"] is None
        assert body["hydrology"]["forecast_days_available"] == 6


def test_gauge_keeps_physical_observation_separate_and_survives_model_outage(stack):
    base, _, _ = stack
    for lat in (38.95, 39.1):
        result = requests.get(f"{base}/api/hydrology-station", params={"lat": lat, "lng": -77.12}, timeout=10)
        assert result.status_code == 200, result.text
        body = result.json()
        assert body["observation"]["station_id"] == "USGS-00001"
        assert body["observation"]["discharge_m3s"] == pytest.approx(2.832)
        assert body["observation"]["provisional"] is True
        assert body["hydrology"]["current_discharge_m3s"] == (None if lat == 39.1 else 0)
        assert len(body["forecast_7day"]) == (0 if lat == 39.1 else 7)


def test_timeline_accepts_72_future_hours_with_independent_model_fallback(stack):
    from shapely.geometry import mapping, shape

    base, _, _ = stack
    for lat in (30, 35, 36, 37):
        sar = post(base, "sar/multiscale", {"lat": lat, "lng": 91})
        features = sar.json()["geojson"]["features"]
        if not features:
            pytest.fail("Timeline regression requires SAR polygons")
        # The SAR fixture normally uses 10 m test polygons for building overlaps.
        # Give the scenario several 30 m cell centers inside each detection.
        features = [{**feature, "geometry": mapping(shape(feature["geometry"]).buffer(.00035))}
                    for feature in features]
        request = {"flood_polygons": features, "bbox": [90.95, lat - .05, 91.05, lat + .05],
                   "horizons": [6, 12, 24, 48, 72], "terrain_screening": True}
        result = post(base, "forecast-flood", request)
        assert result.status_code == (503 if lat >= 36 else 200), result.text
        body = result.json()
        if lat >= 36:
            assert body["forecasts"] == {}
            assert ("elevation" if lat == 37 else "precipitation") in body["error"]
            continue
        assert body["model_type"] == "terrain_screened_rainfall_scenario"
        assert set(body["forecasts"]) == {f"t_plus_{hour}h" for hour in request["horizons"]}
        end = body["forecasts"]["t_plus_72h"]
        assert datetime.fromisoformat(end["valid_at_utc"]) - datetime.fromisoformat(body["reference_time_utc"]) == timedelta(hours=72)
        assert end["precipitation_models_mm"]["noaa"] == 72
        assert end["extent_geometry"] is None
        assert end["recession_area_km2"] == body["base_area_km2"] > 0
        if lat == 30:
            assert end["precipitation_models_mm"]["ecmwf"] == 144
            assert body["precipitation_driver"] == "ecmwf"
            assert body["alternate_precipitation_driver"] == "noaa"
            assert end["alternate"]["projected_area_km2"] == 0
            assert end["agreement"]["shared_recession_km2"] == body["base_area_km2"]
        else:
            assert body["precipitation_driver"] == "noaa"
            assert "ecmwf" not in end["precipitation_models_mm"]
            assert "agreement" not in end
    invalid = post(base, "forecast-flood", {**request, "horizons": [73]})
    assert invalid.status_code == 422 and "72" in invalid.json()["error"]


def test_forecast_and_mesh_outages(stack):
    base, _, db = stack
    latest = requests.get(base + "/api/global-prediction/latest", timeout=10)
    assert latest.status_code == 404
    polygon = {"type": "Feature", "properties": {}, "geometry": {
        "type": "Polygon", "coordinates": [[[91, 26], [91.01, 26], [91.01, 26.01], [91, 26]]],
    }}
    forecast = post(base, "forecast-flood", {
        "flood_polygons": [polygon], "bbox": [90.99, 25.99, 91.02, 26.02], "horizons": [6],
    })
    assert forecast.status_code == 503 and forecast.json()["forecasts"] == {}
    scan = post(base, "global-prediction", {})
    assert scan.status_code == 503, scan.text
    assert scan.json()["summary"]["grid_cells_unavailable"] > 0
    assert scan.json()["summary"]["global_average_risk_score"] is None
    assert len(scan.json()["coverage_gaps"]) == scan.json()["summary"]["grid_cells_unavailable"]
    assert scan.json()["rainfall_outlook"] == []
    assert all(gap["reasons"] for gap in scan.json()["coverage_gaps"])
    assert db.global_mesh_alert_candidates.count_documents({}) == 0


def test_mesh_rain_horizons_require_complete_hourly_data(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "disaster-ai-api"))
    from global_mesh.data_ingestion import _forecast_rain_totals

    start = datetime(2026, 5, 10, 6)
    times = [(start + timedelta(hours=hour)).strftime("%Y-%m-%dT%H:%M") for hour in range(72)]
    rain = [0.0] * 24 + [1.0] * 24 + [2.0] * 24
    assert _forecast_rain_totals(times, rain, 0, start) == {24: 0.0, 48: 24.0, 72: 72.0}
    rain[51] = None
    assert _forecast_rain_totals(times, rain, 0, start) == {24: 0.0, 48: 24.0}
    times[32] = times[31]
    assert _forecast_rain_totals(times, rain, 0, start) == {24: 0.0}


def test_impact_matrix_uses_matching_sar_and_checks_actual_overlaps(stack):
    base, _, _ = stack
    target = {"lat": 30, "lng": 91}
    sar = post(base, "sar/multiscale", target)
    assert sar.status_code == 200, sar.text
    response = post(base, "impact/multiscale", {**target, "estimated_depth_m": 1.5})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "partial"
    assert result["sar_evidence"]["scene_id"] == "fixture-sar-30"
    assert result["sar_evidence"]["reused_scan"] is True
    assert result["impact_status"] == "MAPPED_ASSETS_EXPOSED"
    assert result["combined_summary"]["total_flooded_buildings"] == 1
    assert result["combined_summary"]["total_economic_loss_usd"] > 0
    assert result["combined_summary"]["total_economic_loss_usd"] == pytest.approx(
        sum(result["combined_summary"]["loss_breakdown"].values())
    )
    assert result["risk_assessment"]["vulnerability"]["depth_m"] == 1.5
    assert len(result["priority_zones"]) == 1
    assert result["priority_zones"][0]["area_km2"] > 0
    assert [stage["coverage_status"] for stage in result["stages"]] == [
        "ASSESSED", "ASSESSED", "OUTSIDE_SAR_COVERAGE", "OUTSIDE_SAR_COVERAGE",
    ]
    assert "cumulative_total" not in result["stages"][2]


def test_impact_matrix_distinguishes_missing_inputs_and_zero_overlap(stack):
    base, _, _ = stack
    for lat, expected in (
        (31, "NO_MAPPED_ASSET_OVERLAP"), (32, "NO_INUNDATION_DETECTED"),
        (33, "EXPOSURE_UNAVAILABLE"), (34, "unavailable"),
    ):
        response = post(base, "impact/multiscale", {"lat": lat, "lng": 91})
        body = response.json()
        assert response.status_code == (503 if lat == 34 else 200), body
        if lat == 34:
            assert body["status"] == expected and "combined_summary" not in body
            continue
        assert body["impact_status"] == expected
        assert body["sar_evidence"]["scene_id"] == f"fixture-sar-{lat}"
        assert not body["sar_evidence"]["reused_scan"]
        assert body["priority_zones"] == []
        assert body["combined_summary"]["total_flooded_buildings"] == (None if lat == 33 else 0)
        if lat == 32:
            again = post(base, "impact/multiscale", {"lat": lat, "lng": 91}).json()
            assert again["sar_evidence"]["reused_scan"] and again["impact_status"] == expected


def test_agency_registers_require_operator_and_support_validated_updates(stack):
    base, closed, _ = stack
    for register in ("inventory", "evacuees", "personnel"):
        assert requests.get(f"{base}/api/{register}", timeout=10).status_code == 401
    assert requests.get(f"{closed}/api/agency-ops/handovers", timeout=10).status_code == 503
    assert post(base, "inventory", {"item_name": "Fixture kits", "quantity": -1, "location": "HQ"}, headers=AUTH).status_code == 400
    for path, original, edit in (
        ("inventory", {"item_name": "Fixture kits", "quantity": 0, "location": "HQ"}, {"quantity": 4}),
        ("evacuees", {"name": "Fixture case", "age": 0, "status": "evacuated", "shelter_id": "S-1"}, {"status": "safe"}),
        ("personnel", {"name": "Fixture call sign", "role": "rescue", "status": "available"}, {"status": "deployed", "assigned_zone": "Zone 1"}),
    ):
        create = post(base, path, original, headers=AUTH)
        assert create.status_code == 201, create.text
        record_id = create.json()["id"]
        url = f"{base}/api/{path}/{record_id}"
        change = requests.put(url, json={**original, **edit}, headers=AUTH, timeout=10)
        assert change.status_code == 200, change.text
        result = requests.get(f"{base}/api/{path}", headers=AUTH, timeout=10)
        record = next(row for row in result.json() if row["id"] == record_id)
        assert all(record[key] == entry for key, entry in edit.items())
        assert requests.delete(url, headers=AUTH, timeout=10).status_code == 200
        assert requests.delete(url, headers=AUTH, timeout=10).status_code == 404


def test_agency_inventory_adjustments_are_audited_and_safe_to_retry(stack):
    base, _, _ = stack
    existing = requests.get(base + "/api/inventory", headers=AUTH, timeout=10).json()
    original = next(row for row in existing if row["item_name"] == "Legacy fixture stock")
    assert (original["quantity"], original["location"], original["reorder_level"]) == (7, "Legacy store", None)
    entry = post(base, "inventory", {
        "item_name": "Fixture blankets", "location": "East store", "quantity": 10, "reorder_level": 3,
    }, headers=AUTH)
    assert entry.status_code == 201, entry.text
    item_url = f"{base}/api/inventory/{entry.json()['id']}"
    adjustment = {"delta": -7, "reason": "Stocktake correction", "request_id": "stock-1", "expected_quantity": 10}

    def adjust(**changes):
        return requests.patch(item_url + "/stock", json={**adjustment, **changes}, headers=AUTH, timeout=10)

    assert requests.patch(item_url + "/stock", json=adjustment, timeout=10).status_code == 401
    assert requests.get(item_url + "/movements", timeout=10).status_code == 401
    first = adjust()
    assert first.status_code == 200, first.text
    assert first.json()["item"]["quantity"] == 3
    assert first.json()["item"]["reorder_level"] == 3
    assert adjust().json()["item"]["quantity"] == 3
    assert adjust(delta=-6).status_code == 409
    assert adjust(request_id="stale").status_code == 409
    assert adjust(request_id="negative", expected_quantity=3, delta=-4).status_code == 422
    assert adjust(request_id="no-note", reason="").status_code == 400

    edit = requests.put(item_url, json={"item_name": "Fixture blankets", "location": "Main store"}, headers=AUTH, timeout=10)
    assert edit.status_code == 200, edit.text
    latest = adjust(request_id="stock-2", expected_quantity=3, delta=2)
    assert latest.status_code == 200, latest.text
    assert latest.json()["item"]["quantity"] == 5
    assert latest.json()["item"]["location"] == "Main store"
    assert latest.json()["item"]["reorder_level"] == 3
    history = requests.get(item_url + "/movements", headers=AUTH, timeout=10).json()["movements"]
    assert [(row["quantity_before"], row["quantity_after"]) for row in history] == [(3, 5), (10, 3)]
    assert all(row["operator"] == "exercise-reviewer" and row["reason"] == "Stocktake correction" for row in history)
    assert requests.delete(item_url, headers=AUTH, timeout=10).status_code == 200


def test_agency_handover_captures_exact_evidence_and_tracks_assignments(stack):
    base, _, _ = stack
    assert post(base, "impact/multiscale", {"lat": 30, "lng": 91}).status_code == 200
    root = f"{base}/api/agency-ops"
    assert requests.get(f"{root}/evidence", timeout=10).status_code == 401
    evidence = requests.get(f"{root}/evidence", headers=AUTH, timeout=10).json()["evidence"]
    exact = next(entry for entry in evidence if entry["coordinates"]["lat"] == 30)
    draft = {
        "request_id": "fixture-handover", "title": "Fixture flood shift", "shift_hours": 8,
        "evidence_id": exact["id"], "briefing": "Verify mapped exposure in the field.",
        "tasks": [{"objective": "Review road overlap", "team": "Planning"}, {"objective": "Check facility access", "team": "Logistics"}],
    }
    assert post(base, "agency-ops/handovers", draft).status_code == 401
    unknown = post(base, "agency-ops/handovers", {**draft, "evidence_id": "a" * 24}, headers=AUTH)
    assert unknown.status_code == 404, unknown.text
    creation = post(base, "agency-ops/handovers", draft, headers=AUTH)
    assert creation.status_code == 201, creation.text
    saved = creation.json()
    assert saved["evidence"] == exact
    assert saved["evidence"]["scene_id"] == "fixture-sar-30"
    assert saved["operator"] == "exercise-reviewer"
    assert all(task["state"] == "open" for task in saved["tasks"])
    retry = post(base, "agency-ops/handovers", draft, headers=AUTH)
    assert retry.status_code == 200 and retry.json()["id"] == saved["id"]
    item_url = f"{root}/handovers/{saved['id']}"
    task_url = f"{item_url}/tasks/{saved['tasks'][0]['id']}"

    def change(state, version, note=""):
        return requests.patch(task_url, json={"state": state, "version": version, "note": note}, headers=AUTH, timeout=10)

    assert change("done", 0, "Skipped start").status_code == 409
    assert change("blocked", 0).status_code == 400
    assert change("blocked", 0, "Awaiting road inspection").status_code == 200
    assert change("in_progress", 0).status_code == 409
    assert change("in_progress", 1).status_code == 200
    assert change("done", 2, "Inspection note recorded").status_code == 200
    brief = requests.get(item_url + "/briefing", headers=AUTH, timeout=10)
    assert brief.status_code == 200 and "attachment" in brief.headers["Content-Disposition"]
    assert all(text in brief.text for text in ("fixture-sar-30", "Awaiting road inspection", "Inspection note recorded"))
    detail = requests.get(item_url, headers=AUTH, timeout=10).json()
    assert len(detail["activity"]) == 4
    assert detail["tasks"][0]["state"] == "done"
    assert detail["tasks"][1]["state"] == "open"
    no_evidence = post(base, "agency-ops/handovers", {**draft, "request_id": "no-evidence", "evidence_id": None}, headers=AUTH)
    assert no_evidence.status_code == 201 and no_evidence.json()["evidence"] is None


def candidate(candidate_id, **updates):
    issue = datetime.now(timezone.utc) - timedelta(hours=1)
    times = {
        key: {"is_valid_for_operations": True, "timestamp_basis": "provider_issue_time", "timestamps": {
            "observation_time": issue.isoformat(), "forecast_issue_time": issue.isoformat(),
        }}
        for key in ("ecmwf_observation", "ecmwf_forecast", "glofas_discharge", "glofas_forecast")
    }
    return {
        "candidate_id": candidate_id, "cell_id": candidate_id, "status": "PENDING",
        "trust_flag": True, "data_available": True, "model_status": "trained", "missing_factors": [],
        "epistemic_std": 0.10, "freshness": times, "issue_timestamp_utc": issue.isoformat(),
        "target_valid_time_utc": (issue + timedelta(hours=24)).isoformat(),
        "predicted_flood_probability": 0.753, "risk_tier": "IMMINENT", "severity": "CRITICAL",
        "probability_source": "validated_flood_onset_forecast", "risk_tier_source": "onset_probability",
        "lat": 0, "lon": 91, "region_name": "River & <Valley>", "basin": "North & South",
        **updates,
    }


def test_alert_authorization_approval_and_cap(stack):
    base, closed_base, db = stack
    col = db.global_mesh_alert_candidates
    col.delete_many({})
    expired = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    stale_evidence = candidate("stale")["freshness"]
    stale_evidence["glofas_discharge"]["timestamps"]["observation_time"] = (
        datetime.now(timezone.utc) - timedelta(hours=49)
    ).isoformat()
    proxy_evidence = candidate("proxy-time")["freshness"]
    proxy_evidence["glofas_forecast"]["timestamp_basis"] = "provider_valid_time_proxy"
    weather_evidence = candidate("stale-weather")["freshness"]
    weather_evidence["ecmwf_forecast"]["thresholds"] = {"extended_hours": 12}
    weather_evidence["ecmwf_forecast"]["timestamps"]["forecast_issue_time"] = (
        datetime.now(timezone.utc) - timedelta(hours=13)
    ).isoformat()
    col.insert_many([
        candidate("ready"), candidate("ready-2"), candidate("race"),
        candidate("untrusted", trust_flag=False), candidate("missing", data_available=False),
        candidate("expired", target_valid_time_utc=expired), candidate("stale", freshness=stale_evidence),
        candidate("proxy-score", probability_source=None, risk_tier_source="physical_risk_index"),
        candidate("proxy-time", freshness=proxy_evidence), candidate("stale-weather", freshness=weather_evidence),
        candidate("legacy-approved", status="APPROVED"),
    ])

    def decide(candidate_id, action, headers=AUTH):
        return post(base, "alert/decide", {"candidate_id": candidate_id, "action": action}, headers=headers)

    assert requests.get(base + "/api/alert/candidates", timeout=10).status_code == 401
    listed = requests.get(base + "/api/alert/candidates", headers=AUTH, timeout=10).json()["candidates"]
    proxy = next(row for row in listed if row["candidate_id"] == "proxy-score")
    assert proxy["predicted_flood_probability"] is None
    assert "review only" in proxy["approval_block"]
    assert post(closed_base, "alert/cap/export", {}, headers=AUTH).status_code == 503
    assert decide("ready", "APPROVE", {}).status_code == 401
    assert decide("ready", "APPROVE", {"Authorization": "Bearer " + "b" * 32}).status_code == 401
    assert post(base, "alert/cap/export", {}, headers={}).status_code == 401
    assert decide("untrusted", ["APPROVE"]).status_code == 400
    for blocked in ("untrusted", "missing", "expired", "stale", "proxy-score", "proxy-time", "stale-weather"):
        assert decide(blocked, "APPROVE").status_code == 409
    assert decide("untrusted", "REJECT").json()["action"] == "REJECTED"
    assert decide("untrusted", "APPROVE").status_code == 409
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: decide("race", "APPROVE").status_code, range(2))) == [200, 409]
    for ready in ("ready", "ready-2"):
        assert decide(ready, "APPROVE").json()["action"] == "APPROVED"
    assert col.find_one({"candidate_id": "ready"})["decision_history"][0]["operator_id"] == "exercise-reviewer"
    assert decide("ready", "APPROVE").status_code == 409
    assert post(base, "alert/cap/export", {"candidate_ids": ["ready", "untrusted"]}, headers=AUTH).status_code == 409
    assert post(base, "alert/cap/export", {"candidate_ids": ["legacy-approved"]}, headers=AUTH).status_code == 409

    exported = post(base, "alert/cap/export", {"candidate_ids": ["ready", "ready-2"]}, headers=AUTH)
    assert exported.status_code == 200, exported.text
    assert exported.json()["count"] == 2
    xml = exported.json()["cap_xml"]
    root = ElementTree.fromstring(xml)
    assert root.findtext("cap:status", namespaces=CAP) == "Exercise"
    assert root.findtext("cap:scope", namespaces=CAP) == "Restricted"
    assert root.findtext("cap:restriction", namespaces=CAP)
    assert root.findtext("cap:sent", namespaces=CAP).endswith("-00:00")
    infos = root.findall("cap:info", CAP)
    assert len(infos) == 1
    info = infos[0]
    assert info.find("cap:info", CAP) is None
    assert len(info.findall("cap:area", CAP)) == 2
    assert info.findtext("cap:severity", namespaces=CAP) == "Extreme"
    assert info.findtext("cap:certainty", namespaces=CAP) == "Likely"
    assert "River & <Valley>" in info.findtext("cap:description", namespaces=CAP)
    assert "75.3%" in info.findtext("cap:description", namespaces=CAP)
    if os.getenv("CAP_SCHEMA_PATH"):
        from lxml import etree

        schema = etree.XMLSchema(etree.parse(os.environ["CAP_SCHEMA_PATH"]))
        schema.assertValid(etree.fromstring(xml.encode("utf-8")))
    assert decide("ready", "CANCEL").json()["action"] == "CANCELLED"
    assert post(base, "alert/cap/export", {"candidate_ids": ["ready"]}, headers=AUTH).status_code == 409
    col.update_one({"candidate_id": "ready-2"}, {"$set": {"target_valid_time_utc": expired}})
    assert post(base, "alert/cap/export", {"candidate_ids": ["ready-2"]}, headers=AUTH).status_code == 409


def test_verification_requires_mature_window_and_independent_observation(stack):
    base, _, db = stack
    now = datetime.now(timezone.utc)
    issue = now - timedelta(hours=8)
    end = now - timedelta(hours=2)
    col = db.forecast_verifications
    col.insert_one({"region_id": "legacy", "verification_status": "HIT"})
    empty = requests.get(base + "/api/global-prediction/verification-metrics", timeout=10).json()
    assert empty["critical_success_index"] is None and empty["hit_rate"] is None
    for region in ("future", "external-alert", "timely-gauge", "out-of-window"):
        col.insert_one({
            "region_id": region,
            "forecast_timestamp": issue,
            "target_horizon_time": now + timedelta(hours=2) if region == "future" else end,
            "verification_status": "PENDING",
            "predicted": {"risk_score": 60},
        })
    db.global_predictions.insert_one({"timestamp": now, "geojson": {"features": [
        {"properties": {"id": "external-alert", "gdacs_alert": {"alertlevel": "RED"}}},
        {"properties": {"id": "timely-gauge", "in_situ_gauge_flood": True,
                        "in_situ_gauge_observed_at_utc": (end - timedelta(minutes=30)).isoformat()}},
        {"properties": {"id": "out-of-window", "in_situ_gauge_flood": True,
                        "in_situ_gauge_observed_at_utc": now.isoformat()}},
    ]}})
    result = post(base, "global-prediction/verify", {})
    assert result.status_code == 200, result.text
    records = {row["region_id"]: row["verification_status"] for row in col.find({})}
    assert records["future"] == "PENDING"
    assert records["external-alert"] == records["out-of-window"] == "DATA_UNAVAILABLE"
    assert records["timely-gauge"] == "HIT"
    assert result.json()["metrics"]["total_evaluated"] == 1


def test_candidate_builders_do_not_substitute_a_risk_index_for_probability(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "disaster-ai-api"))
    from global_mesh.alerting.alert_candidates import build_alert_candidates, build_candidates_from_region_records
    from global_mesh.data_ingestion import _valid_time_freshness

    state = candidate("test-cell", peak_risk_score=74.5, flood_occurrence_probability=0.097,
                      gru_susceptibility_score=0.097, probability_source=None)
    issue = datetime.now(timezone.utc).isoformat()
    validation = {"model_trained": True, "model_validated": True, "model_auc": 0.89}

    def build_both(region):
        result = {"timestamp": issue, "top_emerging_regions": [region]}
        return [
            build_alert_candidates(result, **validation)[0],
            build_candidates_from_region_records([region], **validation)[0],
        ]

    for material in build_both(state):
        assert material["risk_tier"] == "WARNING"
        assert material["risk_tier_source"] == "physical_risk_index"
        assert material["predicted_flood_probability"] is None
        assert material["peak_risk_score"] == 74.5
        assert material["gru_susceptibility_score"] == 0.097
        assert not material["trust_flag"]

    trusted = {**state, "probability_source": "validated_flood_onset_forecast",
               "flood_occurrence_probability": 0.753}
    for material in build_both(trusted):
        assert material["predicted_flood_probability"] == 0.753
        assert material["trust_flag"]
    trusted["freshness"]["glofas_forecast"] = _valid_time_freshness(
        "glofas_forecast", issue, datetime.now(timezone.utc)
    )
    assert trusted["freshness"]["glofas_forecast"]["timestamps"]["forecast_issue_time"] is None
    assert all(not material["trust_flag"] for material in build_both(trusted))
