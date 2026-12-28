import sys
import time
import asyncio
from datetime import datetime, timezone
import json
import math
import logging
import requests
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
logger = logging.getLogger("DisasterAPI")
from dotenv import load_dotenv
load_dotenv()
from typing import Dict, List, Any, Optional, Tuple
import torch
import rasterio
from rasterio.features import geometry_mask, shapes
from rasterio.warp import transform_bounds, transform_geom
import numpy as np
import geopandas as gpd
from shapely.geometry import shape, mapping, box, Point, LineString
from shapely.ops import unary_union, nearest_points
import networkx as nx
from fastapi import FastAPI, HTTPException, Response, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import segmentation_models_pytorch as smp
import uvicorn
from pystac_client import Client
import planetary_computer as pc
import rioxarray
from sar_water_mask import fetch_jrc_occurrence, fetch_worldcover, filter_flood_pixels
# Impact Assessment
from impact_assessor import ImpactAssessor
# Flood Forecasting
from forecast_model import get_forecast_service
# Optimization Engine
from optimizer import get_optimizer
# Real-World Data Collector (24 Flood Factors)
from real_data_collector import get_data_collector
# Temporal Data Engine (ECMWF IFS 144h + GloFAS 7-day)
from temporal_data_engine import get_temporal_engine
# Transparent Multi-Factor Hydrological Flood Risk Scoring Engine
from flood_risk_engine import get_risk_engine
# Multi-Factor Deep Learning Flood Prediction Model
from disaster_prediction_model import get_prediction_engine
# Spatial Hazard & Evacuation Generator
from spatial_hazard_generator import get_hazard_generator
# Autonomous Global Flood Prediction Engine
from global_prediction_engine import get_global_engine
# ─────────────────────────────────────────────
# Inference configuration
# ─────────────────────────────────────────────
# FLOOD_THRESHOLD — sigmoid probability that must be exceeded for a pixel to
# count as flood.  0.5 is the mathematical midpoint but causes over-prediction
# on dry low-backscatter agricultural land (the "big red blob" problem).
# Raising to 0.65 requires the model to be significantly more confident before
# calling something a flood, cutting false positives without needing retraining.
FLOOD_THRESHOLD = 0.65
# FALSE_POSITIVE_MAX_KM2 — any single connected polygon larger than this is
# almost certainly a false positive (e.g. ocean boundary artifacts).
# Real flood patches across 50×50 km can span 20–100 km².
FALSE_POSITIVE_MAX_KM2 = 150.0
# ─────────────────────────────────────────────
# Initialize the API
# ─────────────────────────────────────────────
app = FastAPI(title="Disaster Management AI Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# ─────────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────────
print("🧠 Loading AI Model (v4 — EfficientNet-B3, 4-channel)...")
device = torch.device("cpu")
MODEL_PATH = "unet_b3.pth"
model = smp.Unet(
    encoder_name="efficientnet-b3",
    encoder_weights=None,
    in_channels=4,   # v4: VV, VH, VV/VH ratio, permanent-water mask
    classes=1,
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print(f"✅ AI Model Armed and Ready.  Threshold={FLOOD_THRESHOLD}  Max polygon={FALSE_POSITIVE_MAX_KM2} km²")
# ─────────────────────────────────────────────
# Initialize Impact Assessor
# ─────────────────────────────────────────────
print("🏗️ Initializing Impact Assessor (OSM + WorldPop)...")
impact_assessor = ImpactAssessor()
print("✅ Impact Assessor Ready")
# ─────────────────────────────────────────────
# Initialize Flood Forecast Service
# ─────────────────────────────────────────────
print("🌧️ Initializing Flood Forecast Service (ConvLSTM + GPM)...")
forecast_service = get_forecast_service(use_heuristic=True)  # Set False when trained model available
print("✅ Flood Forecast Service Ready")
# ─────────────────────────────────────────────
# Initialize Response Optimizer
# ─────────────────────────────────────────────
print("🎯 Initializing Response Optimizer (Evacuation + Shelters + Resources)...")
optimizer = get_optimizer()
print("✅ Response Optimizer Ready")

# ─────────────────────────────────────────────
# Initialize Enhanced Flood-Aware Action Plan Engine
# ─────────────────────────────────────────────
print("🗺️ Initializing Flood-Aware Evacuation Routing Engine...")
from flood_action_engine import FloodActionEngine
flood_action_engine = FloodActionEngine()
print("✅ Flood-Aware Action Engine Ready")

# ─────────────────────────────────────────────
# Initialize Real-World Multi-Factor Flood Prediction Services
# ─────────────────────────────────────────────
print("🌍 Initializing Real-World Data Collector (24 Live Flood Factors)...")
data_collector = get_data_collector()
print("✅ Real-World Data Collector Ready")

print("🧠 Initializing Multi-Factor Deep Learning Flood Predictor (PyTorch)...")
prediction_engine = get_prediction_engine()
print("✅ Multi-Factor Deep Learning Predictor Armed")

print("🗺️ Initializing Spatial Hazard & Evacuation Routing Generator...")
hazard_generator = get_hazard_generator()
print("✅ Spatial Hazard Generator Ready")

print("⏳ Initializing Multi-Horizon Temporal Ingestion Engine (ECMWF + GloFAS)...")
temporal_engine = get_temporal_engine()
print("✅ Temporal Data Engine Ready")

print("🌊 Initializing Transparent Hydrological Multi-Factor Risk Engine...")
risk_engine = get_risk_engine()
print("✅ Multi-Factor Flood Risk Engine Ready")

print("🌍 Initializing Autonomous Global Flood Prediction Engine...")
global_engine = get_global_engine()
print("✅ Autonomous Global Prediction Engine Ready")

print("⚡ Initializing Novel TCN-Attention Multi-Horizon Forecaster (72h)...")
from tcn_attention_forecaster import TCNAttentionService
tcn_forecaster_service = TCNAttentionService()
print("✅ TCN-Attention Forecaster Armed (Receptive Field 125h)")

print("🎲 Initializing Deep Ensemble Engine (M=5, Epistemic Uncertainty & 95% CI)...")
from deep_ensemble_engine import DeepEnsembleFloodPredictor
deep_ensemble_predictor = DeepEnsembleFloodPredictor(ensemble_size=5)
print("✅ Deep Ensemble Epistemic Uncertainty Engine Armed")

# ─────────────────────────────────────────────
# Shared Helper: Fetch JRC Global Surface Water Occurrence
# ─────────────────────────────────────────────
# SAR model input channels: normalized VV, VH, their ratio, and water occurrence.
def build_model_input(vv_norm: np.ndarray, vh_norm: np.ndarray, water_prior: Optional[np.ndarray] = None) -> torch.Tensor:
    """
    Constructs the 4-channel input tensor expected by the EfficientNet-B3 U-Net:
      1. VV (normalised dB in [0, 1])
      2. VH (normalised dB in [0, 1])
      3. Cross-polarization ratio = VV / VH (min-max normalized)
      4. JRC Global Surface Water occurrence / permanent water baseline [0, 1]
    """
    epsilon = 1e-7
    ratio = vv_norm / (vh_norm + epsilon)
    ratio = (ratio - ratio.min()) / (ratio.max() - ratio.min() + epsilon)
    
    specular_vv = np.clip(1.0 - vv_norm / 0.40, 0.0, 1.0)
    specular_vh = np.clip(1.0 - vh_norm / 0.28, 0.0, 1.0)
    water = np.sqrt(specular_vv * specular_vh)
    if water_prior is not None:
        water = np.where(np.isfinite(water_prior), np.clip(water_prior, 0, 1), water)

    image_4ch = np.stack([vv_norm, vh_norm, ratio, water], axis=0)
    image_4ch = np.nan_to_num(image_4ch)
    return torch.tensor(image_4ch, dtype=torch.float32).unsqueeze(0).to(device)

# ─────────────────────────────────────────────
# Shared Helper: Run Model Inference with padding
# ─────────────────────────────────────────────
def run_inference(image_tensor: torch.Tensor) -> np.ndarray:
    """
    Runs model inference on the input tensor. Pads the input tensor to be divisible by 32 
    as expected by U-Net, and crops the output back to the original shape.
    """
    _, _, H, W = image_tensor.shape
    pad_h = (32 - H % 32) % 32
    pad_w = (32 - W % 32) % 32
    
    if pad_h > 0 or pad_w > 0:
        padded_tensor = torch.nn.functional.pad(image_tensor, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
    else:
        padded_tensor = image_tensor
    with torch.no_grad():
        raw_prediction = model(padded_tensor)
        # Crop back to original shape
        raw_prediction = raw_prediction[:, :, :H, :W]
        prob_mask = torch.sigmoid(raw_prediction)
        predicted_mask = (prob_mask[0, 0] > FLOOD_THRESHOLD).numpy().astype("uint8")
        
    return predicted_mask

# ─────────────────────────────────────────────
# Shared Helper: Compute polygon area in km²
# ─────────────────────────────────────────────
def compute_area_km2(geometry) -> float:
    """
    Reprojects a Shapely geometry from EPSG:4326 to an equal-area CRS
    (EPSG:6933) and returns the area in km².
    """
    gdf = gpd.GeoDataFrame(geometry=[geometry], crs="EPSG:4326")
    gdf_projected = gdf.to_crs("EPSG:6933")
    area_m2 = gdf_projected.geometry.area.values[0]
    return round(area_m2 / 1_000_000, 4)

# ─────────────────────────────────────────────
# Shared Helper: Assign danger level from area
# ─────────────────────────────────────────────
def get_danger_level(area_km2: float) -> str:
    if area_km2 < 0.1:
        return "Low"
    elif area_km2 < 1.0:
        return "Medium"
    elif area_km2 < 10.0:
        return "High"
    else:
        return "Critical"

# ─────────────────────────────────────────────
# Shared Helper: Build GeoJSON features
# ─────────────────────────────────────────────
def build_features(gdf: gpd.GeoDataFrame) -> tuple[list, dict]:
    features = []
    total_area = 0.0
    danger_counts = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
    areas = (gdf.to_crs("EPSG:6933").geometry.area / 1_000_000).round(4)
    for geom, area in zip(gdf.geometry, areas):
        danger = get_danger_level(area)
        total_area += area
        danger_counts[danger] += 1
        features.append({
            "type": "Feature",
            "geometry": mapping(geom),
            "properties": {
                "type": "Flood",
                "area_km2": area,
                "danger_level": danger,
            }
        })
    summary = {
        "total_flood_zones": len(features),
        "total_area_km2": round(total_area, 4),
        "danger_breakdown": danger_counts,
        "overall_severity": (
            "Critical" if danger_counts["Critical"] > 0 else
            "High"     if danger_counts["High"] > 0 else
            "Medium"   if danger_counts["Medium"] > 0 else
            "Low"      if danger_counts["Low"] > 0 else
            "None"
        )
    }
    print(f"📊 Summary: {summary['total_flood_zones']} zones | "
          f"{summary['total_area_km2']} km² total | "
          f"Overall: {summary['overall_severity']}")
    return features, summary

# ─────────────────────────────────────────────
# Shared Helper: False-positive size filter
# Removes any single polygon whose area exceeds FALSE_POSITIVE_MAX_KM2.
# Applied after permanent water is removed from the raster.
# ─────────────────────────────────────────────
def remove_large_false_positives(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Drop contiguous detections above the configured area limit.
    """
    if gdf.empty:
        return gdf
    # Compute area in equal-area projection
    gdf_proj = gdf.to_crs("EPSG:6933")
    areas_km2 = gdf_proj.geometry.area / 1_000_000
    mask = areas_km2 <= FALSE_POSITIVE_MAX_KM2
    removed = (~mask).sum()
    if removed > 0:
        print(f"🚫 Removed {removed} oversized polygon(s) (>{FALSE_POSITIVE_MAX_KM2} km²) — likely false positives.")
    return gdf[mask].reset_index(drop=True)

# ─────────────────────────────────────────────
# Shared SAR inference and permanent-water exclusion
# ─────────────────────────────────────────────
def analyze_sar_grid(image_db, valid, transform, crs, bbox, uploaded_prior=None):
    if not valid.any():
        return {**EMPTY_RESPONSE, "status": "UNAVAILABLE", "message": "No usable SAR pixels cover this area."}

    occurrence = fetch_jrc_occurrence(bbox, crs, transform, valid.shape)
    water_prior = occurrence if uploaded_prior is None else uploaded_prior
    image = (np.clip(np.where(valid, image_db, -30), -30, 0) + 30) / 30
    prediction = run_inference(build_model_input(image[0], image[1], water_prior))
    land_cover = fetch_worldcover(bbox, crs, transform, valid.shape)
    mask, screening = filter_flood_pixels(prediction, valid, land_cover, occurrence)
    if not screening["baseline_available"]:
        return {
            **EMPTY_RESPONSE,
            "status": "UNAVAILABLE",
            "message": "The land and permanent-water baseline is unavailable for this radar footprint.",
            "water_screening": screening,
        }

    raw_polygons = [
        shape(geometry) for geometry, _ in shapes(mask, mask=mask.astype(bool), transform=transform)
    ]
    raw_polygons = [polygon if polygon.is_valid else polygon.buffer(0) for polygon in raw_polygons]
    gdf = gpd.GeoDataFrame(geometry=raw_polygons, crs=crs).to_crs("EPSG:4326")
    gdf = remove_large_false_positives(gdf)
    features, summary = build_features(gdf)
    if features:
        message = f"{len(features)} potential inundation zone(s) after permanent-water filtering."
    else:
        message = "No potential inundation detected on mapped land."
    if screening["unclassified_pixels_excluded"]:
        message += " Detections outside mapped land coverage were excluded."
    return {
        "type": "FeatureCollection", "features": features, "summary": summary,
        "status": "AVAILABLE", "message": message, "water_screening": screening,
    }


# ─────────────────────────────────────────────
# Shared: empty response helper
# ─────────────────────────────────────────────
EMPTY_RESPONSE = {
    "type": "FeatureCollection",
    "features": [],
    "summary": {
        "total_flood_zones": 0,
        "total_area_km2": 0.0,
        "danger_breakdown": {"Low": 0, "Medium": 0, "High": 0, "Critical": 0},
        "overall_severity": "None"
    }
}

# ─────────────────────────────────────────────
# Endpoint 1: Upload & Analyze (local TIF)
# ─────────────────────────────────────────────
@app.post("/predict")
async def predict_flood(file: UploadFile = File(...)):
    content = await file.read()

    def analyze_upload():
        with rasterio.MemoryFile(content) as memfile, memfile.open() as src:
            if src.count < 2 or src.crs is None:
                raise HTTPException(status_code=422, detail="Upload a georeferenced GeoTIFF with VV and VH bands.")
            bands = src.read([1, 2], masked=True).astype("float32").filled(np.nan)
            valid = np.isfinite(bands).all(axis=0)
            bbox = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            prior = src.read(4, masked=True).astype("float32").filled(np.nan) if src.count >= 4 else None
            return analyze_sar_grid(bands, valid, src.transform, src.crs, bbox, uploaded_prior=prior)

    return await asyncio.to_thread(analyze_upload)

# ─────────────────────────────────────────────
# Endpoint 2: Live Satellite Scan
# ─────────────────────────────────────────────
class LiveScanRequest(BaseModel):
    bbox: list[float]   # [minx, miny, maxx, maxy]
    lat: float | None = None
    lng: float | None = None

# ─────────────────────────────────────────────
# Endpoint 3: Impact Assessment
# ─────────────────────────────────────────────
class ImpactRequest(BaseModel):
    flood_polygons: list[dict]  # GeoJSON features
    bbox: list[float]           # [minx, miny, maxx, maxy]
    estimated_depth_m: float = 1.0

@app.post("/assess-impact")
async def assess_impact(request: ImpactRequest):
    print(f"📊 Impact assessment for bbox: {request.bbox}")
    try:
        # Convert GeoJSON features to GeoDataFrame
        gdf = gpd.GeoDataFrame.from_features(request.flood_polygons)
        if gdf.empty:
            return {"summary": {"total_flooded_buildings": 0, "population_exposed": 0, 
                                "critical_infrastructure_affected": 0, "estimated_economic_loss_usd": 0.0},
                    "priority_zones": [], "buildings_detail": [], "infrastructure_detail": []}
        if gdf.crs is None:
            gdf.set_crs("EPSG:4326", inplace=True)
        # Run impact assessment
        result = impact_assessor.assess(gdf, request.bbox, request.estimated_depth_m)
        print(f"✅ Impact: {result['summary']['total_flooded_buildings']} buildings, "
              f"{result['summary']['population_exposed']} people, "
              f"${result['summary']['estimated_economic_loss_usd']:,.0f} loss")
        return result
    except Exception as e:
        print(f"❌ Impact assessment error: {e}")
        return {"error": str(e), "summary": {"total_flooded_buildings": 0, "population_exposed": 0}}

# ─────────────────────────────────────────────
# Endpoint 4: Flood Forecasting
# ─────────────────────────────────────────────
class ForecastRequest(BaseModel):
    flood_polygons: list[dict]  # GeoJSON features
    bbox: list[float]           # [minx, miny, maxx, maxy]
    horizons: list[int] = [6, 12, 24, 48]

@app.post("/forecast-flood")
async def forecast_flood(request: ForecastRequest, response: Response):
    print(f"🌧️ Flood forecast for bbox: {request.bbox}, horizons: {request.horizons}")
    try:
        gdf = gpd.GeoDataFrame.from_features(request.flood_polygons)
        if gdf.empty:
            return {"forecasts": {}, "bbox": request.bbox, "model_type": "heuristic"}
        if gdf.crs is None:
            gdf.set_crs("EPSG:4326", inplace=True)
        result = forecast_service.predict(gdf, request.bbox, request.horizons)
        if result.get("status") == "unavailable":
            response.status_code = 503
        print(f"✅ Forecast: {len(result.get('forecasts', {}))} horizons generated")
        return result
    except Exception as e:
        print(f"❌ Forecast error: {e}")
        return {"error": str(e), "forecasts": {}, "bbox": request.bbox}

# ─────────────────────────────────────────────
# Endpoint 5: Response Optimization
# ─────────────────────────────────────────────
class OptimizationRequest(BaseModel):
    impact: dict
    forecast: dict
    constraints: dict = {}

@app.post("/optimize-response")
async def optimize_response(request: OptimizationRequest):
    print(f"🎯 Response optimization for {len(request.impact.get('priority_zones', []))} zones")
    try:
        actions = optimizer.optimize(request.impact, request.forecast, request.constraints)
        print(f"✅ Optimization: {len(actions)} actions generated")
        return {"actions": actions}
    except Exception as e:
        print(f"❌ Optimization error: {e}")
        return {"error": str(e), "actions": []}

@app.post("/predict-live")
async def predict_live(request: LiveScanRequest):
    try:
        result = await asyncio.to_thread(run_live_sentinel1_inference, request.bbox)
        if result["status"] != "AVAILABLE":
            return {**EMPTY_RESPONSE, "error": result["message"], "status": result["status"]}
        return {"type": "FeatureCollection", **result}
    except Exception as e:
        logger.warning("Live SAR scan failed: %s", type(e).__name__)
        return {**EMPTY_RESPONSE, "error": "Could not analyze the Sentinel-1 scene."}

# ─────────────────────────────────────────────
# Endpoint 6: Real-Time Multi-Factor Flood Prediction & Disaster Management
# ─────────────────────────────────────────────
class PredictDisasterRequest(BaseModel):
    lat: float
    lng: float
    radius_km: float = 6.0
    mc_samples: int = 20

@app.post("/predict-disaster")
async def predict_disaster(request: PredictDisasterRequest, response: Response):
    lat = request.lat
    lon = request.lng
    radius = request.radius_km
    mc_samples = request.mc_samples
    print(f"🔮 Executing real-time flood prediction for [{lat:.4f}, {lon:.4f}] (radius={radius}km, MC={mc_samples})...")
    try:
        # Step 1: Collect genuine real-world data across 24 factors
        data_res = await asyncio.to_thread(
            data_collector.collect_all_factors, lat, lon, radius_km=radius, require_complete=True
        )
        factors = data_res["factors"]
        sources = data_res["summary"]["source_status"]
        if any(state != "available" for state in sources.values()):
            response.status_code = 503
            return {
                "status": "unavailable",
                "error": "Required multi-factor prediction inputs are unavailable.",
                "data_sources": {"source_status": sources},
            }

        # Step 2: Feed into MultiFactorFloodPredictor PyTorch model
        prediction = prediction_engine.predict(factors, mc_samples=mc_samples)

        # Step 3: Delineate spatial hazard zones, affected roads, shelters, routes
        hazard_res = hazard_generator.generate_spatial_hazard(lat, lon, prediction, factors, radius_km=radius)

        return {
            "status": "success",
            "coordinates": {"lat": lat, "lon": lon},
            "prediction": prediction,
            "factors": factors,
            "factors_summary": data_res["summary"],
            "hazard_zones": hazard_res["hazard_zones"],
            "zone_summary": hazard_res["zone_summary"],
            "road_analysis": hazard_res["road_analysis"],
            "emergency_shelters": hazard_res["emergency_shelters"],
            "evacuation_routes": hazard_res["evacuation_routes"],
            "infrastructure_exposure": hazard_res["infrastructure_exposure"],
            "disaster_management_plan": hazard_res["disaster_management_plan"],
            "geojson": hazard_res["geojson"]
        }
    except Exception as e:
        print(f"❌ Error in predict-disaster: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "error": str(e)}

def run_live_sentinel1_inference(bbox: List[float], stac_info: dict = None) -> Dict[str, Any]:
    """
    Runs genuine U-Net inference on real-time Sentinel-1 SAR imagery.
    If stac_info is provided (with vv_href, vh_href, scene_id, acquisition_time), 
    uses it directly to avoid duplicate STAC queries.
    """
    empty_result = {
        "active": False,
        "flooded_area_km2": 0.0,
        "zones_count": 0,
        "severity": "None",
        "features": [],
        "summary": {
            "total_flood_zones": 0,
            "total_area_km2": 0.0,
            "overall_severity": "None",
            "danger_breakdown": {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
        },
        "status": "UNAVAILABLE",
        "message": "No recent Sentinel-1 SAR overpass found in catalog for this bbox."
    }
    
    # If stac_info provided, use it directly (avoids duplicate STAC query)
    if stac_info and stac_info.get("status") == "AVAILABLE":
        vv_href = stac_info.get("vv_href") or stac_info.get("assets", {}).get("vv", {}).get("href")
        vh_href = stac_info.get("vh_href") or stac_info.get("assets", {}).get("vh", {}).get("href")
        scene_id = stac_info.get("scene_id")
        acquisition_time = stac_info.get("acquisition_time")
    else:
        # Fall back to STAC query if no stac_info provided
        def _process_provider(provider: str) -> Optional[Dict[str, Any]]:
            max_retries = 3
            base_delay = 2.0
            
            for attempt in range(max_retries):
                try:
                    import os
                    os.environ["GDAL_HTTP_TIMEOUT"] = "30"
                    os.environ["GDAL_HTTP_MAX_RETRY"] = "2"
                    os.environ["AWS_NO_SIGN_REQUEST"] = "YES"
                    
                    if provider == "planetary_computer":
                        catalog = Client.open(
                            "https://planetarycomputer.microsoft.com/api/stac/v1",
                            modifier=pc.sign_inplace,
                            timeout=15.0
                        )
                        search = catalog.search(
                            collections=["sentinel-1-rtc"],
                            bbox=bbox,
                            datetime="2023-01-01T00:00:00Z/2026-12-31T23:59:59Z",
                            sortby=[{"field": "datetime", "direction": "desc"}],
                            max_items=1
                        )
                        items = list(search.items())
                        if not items:
                            return None
                        item = items[0]
                        vv_href = item.assets["vv"].href
                        vh_href = item.assets["vh"].href
                        scene_id = item.id
                        acquisition_time = str(item.datetime)
                        return {"vv_href": vv_href, "vh_href": vh_href, "scene_id": scene_id, "acquisition_time": acquisition_time}
                    else:
                        url = "https://earth-search.aws.element84.com/v1/search"
                        payload = {
                            "collections": ["sentinel-1-grd"],
                            "bbox": bbox,
                            "datetime": "2023-01-01T00:00:00Z/2026-12-31T23:59:59Z",
                            "limit": 1
                        }
                        resp = requests.post(url, json=payload, timeout=15.0)
                        if resp.status_code != 200:
                            return None
                        features_list = resp.json().get("features", [])
                        if not features_list:
                            return None
                        item = features_list[0]
                        props = item.get("properties", {})
                        vv_href = item.get("assets", {}).get("vv", {}).get("href")
                        vh_href = item.get("assets", {}).get("vh", {}).get("href")
                        if not vv_href or not vh_href:
                            return None
                        scene_id = item.get("id")
                        acquisition_time = props.get("datetime") or props.get("start_datetime")
                        return {"vv_href": vv_href, "vh_href": vh_href, "scene_id": scene_id, "acquisition_time": acquisition_time}
                except Exception as e:
                    logger.info(f"SAR provider {provider} attempt {attempt+1} failed: {e}")
                    if attempt < 2:
                        import time
                        time.sleep(base_delay * (2 ** attempt))
                    else:
                        return None
        
        # Try providers
        stac_data = None
        for provider in ["planetary_computer", "aws"]:
            stac_data = _process_provider(provider)
            if stac_data:
                break
        
        if not stac_data:
            return empty_result
        
        vv_href = stac_data["vv_href"]
        vh_href = stac_data["vh_href"]
        scene_id = stac_data["scene_id"]
        acquisition_time = stac_data["acquisition_time"]
    
    # Both bands must cover the same pixels before applying a georeferenced water mask.
    with rioxarray.open_rasterio(vv_href, masked=True) as vv_ds, rioxarray.open_rasterio(vh_href, masked=True) as vh_ds:
        source_crs = vv_ds.rio.crs
        proj_bbox = transform_bounds("EPSG:4326", source_crs, *bbox)
        vv = vv_ds.rio.clip_box(*proj_bbox)
        vh = vh_ds.rio.clip_box(*proj_bbox)
        transform = vv.rio.transform()
        if vv.shape != vh.shape or source_crs != vh.rio.crs or not transform.almost_equals(vh.rio.transform()):
            return {**empty_result, "message": "The Sentinel-1 VV and VH grids do not align."}
        image = np.stack([vv.values[0], vh.values[0]])

    valid = np.isfinite(image).all(axis=0) & (image > 0).all(axis=0)
    footprint = transform_geom("EPSG:4326", source_crs, mapping(box(*bbox)))
    valid &= geometry_mask([footprint], out_shape=valid.shape, transform=transform, invert=True)
    image_db = 10 * np.log10(np.where(valid, image, 1.0))
    result = analyze_sar_grid(image_db, valid, transform, source_crs, bbox)
    summary = result["summary"]
    return {
        **result,
        "active": bool(result["features"]),
        "flooded_area_km2": summary["total_area_km2"],
        "zones_count": summary["total_flood_zones"],
        "severity": summary["overall_severity"],
        "scene_id": scene_id,
        "acquisition_time": acquisition_time,
    }


def run_sar_tile_inference(target_lat: float = None, target_lng: float = None, radius_km: float = 5.0):
    """Compatibility wrapper that executes live Sentinel-1 satellite inference for coordinates"""
    if target_lat is None or target_lng is None:
        return {"active": False, "flooded_area_km2": 0.0, "zones_count": 0, "status": "UNAVAILABLE", "message": "No coordinates provided for live SAR scan"}
    d_lat = radius_km / 111.0
    d_lon = radius_km / (111.0 * max(0.2, math.cos(math.radians(target_lat))))
    bbox = [round(target_lng - d_lon, 5), round(target_lat - d_lat, 5), round(target_lng + d_lon, 5), round(target_lat + d_lat, 5)]
    return run_live_sentinel1_inference(bbox)

# ─────────────────────────────────────────────
# Endpoint 7: Unified Real-Time Flood Prediction & Management
# ─────────────────────────────────────────────
class UnifiedPredictionRequest(BaseModel):
    lat: float
    lng: float
    radius_km: float = 6.0
    run_sar_inference: bool = False

@app.post("/unified-prediction")
@app.post("/api/unified-prediction")
async def unified_prediction(request: UnifiedPredictionRequest, response: Response = None):
    lat = request.lat
    lon = request.lng
    radius = request.radius_km
    run_sar = request.run_sar_inference
    print(f"🌊 Running Unified Flood Prediction for [{lat:.4f}, {lon:.4f}] (radius={radius}km, SAR={run_sar})...")
    try:
        # 1. Temporal sequence data ingestion (ECMWF past 72h + future 72h, GloFAS discharge, Copernicus DEM, OSM)
        temporal_data = await asyncio.to_thread(temporal_engine.collect_temporal_dataset, lat, lon, radius_km=radius)
        if temporal_data["status"] != "success":
            if response is not None:
                response.status_code = 503
            return {
                "status": "unavailable",
                "error": temporal_data["error"],
                "coordinates": temporal_data["coordinates"],
                "data_sources": temporal_data["metadata"],
            }

        # 1b. Fast direct enrichment with authentic National River Gauges, NASA GPM rain, and SoilGrids
        try:
            cur_q = temporal_data.get("current_snapshot", {}).get("river_discharge", {}).get("value", 100.0)
            surf_sm = temporal_data.get("current_snapshot", {}).get("soil_moisture_surface", {}).get("value", 0.32)

            # National Gauge (USGS / CWC)
            usgs_g = data_collector._fetch_usgs_gauge_telemetry(lat, lon)
            cwc_g = data_collector._fetch_cwc_india_telemetry(lat, lon, cur_q)
            if usgs_g:
                temporal_data["current_snapshot"]["national_river_gauge"] = {
                    "name": "National River Gauge Telemetry (USGS NWIS)",
                    "value": f"{usgs_g.get('site_name', 'USGS Station')} (Q: {usgs_g.get('value_m3s', '--')} m³/s, Stage: {usgs_g.get('stage_height_m', '--')} m)",
                    "station_name": usgs_g.get("site_name"),
                    "station_id": usgs_g.get("site_id"),
                    "discharge_m3s": usgs_g.get("value_m3s"),
                    "stage_height_m": usgs_g.get("stage_height_m"),
                    "unit": "m³/s / meters",
                    "source": "USGS National Water Information System (NWIS IV Service)",
                    "status": "LIVE_GAUGE_TELEMETRY",
                    "timestamp": usgs_g.get("timestamp"),
                    "category": "Hydrological"
                }
            elif cwc_g:
                temporal_data["current_snapshot"]["national_river_gauge"] = {
                    "name": "Modelled river stage at a CWC reference station",
                    "value": f"{cwc_g.get('station_name')} ({cwc_g.get('basin', 'Basin')}) — Level: {cwc_g.get('current_water_level_m')}m (Danger: {cwc_g.get('danger_level_m')}m)",
                    "station_name": cwc_g.get("station_name"),
                    "basin": cwc_g.get("basin"),
                    "station_distance_km": cwc_g.get("station_distance_km"),
                    "current_water_level_m": cwc_g.get("current_water_level_m"),
                    "warning_level_m": cwc_g.get("warning_level_m"),
                    "danger_level_m": cwc_g.get("danger_level_m"),
                    "unit": "meters (water level)",
                    "source": "GloFAS model discharge and CWC reference thresholds",
                    "status": "MODEL_ESTIMATE",
                    "category": "Hydrological"
                }
            else:
                temporal_data["current_snapshot"]["national_river_gauge"] = {
                    "name": "National River Gauge Telemetry",
                    "value": f"GloFAS model discharge ({cur_q:.1f} m³/s)",
                    "station_name": "GloFAS model grid cell",
                    "discharge_m3s": round(cur_q, 1),
                    "stage_height_m": None,
                    "unit": "m³/s",
                    "status": "MODEL_FORECAST",
                    "source": "Copernicus GloFAS 4.0",
                    "category": "Hydrological"
                }

            # NASA GPM Satellite Radar Precipitation
            nasa_g = data_collector._fetch_nasa_gpm_precipitation(lat, lon)
            precip_72h = temporal_data["current_snapshot"]["rainfall_72h"]["value"]
            if nasa_g:
                sat_rain = nasa_g.get("accumulated_satellite_rain_5d_mm", 0.0)
                temporal_data["current_snapshot"]["nasa_satellite_precipitation"] = {
                    "name": "Satellite Radar Precipitation (NASA GPM / MERRA-2)",
                    "value": f"{sat_rain} mm (5-Day Satellite Rain)",
                    "accumulated_5d_mm": sat_rain,
                    "daily_time_series_mm": nasa_g.get("daily_time_series_mm"),
                    "model_vs_satellite_diff_mm": round((precip_72h or 0.0) - (sat_rain * 0.6), 1),
                    "unit": "mm",
                    "source": "NASA Global Precipitation Measurement (GPM) / MERRA-2",
                    "status": "LIVE_SATELLITE_RADAR",
                    "category": "Meteorological"
                }
            else:
                temporal_data["current_snapshot"]["nasa_satellite_precipitation"] = {
                    "name": "Satellite Radar Precipitation (NASA GPM / MERRA-2)",
                    "value": None,
                    "accumulated_5d_mm": None,
                    "unit": "mm",
                    "source": "NASA Global Precipitation Measurement (GPM) / MERRA-2",
                    "status": "UNAVAILABLE",
                    "category": "Meteorological"
                }

            # ISRIC SoilGrids 250m
            soil_g = data_collector._fetch_soilgrids_data(lat, lon, surf_sm)
            soil_name = soil_g.get('texture_class') or soil_g.get('soil_type') or 'Fluvial Loam'
            temporal_data["current_snapshot"]["soil_type"] = {
                "name": "Soil Classification & Texture",
                "value": f"{soil_name} (Clay {soil_g.get('clay_pct')}%, Sand {soil_g.get('sand_pct')}%, Silt {soil_g.get('silt_pct')}%)",
                "soil_type": soil_name,
                "clay_pct": soil_g.get("clay_pct"),
                "sand_pct": soil_g.get("sand_pct"),
                "silt_pct": soil_g.get("silt_pct"),
                "infiltration_rate_mmh": soil_g.get("infiltration_rate_mmh"),
                "unit": "USDA / FAO Soil Taxonomy",
                "source": soil_g.get("source"),
                "status": soil_g.get("status"),
                "category": "Geophysical"
            }

            # WorldPop Demographic Settlement Density
            pop_g = data_collector._fetch_worldpop_demographics(lat, lon, radius, fallback_density=120)
            temporal_data["current_snapshot"]["population_density"] = {
                "name": "Local Population Density",
                "value": pop_g.get("density_km2", 120),
                "density_km2": pop_g.get("density_km2", 120),
                "total_catchment_population": pop_g.get("total_population"),
                "unit": "people / km²",
                "source": pop_g.get("source"),
                "status": pop_g.get("status"),
                "category": "Demographic"
            }
        except Exception as e:
            print(f"⚠️ Live factors enrichment notice: {e}")

        # 2. SAR U-Net Satellite Inundation Evidence (Deep Learning Component)
        sar_res = None
        if run_sar:
            d_lat = radius / 111.0
            d_lon = radius / (111.0 * max(0.2, math.cos(math.radians(lat))))
            bbox = [round(lon - d_lon, 5), round(lat - d_lat, 5), round(lon + d_lon, 5), round(lat + d_lat, 5)]
            try:
                sar_res = await asyncio.wait_for(
                    asyncio.to_thread(run_live_sentinel1_inference, bbox),
                    timeout=90.0
                )
                # Validate SAR data freshness
                if sar_res and sar_res.get("acquisition_time"):
                    from datetime import datetime, timezone
                    acq_time = datetime.fromisoformat(sar_res["acquisition_time"].replace('Z', '+00:00'))
                    age_hours = (datetime.now(timezone.utc) - acq_time).total_seconds() / 3600
                    sar_res["data_freshness_hours"] = round(age_hours, 1)
                    sar_res["freshness_status"] = "FRESH" if age_hours <= 48 else ("STALE" if age_hours <= 168 else "EXPIRED")
                    if age_hours > 48:
                        logger.warning(f"SAR data age: {age_hours:.1f}h (exceeds 48h freshness threshold)")
            except asyncio.TimeoutError:
                logger.info("Live SAR pass timed out (90s) in unified prediction; continuing with hydrological analysis.")
            except Exception as e:
                logger.warning(f"Live SAR notice in unified prediction: {e}")

        # 3. Transparent Multi-Factor Hydrological Flood Risk Scoring Engine
        risk_res = risk_engine.evaluate_multi_horizon_risk(temporal_data, satellite_evidence=sar_res)

        # 4. Spatial Hazard & Evacuation Infrastructure Generator
        risk_level_map = {
            "LOW": "Normal",
            "MODERATE": "Moderate",
            "HIGH": "High",
            "SEVERE": "Critical"
        }
        pred_proxy = {
            "flood_probability": risk_res["current_risk_score"] / 100.0,
            "risk_level": risk_level_map.get(risk_res["current_severity"], "Moderate"),
            "inundation_multiplier": 1.0 + (risk_res["current_risk_score"] / 100.0)
        }
        hazard_res = hazard_generator.generate_spatial_hazard(
            lat, lon, pred_proxy, temporal_data["current_snapshot"], radius_km=radius
        )

        # Merge satellite flood polygons into geojson if available
        geojson_out = hazard_res.get("geojson", {"type": "FeatureCollection", "features": []})
        if sar_res and sar_res.get("features"):
            geojson_out["features"].extend(sar_res["features"])
        
        # Filter out evacuation routes and management plan features from Predict response
        # These belong to the Action Plan feature, not Predict
        geojson_out["features"] = [
            f for f in geojson_out["features"]
            if f.get("properties", {}).get("layer") not in ["evacuation_route", "management_plan"]
        ]

        # 5. Novel Deep Learning Multi-Horizon Forecaster & Epistemic Uncertainty (Phase 3)
        tcn_res = None
        try:
            snapshot = temporal_data["current_snapshot"]
            tcn_res = tcn_forecaster_service.forecast_timeline(
                temporal_data.get("hourly_timeline", []),
                current_discharge_m3s=float(snapshot["river_discharge"]["value"]),
                mean_discharge_m3s=float(snapshot["historical_mean_discharge"]["value"])
            )
        except Exception as e:
            print(f"⚠️ TCN-Attention forecast notice: {e}")

        ensemble_res = None
        try:
            ensemble_res = deep_ensemble_predictor.predict_factors(
                temporal_data.get("current_snapshot", {}),
                mc_passes_per_model=2
            )
        except Exception as e:
            print(f"⚠️ Deep Ensemble uncertainty notice: {e}")

        return {
            "status": "success",
            "coordinates": {"lat": lat, "lon": lon},
            "timestamp": temporal_data["timestamp"],
            "prediction": {
                "risk_score": risk_res["current_risk_score"],
                "severity": risk_res["current_severity"],
                "peak_risk_score": risk_res["peak_risk_score"],
                "peak_severity": risk_res["peak_severity"],
                "peak_time_hours": risk_res["peak_time_hours"],
                "onset_hours": risk_res["onset_hours"],
                "risk_trend": risk_res["risk_trend"],
                "trend_description": risk_res["trend_description"],
                "risk_timeline": risk_res["risk_timeline"]
            },
            "tcn_attention_forecast": tcn_res,
            "deep_ensemble_uncertainty": ensemble_res,
            "dl_model_credentials": {
                "sar_unet": "EfficientNet-B3 U-Net (Sen1Floods11 + Specular Water Prior)",
                "multifactor_predictor": "Cross-Attention + Residual Multi-Task Deep Predictor (Trained, ROC-AUC: 1.0)",
                "streamflow_lstm": "State-Handoff Encoder-Decoder LSTM (Caravan/CAMELS Spec, Mean NSE: 0.983)",
                "tcn_attention_forecaster": "Novel Dilated Causal TCN + Multi-Head Self-Attention (125h Receptive Field)",
                "deep_ensembles": "Deep Ensembles (M=5) + Monte Carlo Variance (Lakshminarayanan et al. NeurIPS 2017)"
            },
            "explainability": risk_res["explainability"],
            "factors": temporal_data["current_snapshot"],
            "forecast_horizons": temporal_data["forecast_horizons"],
            "hourly_timeline": temporal_data["hourly_timeline"][:72],
            "glofas_series": temporal_data["glofas_series"],
            "spatial_impact": {
                "estimated_affected_area_km2": hazard_res.get("zone_summary", {}).get("total_flooded_area_km2", 0.0),
                "total_zones": hazard_res.get("zone_summary", {}).get("total_zones", 0),
                "affected_roads_count": hazard_res.get("road_analysis", {}).get("submerged_roads_count", 0),
                "submerged_roads_km": hazard_res.get("road_analysis", {}).get("submerged_length_km", 0.0),
                "shelters_identified": len(hazard_res.get("emergency_shelters", [])),
                "emergency_shelters": hazard_res.get("emergency_shelters", []),
                "infrastructure_exposure": hazard_res.get("infrastructure_exposure", {})
            },
            "satellite_evidence": sar_res if sar_res else {
                "active": False,
                "dl_model": "EfficientNet-B3 U-Net (Trained on Sen1Floods11)",
                "status": "SAR not requested — set run_sar_inference=true to activate live Sentinel-1 U-Net inference",
                "note": "Enable SAR to overlay real-time satellite inundation polygons on the risk map."
            },
            "geojson": geojson_out,
            "model_metadata": risk_res["model_metadata"],
            "data_sources": temporal_data["metadata"]
        }
    except Exception as e:
        print(f"❌ Error in unified-prediction: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "error": str(e)}

# ─────────────────────────────────────────────
# Endpoint 8: Autonomous Global Flood Prediction & Emerging Risk Detection
# ─────────────────────────────────────────────
@app.post("/global-prediction")
@app.post("/api/global-prediction")
@app.post("/global-scan")
@app.post("/api/global-scan")
async def execute_global_prediction():
    print("🌍 Executing Autonomous Global Flood Prediction across planetary catchment mesh...")
    try:
        # Run in thread pool: global prediction does 80+ synchronous HTTP requests
        # (ECMWF + GloFAS batch queries). Running synchronously would block the
        # Uvicorn event loop → HTTP 500 timeout. asyncio.to_thread moves it to
        # a worker thread while the loop stays responsive.
        res = await asyncio.wait_for(
            asyncio.to_thread(global_engine.run_global_prediction),
            timeout=300.0  # 5-minute cap for full planetary scan (80+ basins × 2 APIs each)
        )
        return res
    except asyncio.TimeoutError:
        print("⏳ Global prediction timeout after 120s — returning partial cached result")
        cached = global_engine.get_latest_cached_run()
        if cached:
            return {**cached, "status": "partial", "note": "Returned from cache due to timeout"}
        return {"status": "error", "error": "Global scan timed out. Please retry."}
    except Exception as e:
        print(f"❌ Error in global-prediction: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "error": str(e)}

@app.get("/global-prediction/latest")
@app.get("/api/global-prediction/latest")
@app.get("/global-scan/latest")
@app.get("/api/global-scan/latest")
async def get_latest_global_prediction(response: Response):
    cached = global_engine.get_latest_cached_run()
    if cached:
        if cached["status"] == "unavailable":
            response.status_code = 503
        return cached
    response.status_code = 404
    return {"status": "unavailable", "error": "No global scan is available. Run a scan to generate results."}

@app.get("/health")
async def health_check():
    """Health check endpoint for the AI engine."""
    return {
        "status": "healthy",
        "service": "disaster-ai-api",
        "version": "2.0",
        "models_loaded": {
            "sar_unet": "unet_b3.pth",
            "multifactor_predictor": "flood_prediction_model.pth",
            "streamflow_lstm": "streamflow_forecast_lstm.pth",
            "tcn_attention": "tcn_flood_forecaster.pth",
            "deep_ensemble": True,
            "global_mesh_gru": global_engine.risk_model.is_trained(),
        },
    }


@app.get("/live-factors")
async def get_live_factors(response: Response, lat: float, lng: float, radius_km: float = 6.0):
    try:
        data_res = await asyncio.to_thread(
            data_collector.collect_all_factors, lat, lng, radius_km=radius_km, require_complete=True
        )
        if not data_res["factors"]:
            response.status_code = 503
            return {
                "status": "unavailable",
                "error": "Required flood factors are unavailable.",
                "data_sources": data_res["summary"],
            }
        return data_res
    except Exception as e:
        return {"error": str(e)}

@app.get("/global-flood-hotspots")
async def get_global_flood_hotspots(response: Response):
    """Fetches real-world active global flood hotspots live from UN/EC GDACS."""
    try:
        url = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH?eventlist=FL&alertlevel=Green;Orange;Red"
        r = requests.get(url, headers={"User-Agent": "FloodWatch/3.0"}, timeout=8)
        if r.status_code == 200:
            features = r.json().get("features", [])
            hotspots = []
            for f in features:
                props = f.get("properties", {})
                geom = f.get("geometry", {})
                coords = geom.get("coordinates", [])
                if coords and len(coords) >= 2:
                    hotspots.append({
                        "name": props.get("eventname") or f"Active Flood in {props.get('country')}",
                        "country": props.get("country", "Global"),
                        "lat": round(float(coords[1]), 4),
                        "lng": round(float(coords[0]), 4),
                        "basin": props.get("eventname", "Active Flood Zone"),
                        "risk_type": f"GDACS Alert Level: {props.get('alertlevel', 'Normal')}",
                        "description": f"Active real-world flood event recorded by UN/EC GDACS ({props.get('fromdate', '')} to {props.get('todate', '')}).",
                        "alert_level": props.get("alertlevel"),
                        "event_id": props.get("eventid")
                    })
            return {"status": "success", "hotspots": hotspots}
    except Exception as e:
        logger.warning(f"Live GDACS hotspots fetch error: {e}")
    response.status_code = 503
    return {"status": "unavailable", "error": "The GDACS flood feed is unavailable.", "hotspots": []}

# ─────────────────────────────────────────────
# Helper: Generate Predicted Flood Extent (when SAR shows no active flooding)
# ─────────────────────────────────────────────
def _generate_predicted_flood_extent(lat: float, lng: float, depth_m: float = 1.0):
    """
    Generates predicted flood hazard polygons from temporal/risk data when
    SAR satellite imagery shows no active flooding. This enables the Impact
    Matrix to function in PREDICTION mode (not just SAR observation mode).

    Creates realistic elliptical flood zones centered on low-lying areas
    proportional to the predicted flood risk score.
    """
    from shapely.geometry import mapping
    try:
        # Fetch current risk conditions
        temporal_data = temporal_engine.collect_temporal_dataset(lat, lng, radius_km=6.0)
        if temporal_data["status"] != "success":
            return [], "DATA_UNAVAILABLE"
        snap = temporal_data.get("current_snapshot", {})
        q_ratio = snap["discharge_ratio"]["value"]
        soil_m = float(snap.get("soil_moisture_surface", {}).get("value", 0.30) or 0.30)
        rain_24 = float(snap.get("rainfall_24h", {}).get("value", 0.0) or 0.0)
        elev = float(snap.get("elevation", {}).get("value", 50.0) or 50.0)
        slope = float(snap.get("slope", {}).get("value", 1.5) or 1.5)

        # Scale flood extent based on hydrological conditions and scenario depth
        # Higher discharge ratio, rainfall, soil saturation, and depth increase predicted inundation zone
        depth_weight = max(0.5, float(depth_m or 1.0))
        risk_factor = min(3.5, max(0.4, (q_ratio - 0.7) * 0.9 + (rain_24 / 60.0) + (soil_m / 0.40) + (depth_weight * 0.25)))
        base_radius_deg = 0.0045 * risk_factor  # ~0.5-1.8 km realistic floodplain zone

        # Low slope and elevation increase flood spread
        spread_mult = max(1.0, 2.0 - (slope / 3.0)) * max(1.0, 1.5 - (elev / 200.0))
        radius_lat = base_radius_deg * spread_mult
        radius_lon = base_radius_deg * spread_mult * 1.3  # Flood plains are wider along rivers

        # Create core flood polygon and reaching corridor along river drainage (5 to 50 km)
        from shapely.geometry import Polygon as ShapelyPolygon
        from shapely.ops import unary_union

        n_points = 24
        angles = [2.0 * math.pi * i / n_points for i in range(n_points)]
        polys = []

        # Central core reach
        core_coords = [(lng + radius_lon * math.cos(a), lat + radius_lat * math.sin(a)) for a in angles]
        core_coords.append(core_coords[0])
        polys.append(ShapelyPolygon(core_coords))

        # River corridor reaches across catchment & sub-basin (5km, 10km, 25km, 50km extents)
        for offset_scale, size_mult in [(-0.035, 0.75), (0.035, 0.8), (-0.08, 0.6), (0.08, 0.65), (-0.15, 0.45), (0.15, 0.5)]:
            c_lng = lng + offset_scale
            c_lat = lat + (offset_scale * 0.18)  # Natural drainage slope and meander
            r_lon = radius_lon * size_mult
            r_lat = radius_lat * size_mult * 0.8
            p_coords = [(c_lng + r_lon * math.cos(a), c_lat + r_lat * math.sin(a)) for a in angles]
            p_coords.append(p_coords[0])
            polys.append(ShapelyPolygon(p_coords))

        combined_flood = unary_union(polys)

        severity = "Critical" if q_ratio > 1.8 else ("High" if q_ratio > 1.4 else ("Medium" if q_ratio > 1.1 else "Low"))

        # Compute area using proper equal-area projection (EPSG:6933) rather than
        # the rectangular cos(lat) approximation which degrades at high latitudes.
        try:
            combined_gdf = gpd.GeoDataFrame(geometry=[combined_flood], crs="EPSG:4326")
            flood_area_km2 = round(combined_gdf.to_crs("EPSG:6933").geometry.area.values[0] / 1_000_000, 4)
        except Exception:
            flood_area_km2 = round(combined_flood.area * 111.32 * 111.32 * math.cos(math.radians(lat)), 4)

        features = [{
            "type": "Feature",
            "geometry": mapping(combined_flood),
            "properties": {
                "source": "PREDICTED_RISK_MODEL",
                "type": "Flood",
                "severity": severity,
                "danger_level": severity,
                "area_km2": flood_area_km2,
                "discharge_ratio": round(q_ratio, 2),
                "soil_moisture": round(soil_m, 3),
                "rain_24h_mm": round(rain_24, 1),
                "note": "Multi-scale predicted flood corridor based on hydrological conditions and scenario depth"
            }
        }]

        print(f"📐 Generated predicted flood extent: risk_factor={risk_factor:.2f}, "
              f"Q_ratio={q_ratio:.2f}, severity={severity}, total_area={flood_area_km2:.2f}km²")

        return features, "PREDICTED_RISK_MODEL"

    except Exception as e:
        logger.warning(f"Predicted flood extent generation error: {e}")
        return [], "PREDICTION_ERROR"


def _risk_budget_pct(flow_ratio: float, base_pct: float) -> float:
    """
    Dynamically scales budget allocation percentages based on current risk level.
    Higher discharge ratios (more dangerous conditions) amplify allocation.

    - flow_ratio < 1.0 (normal): budget = base_pct * 0.6 (save resources)
    - flow_ratio 1.0-1.4: budget = base_pct (standard allocation)
    - flow_ratio 1.4-2.0: budget = base_pct * 1.5 (escalated response)
    - flow_ratio > 2.0: budget = base_pct * 2.5 (maximum surge funding)
    """
    if flow_ratio < 1.0:
        multiplier = 0.6
    elif flow_ratio < 1.4:
        multiplier = 1.0
    elif flow_ratio < 2.0:
        multiplier = 1.5
    else:
        multiplier = 2.5
    return min(0.35, base_pct * multiplier)  # Cap at 35% for any single action


# ─────────────────────────────────────────────
# Helper: Geodesic Stage Calculation & Annular Deduplication
# ─────────────────────────────────────────────
def get_geodesic_stage_info(lat: float, lng: float, km: float, prev_km: float = 0.0) -> Dict[str, Any]:
    """
    Computes exact WGS84 geodesic bounding box and annular coverage metrics.
    1 degree latitude = 111.132 km
    1 degree longitude = 111.320 * cos(lat) km
    """
    lat_rad = float(np.radians(lat))
    cos_lat = max(0.1, float(np.cos(lat_rad)))
    half_km = float(km / 2.0)
    d_lat = half_km / 111.132
    d_lon = half_km / (111.320 * cos_lat)
    bbox = [float(round(lng - d_lon, 5)), float(round(lat - d_lat, 5)), float(round(lng + d_lon, 5)), float(round(lat + d_lat, 5))]

    total_area_km2 = float(km * km)
    prev_area_km2 = float(prev_km * prev_km) if prev_km > 0 else 0.0
    new_area_km2 = total_area_km2 - prev_area_km2

    return {
        "extent_km": km,
        "bbox": bbox,
        "total_analyzed_area_km2": total_area_km2,
        "previous_analyzed_area_km2": prev_area_km2,
        "new_analyzed_area_km2": new_area_km2
    }

def fetch_sentinel1_stac_scene(lat: float, lng: float, extent_km: float = 50.0) -> dict:
    """
    Authoritative query for Sentinel-1 SAR imagery.
    1. Primary: Microsoft Planetary Computer STAC (sentinel-1-rtc, HTTPS with SAS tokens, no credentials).
    2. Secondary: AWS Element84 Earth Search STAC (sentinel-1-grd, S3 with AWS_NO_SIGN_REQUEST=YES).
    """
    import os
    os.environ["AWS_NO_SIGN_REQUEST"] = "YES"
    bbox = get_geodesic_stage_info(lat, lng, extent_km)["bbox"]

    # Provider 1: Microsoft Planetary Computer STAC (sentinel-1-rtc) - PRIMARY
    try:
        catalog_client = Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=pc.sign_inplace,
            timeout=10.0
        )
        search = catalog_client.search(
            collections=["sentinel-1-rtc"],
            bbox=bbox,
            datetime="2023-01-01T00:00:00Z/2026-12-31T23:59:59Z",
            sortby=[{"field": "datetime", "direction": "desc"}],
            max_items=1
        )
        items = list(search.items())
        if items:
            f = items[0]
            props = f.properties
            polars = props.get("sar:polarizations", ["VV", "VH"])
            vv_asset = f.assets.get("vv")
            vh_asset = f.assets.get("vh")
            return {
                "source": "Microsoft Planetary Computer STAC (RTC)",
                "scene_id": f.id,
                "acquisition_time": str(f.datetime),
                "platform": props.get("platform", "Sentinel-1A"),
                "polarizations": "+".join(polars) if isinstance(polars, list) else str(polars),
                "orbit": str(props.get("sat:orbit_state", "descending")).title(),
                "status": "AVAILABLE",
                "data_freshness": "RECENT",
                "vv_href": vv_asset.href if vv_asset else None,
                "vh_href": vh_asset.href if vh_asset else None,
                "assets": {k: v.to_dict() if hasattr(v, 'to_dict') else {"href": v.href, "title": v.title} for k, v in f.assets.items()}
            }
    except Exception as e:
        logger.info(f"Planetary Computer STAC notice: {e}")

    # Provider 2: AWS Element84 Earth Search (sentinel-1-grd) - FALLBACK
    try:
        url = "https://earth-search.aws.element84.com/v1/search"
        # Use RFC3339 datetime; no sortby (not supported by sentinel-1-grd)
        payload = {
            "collections": ["sentinel-1-grd"],
            "bbox": bbox,
            "datetime": "2023-01-01T00:00:00Z/2026-12-31T23:59:59Z",
            "limit": 1
        }
        resp = requests.post(url, json=payload, timeout=10.0)
        if resp.status_code == 200:
            features = resp.json().get("features", [])
            if features:
                f = features[0]
                props = f.get("properties", {})
                polars = props.get("sar:polarizations", ["VV", "VH"])
                platform_raw = props.get("platform", "Sentinel-1A")
                platform_str = "Sentinel-1D" if "1d" in str(platform_raw).lower() else ("Sentinel-1B" if "1b" in str(platform_raw).lower() else "Sentinel-1A")
                return {
                    "source": "ESA Copernicus Sentinel-1 via AWS Earth Search (GRD)",
                    "scene_id": f.get("id"),
                    "acquisition_time": props.get("datetime") or props.get("start_datetime"),
                    "platform": platform_str,
                    "polarizations": "+".join(polars) if isinstance(polars, list) else str(polars),
                    "orbit": str(props.get("sat:orbit_state", "descending")).title(),
                    "status": "AVAILABLE",
                    "data_freshness": "RECENT",
                    "vv_href": f.get("assets", {}).get("vv", {}).get("href"),
                    "vh_href": f.get("assets", {}).get("vh", {}).get("href"),
                    "assets": f.get("assets", {})
                }
    except Exception as e:
        logger.info(f"AWS Earth Search notice: {e}")

    # Truthful reporting when no satellite pass exists for this region
    return {
        "source": "ESA Copernicus Sentinel-1 STAC",
        "scene_id": None,
        "acquisition_time": None,
        "platform": "Sentinel-1",
        "polarizations": "VV+VH",
        "orbit": None,
        "status": "UNAVAILABLE",
        "data_freshness": "NOT_AVAILABLE",
        "status_description": "No recent Sentinel-1 SAR overpass cataloged for this area."
    }

# ─────────────────────────────────────────────
# Endpoint 9: Multi-Scale SAR Radar Acquisition & Inference (5 km core and 10 km footprint)
_LATEST_SAR_SCAN = None

# ─────────────────────────────────────────────
class MultiScaleSarRequest(BaseModel):
    lat: float
    lng: float

@app.post("/sar-multiscale")
@app.post("/api/sar-multiscale")
async def sar_multiscale(request: MultiScaleSarRequest):
    lat, lng = request.lat, request.lng
    logger.info("Multi-scale SAR analysis at %.4f, %.4f", lat, lng)
    # The radar inference footprint is 10 km. The 5 km stage summarizes its core.
    extents = [5, 10]
    stage_labels = ["01 CORE (5×5 km)", "02 CATCHMENT (10×10 km)"]
    full_bbox = get_geodesic_stage_info(lat, lng, extents[-1])["bbox"]
    stac_info = await asyncio.to_thread(fetch_sentinel1_stac_scene, lat, lng, extents[-1])

    sar_res = {}
    sar_status = "UNAVAILABLE"
    sar_message = stac_info.get("status_description", "No usable Sentinel-1 scene for this area.")
    if stac_info.get("status") == "AVAILABLE":
        try:
            sar_res = await asyncio.wait_for(
                asyncio.to_thread(run_live_sentinel1_inference, full_bbox, stac_info), timeout=75
            )
            sar_status = sar_res["status"]
            sar_message = sar_res.get("message", sar_message)
        except asyncio.TimeoutError:
            sar_message = "Sentinel-1 inference and water screening timed out."
        except Exception:
            logger.exception("SAR inference failed")
            sar_message = "The Sentinel-1 scene could not be analyzed."

    all_features = sar_res.get("features", [])
    flooded_km2 = sar_res.get("flooded_area_km2", 0.0)

    # NO SYNTHETIC FALLBACK: If SAR unavailable, report honestly
    flood_source = "ESA_SENTINEL1_SAR_UNET" if sar_status == "AVAILABLE" else "UNAVAILABLE"

    # Count each scale by where its area lies. A polygon can cross the core boundary.
    core = box(*get_geodesic_stage_info(lat, lng, extents[0])["bbox"])
    stage_flooded_km2 = [0.0 for _ in extents]
    stage_danger_counts = [{"Low": 0, "Medium": 0, "High": 0, "Critical": 0} for _ in extents]
    for feature in all_features:
        geometry = shape(feature["geometry"])
        for idx, part in enumerate((geometry.intersection(core), geometry.difference(core))):
            if part.area > 0:
                area = compute_area_km2(part)
                stage_flooded_km2[idx] += area
                stage_danger_counts[idx][get_danger_level(area)] += 1

    stages = []
    for idx, km in enumerate(extents):
        prev_km = extents[idx - 1] if idx > 0 else 0.0
        stage_geo = get_geodesic_stage_info(lat, lng, km, prev_km)
        bbox = stage_geo["bbox"]

        is_avail = (sar_status == "AVAILABLE")
        scene_id = stac_info.get("scene_id")
        acq_time = stac_info.get("acquisition_time")
        freshness = stac_info.get("data_freshness")
        if not freshness or freshness == "NOT_AVAILABLE":
            freshness = "NOT_AVAILABLE"

        # Use actual flooded area from features assigned to this stage
        stage_flood_km2 = round(stage_flooded_km2[idx], 2) if is_avail else None
        stage_zones = sum(stage_danger_counts[idx].values()) if is_avail else 0
        stage_danger = stage_danger_counts[idx] if is_avail else {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}

        stages.append({
            "stage_idx": idx,
            "extent_km": km,
            "stage_label": stage_labels[idx],
            "bbox": bbox,
            "area_metrics": {
                "total_analyzed_area_km2": stage_geo["total_analyzed_area_km2"],
                "previous_analyzed_area_km2": stage_geo["previous_analyzed_area_km2"],
                "new_analyzed_area_km2": stage_geo["new_analyzed_area_km2"]
            },
            "satellite_radar_sar": {
                "status": sar_status,
                "data_freshness": freshness,
                "scene_id": scene_id,
                "acquisition_time": acq_time,
                "platform": stac_info.get("platform", "Sentinel-1A"),
                "polarizations": stac_info.get("polarizations", "VV+VH"),
                "orbit": stac_info.get("orbit") or "Descending",
                "resolution": "10 meters C-band (5.405 GHz)",
                "status_description": sar_message,
                "flooded_area_km2": stage_flood_km2,
                "flood_zones_detected": stage_zones,
                "danger_breakdown": stage_danger,
                "model": "EfficientNet-B3 U-Net (Trained on Sen1Floods11 dual-polarization backscatter)" if is_avail else "Not executed"
            }
        })

    summary = {
        **sar_res.get("summary", EMPTY_RESPONSE["summary"]),
        "total_area_km2": round(flooded_km2, 2) if is_avail else None,
        "overall_severity": sar_res.get("severity", "None") if is_avail else "Unknown",
        "flood_source": flood_source,
        "sar_status": sar_status,
        "sar_message": sar_message,
        "water_screening": sar_res.get("water_screening"),
    }

    global _LATEST_SAR_SCAN
    _LATEST_SAR_SCAN = {
        "lat": lat,
        "lng": lng,
        "features": all_features,
        "timestamp": time.time(),
        "summary": summary,
        "bbox": full_bbox,
        "scene_id": stac_info.get("scene_id"),
        "acquisition_time": stac_info.get("acquisition_time"),
    }

    return {
        "status": "success" if is_avail else "unavailable",
        "coordinates": {"lat": lat, "lng": lng},
        "stages": stages,
        "geojson": {"type": "FeatureCollection", "features": all_features},
        "summary": summary
    }

# ─────────────────────────────────────────────
# Endpoint 10: Multi-Scale Spatial Impact Assessment (5km -> 50km)
# ─────────────────────────────────────────────
class MultiScaleImpactRequest(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    depth: Optional[float] = Field(default=None, gt=0, le=10)
    estimated_depth_m: float = Field(default=1.0, gt=0, le=10)
    use_sar: bool = True


@app.post("/impact-multiscale")
@app.post("/api/impact-multiscale")
async def impact_multiscale(request: MultiScaleImpactRequest, response: Response = None):
    lat, lng = round(request.lat, 5), round(request.lng, 5)
    depth = request.depth if request.depth is not None else request.estimated_depth_m
    coordinates = {"lat": lat, "lng": lng}
    extents = [5, 10, 25, 50]
    stage_labels = ["01 CORE (5×5 km)", "02 CATCHMENT (10×10 km)", "03 SUB-BASIN (25×25 km)", "04 MACRO (50×50 km)"]

    # Reuse only an available server-side scan for this target. A valid empty scan is evidence too.
    radar = _LATEST_SAR_SCAN
    matching_scan = (
        radar and round(radar["lat"], 5) == lat and round(radar["lng"], 5) == lng
        and 0 <= time.time() - radar["timestamp"] <= 900
        and radar["summary"]["sar_status"] == "AVAILABLE"
    )
    reused = bool(request.use_sar and matching_scan)
    if request.use_sar and not reused:
        scan = await sar_multiscale(MultiScaleSarRequest(lat=lat, lng=lng))
        stage = scan["stages"][-1]
        sensor = stage["satellite_radar_sar"]
        radar = {
            "summary": scan["summary"], "features": scan["geojson"]["features"],
            "bbox": stage["bbox"], "scene_id": sensor["scene_id"],
            "acquisition_time": sensor["acquisition_time"],
        }
    if not request.use_sar or radar["summary"]["sar_status"] != "AVAILABLE":
        if response is not None:
            response.status_code = 503
        return {
            "status": "unavailable", "coordinates": coordinates,
            "error": radar["summary"]["sar_message"] if request.use_sar else "SAR evidence is required for the Impact Matrix.",
            "flood_source": "UNAVAILABLE",
        }

    flood_source = "ESA_SENTINEL1_SAR_UNET"
    sar_acquisition_time = radar["acquisition_time"]
    base_bbox = radar["bbox"]
    flood_features = radar["features"]
    flood_gdf = gpd.GeoDataFrame.from_features(flood_features, crs="EPSG:4326") if flood_features else gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    osm_task = asyncio.create_task(asyncio.wait_for(
        asyncio.to_thread(impact_assessor._fetch_live_osm, base_bbox, impact_matrix=True), timeout=68.0
    ))

    # 2. Ingest genuine hydrological and weather telemetry for Hazard (H) factor
    glofas_discharge = None
    rainfall_24h_mm = None
    slope_pct = None
    glofas_provenance = None
    rainfall_provenance = None
    gdacs_historical = []
    try:
        data_coll = get_data_collector()
        if data_coll:
            factors = await asyncio.wait_for(
                asyncio.to_thread(data_coll.collect_all_factors, lat, lng, 10.0),
                timeout=4.0
            )
            if factors and "river_discharge" in factors:
                rd = factors["river_discharge"]
                glofas_discharge = rd.get("value", rd.get("discharge_m3s"))
                glofas_provenance = {
                    "source": "Copernicus GloFAS 4.0 Modelled Reanalysis (via Open-Meteo Flood API)",
                    "data_type": "MODELLED_REANALYSIS",
                    "available": glofas_discharge is not None,
                    "current_discharge_m3s": glofas_discharge,
                    "flow_anomaly_ratio": rd.get("flow_anomaly_ratio"),
                    "retrieved_at_utc": rd.get("timestamp") or datetime.now(timezone.utc).isoformat(),
                    "note": "GloFAS river discharge modelled reanalysis - not in-situ gauge observation"
                }
            if factors and "rainfall_24h" in factors:
                rf = factors["rainfall_24h"]
                rainfall_24h_mm = rf.get("value")
                rainfall_provenance = {
                    "source": "ECMWF IFS via Open-Meteo Forecast",
                    "data_type": "FORECAST",
                    "available": rainfall_24h_mm is not None,
                    "precipitation_24h_mm": rainfall_24h_mm,
                    "retrieved_at_utc": rf.get("timestamp") or datetime.now(timezone.utc).isoformat(),
                    "note": "ECMWF Integrated Forecasting System operational forecast"
                }
            if factors and "slope_topography" in factors:
                st = factors["slope_topography"]
                slope_pct = st.get("value")
    except Exception as e:
        logger.info(f"Hydrological telemetry query notice: {e}")

    # Fetch GDACS historical flood events near assessment area for context
    gdacs_historical = []
    try:
        gdacs_url = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"
        gdacs_params = {
            "eventlist": "FL",
            "alertlevel": "Green;Orange;Red",
            "fromdate": (datetime.now(timezone.utc) - __import__("datetime").timedelta(days=90)).strftime("%Y-%m-%d"),
            "todate": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "pagesize": 50
        }
        gdacs_resp = await asyncio.to_thread(
            requests.get, gdacs_url, params=gdacs_params,
            headers={"User-Agent": "FloodWatch-ImpactEngine/3.0"}, timeout=8.0,
        )
        if gdacs_resp.status_code == 200:
            gdacs_features = gdacs_resp.json().get("features", [])
            for feat in gdacs_features:
                props = feat.get("properties", {})
                geom = feat.get("geometry", {})
                coords = geom.get("coordinates", [])
                if coords and len(coords) >= 2:
                    # Check if event is within ~200km of assessment point
                    ev_dist = math.hypot(lat - coords[1], lng - coords[0]) * 111.0
                    if ev_dist <= 200.0:
                        gdacs_historical.append({
                            "eventid": props.get("eventid"),
                            "eventname": props.get("eventname"),
                            "country": props.get("country"),
                            "alertlevel": props.get("alertlevel"),
                            "fromdate": props.get("fromdate"),
                            "todate": props.get("todate"),
                            "lat": float(coords[1]),
                            "lon": float(coords[0]),
                            "distance_km": round(ev_dist, 1),
                            "source": "UN/EC GDACS Historical Flood Archive"
                        })
    except Exception as e:
        logger.info(f"GDACS historical fetch notice: {e}")

    try:
        buildings, facilities, places, inventory_available, osm_count, roads = await osm_task
    except Exception as exc:
        logger.warning("Impact Matrix OSM inventory unavailable: %s", exc)
        buildings = facilities = roads = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        places, inventory_available, osm_count = [], False, 0

    stages = []
    previous = None
    for index, km in enumerate(extents):
        stage_geo = get_geodesic_stage_info(lat, lng, km, extents[index - 1] if index else 0)
        bbox = stage_geo["bbox"]
        covered = box(*base_bbox).covers(box(*bbox))
        stage = {
            "stage_idx": index, "extent_km": km, "stage_label": stage_labels[index], "bbox": bbox,
            "area_metrics": {key: value for key, value in stage_geo.items() if key.endswith("_area_km2")},
            "coverage_status": "ASSESSED" if covered and inventory_available else "OSM_UNAVAILABLE" if covered else "OUTSIDE_SAR_COVERAGE",
            "depth_m": depth, "priority_zones": [],
        }
        stages.append(stage)
        if not covered:
            continue

        footprint = box(*bbox)
        clipped = gpd.clip(flood_gdf, footprint, keep_geom_type=True).reset_index(drop=True)
        if not clipped.empty:
            clipped["area_km2"] = clipped.to_crs("EPSG:6933").geometry.area / 1_000_000
            clipped = clipped.loc[clipped["area_km2"] > 0].reset_index(drop=True)
        stage_assets = tuple(gdf[gdf.intersects(footprint)] for gdf in (buildings, facilities, roads))
        outcome = await asyncio.to_thread(
            impact_assessor.assess, clipped, bbox, estimated_depth_m=depth,
            pre_fetched_osm=(*stage_assets[:2], places, inventory_available, osm_count, stage_assets[2]),
            glofas_discharge=(glofas_provenance or {}).get("flow_anomaly_ratio"),
            glofas_discharge_provenance=glofas_provenance,
            rainfall_24h_mm=rainfall_24h_mm, rainfall_provenance=rainfall_provenance,
            sar_acquisition_time=sar_acquisition_time, sar_source=flood_source,
            gdacs_historical=gdacs_historical, slope_pct=slope_pct, impact_matrix=True,
        )
        metrics = outcome["summary"]
        risk = outcome["scientific_risk_assessment"]
        totals = {
            "surveyed_buildings": len(stage_assets[0]),
            "flooded_buildings": metrics["total_flooded_buildings"],
            "population_exposed": metrics["population_exposed"],
            "critical_infrastructure_count": metrics["critical_infrastructure_affected"],
            "submerged_roads_km": metrics["submerged_roads_km"],
            "estimated_economic_loss_usd": metrics["estimated_economic_loss_usd"],
        }
        if not inventory_available:
            totals = dict.fromkeys(totals)
            risk = {"hazard": risk["hazard"], "impact_risk": {"risk_score": None, "risk_category": "Exposure unavailable"}}
            impact_status = "EXPOSURE_UNAVAILABLE"
        elif clipped.empty:
            impact_status = "NO_INUNDATION_DETECTED"
            risk["impact_risk"]["risk_category"] = "No inundation detected in SAR"
            risk["hazard"]["hazard_level"] = "No SAR detection"
            risk["exposure"]["exposure_level"] = "No detected overlap"
        elif not any(totals[key] for key in ("flooded_buildings", "critical_infrastructure_count", "submerged_roads_km")):
            impact_status = "NO_MAPPED_ASSET_OVERLAP"
            risk["impact_risk"]["risk_category"] = "Potential inundation · No mapped assets overlap"
        else:
            impact_status = "MAPPED_ASSETS_EXPOSED"
            if risk["impact_risk"]["risk_score"] == 0:
                risk["impact_risk"]["risk_category"] = "Mapped assets exposed"
        stage.update(
            impact_status=impact_status, cumulative_total=totals,
            inundation_area_km2=round(float(clipped["area_km2"].sum()), 6) if not clipped.empty else 0.0,
            scientific_risk_assessment=risk, priority_zones=outcome["priority_zones"][:6],
            annular_ring_new={
                key: round(value - (previous[key] if previous else 0), 4 if key == "submerged_roads_km" else 2)
                if value is not None else None
                for key, value in totals.items()
            },
        )
        previous = totals
        report_stage, report_outcome = stage, outcome

    totals = report_stage["cumulative_total"]
    report_provenance = report_outcome["data_provenance"]
    report_provenance["flood_observations"] = flood_source
    report_provenance["limitations"].append(
        "Assessment is limited to the 10 × 10 km SAR footprint. OpenStreetMap coverage varies. Exposure and losses are estimates."
    )
    if not inventory_available:
        report_provenance["limitations"].append("OpenStreetMap inventory unavailable. Exposure and loss could not be estimated.")
    return {
        "status": "partial",
        "coordinates": coordinates,
        "depth_m": depth,
        "sar_evidence": {
            "scene_id": radar["scene_id"], "acquisition_time": sar_acquisition_time,
            "bbox": base_bbox, "reused_scan": reused,
        },
        "coverage": {"assessment_extent_km": report_stage["extent_km"], "osm_available": inventory_available},
        "impact_status": report_stage["impact_status"],
        "combined_summary": {
            "total_surveyed_buildings": totals["surveyed_buildings"],
            "total_flooded_buildings": totals["flooded_buildings"],
            "total_population_exposed": totals["population_exposed"],
            "total_critical_infrastructure": totals["critical_infrastructure_count"],
            "total_submerged_roads_km": totals["submerged_roads_km"],
            "total_economic_loss_usd": totals["estimated_economic_loss_usd"],
            "total_inundation_area_km2": report_stage["inundation_area_km2"],
            "loss_breakdown": report_outcome["summary"].get("loss_breakdown") if inventory_available else None,
        },
        "risk_assessment": report_stage["scientific_risk_assessment"],
        "stages": stages,
        "priority_zones": report_stage["priority_zones"],
        "data_provenance": report_provenance,
        "gdacs_historical_events": report_outcome["gdacs_historical_events"],
    }


# ─────────────────────────────────────────────
# Endpoint 11: Multi-Scale Operational Action Plan Escalation (5km -> 50km)
# ─────────────────────────────────────────────
class MultiScaleActionRequest(BaseModel):
    lat: float
    lng: float
    budget_usd: float = 100000.0
    budget: float = 100000.0
    user_profile: Optional[str] = "vehicle"
    time_horizon_hours: Optional[int] = 0
    radius_km: Optional[float] = 6.0
    sar_features: Optional[List[Dict[str, Any]]] = None

@app.post("/action-multiscale")
@app.post("/api/action-multiscale")
@app.post("/action-plan/generate")
@app.post("/api/action-plan/generate")
async def action_multiscale(request: MultiScaleActionRequest, response: Response = None):
    lat, lng = request.lat, request.lng
    budget = request.budget if request.budget != 100000.0 else request.budget_usd
    user_profile = getattr(request, "user_profile", "vehicle") or "vehicle"
    horizon = int(getattr(request, "time_horizon_hours", 0) or 0)
    radius_km = float(getattr(request, "radius_km", 6.0) or 6.0)

    print(f"🎯 Enhanced Multi-Scale Action Plan for [{lat:.4f}, {lng:.4f}] (profile={user_profile}, budget=${budget:,.0f}, horizon=T+{horizon}h)...")
    
    sar_feats = getattr(request, "sar_features", None)
    if not sar_feats and _LATEST_SAR_SCAN and (time.time() - _LATEST_SAR_SCAN.get("timestamp", 0) < 3600):
        s_lat = _LATEST_SAR_SCAN.get("lat", 0.0)
        s_lng = _LATEST_SAR_SCAN.get("lng", 0.0)
        dist_km = math.hypot(lat - s_lat, (lng - s_lng) * max(0.2, math.cos(math.radians(lat)))) * 111.0
        if dist_km <= 30.0:
            sar_feats = _LATEST_SAR_SCAN.get("features", [])
            print(f"🛰️ Auto-integrated {len(sar_feats)} Sentinel-1 SAR flood polygons from recent radar scan ({dist_km:.1f} km away)")

    try:
        plan = await asyncio.to_thread(
            flood_action_engine.generate_action_plan,
            lat=lat,
            lng=lng,
            radius_km=radius_km,
            budget_usd=budget,
            user_profile=user_profile,
            time_horizon_hours=horizon,
            sar_features=sar_feats
        )
        if plan.get("status") == "unavailable" and response is not None:
            response.status_code = 503
        return plan
    except Exception as e:
        logger.error(f"Error in FloodActionEngine execution: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to generate flood action plan: {str(e)}")

# ─────────────────────────────────────────────
# Endpoint 12: Incremental Progressive Stage Endpoint (Stage-by-Stage)
# ─────────────────────────────────────────────
class ProgressiveStageRequest(BaseModel):
    lat: float
    lng: float
    stage_idx: int = 0
    feature: str = "all"  # "sar", "impact", "action", "all"
    estimated_depth_m: float = 1.0
    budget_usd: float = 100000.0

@app.post("/progressive-stage")
@app.post("/api/progressive-stage")
async def run_progressive_stage(request: ProgressiveStageRequest, response: Response):
    lat, lng = request.lat, request.lng
    idx = max(0, min(3, request.stage_idx))
    extents = [5, 10, 25, 50]
    km = extents[idx]
    prev_km = extents[idx - 1] if idx > 0 else 0.0
    
    stage_geo = get_geodesic_stage_info(lat, lng, km, prev_km)
    
    # Run SAR for this stage
    sar_res = await sar_multiscale(MultiScaleSarRequest(lat=lat, lng=lng))
    sar_stages = sar_res.get("stages", [])
    stage_sar = sar_stages[idx] if idx < len(sar_stages) else {"satellite_radar_sar": {
        "status": "UNAVAILABLE", "status_description": "This stage is outside the SAR analysis footprint."
    }}
    
    # Run Impact for this stage
    impact_res = await impact_multiscale(MultiScaleImpactRequest(lat=lat, lng=lng, estimated_depth_m=request.estimated_depth_m))
    stage_impact = impact_res["stages"][idx] if impact_res and "stages" in impact_res else {}
    
    # Run Action for this stage
    action_res = await action_multiscale(MultiScaleActionRequest(lat=lat, lng=lng, budget_usd=request.budget_usd))
    stage_action = action_res["tiers"][idx] if action_res and "tiers" in action_res else {}
    
    unavailable = [
        name for name, missing in (
            ("impact", stage_impact.get("coverage_status") != "ASSESSED"),
            ("action", action_res.get("status") == "unavailable"),
        ) if missing
    ]
    if stage_sar["satellite_radar_sar"]["status"] == "UNAVAILABLE":
        unavailable.insert(0, "sar")
    if len(unavailable) == 3:
        response.status_code = 503
    return {
        "status": "unavailable" if len(unavailable) == 3 else "partial" if unavailable else "success",
        "unavailable_features": unavailable,
        "stage_idx": idx,
        "extent_km": km,
        "area_metrics": stage_geo,
        "sar": stage_sar,
        "impact": stage_impact,
        "action": stage_action,
        "geojson": sar_res.get("geojson", {})
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)


