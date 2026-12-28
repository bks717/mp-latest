const express  = require('express');
const cors     = require('cors');
const multer   = require('multer');
const axios    = require('axios');
const FormData = require('form-data');
const path     = require('path');
const fs       = require('fs');
const { logScan, getHistory, deleteScan, clearHistory } = require('./history');
const mgmt = require('./management');
const predictionStore = require('./prediction_store');
const progressiveScanner = require('./progressive_scanner');
require('dotenv').config();

const app  = express();
const PORT = process.env.PORT || 3000;
const AI_API_URL = process.env.API_URL || 'http://127.0.0.1:8000';

// ── Middleware ────────────────────────────────────────────────────────────────
app.use(cors());
app.use(express.json({ limit: '10mb' }));
app.use(express.static(path.join(__dirname, 'public')));

// Multer: keep uploaded files in memory
const upload = multer({ storage: multer.memoryStorage() });


// ── Upload & Analyze ──────────────────────────────────────────────────────────
// POST /api/analyze-satellite
// Receives a TIF from the frontend, forwards to Python AI, logs the result.
app.post('/api/analyze-satellite', upload.single('satelliteImage'), async (req, res) => {
    try {
        console.log(`🛰️  Received upload: ${req.file.originalname} — forwarding to AI Engine...`);

        const formData = new FormData();
        formData.append('file', req.file.buffer, { filename: req.file.originalname });

        const aiResponse = await axios.post(AI_API_URL + '/predict', formData, {
            headers: { ...formData.getHeaders() },
            timeout: 300_000,   // 5-minute cap — inference can be slow on CPU
        });

        const data = aiResponse.data;
        console.log('✅ AI Engine replied. Logging to history...');

        // Log to SQLite
        if (data.summary && data.status !== 'UNAVAILABLE') {
            logScan({
                scan_type: 'upload',
                filename:  req.file.originalname,
                summary:   data.summary,
            });
        }

        res.json(data);

    } catch (error) {
        console.error('🚨 Error communicating with AI Engine (upload):', error.message);
        if (error.response?.status === 422 && typeof error.response.data?.detail === 'string') {
            return res.status(422).json({ error: error.response.data.detail });
        }
        res.status(500).json({ error: 'Failed to process image through AI.' });
    }
});



// ── Live Satellite Scan ───────────────────────────────────────────────────────
// POST /api/live-analyze
// Receives bbox + centre point from frontend, forwards to Python AI, logs result.
app.post('/api/live-analyze', async (req, res) => {
    try {
        console.log('🛰️  Received live scan request — forwarding to AI Engine...', req.body);

        const { bbox, lat, lng } = req.body;

        const aiResponse = await axios.post(
            AI_API_URL + '/predict-live',
            { bbox },
            { timeout: 600_000 }  // 10-minute cap — live scan fetches satellite data
        );

        const data = aiResponse.data;
        console.log('✅ AI Engine replied. Logging to history...');

        // Log to SQLite — store the centre point so the history table is informative
        if (data.summary && data.status !== 'UNAVAILABLE') {
            logScan({
                scan_type: 'live',
                lat:       lat  ?? null,
                lng:       lng  ?? null,
                summary:   data.summary,
            });
        }

        res.json(data);

    } catch (error) {
        console.error('🚨 Error communicating with AI Engine (live scan):', error.message);
        res.status(500).json({ error: 'Failed to run live scan through AI.' });
    }
});


// ── Unified Real-Time Flood Prediction & Disaster Management (Single Intelligent Feature) ──
// POST /api/unified-prediction
// Combines Live Telemetry (24 factors) + ECMWF Forecasts + GloFAS Hydrology +
// SAR U-Net Satellite Evidence + Spatial Impact + Emergency Management + MongoDB Storage
app.post('/api/unified-prediction', async (req, res) => {
    try {
        const { lat, lng, radius_km, run_sar_inference } = req.body;
        const numeric = value => typeof value === 'number' ? value : typeof value === 'string' && value.trim() ? Number(value) : NaN;
        const latitude = numeric(lat);
        const longitude = numeric(lng);
        const radius = numeric(radius_km ?? 6);
        if (!Number.isFinite(latitude) || !Number.isFinite(longitude) || Math.abs(latitude) >= 90 || Math.abs(longitude) > 180 ||
            !Number.isFinite(radius) || radius <= 0 || radius > 50 || (run_sar_inference != null && typeof run_sar_inference !== 'boolean')) {
            return res.status(400).json({ error: 'Enter valid latitude and longitude, a radius from above 0 to 50 km, and a boolean SAR option.' });
        }

        const gaugeRequest = nearbyUsgsDischarge(latitude, longitude, new Date()).then(
            observation => ({status: observation ? 'available' : 'no_recent_nearby_observation', observation}),
            () => ({status: 'unavailable', observation: null}),
        );
        const aiResponse = await axios.post(
            AI_API_URL + '/unified-prediction',
            {
                lat: latitude,
                lng: longitude,
                radius_km: radius,
                run_sar_inference: run_sar_inference ?? false
            },
            { timeout: 300_000, validateStatus: status => status === 200 || status === 503 }
        );

        const data = aiResponse.data;
        if (res.destroyed) return;
        if (data.status === 'success') {
            data.gauge_evidence = await gaugeRequest;
            // Save complete prediction snapshot to MongoDB
            const savedDoc = await predictionStore.savePrediction({
                report_version: data.report_version,
                location: {lat: latitude, lng: longitude, radius_km: radius},
                timestamp: data.timestamp || new Date().toISOString(),
                prediction: data.prediction,
                explainability: data.explainability,
                conditions_snapshot: data.factors,
                forecast_horizons: data.forecast_horizons,
                spatial_impact: data.spatial_impact,
                management_response: data.management_response,
                satellite_evidence: data.satellite_evidence,
                model_metadata: data.model_metadata,
                data_sources: data.data_sources,
                rainfall_comparison: data.rainfall_comparison,
                gauge_evidence: data.gauge_evidence,
                geojson: data.geojson,
            });

            data._id = savedDoc._id;
            data.storage = savedDoc.storage;
        }

        res.status(aiResponse.status).json(data);
    } catch (error) {
        console.error('🚨 Error in unified prediction proxy:', error.message);
        res.status(500).json({ error: 'Failed to generate unified prediction: ' + error.message });
    }
});

// GET /api/prediction-history
app.get('/api/prediction-history', async (req, res) => {
    try {
        const { lat, lng, limit = 20 } = req.query;
        if (lat != null || lng != null) {
            if (typeof lat !== 'string' || !lat.trim() || typeof lng !== 'string' || !lng.trim() ||
                !Number.isFinite(Number(lat)) || Math.abs(Number(lat)) > 90 || !Number.isFinite(Number(lng)) || Math.abs(Number(lng)) > 180) {
                return res.status(400).json({ error: 'Provide both valid history coordinates.' });
            }
        }
        const count = Number(limit);
        if (!Number.isInteger(count) || count < 1 || count > 100) return res.status(400).json({ error: 'History limit must be between 1 and 100.' });
        const history = await predictionStore.getHistory({ lat, lng, limit: count });
        res.json({ history });
    } catch (error) {
        res.status(500).json({ error: 'Failed to fetch prediction history: ' + error.message });
    }
});

// GET /api/prediction-history/:id
app.get('/api/prediction-history/:id', async (req, res) => {
    try {
        const doc = await predictionStore.getPredictionById(req.params.id);
        if (!doc) return res.status(404).json({ error: 'Prediction record not found' });
        res.json(doc);
    } catch (error) {
        res.status(500).json({ error: 'Failed to fetch prediction record: ' + error.message });
    }
});

// GET /api/prediction-stats
app.get('/api/prediction-stats', async (req, res) => {
    try {
        const stats = await predictionStore.getStats();
        res.json(stats);
    } catch (error) {
        res.status(500).json({ error: 'Failed to fetch prediction stats: ' + error.message });
    }
});

// ── Autonomous Global Flood Prediction & Emerging Risk Detection ───────────────
// POST /api/global-prediction
// Triggers autonomous global catchment scan, batch weather/hydrology ingestion,
// dynamic ranking of top emerging risk zones, and saves snapshot to MongoDB.
app.post('/api/global-prediction', async (req, res) => {
    try {
        console.log('🌍 Autonomous Global Prediction Triggered...');
        let aiResponse;
        let attempts = 0;
        while (attempts < 2) {
            try {
                attempts++;
                aiResponse = await axios.post(
                    AI_API_URL + '/global-prediction',
                    {},
                    { timeout: 180_000 }  // 3-min cap: 80+ nodes × (ECMWF + GloFAS) queries
                );
                break;
            } catch (err) {
                const isRetryable = err.code === 'ECONNRESET' || err.code === 'ECONNREFUSED' || err.message?.includes('socket hang up');
                if (attempts < 2 && isRetryable) {
                    console.warn(`⚠️ API connection notice (${err.message}), retrying in 2s...`);
                    await new Promise(r => setTimeout(r, 2000));
                } else {
                    throw err;
                }
            }
        }

        const data = aiResponse.data;
        if (data.status === 'success' || data.status === 'partial') {
            try {
                const savedDoc = await predictionStore.saveGlobalPrediction(data);
                if (savedDoc?._id) data._id = savedDoc._id;
                console.log(`💾 Persisted Global Prediction to MongoDB (Scan ID: ${data.scan_id}, Emerging: ${data.summary?.emerging_threats_count}, Critical: ${data.summary?.critical_zones_count})`);
            } catch (dbErr) {
                console.warn('⚠️ MongoDB save notice (non-fatal):', dbErr.message);
            }
        }

        res.status(data.status === 'unavailable' ? 503 : 200).json(data);
    } catch (error) {
        console.error('🚨 Error in global prediction proxy:', error.message);
        res.status(500).json({ error: 'Failed to execute global prediction: ' + error.message });
    }
});

// Alias: some frontend panels call /api/global-scan (e.g. Global Mesh panel)
app.post('/api/global-scan', (req, res) => res.redirect(307, '/api/global-prediction'));

// GET /api/global-prediction/latest
// Returns the most recent saved global scan.
app.get('/api/global-prediction/latest', async (req, res) => {
    try {
        const latest = await predictionStore.getLatestGlobalPrediction().catch(err => {
            console.warn('⚠️ MongoDB read notice:', err.message);
            return null;
        });
        if (latest) {
            if (!latest.summary?.total_regions_evaluated) {
                return res.status(503).json({ status: 'unavailable', error: 'The latest scan has no usable results.' });
            }
            latest.status ??= latest.summary.grid_cells_unavailable > 0 ? 'partial' : 'success';
            return res.json(latest);
        }

        const aiResponse = await axios.get(
            AI_API_URL + '/global-prediction/latest',
            { timeout: 10_000, validateStatus: status => [200, 404, 503].includes(status) }
        );

        res.status(aiResponse.status).json(aiResponse.data);
    } catch (error) {
        console.error('🚨 Error fetching latest global prediction:', error.message);
        res.status(500).json({ error: 'Failed to retrieve latest global prediction: ' + error.message });
    }
});

// GET /api/global-prediction/history
// Returns global prediction history to observe how planetary flood risk evolves over time
app.get('/api/global-prediction/history', async (req, res) => {
    try {
        const limit = req.query.limit || 10;
        const history = await predictionStore.getGlobalHistory(limit);
        res.json({ history });
    } catch (error) {
        console.error('🚨 Error fetching global prediction history:', error.message);
        res.status(500).json({ error: 'Failed to retrieve global prediction history: ' + error.message });
    }
});
// GET /api/global-flood-hotspots
// Proxies live UN/EC GDACS Active Floods telemetry directly from AI API
app.get('/api/global-flood-hotspots', async (req, res) => {
    try {
        const aiResponse = await axios.get(AI_API_URL + '/global-flood-hotspots', {
            timeout: 30_000, validateStatus: status => status === 200 || status === 503
        });
        res.status(aiResponse.status).json(aiResponse.data);
    } catch (error) {
        console.error('🚨 Error fetching live flood hotspots from GDACS:', error.message);
        res.status(500).json({ error: 'Failed to retrieve live flood hotspots: ' + error.message });
    }
});

// ── Closed-Loop Forecast Verification Pipeline ─────────────────────────────────
// GET /api/global-prediction/verification-metrics
// Returns live verification metrics: Hits, Misses, False Alarms, CSI, Hit Rate
app.get('/api/global-prediction/verification-metrics', async (req, res) => {
    try {
        const metrics = await predictionStore.getVerificationMetrics();
        res.json(metrics);
    } catch (error) {
        console.error('🚨 Error fetching verification metrics:', error.message);
        res.status(500).json({ error: 'Failed to retrieve verification metrics: ' + error.message });
    }
});

// POST /api/global-prediction/verify
// Triggers an audit of past forecasts against latest observed river discharge & satellite alerts
app.post('/api/global-prediction/verify', async (req, res) => {
    try {
        console.log('🔍 Executing Closed-Loop Forecast Verification Audit...');
        const latestScan = await predictionStore.getLatestGlobalPrediction();
        const observedMap = new Map();
        for (const feature of latestScan?.geojson?.features || []) {
            const props = feature.properties || {};
            if (!props.id) continue;
            const observations = observedMap.get(props.id) || [];
            if (typeof props.in_situ_gauge_flood === 'boolean' && props.in_situ_gauge_observed_at_utc) {
                observations.push({
                    source: 'OBSERVED_GAUGE',
                    flood_detected: props.in_situ_gauge_flood,
                    observed_at: props.in_situ_gauge_observed_at_utc,
                    coverage_start: props.in_situ_gauge_coverage_start_utc,
                    coverage_end: props.in_situ_gauge_coverage_end_utc,
                });
            }
            if (props.satellite_pass_confirmed === true && typeof props.sentinel_sar_water === 'boolean'
                && props.sentinel_sar_acquired_at_utc) {
                observations.push({
                    source: 'SATELLITE_DERIVED_OBSERVATION',
                    flood_detected: props.sentinel_sar_water,
                    observed_at: props.sentinel_sar_acquired_at_utc,
                });
            }
            observedMap.set(props.id, observations);
        }

        const auditedCount = await predictionStore.auditAndEvaluateVerifications(observedMap);
        const updatedMetrics = await predictionStore.getVerificationMetrics();
        res.json({
            status: 'success',
            audited_checkpoints: auditedCount,
            metrics: updatedMetrics
        });
    } catch (error) {
        console.error('🚨 Error running verification audit:', error.message);
        res.status(500).json({ error: 'Failed to execute verification audit: ' + error.message });
    }
});

// ── Legacy Multi-Factor Flood Disaster Prediction (Backwards Compatibility) ──
app.post('/api/predict-disaster', async (req, res) => {
    try {
        const { lat, lng, radius_km, mc_samples } = req.body;
        console.log(`🔮 Real-Time Flood Prediction Request for [${lat}, ${lng}] (radius=${radius_km || 6}km, MC=${mc_samples || 20})...`);

        if (lat == null || lng == null) {
            return res.status(400).json({ error: 'lat and lng coordinates are required.' });
        }

        const aiResponse = await axios.post(
            AI_API_URL + '/predict-disaster',
            { lat: parseFloat(lat), lng: parseFloat(lng), radius_km: parseFloat(radius_km || 6.0), mc_samples: parseInt(mc_samples || 20, 10) },
            { timeout: 60_000, validateStatus: status => status === 200 || status === 503 }
        );

        const data = aiResponse.data;
        if (aiResponse.status === 503) return res.status(503).json(data);
        console.log(`✅ Prediction Complete: Risk=${data.prediction?.risk_level} (${data.prediction?.flood_probability_pct}%), Zones=${data.zone_summary?.total_zones}`);

        // Log to SQLite scan history
        if (data.zone_summary) {
            logScan({
                scan_type: 'prediction',
                lat: parseFloat(lat),
                lng: parseFloat(lng),
                summary: {
                    total_flood_zones: data.zone_summary.total_zones,
                    total_area_km2: data.zone_summary.total_flooded_area_km2,
                    overall_severity: data.prediction?.risk_level || 'Normal',
                    danger_breakdown: {
                        Low: data.prediction?.risk_level === 'Normal' ? 1 : 0,
                        Medium: data.prediction?.risk_level === 'Advisory' ? 1 : 0,
                        High: data.prediction?.risk_level === 'Moderate' ? 1 : 0,
                        Critical: (data.prediction?.risk_level === 'High' || data.prediction?.risk_level === 'Critical') ? 1 : 0
                    }
                }
            });
        }

        res.json(data);
    } catch (error) {
        console.error('🚨 Error communicating with AI Engine (predict-disaster):', error.message);
        res.status(500).json({ error: 'Failed to generate flood prediction: ' + error.message });
    }
});

// GET /api/live-factors
app.get('/api/live-factors', async (req, res) => {
    try {
        const { lat, lng, radius_km } = req.query;
        if (!lat || !lng) return res.status(400).json({ error: 'lat and lng query params are required' });
        const aiResponse = await axios.get(AI_API_URL + '/live-factors', {
            params: { lat, lng, radius_km: radius_km || 6.0 },
            timeout: 60_000,
            validateStatus: status => status === 200 || status === 503
        });
        res.status(aiResponse.status).json(aiResponse.data);
    } catch (error) {
        res.status(500).json({ error: 'Failed to fetch live factors: ' + error.message });
    }
});

// Alias kept for any client code that directly calls /api/global-flood-hotspots
// (the primary route is registered at line 283 via the AI engine proxy).


// ── Health Check ────────────────────────────────────────────────────────────
// GET /api/health — reports whether the Python AI engine is reachable.
// Used by the frontend status dot.
app.get('/api/health', async (req, res) => {
    try {
        await axios.get(AI_API_URL + '/docs', { timeout: 3000 });
        res.json({ ai_engine: 'online' });
    } catch {
        res.status(503).json({ ai_engine: 'offline' });
    }
});

// ── Alert Service (Global Mesh) ─────────────────────────────────────────────
// Single route-mount for alert candidates, decisions, and CAP export.
app.use('/api/alert', require('./alerts/routes'));


// ── Live Data (real-world floods from GDACS) ──────────────────────────────────
// GDACS = Global Disaster Alert & Coordination System (UN/EU). Free, no API key.
// We proxy it server-side so the browser doesn't hit CORS restrictions.
const GDACS_UA = { 'User-Agent': 'FloodWatch-AI/1.0 (educational project)' };

// GET /api/live-floods — list of currently active floods worldwide (as GeoJSON points).
app.get('/api/live-floods', async (req, res) => {
    try {
        const now = new Date();
        const todate = req.query.todate || now.toISOString().split('T')[0];
        
        // Dynamic default: past 90 days for recent active events
        const defaultFrom = new Date(now);
        defaultFrom.setDate(defaultFrom.getDate() - 90);
        const fromdate = req.query.fromdate || defaultFrom.toISOString().split('T')[0];
        
        const alertlevel = req.query.alertlevel || 'Green;Orange;Red';
        const pagesize = parseInt(req.query.pagesize, 10) || 100;
        const maxPages = parseInt(req.query.maxpages, 10) || 5;

        console.log(`🌐 Fetching live floods from GDACS (Date: ${fromdate} to ${todate}, AlertLevels: ${alertlevel}, maxPages: ${maxPages})...`);

        const allFeatures = [];
        const seenEventIds = new Set();
        const eventIdsReceived = [];

        for (let page = 1; page <= maxPages; page++) {
            try {
                const response = await axios.get(
                    'https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH',
                    {
                        params: {
                            eventlist: 'FL',
                            alertlevel,
                            fromdate,
                            todate,
                            pagesize,
                            pagenumber: page
                        },
                        headers: GDACS_UA,
                        timeout: 25_000
                    }
                );

                const features = response.data?.features || [];
                console.log(`   📄 Page ${page}: received ${features.length} features`);

                if (!features.length) break;

                for (const feat of features) {
                    const eventId = feat.properties?.eventid;
                    if (eventId && !seenEventIds.has(eventId)) {
                        seenEventIds.add(eventId);
                        eventIdsReceived.push(eventId);
                        allFeatures.push(feat);
                    }
                }

                if (features.length < pagesize) break;
            } catch (pageErr) {
                console.error(`   ⚠️ Page ${page} fetch error:`, pageErr.message);
                if (page === 1) throw pageErr;
                break;
            }
        }

        // Server-side diagnostic logging
        const target1103972 = allFeatures.find(f => f.properties?.eventid == 1103972);
        console.log(`📊 GDACS Flood Summary: ${allFeatures.length} unique events received worldwide.`);
        console.log(`   📋 Event IDs (${eventIdsReceived.length}): ${eventIdsReceived.slice(0, 15).join(', ')}${eventIdsReceived.length > 15 ? '...' : ''}`);
        if (target1103972) {
            const p = target1103972.properties || {};
            const coords = target1103972.geometry?.coordinates;
            console.log(`   ✅ Event 1103972 found -> Name: "${p.name}", Country: "${p.country}", Alert: "${p.alertlevel}", Dates: ${p.fromdate} -> ${p.todate}, Coords: [${coords ? coords.join(', ') : 'N/A'}]`);
        } else {
            console.log('   ℹ️ Event 1103972 was not found in the current fetched dataset.');
        }

        res.json({
            type: 'FeatureCollection',
            features: allFeatures
        });
    } catch (err) {
        console.error('🚨 GDACS list fetch failed:', err.message);
        res.status(502).json({ error: 'Could not reach GDACS live-flood feed.' });
    }
});

// GET /api/live-floods/shape?eventid=&episodeid= — real "affected area" polygon
// for one flood event, so we can draw its actual shape on the map.
app.get('/api/live-floods/shape', async (req, res) => {
    const { eventid, episodeid } = req.query;
    if (!eventid || !episodeid) {
        return res.status(400).json({ error: 'eventid and episodeid are required.' });
    }
    try {
        const r = await axios.get(
            'https://www.gdacs.org/gdacsapi/api/polygons/getgeometry',
            { params: { eventtype: 'FL', eventid, episodeid }, headers: GDACS_UA, timeout: 25_000 }
        );
        res.json(r.data);
    } catch (err) {
        console.error('🚨 GDACS shape fetch failed:', err.message);
        res.status(502).json({ error: 'Could not fetch flood shape from GDACS.' });
    }
});


// ── History Endpoints ─────────────────────────────────────────────────────────

// GET /api/history — return last 100 scans as JSON
app.get('/api/history', (req, res) => {
    try {
        const rows = getHistory();
        res.json(rows);
    } catch (err) {
        console.error('🚨 Failed to read history:', err.message);
        res.status(500).json({ error: 'Could not read scan history.' });
    }
});

// DELETE /api/history/:id — remove one scan
app.delete('/api/history/:id', (req, res) => {
    const id = parseInt(req.params.id, 10);
    if (isNaN(id)) return res.status(400).json({ error: 'Invalid id.' });

    const deleted = deleteScan(id);
    if (deleted) {
        res.json({ success: true });
    } else {
        res.status(404).json({ error: 'Scan not found.' });
    }
});

// DELETE /api/history — wipe all scans
app.delete('/api/history', (req, res) => {
    try {
        const count = clearHistory();
        res.json({ success: true, deleted: count });
    } catch (err) {
        console.error('🚨 Failed to clear history:', err.message);
        res.status(500).json({ error: 'Could not clear history.' });
    }
});


// ── Impact Assessment ───────────────────────────────────────────────────────────
// POST /api/assess-impact — forwards flood polygons to Python for impact analysis
app.post('/api/assess-impact', async (req, res) => {
    try {
        console.log('📊 Impact assessment request — forwarding to AI Engine...');
        
        const { flood_polygons, bbox, estimated_depth_m } = req.body;
        
        if (!flood_polygons || !Array.isArray(flood_polygons) || !bbox) {
            return res.status(400).json({ error: 'flood_polygons (array) and bbox are required.' });
        }

        const aiResponse = await axios.post(
            AI_API_URL + '/assess-impact',
            { flood_polygons, bbox, estimated_depth_m: estimated_depth_m ?? 1.0 },
            { timeout: 300_000 }  // 5 minutes — OSM queries can be slow
        );

        console.log('✅ AI Engine replied with impact assessment.');
        res.json(aiResponse.data);

    } catch (error) {
        console.error('🚨 Error in impact assessment:', error.message);
        res.status(500).json({ error: 'Failed to run impact assessment.' });
    }
});


// ── Flood Forecasting ───────────────────────────────────────────────────────────
// POST /api/forecast-flood — forwards flood polygons to Python for forecasting
app.post('/api/forecast-flood', async (req, res) => {
    try {
        console.log('🌧️ Flood forecast request — forwarding to AI Engine...');
        
        const { flood_polygons, bbox, horizons, terrain_screening } = req.body;
        
        if (!flood_polygons || !Array.isArray(flood_polygons) || !bbox) {
            return res.status(400).json({ error: 'flood_polygons (array) and bbox are required.' });
        }

        const aiResponse = await axios.post(
            AI_API_URL + '/forecast-flood',
            { flood_polygons, bbox, horizons: horizons ?? [6, 12, 24, 48], terrain_screening: terrain_screening === true },
            { timeout: 300_000, validateStatus: status => [200, 422, 503].includes(status) }
        );

        if (aiResponse.status === 422) {
            const detail = aiResponse.data?.detail;
            return res.status(422).json({ error: typeof detail === 'string' ? detail : 'Invalid forecast inputs.' });
        }
        res.status(aiResponse.status).json(aiResponse.data);

    } catch (error) {
        console.error('🚨 Error in flood forecast:', error.message);
        res.status(500).json({ error: 'Failed to run flood forecast.' });
    }
});


// ── Response Optimization ────────────────────────────────────────────────────────
// POST /api/optimize-response — forwards impact + forecast to Python for action planning
app.post('/api/optimize-response', async (req, res) => {
    try {
        console.log('🎯 Response optimization request — forwarding to AI Engine...');
        
        const { impact, forecast, constraints } = req.body;
        
        if (!impact || !forecast) {
            return res.status(400).json({ error: 'impact and forecast are required.' });
        }

        const aiResponse = await axios.post(
            AI_API_URL + '/optimize-response',
            { impact, forecast, constraints: constraints ?? {} },
            { timeout: 60_000 }
        );

        console.log('✅ AI Engine replied with action plan.');
        res.json(aiResponse.data);

    } catch (error) {
        console.error('🚨 Error in response optimization:', error.message);
        res.status(500).json({ error: 'Failed to run response optimization.' });
    }
});

// Aliases for frontend & test convenience
app.post('/api/impact-assessment', (req, res) => res.redirect(307, '/api/assess-impact'));
app.post('/api/flood-forecast', (req, res) => res.redirect(307, '/api/forecast-flood'));
app.post('/api/action-plan', (req, res) => res.redirect(307, '/api/optimize-response'));

function extractCenter(geometry) {
    if (!geometry) return null;
    try {
        const coords = geometry.coordinates;
        if (!coords) return null;
        const flat = [];
        function walk(arr) {
            if (Array.isArray(arr) && arr.length >= 2 && typeof arr[0] === 'number') {
                flat.push(arr);
            } else if (Array.isArray(arr)) {
                arr.forEach(walk);
            }
        }
        walk(coords);
        if (flat.length > 0) {
            const sumLng = flat.reduce((s, p) => s + p[0], 0);
            const sumLat = flat.reduce((s, p) => s + p[1], 0);
            return [sumLat / flat.length, sumLng / flat.length];
        }
    } catch (e) {}
    return null;
}

async function nearbyUsgsDischarge(lat, lng, requestedAt) {
    // The USGS service covers U.S. locations, including Alaska, Hawaii and territories.
    if (lat < 13 || lat > 73 || (lng > -60 && lng < 140)) return null;
    const latRange = 10 / 111.2;
    const lonScale = Math.cos(lat * Math.PI / 180);
    const lonRange = latRange / lonScale;
    const {data} = await axios.get('https://api.waterdata.usgs.gov/ogcapi/v1/collections/latest-continuous/items', {
        timeout: 5000,
        params: { f: 'json', parameter_code: '00060', limit: 100,
            bbox: [Math.max(-180, lng - lonRange), lat - latRange, Math.min(180, lng + lonRange), lat + latRange].join(',') },
    });
    let nearby = null;
    for (const feature of data.features || []) {
        const p = feature.properties || {};
        const [x, y] = feature.geometry?.coordinates || [];
        const observed = Date.parse(p.time);
        const age = requestedAt.getTime() - observed;
        const distance = 111.2 * Math.hypot(y - lat, (x - lng) * lonScale);
        const value = p.value == null || String(p.value).trim() === '' ? NaN : Number(p.value);
        if (!Number.isFinite(distance) || distance > 10 || !Number.isFinite(observed) || age < -120000 || age > 6 * 3600000 ||
            !Number.isFinite(value) || value < 0 || p.parameter_code !== '00060' || p.unit_of_measure !== 'ft^3/s' ||
            !/^USGS-\d+$/.test(p.monitoring_location_id || '') || (nearby && distance >= nearby.distance)) continue;
        nearby = {
            distance,
            observation: {
                station_id: p.monitoring_location_id, lat: y, lng: x, distance_km: Number(distance.toFixed(2)),
                discharge_m3s: Number((value * 0.028316846592).toFixed(3)), observed_at_utc: new Date(observed).toISOString(),
                provisional: p.approval_status !== 'Approved', source: 'USGS Water Data',
            },
        };
    }
    return nearby?.observation ?? null;
}

// ── Copernicus GloFAS River Flow & Nearby Gauge Observations ────────────────
app.all(['/api/hydrology-station', '/api/drone-recon'], async (req, res) => {
    try {
        let lat = parseFloat(req.query?.lat ?? req.body?.lat);
        let lng = parseFloat(req.query?.lng ?? req.body?.lng);

        if (isNaN(lat) || isNaN(lng)) {
            const flood_features = req.body?.flood_features;
            if (Array.isArray(flood_features) && flood_features.length > 0) {
                let totalLat = 0, totalLng = 0, count = 0;
                flood_features.forEach(f => {
                    const c = f.properties?.center || extractCenter(f.geometry);
                    if (c && Array.isArray(c) && c.length >= 2) {
                        totalLat += c[0]; totalLng += c[1]; count++;
                    }
                });
                if (count > 0) { lat = totalLat / count; lng = totalLng / count; }
            }
        }

        if (!Number.isFinite(lat) || !Number.isFinite(lng) || Math.abs(lat) > 90 || Math.abs(lng) > 180) {
            return res.status(400).json({ error: 'Valid latitude and longitude are required.' });
        }

        const requestedAt = new Date();
        const coordinates = `latitude=${lat.toFixed(4)}&longitude=${lng.toFixed(4)}`;
        const [glofasRes, weatherRes, demRes, usgsRes] = await Promise.allSettled([
            axios.get(`https://flood-api.open-meteo.com/v1/flood?${coordinates}&daily=river_discharge,river_discharge_mean,river_discharge_p25,river_discharge_p75&forecast_days=7&timezone=GMT`, {timeout: 8000}),
            axios.get(`https://api.open-meteo.com/v1/forecast?${coordinates}&current=precipitation,soil_moisture_0_to_1cm&timezone=GMT`, {timeout: 8000}),
            axios.get(`https://api.open-meteo.com/v1/elevation?${coordinates}`, {timeout: 6000}),
            nearbyUsgsDischarge(lat, lng, requestedAt),
        ]);

        const glofas = glofasRes.value?.data;
        const dayMs = 24 * 60 * 60 * 1000;
        const daily = glofas?.daily;
        const dates = Array.isArray(daily?.time) ? daily.time : [];
        const discharge = value => Number.isFinite(value) && value >= 0 ? value : null;
        const forecastSeries = Array.from({length: 7}, (_, i) => {
            const date = new Date(requestedAt.getTime() + i * dayMs).toISOString().slice(0, 10);
            const index = dates.indexOf(date);
            const p25 = discharge(daily?.river_discharge_p25?.[index]);
            const p75 = discharge(daily?.river_discharge_p75?.[index]);
            const rangeAvailable = p25 != null && p75 != null && p25 <= p75;
            return {
                date,
                discharge_m3s: discharge(daily?.river_discharge?.[index]),
                ensemble_mean_m3s: discharge(daily?.river_discharge_mean?.[index]),
                ensemble_p25_m3s: rangeAvailable ? p25 : null,
                ensemble_p75_m3s: rangeAvailable ? p75 : null,
            };
        });

        const today = forecastSeries[0];
        const modelAvailable = today.discharge_m3s != null && Number.isFinite(glofas?.latitude) && Number.isFinite(glofas?.longitude) &&
            glofas?.utc_offset_seconds === 0 && ['m³/s', 'm3/s'].includes(glofas?.daily_units?.river_discharge);
        const observation = usgsRes.value ?? null;
        if (!modelAvailable && !observation) {
            return res.status(503).json({
                status: 'unavailable',
                error: 'Today’s GloFAS forecast and recent nearby USGS observations are unavailable for this target.',
                data_source: { is_live_telemetry: false, river_data_class: 'MODEL_FORECAST' },
            });
        }
        const availableDays = modelAvailable ? forecastSeries.filter(day => day.discharge_m3s != null) : [];
        const peak = availableDays.reduce((highest, day) => !highest || day.discharge_m3s > highest.discharge_m3s ? day : highest, null);
        const weather = weatherRes.value?.data;
        const weatherTime = weather?.utc_offset_seconds === 0 && typeof weather.current?.time === 'string'
            ? Date.parse(weather.current.time + 'Z') : NaN;
        const weatherUsable = Number.isFinite(weatherTime) && Math.abs(requestedAt.getTime() - weatherTime) <= 3600000;
        const soilMoisture = weatherUsable ? discharge(weather.current.soil_moisture_0_to_1cm) : null;
        const precipitation = weatherUsable && weather.current_units?.precipitation === 'mm'
            ? discharge(weather.current.precipitation) : null;
        const elevation = demRes.value?.data?.elevation?.[0];
        const complete = modelAvailable && forecastSeries.every(day => day.discharge_m3s != null && day.ensemble_mean_m3s != null &&
            day.ensemble_p25_m3s != null) && soilMoisture != null && soilMoisture <= 1 && precipitation != null && Number.isFinite(elevation);
        const gridLat = glofas?.latitude;
        const gridLng = glofas?.longitude;
        const coordinatesLabel = modelAvailable ? `${gridLat.toFixed(4)}°, ${gridLng.toFixed(4)}°` : null;
        const recommendation = 'Review the modeled discharge and ensemble range alongside authoritative local gauge readings and advisories.';
        const responseData = {
            status: complete ? 'success' : 'partial',
            station: modelAvailable ? {
                name: 'Copernicus GloFAS model cell', lat: gridLat, lng: gridLng, coordinates: coordinatesLabel,
                elevation_m: Number.isFinite(elevation) ? elevation : null,
            } : null,
            requested_target: {lat, lng},
            observation,
            observation_status: observation ? 'available' : usgsRes.status === 'rejected' ? 'unavailable' : 'no_recent_observation',
            hydrology: {
                current_discharge_m3s: modelAvailable ? today.discharge_m3s : null,
                ensemble_mean_m3s: modelAvailable ? today.ensemble_mean_m3s : null,
                ensemble_p25_m3s: modelAvailable ? today.ensemble_p25_m3s : null,
                ensemble_p75_m3s: modelAvailable ? today.ensemble_p75_m3s : null,
                peak_forecast_m3s: peak?.discharge_m3s ?? null, peak_forecast_date_utc: peak?.date ?? null, forecast_days_available: availableDays.length,
                soil_moisture_m3m3: soilMoisture != null && soilMoisture <= 1 ? soilMoisture : null,
                precipitation_mm: precipitation,
                precipitation_period_seconds: precipitation != null ? weather.current.interval ?? null : null,
            },
            forecast_7day: modelAvailable ? forecastSeries : [],
            data_source: {
                river_model: 'Copernicus GloFAS via Open-Meteo Flood API',
                atmospheric_model: 'Open-Meteo Forecast API (automatic model selection)',
                elevation_model: 'Copernicus DEM via Open-Meteo Elevation API (requested coordinates)',
                is_live_telemetry: false, river_data_class: 'MODEL_FORECAST',
                river_valid_date_utc: modelAvailable ? today.date : null, retrieved_at_utc: new Date().toISOString(),
                weather_valid_time_utc: weatherUsable ? new Date(weatherTime).toISOString() : null,
            },
            sector: modelAvailable ? {name: 'GloFAS model cell', coordinates: coordinatesLabel} : null,
            recommendation,
        };

        res.json(responseData);

    } catch (error) {
        console.error('Hydrology query failed:', error.message);
        res.status(503).json({ status: 'unavailable', error: 'GloFAS river model data could not be loaded.' });
    }
});

// Operational Dispatch to Designated Shelter / Community Facility
app.post('/api/dispatch-shelter', (req, res) => {
    try {
        const { shelter_name, location, supplies, personnel_name, personnel_role } = req.body;
        console.log(`📦 Operational Dispatch to: ${shelter_name} at [${location}]`);

        if (supplies && Array.isArray(supplies)) {
            supplies.forEach(s => {
                mgmt.addInventory({
                    item_name: s.item_name || 'Emergency Rations',
                    quantity: s.quantity || 100,
                    location: `${shelter_name}`
                });
            });
        }

        if (personnel_name) {
            mgmt.addPersonnel({
                name: personnel_name,
                role: personnel_role || 'rescue',
                status: 'deployed',
                assigned_zone: shelter_name
            });
        }

        res.json({
            success: true,
            shelter: shelter_name,
            timestamp: new Date().toISOString()
        });
    } catch (err) {
        res.status(500).json({ error: 'Failed to record shelter dispatch: ' + err.message });
    }
});


// ── Agency Management Endpoints ───────────────────────────────────────────────

app.use(require('./agency-ops'));
// ── Progressive Scan & Provenance Audit Endpoints ─────────────────────────
app.post('/api/scan/start', (req, res) => {
    try {
        const { lat, lng } = req.body;
        const latNum = parseFloat(lat);
        const lngNum = parseFloat(lng);
        if (isNaN(latNum) || isNaN(lngNum) || latNum < -90 || latNum > 90 || lngNum < -180 || lngNum > 180) {
            return res.status(400).json({ error: 'Valid latitude (-90..90) and longitude (-180..180) are required.' });
        }
        const scanId = progressiveScanner.startProgressiveScan(latNum, lngNum);
        console.log(`📡 Started progressive scan [${scanId}] for coords [${latNum.toFixed(4)}, ${lngNum.toFixed(4)}]`);
        res.json({
            success: true,
            scanId: scanId,
            message: 'Progressive scan initialized (Stage 1: 5×5 km Core Basin)'
        });
    } catch (err) {
        console.error('🚨 Error starting progressive scan:', err);
        res.status(500).json({ error: 'Failed to initiate progressive scan: ' + err.message });
    }
});

app.get('/api/scan/status/:scanId', (req, res) => {
    try {
        const status = progressiveScanner.getScanStatus(req.params.scanId);
        if (!status) {
            return res.status(404).json({ error: 'Scan job not found' });
        }
        res.json(status);
    } catch (err) {
        res.status(500).json({ error: 'Failed to retrieve scan status: ' + err.message });
    }
});

app.post('/api/scan/cancel/:scanId', (req, res) => {
    try {
        const success = progressiveScanner.cancelScan(req.params.scanId);
        if (!success) {
            return res.status(404).json({ error: 'Scan job not found' });
        }
        console.log(`⏹️ Cancelled progressive scan [${req.params.scanId}]`);
        res.json({ success: true, message: 'Scan cancelled successfully' });
    } catch (err) {
        res.status(500).json({ error: 'Failed to cancel scan: ' + err.message });
    }
});

app.get('/api/scan/provenance/:scanId', (req, res) => {
    try {
        const logs = progressiveScanner.getScanProvenance(req.params.scanId);
        res.json({ scanId: req.params.scanId, count: logs.length, logs });
    } catch (err) {
        res.status(500).json({ error: 'Failed to fetch provenance logs: ' + err.message });
    }
});

app.get('/api/scan/provenance-global', (req, res) => {
    try {
        const logs = progressiveScanner.getGlobalProvenanceLogs();
        res.json({ count: logs.length, logs });
    } catch (err) {
        res.status(500).json({ error: 'Failed to fetch global provenance logs: ' + err.message });
    }
});

// ── Multi-Scale Progressive Analysis Endpoints (5x5 -> 10x10 -> 25x25 -> 50x50 km) ──
app.post('/api/sar/multiscale', async (req, res) => {
    try {
        const { lat, lng } = req.body;
        if (lat == null || lng == null) {
            return res.status(400).json({ error: 'lat and lng coordinates are required.' });
        }
        console.log(`🛰️ Multi-Scale SAR scan request for [${lat}, ${lng}]...`);
        const aiResponse = await axios.post(
            AI_API_URL + '/api/sar-multiscale',
            { lat: parseFloat(lat), lng: parseFloat(lng) },
            { timeout: 600_000 }
        );
        res.json(aiResponse.data);
    } catch (error) {
        console.error('🚨 Error in multi-scale SAR proxy:', error.message);
        res.status(500).json({ error: 'Failed to execute multi-scale SAR scan: ' + error.message });
    }
});

app.post('/api/impact/multiscale', async (req, res) => {
    try {
        const { lat, lng, depth, estimated_depth_m } = req.body;
        const latitude = parseFloat(lat);
        const longitude = parseFloat(lng);
        const depthVal = parseFloat(depth ?? estimated_depth_m ?? 1.0);
        if (!Number.isFinite(latitude) || Math.abs(latitude) > 90 || !Number.isFinite(longitude) || Math.abs(longitude) > 180) {
            return res.status(400).json({ error: 'Valid latitude and longitude are required.' });
        }
        if (!Number.isFinite(depthVal) || depthVal <= 0 || depthVal > 10) {
            return res.status(400).json({ error: 'Scenario depth must be greater than 0 and at most 10 metres.' });
        }

        const aiResponse = await axios.post(
            AI_API_URL + '/api/impact-multiscale',
            {
                lat: latitude,
                lng: longitude,
                depth: depthVal
            },
            { timeout: 600_000, validateStatus: status => status === 200 || status === 503 }
        );

        // Persist authentic assessment snapshot into isolated MongoDB collection
        if (['success', 'partial'].includes(aiResponse.data?.status)) {
            try {
                await predictionStore.saveImpactAssessment({
                    coordinates: { lat: parseFloat(lat), lng: parseFloat(lng) },
                    depth_m: depthVal,
                    combined_summary: aiResponse.data.combined_summary,
                    risk_assessment: aiResponse.data.risk_assessment,
                    stages: (aiResponse.data.stages || []).map(s => ({
                        extent_km: s.extent_km,
                        stage_label: s.stage_label,
                        coverage_status: s.coverage_status,
                        cumulative_total: s.cumulative_total,
                        scientific_risk_assessment: s.scientific_risk_assessment
                    })),
                    priority_zones_count: aiResponse.data.priority_zones?.length || 0,
                    coverage: aiResponse.data.coverage,
                    sar_evidence: aiResponse.data.sar_evidence,
                    impact_status: aiResponse.data.impact_status,
                    data_provenance: aiResponse.data.data_provenance
                });
            } catch (saveErr) {
                console.warn('⚠️ Could not persist impact assessment to MongoDB:', saveErr.message);
            }
        }

        res.status(aiResponse.status).json(aiResponse.data);
    } catch (error) {
        console.error('🚨 Error in multi-scale Impact proxy:', error.message);
        res.status(500).json({ error: 'Failed to execute multi-scale impact assessment: ' + error.message });
    }
});

app.get('/api/impact/history', async (req, res) => {
    try {
        const { lat, lng, limit } = req.query;
        const history = await predictionStore.getImpactAssessmentHistory({ lat, lng, limit: limit || 10 });
        res.json({ history });
    } catch (error) {
        console.error('🚨 Error fetching impact history:', error.message);
        res.status(500).json({ error: 'Failed to fetch impact assessment history: ' + error.message });
    }
});

app.post(['/api/action/multiscale', '/api/action-plan/generate'], async (req, res) => {
    try {
        const { lat, lng, budget, user_profile, time_horizon_hours, radius_km, sar_features, sar_zone_id, sar_point } = req.body;
        if (lat == null || lng == null) {
            return res.status(400).json({ error: 'lat and lng coordinates are required.' });
        }
        const sarCount = Array.isArray(sar_features) ? sar_features.length : 0;
        console.log(`🎯 Multi-Scale Action Plan request for [${lat}, ${lng}] (profile=${user_profile || 'vehicle'}, budget=$${budget}, horizon=T+${time_horizon_hours || 0}h, SAR_features=${sarCount})...`);
        const aiResponse = await axios.post(
            AI_API_URL + '/api/action-multiscale',
            {
                lat: parseFloat(lat),
                lng: parseFloat(lng),
                budget: budget ? parseFloat(budget) : 100000.0,
                budget_usd: budget ? parseFloat(budget) : 100000.0,
                user_profile: user_profile || 'vehicle',
                time_horizon_hours: parseInt(time_horizon_hours || 0, 10),
                radius_km: parseFloat(radius_km || 6.0),
                sar_features: Array.isArray(sar_features) ? sar_features : undefined,
                sar_zone_id,
                sar_point,
            },
            { timeout: 600_000, validateStatus: status => [200, 422, 503].includes(status) }
        );

        // Store into MongoDB action_plans collection for reproducible incident command records
        if (aiResponse.data && aiResponse.data.status === 'success') {
            try {
                await predictionStore.saveActionPlan(aiResponse.data);
            } catch (pErr) {
                console.warn('⚠️ Could not save action plan to store:', pErr.message);
            }
        }

        res.status(aiResponse.status).json(aiResponse.data);
    } catch (error) {
        console.error('🚨 Error in multi-scale Action Plan proxy:', error.message);
        res.status(500).json({ error: 'Failed to execute multi-scale action plan: ' + error.message });
    }
});

app.get('/api/action-plan/history', async (req, res) => {
    try {
        const { lat, lng, limit } = req.query;
        const plans = await predictionStore.getActionPlanHistory({ lat, lng, limit });
        res.json({ status: 'success', history: plans });
    } catch (error) {
        res.status(500).json({ error: 'Failed to fetch action plan history: ' + error.message });
    }
});

app.post('/api/progressive/stage', async (req, res) => {
    try {
        const { lat, lng, stage_idx, feature, estimated_depth_m, budget_usd } = req.body;
        if (lat == null || lng == null) {
            return res.status(400).json({ error: 'lat and lng coordinates are required.' });
        }
        const aiResponse = await axios.post(
            AI_API_URL + '/api/progressive-stage',
            {
                lat: parseFloat(lat),
                lng: parseFloat(lng),
                stage_idx: parseInt(stage_idx || 0, 10),
                feature: feature || 'all',
                estimated_depth_m: parseFloat(estimated_depth_m || 1.0),
                budget_usd: parseFloat(budget_usd || 100000.0)
            },
            { timeout: 180_000, validateStatus: status => status === 200 || status === 503 }
        );
        res.status(aiResponse.status).json(aiResponse.data);
    } catch (error) {
        console.error('🚨 Error in progressive stage proxy:', error.message);
        res.status(500).json({ error: 'Failed to execute progressive stage: ' + error.message });
    }
});

// ── Start ─────────────────────────────────────────────────────────────────────
app.listen(PORT, async () => {
    console.log(`🌍 Main Dashboard Server running on http://localhost:${PORT}`);
    try {
        await predictionStore.initMongo();
    } catch (e) {
        console.warn('MongoDB initialization notice:', e.message);
    }
});
