/** Dashboard Predict workflow. Risk screening and SAR evidence have separate provenance. */
let predictMapLayers = null;
let currentPredictionData = null;
let predictTarget = null;
let predictRequest = null;
let predictHistoryRequest = 0;
let predictChart = null;
let autoRefreshTimer = null;

const predictEl = id => document.getElementById(id);
const predictText = (id, value) => { predictEl(id).textContent = value; };
const predictNumber = value => Number.isFinite(value) ? value.toLocaleString() : 'Unavailable';
const predictUtc = value => {
    const time = Date.parse(value);
    return Number.isFinite(time) ? new Date(time).toISOString().slice(0, 16).replace('T', ' ') + ' UTC' : 'Unavailable';
};
const predictRainModels = [
    {name: 'ECMWF IFS', color: '#fbbf24'},
    {name: 'NOAA GFS', color: '#fb7185'},
];

function predictNode(tag, text) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
}

function validPredictCoordinates(lat, lng) {
    return Number.isFinite(lat) && Number.isFinite(lng) && Math.abs(lat) < 90 && Math.abs(lng) <= 180;
}

async function loadLiveHotspots() {
    const select = predictEl('header-basin-select');
    const grid = predictEl('hotspots-grid-container');
    let hotspots = [];
    let message = 'No active floods reported by GDACS.';
    try {
        const response = await fetch('/api/global-flood-hotspots');
        if (!response.ok) throw new Error('Feed unavailable');
        const data = await response.json();
        hotspots = (data.hotspots || []).filter(event => validPredictCoordinates(event.lat, event.lng));
    } catch {
        message = 'The GDACS flood event feed is unavailable. You can still enter coordinates.';
    }
    select?.replaceChildren(new Option(hotspots.length ? 'Select a reported GDACS flood event' : message, ''));
    grid.replaceChildren();
    if (!hotspots.length) grid.textContent = message;
    for (const [index, event] of hotspots.entries()) {
        const name = `${event.name || 'Flood event'} (${event.country || 'location unavailable'})`;
        select?.append(new Option(name, `${event.lat}|${event.lng}|${name.replaceAll('|', ' ')}`));
        if (index >= 6) continue;
        const chip = predictNode('button', name);
        chip.type = 'button';
        chip.className = 'hotspot-chip';
        chip.onclick = () => selectHotspot(event.lat, event.lng, name);
        grid.append(chip);
    }
}

function initPredictLayers() {
    if (!predictMapLayers && typeof map !== 'undefined') predictMapLayers = L.featureGroup().addTo(map);
}

function clearPredictLayers() {
    predictMapLayers?.clearLayers();
}

function resetPredictReport() {
    currentPredictionData = null;
    clearPredictLayers();
    predictChart?.destroy();
    predictChart = null;
    predictEl('predict-results-panel').style.display = 'none';
    closeFactorsModal();
}

function cancelPredictRun() {
    if (predictRequest) {
        predictRequest.abort();
        predictRequest = null;
    }
    predictEl('startComprehensiveAssessmentBtn').disabled = false;
    predictEl('cancelPredictBtn').hidden = true;
    predictText('predict-status', 'Stopped waiting for the assessment.');
}

function setPredictTarget(lat, lng, fly = true, reloadHistory = true) {
    if (!validPredictCoordinates(lat, lng)) {
        predictText('predict-status', 'Enter a valid latitude and longitude.');
        return false;
    }
    if (predictTarget?.lat !== lat || predictTarget?.lng !== lng) {
        if (predictRequest) cancelPredictRun();
        predictHistoryRequest++;
        predictEl('mongo-history-list').replaceChildren();
        predictText('history-count-badge', '');
        resetPredictReport();
        predictText('predict-status', 'Target set. Start Flood Assessment to fetch current model inputs.');
        if (reloadHistory) fetchMongoHistory(lat, lng);
    }
    predictTarget = {lat, lng};
    predictEl('predictLat').value = String(lat);
    predictEl('predictLng').value = String(lng);
    predictText('predict-target-readout', `${lat.toFixed(4)}°, ${lng.toFixed(4)}°`);
    if (typeof setTarget === 'function') setTarget(lat, lng, fly);
    return true;
}

function setPredictTargetFromInputs() {
    return setPredictTarget(parseFloat(predictEl('predictLat').value), parseFloat(predictEl('predictLng').value));
}

function selectHotspot(lat, lng, name) {
    if (setPredictTarget(lat, lng)) predictText('predict-status', `${name} selected. Start Flood Assessment to check current conditions.`);
}

async function runUnifiedPrediction() {
    if (predictRequest) return;
    const lat = parseFloat(predictEl('predictLat').value);
    const lng = parseFloat(predictEl('predictLng').value);
    if (!setPredictTarget(lat, lng, false, false)) return;
    const radius = Number(predictEl('predictRadius').value);
    const includeSar = predictEl('includeSarCheck').checked;
    resetPredictReport();
    const request = new AbortController();
    predictRequest = request;
    predictEl('startComprehensiveAssessmentBtn').disabled = true;
    predictEl('cancelPredictBtn').hidden = false;
    predictText('predict-status', includeSar ? 'Checking weather, discharge, terrain and recent Sentinel‑1 evidence…' : 'Checking weather, discharge and terrain…');
    try {
        const response = await fetch('/api/unified-prediction', {
            method: 'POST', headers: {'Content-Type': 'application/json'}, signal: request.signal,
            body: JSON.stringify({lat, lng, radius_km: radius, run_sar_inference: includeSar}),
        });
        const data = await response.json();
        if (predictRequest !== request) return;
        if (!response.ok || data.status !== 'success' || data.report_version !== 2) {
            const unavailable = Object.entries(data.data_sources?.source_status || {})
                .filter(([source, status]) => ['weather', 'hydrology', 'terrain'].includes(source) && status === 'unavailable')
                .map(([source]) => source);
            const message = unavailable.length ? `Required data unavailable · ${unavailable.join(', ')}. Retry the assessment for this location.` : data.error;
            throw new Error(message || 'The screening inputs could not be verified.');
        }
        renderUnifiedResults(data);
        const destination = data.storage === 'mongodb' ? 'Saved to MongoDB' : data.storage === 'temporary_memory' ? 'Saved temporarily in memory' : 'Storage unavailable';
        predictText('predict-status', `Assessment generated ${predictUtc(data.timestamp)} · ${destination}`);
        fetchMongoHistory(lat, lng);
    } catch (error) {
        if (predictRequest !== request) return;
        resetPredictReport();
        predictText('predict-status', error.message || 'Flood assessment unavailable.');
    } finally {
        if (predictRequest === request) {
            predictRequest = null;
            predictEl('startComprehensiveAssessmentBtn').disabled = false;
            predictEl('cancelPredictBtn').hidden = true;
        }
    }
}

function renderUnifiedResults(data, historical = false) {
    currentPredictionData = data;
    const prediction = data.prediction;
    const timeline = prediction.risk_timeline;
    const spatial = data.spatial_impact || {};
    const sar = data.satellite_evidence || {};
    predictEl('predict-results-panel').style.display = 'block';
    predictText('res-peak-timing', `Peak index ${prediction.peak_risk_score}/100 at T+${prediction.peak_time_hours}h`);
    predictText('res-onset-val', prediction.onset_hours == null ? 'Index stays below 50/100 in this run.' : `First index at or above 50/100 · T+${prediction.onset_hours}h`);
    const pills = predictEl('horizon-pills-wrap');
    pills.replaceChildren();
    for (const [index, item] of timeline.entries()) {
        const button = predictNode('button', `T+${item.hours}h`);
        button.type = 'button';
        button.className = 'btn btn-ghost';
        button.style.width = 'auto';
        button.onclick = () => highlightPredictHorizon(timeline, index);
        pills.append(button);
    }
    highlightPredictHorizon(timeline, 0);

    predictChart?.destroy();
    const chartWrap = predictEl('predict-chart-wrap');
    chartWrap.style.display = typeof Chart === 'function' ? 'block' : 'none';
    if (typeof Chart === 'function') {
        predictChart = new Chart(predictEl('riskTimelineChart').getContext('2d'), {
            type: 'line',
            data: {labels: timeline.map(item => `T+${item.hours}h`), datasets: [
                {label: 'Screening index', data: timeline.map(item => item.risk_score), borderColor: '#2dd4bf', yAxisID: 'y'},
                ...predictRainModels.flatMap(({name, color}) => {
                    const scenarios = new Map(data.rainfall_comparison?.horizons?.map(row => [row.hours, row.models[name]?.risk_score]));
                    if (!scenarios.size || ![...scenarios.values()].some(Number.isFinite)) return [];
                    return [{label: name, data: timeline.map(item => scenarios.get(item.hours) ?? null),
                        borderColor: color, borderDash: [4, 3], borderWidth: 1.5, pointRadius: 2, yAxisID: 'y'}];
                }),
                {label: 'Forecast precipitation (mm)', data: timeline.map(item => item.forecast_rainfall_mm), type: 'bar', backgroundColor: '#2563eb', yAxisID: 'rain'},
            ]},
            options: {responsive: true, maintainAspectRatio: false, scales: {y: {min:0, max:100}, rain: {position:'right', beginAtZero:true}}},
        });
    }
    const explain = predictEl('res-explainability-list');
    explain.replaceChildren(...(data.explainability || []).map(driver =>
        predictNode('li', `${driver.factor} · ${driver.points} of the 92 raw component points at peak`)));
    const stale = sar.status === 'STALE';
    const aged = historical && sar.status === 'AVAILABLE' && Date.now() - Date.parse(sar.acquisition_time) > 48 * 3600000;
    predictText('sar-evidence-badge', aged ? 'DATED' : (sar.status || 'Unavailable').replaceAll('_', ' '));
    const archive = stale ? sar.archived_footprint
        : aged ? {features: sar.features, area_km2: spatial.estimated_affected_area_km2} : null;
    const datedDetections = archive?.features || [];
    const capture = sar.acquisition_time ? `Captured ${predictUtc(sar.acquisition_time)}` : '';
    predictText('sar-evidence-details', [sar.message, capture].filter(Boolean).join(' · '));
    const metadata = predictEl('predict-sar-metadata');
    metadata.replaceChildren();
    if (sar.scene_id) {
        const details = predictNode('details');
        details.append(predictNode('summary', 'Satellite scene ID'), predictNode('div', sar.scene_id));
        metadata.append(details);
    }
    predictEl('predict-sar-action').hidden = !stale && !predictTimelineFootprint(data);
    predictText('predict-open-spread', datedDetections.length ? 'Explore dated footprint in 72h Timeline'
        : stale ? 'Open SAR Radar at this location' : 'Explore this footprint in 72h Timeline');
    predictEl('predict-sar-stats').hidden = sar.status !== 'AVAILABLE' || aged;
    const gauge = data.gauge_evidence?.observation;
    predictText('predict-gauge-evidence', gauge
        ? `${gauge.station_id} · ${predictNumber(gauge.discharge_m3s)} m³/s at ${predictUtc(gauge.observed_at_utc)} · ${predictNumber(gauge.distance_km)} km away · ${gauge.provisional ? 'Provisional' : 'Approved'} USGS observation. Nearby gauge readings are shown separately from the modeled river cell used in the index.`
        : data.gauge_evidence?.status === 'unavailable' ? 'The USGS observation service was unavailable for this assessment.'
        : data.gauge_evidence ? 'No recent USGS observation within 10 km for this assessment.'
        : 'Gauge observations were not recorded for this saved assessment.');
    const spatialDescription = ({
        ASSESSED: 'Mapped asset overlaps with SAR detections. Consult Impact Matrix for an impact report.',
        WAITING: 'Awaiting SAR evidence.',
        AWAITING_SAR_EVIDENCE: 'Mapped asset overlap requires recent SAR evidence.',
        NO_SAR_DETECTIONS: 'No potential inundation detected by the selected scene.',
        MAPPED_ASSETS_UNAVAILABLE: 'SAR is available. The mapped asset inventory is unavailable.',
    })[spatial.status];
    predictText('predict-impact-status', stale || aged
        ? datedDetections.length
            ? `Amber outlines show ${datedDetections.length} potential inundation zones from the dated capture · ${predictNumber(archive.area_km2)} km². Current inundation and asset overlaps are unavailable.`
            : archive ? 'No potential inundation was detected in this dated capture. Current inundation and asset overlaps are unavailable.'
            : 'The dated footprint could not be loaded. Current inundation and asset overlaps are unavailable.'
        : spatialDescription || 'Mapped exposure unavailable.');
    predictText('res-stat-area', spatial.estimated_affected_area_km2 == null ? 'Unavailable' : `${predictNumber(spatial.estimated_affected_area_km2)} km²`);
    predictText('res-stat-roads', predictNumber(spatial.affected_roads_count));
    predictText('predict-stat-buildings', predictNumber(spatial.mapped_building_overlaps));
    predictText('predict-stat-facilities', predictNumber(spatial.mapped_facility_overlaps));
    renderPredictSources(data.data_sources);
    plotPredictFeatures(stale || aged ? {type: 'FeatureCollection', features: datedDetections} : data.geojson,
        datedDetections.length ? sar.acquisition_time : null);
}

function predictTimelineFootprint(data) {
    const sar = data?.satellite_evidence;
    const age = Date.now() - Date.parse(sar?.acquisition_time);
    if (!Number.isFinite(age) || age < 0 || !sar.bbox) return null;
    const archived = sar.status === 'STALE' || age > 48 * 3600000;
    const features = sar.status === 'STALE' ? sar.archived_footprint?.features : sar.status === 'AVAILABLE' ? sar.features : null;
    return features?.length ? {features, bbox: sar.bbox, sarAcquiredAt: sar.acquisition_time, archived} : null;
}

function openPredictSpread() {
    const scan = predictTimelineFootprint(currentPredictionData);
    if (!scan) {
        if (currentPredictionData?.satellite_evidence?.acquisition_time && predictTarget) {
            const {lat, lng} = predictTarget;
            setTarget(lat, lng, true);
            predictEl('inputLat').value = String(lat);
            predictEl('inputLng').value = String(lng);
            switchTab('live');
        }
        return;
    }
    timelinePredictScan = scan;
    switchTab('forecast');
    runForecast();
}

function highlightPredictHorizon(timeline, index) {
    const item = timeline[index];
    if (!item) return;
    const badge = predictEl('res-risk-badge');
    badge.textContent = item.severity;
    badge.className = 'predict-badge ' + ({LOW:'badge-normal', MODERATE:'badge-moderate', HIGH:'badge-high', SEVERE:'badge-critical'})[item.severity];
    predictText('res-risk-score-val', `${item.risk_score} / 100`);
    predictText('predict-selected-horizon', `T+${item.hours}h · ${predictUtc(item.timestamp)} · Modeled flow ${predictNumber(item.river_discharge_m3s)} m³/s · Forecast precipitation ${predictNumber(item.forecast_rainfall_mm)} mm`);
    renderPredictRainfallComparison(item.hours);
    [...predictEl('horizon-pills-wrap').children].forEach((button, i) => {
        button.setAttribute('aria-pressed', String(index === i));
        button.classList.toggle('btn-primary', index === i);
        button.classList.toggle('btn-ghost', index !== i);
    });
}

function renderPredictRainfallComparison(hour) {
    const comparison = currentPredictionData.rainfall_comparison;
    const panel = predictEl('predict-rainfall-comparison');
    panel.replaceChildren();
    if (!comparison || comparison.status === 'UNAVAILABLE') {
        predictText('predict-rainfall-comparison-status', comparison ? 'Rain forecast comparison unavailable for this run.' : 'This saved report predates the rain forecast comparison.');
        return;
    }
    const forecastHour = hour || 72;
    const row = comparison.horizons.find(item => item.hours === forecastHour);
    const scores = Object.values(row?.models ?? {}).map(model => model.risk_score);
    const range = scores.length > 1 ? ` · Scenario index range ${Math.min(...scores)}–${Math.max(...scores)}/100`
        : ' · One model available';
    predictText('predict-rainfall-comparison-status', `T+${forecastHour}h outlook${range}. Only precipitation varies. Both forecasts come through Open-Meteo.`);
    for (const {name, color} of predictRainModels) {
        const values = row?.models[name];
        const display = values ? `${predictNumber(values.precipitation_mm)} mm · index ${predictNumber(values.risk_score)}/100` : 'Unavailable';
        const line = predictNode('p', `${name} · ${display}`);
        line.className = 'hint';
        line.style.borderLeft = `2px solid ${color}`;
        line.style.paddingLeft = '8px';
        panel.append(line);
    }
}

function renderPredictSources(sources = {}) {
    const baseline = sources.baseline;
    const list = predictEl('predict-source-list');
    list.replaceChildren(...[
        `Weather · ${sources.weather_source || 'Unavailable'} · reference ${predictUtc(sources.weather_reference_time_utc)}`,
        `Discharge · ${sources.hydrology_source || 'Unavailable'} · valid date ${sources.hydrology_valid_date_utc || 'Unavailable'} UTC`,
        baseline ? `Seasonal reference · ${baseline.source} · ${baseline.start_date} to ${baseline.end_date} · ${baseline.sample_days} daily samples` : 'Seasonal reference unavailable.',
        `Terrain · ${sources.dem_source || 'Unavailable'}`,
        `Mapped assets · ${sources.infrastructure_source || 'Unavailable'} · ${(sources.source_status?.infrastructure || 'unavailable').replaceAll('_', ' ')}`,
    ].map(text => predictNode('li', text)));
}

function plotPredictFeatures(geojson, archivedAt = null) {
    clearPredictLayers();
    if (!geojson?.features?.length) return;
    initPredictLayers();
    L.geoJSON(geojson, {
        style: feature => archivedAt ? {color: '#fbbf24', weight: 2, dashArray: '5,3', fillOpacity: 0.2}
            : {color: feature.properties?.layer === 'affected_road' ? '#f59e0b' : '#38bdf8', weight: 2, fillOpacity: 0.35},
        pointToLayer: (_feature, coords) => L.circleMarker(coords, {radius: 6, color: '#f59e0b'}),
        onEachFeature(feature, layer) {
            const props = feature.properties || {};
            const text = archivedAt ? `Dated Sentinel‑1 detection · captured ${predictUtc(archivedAt)} · ${props.area_km2 ?? 'Unavailable'} km²`
                : props.layer === 'affected_road' ? `${props.road_name} · mapped segment overlapping SAR · ${props.overlap_km} km`
                : props.layer === 'vulnerable_infra' ? `${props.name} · mapped facility overlapping SAR`
                : `Sentinel‑1 potential inundation · ${props.area_km2 ?? 'Unavailable'} km²`;
            layer.bindPopup(predictNode('div', text));
        },
    }).addTo(predictMapLayers);
    const bounds = predictMapLayers.getBounds();
    if (bounds.isValid()) map.fitBounds(bounds, {padding:[40,40], maxZoom:14});
}

async function fetchMongoHistory(lat, lng) {
    const id = ++predictHistoryRequest;
    const list = predictEl('mongo-history-list');
    list.textContent = 'Loading nearby assessments…';
    try {
        const response = await fetch(`/api/prediction-history?lat=${lat}&lng=${lng}&limit=20`);
        const data = await response.json();
        if (id !== predictHistoryRequest) return;
        if (!response.ok) throw new Error();
        const entries = (data.history || []).filter(item => item.report_version === 2);
        predictText('history-count-badge', `(${entries.length})`);
        list.replaceChildren();
        if (!entries.length) list.textContent = 'No saved assessments using the audited report format.';
        for (const entry of entries) {
            const button = predictNode('button', `${predictUtc(entry.timestamp)} · ${entry.prediction?.risk_score}/100 · ${entry.location.lat}, ${entry.location.lng}`);
            button.type = 'button';
            button.className = 'btn btn-ghost';
            button.onclick = () => replayPrediction(entry._id);
            list.append(button);
        }
    } catch {
        if (id === predictHistoryRequest) list.textContent = 'Assessment history unavailable.';
    }
}

async function replayPrediction(id) {
    if (predictRequest) cancelPredictRun();
    const request = new AbortController();
    predictRequest = request;
    predictEl('startComprehensiveAssessmentBtn').disabled = true;
    predictEl('cancelPredictBtn').hidden = false;
    predictText('predict-status', 'Loading saved assessment…');
    try {
        const response = await fetch('/api/prediction-history/' + encodeURIComponent(id), {signal: request.signal});
        const doc = await response.json();
        if (predictRequest !== request) return;
        if (!response.ok || doc.report_version !== 2) throw new Error('This saved assessment is unavailable.');
        predictRequest = null;
        const {lat, lng} = doc.location;
        setPredictTarget(lat, lng, true, false);
        predictEl('predictRadius').value = String(doc.location.radius_km);
        if (!predictEl('predictRadius').value) predictEl('predictRadius').value = '5';
        predictEl('includeSarCheck').checked = doc.satellite_evidence?.status !== 'NOT_REQUESTED';
        renderUnifiedResults({...doc, factors: doc.conditions_snapshot}, true);
        predictText('predict-status', `Historical assessment · generated ${predictUtc(doc.timestamp)}`);
        fetchMongoHistory(lat, lng);
    } catch (error) {
        if (predictRequest === request) predictText('predict-status', error.message);
    } finally {
        if (predictRequest === request) predictRequest = null;
        if (!predictRequest) {
            predictEl('startComprehensiveAssessmentBtn').disabled = false;
            predictEl('cancelPredictBtn').hidden = true;
        }
    }
}

function toggleAutoRefresh(enable) {
    clearInterval(autoRefreshTimer);
    autoRefreshTimer = enable ? setInterval(() => {
        if (predictEl('predict-section').classList.contains('active')) runUnifiedPrediction();
    }, 10 * 60 * 1000) : null;
}

function openFactorsModal() {
    if (!currentPredictionData) return;
    const tbody = predictEl('factors-tbody');
    tbody.replaceChildren();
    for (const item of Object.values(currentPredictionData.factors || {})) {
        const row = predictNode('tr');
        for (const value of [
            item.name, item.value == null ? 'Unavailable' : `${item.value} ${item.unit || ''}`,
            item.source || 'Unavailable', [item.status, item.timestamp].filter(Boolean).join(' · '),
        ]) row.append(predictNode('td', value));
        tbody.append(row);
    }
    predictEl('factors-modal').style.display = 'flex';
}

function closeFactorsModal() {
    predictEl('factors-modal').style.display = 'none';
}

document.addEventListener('DOMContentLoaded', () => {
    initPredictLayers();
    loadLiveHotspots();
    predictEl('cancelPredictBtn').hidden = true;
    for (const id of ['predictLat','predictLng','predictRadius','includeSarCheck']) {
        predictEl(id).addEventListener('change', () => {
            if (predictRequest) cancelPredictRun();
            resetPredictReport();
            if (id === 'predictLat' || id === 'predictLng') {
                predictTarget = null;
                predictHistoryRequest++;
                predictEl('mongo-history-list').replaceChildren();
                predictText('history-count-badge', '');
            }
            predictText('predict-status', 'Inputs changed. Start a new flood assessment.');
        });
    }
});
