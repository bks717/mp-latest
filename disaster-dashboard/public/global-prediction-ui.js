let globalMapLayer;
let currentGlobalData;
let meshRequest;
let meshMode = 'risk';
const meshMarkers = new Map();
const meshId = id => document.getElementById(id);
const meshNumber = (value, unit = '') => Number.isFinite(value) ? value.toFixed(1) + unit : 'Unavailable';
const meshPercent = value => Number.isFinite(value) ? meshNumber(value * 100, '%') : 'Unavailable';
const meshActive = () => meshId('global-section').classList.contains('active');
const meshRainHour = () => Number(meshId('global-rain-horizon').value);
const meshRiskColor = score => score >= 75 ? '#ef4444' : score >= 50 ? '#f97316' : score >= 25 ? '#f59e0b' : '#34d399';
const meshRainColor = rain => rain >= 100 ? '#c084fc' : rain >= 50 ? '#2563eb' : rain >= 10 ? '#38bdf8' : '#a5f3fc';

function meshNode(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
}

function clearGlobalLayers() {
    globalMapLayer?.clearLayers();
    meshMarkers.clear();
}

function resetGlobalMapView() {
    if (typeof map !== 'undefined' && map) map.flyTo([20, 0], 2.5, { duration: 0.8 });
}

function initGlobalPredictionWorkspace() {
    resetGlobalMapView();
    if (currentGlobalData) updateGlobalExplorer();
    else if (!meshRequest) requestGlobalMesh(false);
    fetchVerificationMetrics();
}

function executeGlobalScan() {
    return requestGlobalMesh(true);
}

async function requestGlobalMesh(live) {
    if (meshRequest) return;
    const status = meshId('global-status');
    const button = meshId('runGlobalScanBtn');
    const loader = meshId('global-loader');
    button.disabled = true;
    loader.style.display = 'flex';
    meshId('global-loader-text').textContent = live ? 'Checking weather, modeled river discharge and terrain…' : 'Loading the last saved scan…';
    status.textContent = live
        ? (currentGlobalData ? 'Scan running. The map shows the previous result until the scan finishes.' : 'Scan running…')
        : 'Checking saved results…';
    try {
        meshRequest = fetch(live ? '/api/global-prediction' : '/api/global-prediction/latest', { method: live ? 'POST' : 'GET' });
        const response = await meshRequest;
        const data = await response.json();
        if (!response.ok && !data.summary) throw new Error(data.error || 'Scan service unavailable.');
        if (!data.summary) throw new Error(data.error || 'No scan result was returned.');
        currentGlobalData = data;
        const date = new Date(data.timestamp);
        const stamp = Number.isFinite(date.getTime()) ? date.toISOString().slice(0, 16).replace('T', ' ') + ' UTC' : 'time unavailable';
        const label = live ? 'Scan completed' : 'Saved scan';
        status.textContent = data.status === 'unavailable'
            ? `No cells could be screened · ${stamp}`
            : `${label} · ${stamp}${data.status === 'partial' ? ' · Partial coverage' : ''}`;
        if (data.status === 'unavailable') setGlobalMapMode('coverage');
        renderGlobalSummary(data);
        fetchGlobalHistory();
    } catch (error) {
        status.textContent = currentGlobalData
            ? `${error.message} Previous result remains on the map.`
            : error.message;
    } finally {
        meshRequest = null;
        button.disabled = false;
        loader.style.display = 'none';
    }
}

function renderGlobalSummary(data) {
    const s = data.summary;
    const checked = s.total_regions_evaluated;
    const unavailable = s.grid_cells_unavailable;
    meshId('global-coverage').textContent = Number.isFinite(checked) && Number.isFinite(unavailable) ? `${checked} / ${checked + unavailable}` : checked ?? '—';
    meshId('global-avg-risk').textContent = meshNumber(s.global_average_risk_score, ' / 100');
    meshId('global-critical-count').textContent = checked ? (s.critical_zones_count ?? 0) + (s.high_risk_count ?? 0) : '—';
    meshId('global-gdacs-count').textContent = s.gdacs_live_events_linked || '—';
    const coverage = meshId('global-coverage-note');
    coverage.hidden = false;
    coverage.textContent = Number.isFinite(unavailable)
        ? `${unavailable} sampled cells lacked usable inputs. Unsampled areas have no result.`
        : 'Coverage totals are unavailable for this saved scan.';
    updateGlobalExplorer();
}

function meshRegions() {
    return (currentGlobalData?.geojson?.features || []).flatMap(feature => {
        const [lon, lat] = feature.geometry?.coordinates || [];
        return feature.geometry?.type === 'Point' && Number.isFinite(lat) && Number.isFinite(lon)
            ? [{ ...feature.properties, lon, lat }] : [];
    });
}

function filteredMeshRegions(regions) {
    const continent = meshId('global-continent-filter').value;
    const severity = meshId('global-severity-filter').value;
    const regionGroup = region => ['North America', 'South America'].includes(region.continent) ? 'Americas' : region.continent;
    return regions.filter(region => (continent === 'ALL' || regionGroup(region) === continent)
        && (severity !== 'EMERGING' || region.is_emerging)
        && (severity !== 'HIGH_CRITICAL' || region.flood_risk_score >= 50));
}

function setGlobalMapMode(mode) {
    meshMode = mode;
    updateGlobalExplorer();
}

function updateGlobalExplorer() {
    const regions = filteredMeshRegions(meshRegions());
    const hours = meshRainHour();
    document.querySelectorAll('[data-mesh-mode]').forEach(button =>
        button.setAttribute('aria-pressed', String(button.dataset.meshMode === meshMode)));
    meshId('global-rain-control').hidden = meshMode !== 'rain';
    const key = {
        risk: 'Current index · Green <25 · Amber 25–49 · Orange 50–74 · Red ≥75',
        rain: `T+${hours}h cumulative rain · Cyan <10 mm · Blue 10–49 · Dark blue 50–99 · Purple ≥100 · Grey unavailable`,
        coverage: 'Teal = screened · Hollow grey = sampled without usable data',
    };
    meshId('global-map-key').textContent = key[meshMode];
    renderMeshOutlook();
    renderMeshRegions(regions);
    if (meshActive()) renderMeshMap(regions);
}

function renderMeshOutlook() {
    const outlook = currentGlobalData?.rainfall_outlook || [];
    const max = Math.max(1, ...outlook.map(horizon => horizon.mean_rain_mm));
    meshId('global-rain-outlook').replaceChildren(...[24, 48, 72].map(hours => {
        const point = outlook.find(horizon => horizon.hour === hours);
        const button = meshNode('button');
        button.type = 'button';
        button.setAttribute('aria-pressed', String(meshMode === 'rain' && meshRainHour() === hours));
        button.append(meshNode('strong', `T+${hours}h`), meshNode('span', meshNumber(point?.mean_rain_mm, ' mm')));
        if (point) {
            const bar = meshNode('meter');
            bar.max = max;
            bar.value = point.mean_rain_mm;
            bar.setAttribute('aria-label', 'Mean accumulated rain in millimetres');
            button.append(bar);
        }
        button.onclick = () => {
            meshId('global-rain-horizon').value = String(hours);
            setGlobalMapMode('rain');
        };
        return button;
    }));
    meshId('global-rain-cohort').textContent = outlook.length
        ? `Mean cumulative forecast across the same ${outlook[0].cells} screened cells at every horizon.`
        : 'Complete horizon totals are unavailable for this scan.';
}

function renderMeshMap(regions) {
    if (typeof map === 'undefined' || !map) return;
    if (!globalMapLayer) globalMapLayer = L.featureGroup().addTo(map);
    clearGlobalLayers();
    const hours = meshRainHour();
    for (const region of regions) {
        const rain = region[`forecast_rain_${hours}h_mm`];
        const score = region.flood_risk_score;
        const rainAvailable = Number.isFinite(rain);
        const color = meshMode === 'coverage' ? '#2dd4bf'
            : meshMode === 'rain' ? (rainAvailable ? meshRainColor(rain) : '#94a3b8') : meshRiskColor(score);
        const metric = meshMode === 'rain' ? meshNumber(rain, ' mm forecast')
            : meshMode === 'coverage' ? 'Screened' : meshNumber(score, ' / 100 screening index');
        const marker = L.circleMarker([region.lat, region.lon], {
            radius: meshMode === 'risk' && score >= 50 ? 7 : 5,
            color: '#0f172a', fillColor: color, weight: 1, fillOpacity: .9,
        }).addTo(globalMapLayer);
        const popup = meshNode('div', undefined, 'mesh-popup');
        const details = meshNode('button', 'Inspect location', 'btn btn-primary');
        details.onclick = () => openRegionDrilldown(region);
        popup.append(meshNode('strong', region.name), meshNode('span', metric), details);
        marker.bindTooltip(meshNode('span', `${region.name} · ${metric}`));
        marker.bindPopup(popup);
        meshMarkers.set(region.id, marker);
    }
    if (meshMode === 'coverage') {
        for (const gap of currentGlobalData?.coverage_gaps || []) {
            const popup = meshNode('div', undefined, 'mesh-popup');
            popup.append(meshNode('strong', 'Screening unavailable'), meshNode('span', `${gap.lat.toFixed(2)}°, ${gap.lon.toFixed(2)}°`));
            const reasons = meshNode('ul');
            for (const reason of gap.reasons || []) reasons.append(meshNode('li', reason.replaceAll('_', ' ')));
            popup.append(reasons);
            L.circleMarker([gap.lat, gap.lon], { radius: 4, color: '#94a3b8', fill: false, weight: 2 })
                .addTo(globalMapLayer).bindPopup(popup);
        }
    }
}

function renderMeshRegions(regions) {
    const list = meshId('global-regions-list');
    const hours = meshRainHour();
    const rain = region => region[`forecast_rain_${hours}h_mm`];
    const rank = region => meshMode === 'rain' ? rain(region) : region.flood_risk_score;
    const ordered = regions.toSorted((a, b) => (rank(b) ?? -1) - (rank(a) ?? -1));
    meshId('global-list-count').textContent = ordered.length ? `${ordered.length} matched` : '';
    if (!ordered.length) {
        list.replaceChildren(meshNode('p', currentGlobalData ? 'No screened locations match these filters.' : 'Run a scan to see screened locations.', 'hint'));
        return;
    }
    list.replaceChildren(...ordered.map(region => {
        const card = meshNode('article', undefined, 'mesh-region');
        const head = meshNode('div', undefined, 'mesh-region-head');
        const color = meshMode === 'rain'
            ? (Number.isFinite(rain(region)) ? meshRainColor(rain(region)) : '#94a3b8')
            : meshRiskColor(region.flood_risk_score);
        card.style.setProperty('--mesh-color', color);
        const value = meshNode('strong', meshMode === 'rain' ? meshNumber(rain(region), ' mm') : meshNumber(region.flood_risk_score, ' / 100'));
        head.append(meshNode('strong', region.name), value);
        const buttons = meshNode('div', undefined, 'mesh-controls');
        const inspect = meshNode('button', 'Inspect location', 'btn btn-secondary');
        inspect.onclick = () => openRegionDrilldown(region);
        const focus = meshNode('button', 'Locate on map', 'btn btn-secondary');
        focus.onclick = () => {
            map.setView([region.lat, region.lon], 6);
            meshMarkers.get(region.id)?.openPopup();
        };
        buttons.append(inspect, focus);
        card.append(head, meshNode('p', `${region.country} · ${region.basin}`, 'hint'), buttons);
        return card;
    }));
}

function meshEvidence(title, entries) {
    const section = meshNode('section', undefined, 'mesh-card');
    const values = meshNode('dl');
    for (const [key, value] of entries) values.append(meshNode('dt', key), meshNode('dd', value));
    section.append(meshNode('h3', title, 'section-label'), values);
    return section;
}

function openRegionDrilldown(region) {
    meshId('gmodal-title').textContent = region.name;
    meshId('gmodal-basin').textContent = `${region.country} · ${region.lat.toFixed(3)}°, ${region.lon.toFixed(3)}°`;
    const onset = region.probability_source === 'validated_flood_onset_forecast' && Number.isFinite(region.flood_occurrence_probability)
        ? meshPercent(region.flood_occurrence_probability) : 'Unavailable';
    const freshness = Object.entries(region.freshness || {}).filter(([source]) =>
        ['ecmwf_observation', 'ecmwf_forecast', 'glofas_discharge'].includes(source)).map(([source, info]) => [
        { ecmwf_observation: 'Weather analysis', ecmwf_forecast: 'Rain forecast', glofas_discharge: 'Modeled discharge' }[source],
        info.timestamps?.forecast_valid_time || info.timestamps?.observation_time || 'Valid time unavailable',
    ]);
    meshId('gmodal-evidence').replaceChildren(
        meshEvidence('Screening result', [
            ['Current index', meshNumber(region.flood_risk_score, ' / 100')],
            ['72h screening estimate', meshNumber(region.peak_risk_score, ' / 100')],
            ['Primary driver', region.primary_driver || 'Unavailable'],
            ['Calibrated flood onset', onset],
        ]),
        meshEvidence('ECMWF forecast rainfall', [24, 48, 72].map(hours => [
            `T+${hours}h cumulative`, meshNumber(region[`forecast_rain_${hours}h_mm`], ' mm'),
        ])),
        meshEvidence('Modeled river and terrain inputs', [
            ['GloFAS discharge', meshNumber(region.river_discharge_m3s, ' m³/s')],
            ['Discharge / reference flow', meshNumber(region.discharge_ratio, '×')],
            ['Root-zone volumetric soil moisture', meshNumber(region.soil_moisture, ' m³/m³')],
            ['Copernicus DEM elevation', meshNumber(region.elevation_m, ' m')],
        ]),
        meshEvidence('Provider valid times', freshness.length ? freshness : [['Source times', 'Unavailable for this scan']]),
        meshNode('p', 'The screening estimate ranks locations for follow-up. Local assessment is needed to check inundation and impacts.', 'hint'),
    );
    meshId('gmodal-jump-btn').onclick = () => {
        meshId('global-region-modal').close();
        switchTab('predict');
        meshId('predictLat').value = region.lat.toFixed(4);
        meshId('predictLng').value = region.lon.toFixed(4);
        setPredictTarget(region.lat, region.lon, true);
        runUnifiedPrediction();
    };
    meshId('global-region-modal').showModal();
}

async function fetchGlobalHistory() {
    const list = meshId('global-history-list');
    try {
        const response = await fetch('/api/global-prediction/history?limit=6');
        if (!response.ok) throw new Error();
        const { history = [] } = await response.json();
        list.replaceChildren(...history.map(scan => {
            const row = meshNode('div', undefined, 'global-kpi-card');
            const time = new Date(scan.timestamp);
            row.append(meshNode('strong', Number.isFinite(time.getTime()) ? time.toLocaleString() : 'Saved scan'));
            row.append(meshNode('p', `${scan.summary?.total_regions_evaluated ?? '—'} screened · Mean index ${meshNumber(scan.summary?.global_average_risk_score, ' / 100')}`, 'hint'));
            return row;
        }));
        if (!history.length) list.textContent = 'No saved scans yet.';
    } catch {
        list.textContent = 'Scan history unavailable.';
    }
}

async function fetchVerificationMetrics() {
    const list = meshId('verif-recent-list');
    try {
        const response = await fetch('/api/global-prediction/verification-metrics');
        if (!response.ok) throw new Error();
        const metrics = await response.json();
        for (const [id, value] of Object.entries({
            csi: metrics.critical_success_index, 'hit-rate': metrics.hit_rate, far: metrics.false_alarm_ratio,
        })) meshId('verif-' + id).textContent = meshPercent(value);
        for (const [id, value] of Object.entries({
            hits: metrics.hits, misses: metrics.misses, fa: metrics.false_alarms, unavail: metrics.data_unavailable,
        })) meshId('verif-' + id).textContent = value ?? 0;
        const recent = metrics.recent_audits || [];
        list.replaceChildren(...recent.slice(0, 4).map(a => meshNode('p',
            `${a.region_name || 'Catchment'} · T+${a.target_horizon_hours ?? '—'}h · ${a.verification_status?.replaceAll('_', ' ') || 'Pending'}`, 'hint')));
        if (!recent.length) list.textContent = 'No forecast checkpoints have been audited yet.';
    } catch {
        list.textContent = 'Verification metrics unavailable.';
    }
}

async function triggerVerificationAudit() {
    if (typeof toast === 'function') toast('Executing Closed-Loop Forecast Verification Audit...', 'info', 2000);
    try {
        const resp = await fetch('/api/global-prediction/verify', { method: 'POST' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        await fetchVerificationMetrics();
        if (typeof toast === 'function') {
            toast(`Audit complete: Evaluated ${data.audited_checkpoints || 0} forecast checkpoints against satellite & gauge observations.`, 'ok', 3500);
        }
    } catch (e) {
        console.error("Verification audit failed:", e);
        if (typeof toast === 'function') toast(`Audit notice: ${e.message}`, 'err', 3000);
    }
}
