const express = require('express');
const { requireOperator } = require('./alerts/routes');
const mgmt = require('./management');
const predictionStore = require('./prediction_store');

const router = express.Router();

function badInput(message) {
    const error = new Error(message);
    error.status = 400;
    throw error;
}

function text(value, name, max, optional = false) {
    if (optional && (value == null || value === '')) return '';
    if (typeof value !== 'string' || !value.trim() || value.trim().length > max || /\x00/.test(value)) {
        badInput(`${name} must contain 1–${max} characters.`);
    }
    return value.trim();
}

function integer(value, name, min, max) {
    const number = typeof value === 'string' && /^-?\d+$/.test(value) ? Number(value) : value;
    if (!Number.isSafeInteger(number) || number < min || number > max) badInput(`${name} is out of range.`);
    return number;
}

function option(value, name, allowed) {
    if (!allowed.includes(value)) badInput(`Invalid ${name}.`);
    return value;
}

function handler(callback) {
    return async (req, res) => {
        try {
            await callback(req, res);
        } catch (error) {
            if (error.status === 400) return res.status(400).json({ error: error.message });
            console.error('Agency Ops request failed:', error.code || error.name);
            res.status(503).json({ error: 'Agency Ops could not complete this request. Try again.' });
        }
    };
}

const registers = {
    inventory: {
        list: mgmt.listInventory, add: mgmt.addInventory, edit: mgmt.editInventory.immediate, remove: mgmt.removeInventory,
        fields: (body, editing = false) => ({
            item_name: text(body.item_name, 'Item', 120), location: text(body.location, 'Location', 120),
            ...(editing && body.quantity === undefined ? {} : { quantity: integer(body.quantity, 'Quantity', 0, 1000000000) }),
            ...(editing && body.reorder_level === undefined ? {} : {
                reorder_level: body.reorder_level == null || body.reorder_level === '' ? null : integer(body.reorder_level, 'Restock level', 0, 1000000000),
            }),
        }),
    },
    evacuees: {
        list: mgmt.listEvacuees, add: mgmt.addEvacuee, edit: mgmt.editEvacuee, remove: mgmt.removeEvacuee,
        fields: body => ({ name: text(body.name, 'Reference', 120), age: body.age == null || body.age === '' ? null : integer(body.age, 'Age', 0, 130), status: option(body.status, 'evacuee status', ['safe', 'missing', 'evacuated']), shelter_id: text(body.shelter_id, 'Shelter', 120, true) || null }),
    },
    personnel: {
        list: mgmt.listPersonnel, add: mgmt.addPersonnel, edit: mgmt.editPersonnel, remove: mgmt.removePersonnel,
        fields: body => ({ name: text(body.name, 'Name or call sign', 120), role: text(body.role, 'Role', 80), status: option(body.status, 'personnel status', ['available', 'deployed']), assigned_zone: text(body.assigned_zone, 'Assignment', 120, true) || null }),
    },
};

const recordId = value => integer(value, 'Record ID', 1, Number.MAX_SAFE_INTEGER);
for (const [name, register] of Object.entries(registers)) {
    const path = `/api/${name}`;
    router.get(path, requireOperator, handler((req, res) => res.json(register.list())));
    router.post(path, requireOperator, handler((req, res) => res.status(201).json({ id: register.add(register.fields(req.body || {})) })));
    router.put(`${path}/:id`, requireOperator, handler((req, res) => {
        const id = recordId(req.params.id);
        return register.edit({ ...register.fields(req.body || {}, true), id }, req.alertOperator)
            ? res.json({ id }) : res.status(404).json({ error: 'Record not found.' });
    }));
    router.delete(`${path}/:id`, requireOperator, handler((req, res) => register.remove(recordId(req.params.id))
        ? res.json({ success: true }) : res.status(404).json({ error: 'Record not found.' })));
}

router.get('/api/inventory/:id/movements', requireOperator, handler((req, res) => {
    const movements = mgmt.inventoryMovements(recordId(req.params.id));
    return movements ? res.json({ movements }) : res.status(404).json({ error: 'Inventory item not found.' });
}));

router.patch('/api/inventory/:id/stock', requireOperator, handler((req, res) => {
    const body = req.body || {};
    const delta = integer(body.delta, 'Stock adjustment', -1000000000, 1000000000);
    if (!delta) badInput('Stock adjustment must be nonzero.');
    const reason = text(body.reason, 'Reason', 300);
    const requestId = text(body.request_id, 'Request ID', 64);
    if (!/^[\w-]+$/.test(requestId)) badInput('Invalid request ID.');
    const expectedQuantity = integer(body.expected_quantity, 'Current quantity', 0, 1000000000);
    const result = mgmt.adjustInventory.immediate(recordId(req.params.id), delta, reason, req.alertOperator, requestId, expectedQuantity);
    if (result.status === 'missing') return res.status(404).json({ error: 'Inventory item not found.' });
    if (result.status === 'conflict') return res.status(409).json({ error: 'This adjustment conflicts with the recorded stock. Refresh and reopen the item before adjusting it.' });
    if (result.status === 'invalid_stock') return res.status(422).json({ error: 'The adjustment would put the quantity outside the allowed range.' });
    return res.json({ item: result.item });
}));

const prefix = '/api/agency-ops';
router.use(prefix, requireOperator);

function evidenceSnapshot(record) {
    const coords = record.coordinates;
    const evidence = record.sar_evidence;
    const stats = record.combined_summary;
    const assessmentTime = new Date(record.timestamp);
    const acquisitionTime = new Date(evidence?.acquisition_time);
    if (!coords || !evidence?.scene_id || !evidence.acquisition_time || !stats || !record.coverage ||
        !Number.isFinite(assessmentTime.valueOf()) || !Number.isFinite(acquisitionTime.valueOf()) ||
        !Number.isFinite(coords.lat) || !Number.isFinite(coords.lng)) return null;
    return {
        id: String(record._id), coordinates: coords, assessed_at: assessmentTime.toISOString(),
        acquired_at: acquisitionTime.toISOString(), scene_id: evidence.scene_id,
        extent_km: record.coverage.assessment_extent_km, exposure_available: record.coverage.osm_available === true,
        inundation_km2: stats.total_inundation_area_km2 ?? null,
        building_overlaps: stats.total_flooded_buildings ?? null,
        estimated_people: stats.total_population_exposed ?? null,
    };
}

router.get(`${prefix}/evidence`, handler(async (req, res) => {
    const records = await predictionStore.getImpactAssessmentHistory({ limit: 50 });
    res.json({ evidence: records.map(evidenceSnapshot).filter(Boolean) });
}));

router.get(`${prefix}/handovers`, handler((req, res) => res.json({ handovers: mgmt.listHandovers() })));
router.post(`${prefix}/handovers`, handler(async (req, res) => {
    const body = req.body || {};
    const requestId = text(body.request_id, 'Request ID', 64);
    if (!/^[\w-]+$/.test(requestId)) badInput('Invalid request ID.');
    const operator = req.alertOperator;
    const existing = mgmt.findHandoverRequest(operator, requestId);
    if (existing) return res.json(mgmt.getHandover(existing.id));
    const title = text(body.title, 'Incident title', 100);
    const briefing = text(body.briefing, 'Briefing', 1500, true);
    const hours = option(body.shift_hours, 'shift duration', [4, 8, 12, 24]);
    if (!Array.isArray(body.tasks) || body.tasks.length < 1 || body.tasks.length > 8) badInput('Include 1–8 assignments.');
    const tasks = body.tasks.map(task => ({
        objective: text(task?.objective, 'Assignment', 200), team: text(task?.team, 'Responsible team', 80),
    }));
    let evidence = null;
    if (body.evidence_id != null && body.evidence_id !== '') {
        const id = text(body.evidence_id, 'Impact report ID', 24);
        if (!/^[a-f0-9]{24}$/.test(id)) badInput('Invalid Impact report ID.');
        const report = await predictionStore.getImpactAssessmentById(id);
        evidence = report && evidenceSnapshot(report);
        if (!evidence) return res.status(404).json({ error: 'A saved SAR-linked Impact report was not found.' });
    }
    const startedAt = new Date();
    const result = mgmt.createHandover.immediate({
        title, briefing, operator, request_id: requestId, evidence: evidence && JSON.stringify(evidence),
        started_at: startedAt.toISOString(), ends_at: new Date(startedAt.getTime() + hours * 3600000).toISOString(),
    }, tasks);
    return res.status(result.created ? 201 : 200).json(mgmt.getHandover(result.id));
}));

router.get(`${prefix}/handovers/:id`, handler((req, res) => {
    const handover = mgmt.getHandover(recordId(req.params.id));
    return handover ? res.json(handover) : res.status(404).json({ error: 'Handover not found.' });
}));

router.patch(`${prefix}/handovers/:id/tasks/:taskId`, handler((req, res) => {
    const id = recordId(req.params.id);
    const body = req.body || {};
    const state = option(body.state, 'assignment status', ['in_progress', 'blocked', 'done']);
    const note = text(body.note, 'Update note', 600, state !== 'blocked' && state !== 'done');
    const version = integer(body.version, 'Assignment version', 0, Number.MAX_SAFE_INTEGER);
    const result = mgmt.transitionTask.immediate(id, recordId(req.params.taskId), version, state, note, req.alertOperator);
    if (result === 'missing') return res.status(404).json({ error: 'Assignment not found.' });
    if (result === 'conflict') return res.status(409).json({ error: 'Assignment changed or this transition is unavailable. Refresh and try again.' });
    return res.json(mgmt.getHandover(id));
}));

router.get(`${prefix}/handovers/:id/briefing`, handler((req, res) => {
    const id = recordId(req.params.id);
    const handover = mgmt.getHandover(id);
    if (!handover) return res.status(404).json({ error: 'Handover not found.' });
    const e = handover.evidence;
    const lines = [
        'FloodWatch internal shift handover', handover.title,
        `Operational period: ${handover.started_at} – ${handover.ends_at}`,
        `Recorded by: ${handover.operator}`, '', handover.briefing, '',
        'Impact evidence',
        ...(e ? [
            `Report ${e.id} · assessed ${e.assessed_at}`,
            `Sentinel-1 ${e.scene_id} · captured ${e.acquired_at}`,
            `Coverage: ${e.extent_km} × ${e.extent_km} km at ${e.coordinates.lat}, ${e.coordinates.lng}`,
            `Potential inundation: ${e.inundation_km2 ?? 'unavailable'} km²`,
            e.exposure_available ? `Mapped building overlaps: ${e.building_overlaps ?? 'unavailable'} · Estimated people: ${e.estimated_people ?? 'unavailable'}` : 'Mapped exposure unavailable.',
        ] : ['No saved assessment attached.']),
        '', 'Assignments', ...handover.tasks.map(task => `#${task.id} [${task.state}] ${task.team} — ${task.objective}`),
        '', 'Activity', ...handover.activity.map(event => `${event.timestamp} ${event.operator}${event.task_id ? ` · #${event.task_id} ${event.from_state} → ${event.to_state}` : ''}${event.note ? ` · ${event.note}` : ''}`),
        '', 'For internal coordination. Public warnings and dispatch remain separate workflows.',
    ];
    res.attachment(`floodwatch-handover-${id}.txt`).type('text/plain').send(lines.join('\n'));
}));

module.exports = router;
