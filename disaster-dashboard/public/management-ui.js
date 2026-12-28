(() => {
    'use strict';

    const el = id => document.getElementById(id);
    const prefix = '/api/agency-ops';
    const stateNames = {open: 'Open', in_progress: 'In progress', blocked: 'Blocked', done: 'Completed'};
    const transitions = {open: ['in_progress', 'blocked'], in_progress: ['blocked', 'done'], blocked: ['in_progress'], done: []};
    let token = '';
    let session = 0;
    let draftRequest;
    let registerKind = 'inventory';
    let registerRecords = null;
    let registerLoad = 0;
    let editorVersion = 0;
    let initialized = false;
    let evidenceById = new Map();

    function node(tag, label, className) {
        const result = document.createElement(tag);
        if (label != null) result.textContent = label;
        if (className) result.className = className;
        return result;
    }

    function button(label, callback, style = 'ghost') {
        const result = node('button', label, 'btn btn-' + style);
        result.type = 'button';
        result.addEventListener('click', callback);
        return result;
    }

    function message(text, error = false) {
        el('ops-status').textContent = text;
        el('ops-status').classList.toggle('ops-error', error);
    }

    async function request(path, {method = 'GET', body, download = false} = {}) {
        const currentSession = session;
        const headers = {Authorization: 'Bearer ' + token};
        if (body) headers['Content-Type'] = 'application/json';
        const response = await fetch(path, {method, headers, body: body && JSON.stringify(body), cache: 'no-store'});
        const result = download && response.ok ? await response.blob() : await response.json().catch(() => ({}));
        if (session !== currentSession) throw new Error('Agency Ops is locked.');
        if (!response.ok) {
            if (response.status === 401) lock();
            throw new Error(result.error || 'Agency Ops could not complete the request.');
        }
        return result;
    }

    function lock() {
        token = '';
        session++;
        draftRequest = undefined;
        evidenceById.clear();
        registerRecords = null;
        registerLoad++;
        closeRegisterEditor();
        el('ops-register-overview').replaceChildren();
        el('ops-register-count').textContent = '';
        el('ops-register-search').value = '';
        el('ops-evidence-preview').textContent = '';
        el('ops-token').value = '';
        el('ops-workspace').hidden = true;
        el('ops-lock').hidden = true;
        el('ops-connect').hidden = false;
        for (const id of ['ops-shift-list', 'ops-evidence', 'ops-handover', 'ops-record-list', 'ops-record-form', 'ops-task-drafts']) {
            el(id).replaceChildren();
        }
        el('ops-create').reset();
        message('Agency Ops is locked.');
    }

    function addChoices(select, items, placeholder, selected = '') {
        select.replaceChildren(new Option(placeholder, ''));
        for (const item of items) select.append(new Option(item.label, item.value));
        if ([...select.options].some(item => item.value === selected)) select.value = selected;
    }

    const utc = value => new Date(value).toISOString().slice(0, 16).replace('T', ' ') + ' UTC';
    const value = input => input == null ? 'Unavailable' : String(input);

    async function refreshHandovers(selected = el('ops-shift-list').value) {
        const {handovers} = await request(prefix + '/handovers');
        addChoices(el('ops-shift-list'), handovers.map(shift => ({
            value: shift.id,
            label: `${shift.title} · ${shift.done}/${shift.total} complete${shift.blocked ? ' · ' + shift.blocked + ' blocked' : ''}`,
        })), handovers.length ? 'Select a saved handover' : 'No handovers saved');
        if (selected && handovers.some(shift => String(shift.id) === String(selected))) {
            el('ops-shift-list').value = selected;
            await openHandover(selected);
        } else {
            el('ops-handover').replaceChildren();
        }
    }

    async function refreshEvidence() {
        const select = el('ops-evidence');
        const selected = select.value;
        const {evidence} = await request(prefix + '/evidence');
        evidenceById = new Map(evidence.map(report => [report.id, report]));
        addChoices(select, evidence.map(report => ({
            value: report.id,
            label: `${report.coordinates.lat.toFixed(4)}, ${report.coordinates.lng.toFixed(4)} · ${utc(report.acquired_at)} · ${report.extent_km} km`,
        })), evidence.length ? 'No report attached' : 'No saved SAR-linked reports', selected);
        showEvidencePreview();
    }

    function showEvidencePreview() {
        const e = evidenceById.get(el('ops-evidence').value);
        el('ops-evidence-preview').textContent = e
            ? `${e.extent_km} × ${e.extent_km} km SAR footprint · captured ${utc(e.acquired_at)}. ${e.exposure_available ? value(e.building_overlaps) + ' mapped building overlaps.' : 'Mapped exposure unavailable.'}`
            : '';
    }

    async function openHandover(id) {
        if (!id) {
            el('ops-handover').replaceChildren();
            return;
        }
        const report = await request(prefix + '/handovers/' + id);
        if (el('ops-shift-list').value === String(id)) renderHandover(report);
    }

    function renderHandover(report) {
        const container = el('ops-handover');
        const card = node('article', null, 'ops-card');
        const blocked = report.tasks.filter(task => task.state === 'blocked').length;
        const done = report.tasks.filter(task => task.state === 'done').length;
        const ended = Date.parse(report.ends_at) <= Date.now();
        card.append(node('h3', report.title), node('p', `${utc(report.started_at)} → ${utc(report.ends_at)}`, 'hint'));
        const status = node('div', null, 'ops-row');
        status.append(node('span', `${done} / ${report.tasks.length} completed`, 'chip'));
        if (blocked) status.append(node('span', `${blocked} blocked`, 'chip chip-warning'));
        if (ended && done < report.tasks.length) status.append(node('span', 'Shift ended · work open', 'chip chip-warning'));
        card.append(status);
        if (report.briefing) card.append(node('p', report.briefing, 'ops-wrap'));

        const evidence = node('div', null, 'ops-evidence-card');
        evidence.append(node('h4', 'Impact evidence'));
        if (report.evidence) {
            const e = report.evidence;
            evidence.append(
                node('div', `${e.extent_km} × ${e.extent_km} km · ${e.coordinates.lat}, ${e.coordinates.lng}`),
                node('div', `SAR captured ${utc(e.acquired_at)} · report saved ${utc(e.assessed_at)}`, 'hint'),
                node('div', e.scene_id, 'ops-scene'),
                node('div', `Potential inundation · ${value(e.inundation_km2)} km²`),
                node('div', e.exposure_available
                    ? `${value(e.building_overlaps)} building overlaps · ${value(e.estimated_people)} estimated residents`
                    : 'Mapped exposure unavailable', 'hint')
            );
            evidence.append(button('Show location', () => setTarget(e.coordinates.lat, e.coordinates.lng, true)));
        } else {
            evidence.append(node('div', 'No saved Impact report attached.', 'hint'));
        }
        card.append(evidence, node('h4', 'Assignments'));
        for (const task of report.tasks) {
            const section = node('div', null, 'ops-task');
            section.append(node('strong', task.objective, 'ops-wrap'), node('div', `${task.team} · ${stateNames[task.state]}`, 'hint'));
            if (transitions[task.state].length) {
                const form = node('form', null, 'ops-form');
                const select = node('select', null, 'field');
                select.setAttribute('aria-label', 'New assignment status');
                addChoices(select, transitions[task.state].map(state => ({value: state, label: stateNames[state]})), 'Change status');
                select.required = true;
                const note = node('input', null, 'field');
                note.maxLength = 600;
                note.placeholder = 'Progress note or blocker';
                note.setAttribute('aria-label', 'Assignment update note');
                select.addEventListener('change', () => { note.required = ['blocked', 'done'].includes(select.value); });
                const save = node('button', 'Record update', 'btn btn-ghost');
                save.type = 'submit';
                form.append(select, note, save);
                form.onsubmit = event => {
                    event.preventDefault();
                    run(save, async () => {
                        const updated = await request(`${prefix}/handovers/${report.id}/tasks/${task.id}`, {
                            method: 'PATCH', body: {state: select.value, note: note.value.trim(), version: task.version},
                        });
                        if (el('ops-shift-list').value === String(updated.id)) await refreshHandovers(updated.id);
                        message('Assignment update saved.');
                    });
                };
                section.append(form);
            }
            card.append(section);
        }
        const activity = node('details', null, 'ops-activity');
        activity.append(node('summary', 'Activity log'));
        const log = node('ol');
        for (const entry of [...report.activity].reverse()) {
            const change = entry.task_id ? ` · #${entry.task_id} ${stateNames[entry.from_state]} → ${stateNames[entry.to_state]}` : '';
            log.append(node('li', `${utc(entry.timestamp)} · ${entry.operator}${change}${entry.note ? ' · ' + entry.note : ''}`, 'ops-wrap'));
        }
        activity.append(log);
        card.append(activity, button('Download shift briefing', event => run(event.currentTarget, async () => {
            const blob = await request(`${prefix}/handovers/${report.id}/briefing`, {download: true});
            const url = URL.createObjectURL(blob);
            const link = node('a');
            link.href = url;
            link.download = `floodwatch-handover-${report.id}.txt`;
            link.click();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
        })));
        container.replaceChildren(card);
    }

    async function run(control, operation) {
        control.disabled = true;
        try { await operation(); }
        catch (error) { message(error.message, true); }
        finally { control.disabled = false; }
    }

    function addTask() {
        const container = el('ops-task-drafts');
        if (container.children.length >= 8) return;
        const draft = node('fieldset', null, 'ops-task ops-form');
        draft.append(node('legend', 'Assignment'));
        for (const [name, label, max] of [['objective', 'Task', 200], ['team', 'Responsible team', 80]]) {
            const field = node('label', label);
            const input = node('input', null, 'field');
            input.name = name;
            input.maxLength = max;
            input.required = true;
            field.append(input);
            draft.append(field);
        }
        draft.append(button('Remove assignment', () => {
            if (container.children.length > 1) draft.remove();
            else message('Include at least one assignment.');
        }));
        container.append(draft);
    }

    const registers = {
        inventory: {
            title: 'Inventory', add: 'Add item',
            description: 'Supplies recorded by item and storage location. Restock levels are optional per item.',
            statuses: [['restock', 'Restock due'], ['out', 'Out of stock'], ['stock', 'In stock']],
            fields: [
                ['item_name', 'Item'], ['quantity', 'Opening quantity', 'number'], ['location', 'Storage location'],
                ['reorder_level', 'Restock level (optional)', 'number', true],
            ],
        },
        evacuees: {
            title: 'Evacuees', add: 'Add evacuee',
            description: 'Manually recorded welfare status and shelter assignments. Use a case reference where possible.',
            statuses: [['missing', 'Missing'], ['evacuated', 'Evacuated'], ['safe', 'Safe']],
            fields: [['name', 'Case reference or name'], ['age', 'Age (optional)', 'number', true], ['status', 'Status', ['safe', 'missing', 'evacuated']], ['shelter_id', 'Shelter (optional)', 'text', true]],
        },
        personnel: {
            title: 'Personnel', add: 'Add team member',
            description: 'Recorded availability and assignments for local response personnel.',
            statuses: [['available', 'Available'], ['deployed', 'Deployed']],
            fields: [['name', 'Name or call sign'], ['role', 'Role'], ['status', 'Status', ['available', 'deployed']], ['assigned_zone', 'Assignment (optional)', 'text', true]],
        },
    };

    function registerStatus(kind, record) {
        if (kind !== 'inventory') return record.status;
        if (record.quantity === 0) return 'out';
        return record.reorder_level != null && record.quantity <= record.reorder_level ? 'restock' : 'stock';
    }

    function closeRegisterEditor() {
        editorVersion++;
        const form = el('ops-record-form');
        form.hidden = true;
        form.onsubmit = null;
        form.replaceChildren();
    }

    function openRegisterEditor(title) {
        const form = el('ops-record-form');
        closeRegisterEditor();
        form.hidden = false;
        form.append(node('h4', title));
        return form;
    }

    function inputField(form, name, caption, type = 'text', optional = false, initial) {
        const label = node('label', caption);
        const input = node(Array.isArray(type) ? 'select' : 'input', null, 'field');
        input.name = name;
        input.required = !optional;
        if (Array.isArray(type)) {
            for (const choice of type) input.append(new Option(choice.replace(/^./, c => c.toUpperCase()), choice));
        } else {
            input.type = type;
            input.maxLength = name === 'role' ? 80 : 120;
            if (type === 'number') {
                input.min = 0;
                input.max = name === 'age' ? 130 : 1000000000;
            }
        }
        if (initial != null) input.value = initial;
        label.append(input);
        form.append(label);
        return input;
    }

    function editorActions(form, label) {
        const actions = node('div', null, 'ops-row');
        const save = node('button', label, 'btn btn-primary');
        save.type = 'submit';
        actions.append(save, button('Cancel', closeRegisterEditor));
        form.append(actions);
    }

    function recordForm(kind, record) {
        const form = openRegisterEditor(record ? 'Edit register entry' : registers[kind].add);
        const version = editorVersion;
        for (const [name, caption, type, optional] of registers[kind].fields) {
            if (kind === 'inventory' && record && name === 'quantity') continue;
            inputField(form, name, caption, type, optional, record?.[name]);
        }
        editorActions(form, record ? 'Save changes' : 'Save record');
        form.onsubmit = event => {
            event.preventDefault();
            const body = Object.fromEntries(new FormData(form));
            run(event.submitter, async () => {
                await request('/api/' + kind + (record ? '/' + record.id : ''), {method: record ? 'PUT' : 'POST', body});
                if (version === editorVersion) closeRegisterEditor();
                message('Register entry saved.');
                if (registerKind === kind) await loadRecords();
            });
        };
        form.querySelector('input, select')?.focus();
    }

    function makeRequestId() {
        return Array.from(crypto.getRandomValues(new Uint32Array(4)), part => part.toString(16).padStart(8, '0')).join('');
    }

    function stockForm(item) {
        const form = openRegisterEditor('Adjust stock · ' + item.item_name);
        const version = editorVersion;
        const current = Number(item.quantity);
        form.append(node('p', `On hand · ${current.toLocaleString()} at ${item.location}`, 'hint'));
        const direction = inputField(form, 'direction', 'Movement', ['receive', 'remove']);
        const amount = inputField(form, 'amount', 'Quantity', 'number');
        amount.min = 1;
        const reason = inputField(form, 'reason', 'Reason');
        reason.maxLength = 300;
        reason.placeholder = 'Supply delivery or stocktake correction';
        const after = node('p', '', 'hint');
        after.setAttribute('aria-live', 'polite');
        const signedAmount = () => Number(amount.value) * (direction.value === 'receive' ? 1 : -1);
        const preview = () => {
            const next = current + signedAmount();
            after.textContent = amount.value ? `Balance after update · ${next.toLocaleString()}` : '';
            amount.setCustomValidity(next < 0 || next > 1000000000 ? 'The resulting balance is outside the allowed range.' : '');
        };
        amount.oninput = preview;
        direction.onchange = preview;
        form.append(after);
        editorActions(form, 'Record movement');
        let attempt;
        form.onsubmit = event => {
            event.preventDefault();
            const delta = signedAmount();
            const note = reason.value.trim();
            if (!attempt || attempt.delta !== delta || attempt.reason !== note) attempt = {delta, reason: note, request_id: makeRequestId()};
            run(event.submitter, async () => {
                await request(`/api/inventory/${item.id}/stock`, {
                    method: 'PATCH', body: {...attempt, expected_quantity: current},
                });
                if (version === editorVersion) closeRegisterEditor();
                message('Stock movement recorded.');
                if (registerKind === 'inventory') await loadRecords();
            });
        };
        amount.focus();
    }

    async function showMovements(item) {
        const details = openRegisterEditor('Stock history · ' + item.item_name);
        const version = editorVersion;
        details.append(button('Close history', closeRegisterEditor));
        const {movements} = await request(`/api/inventory/${item.id}/movements`);
        if (version !== editorVersion) return;
        if (!movements.length) {
            details.append(node('p', 'No stock movements recorded for this item.', 'hint'));
            return;
        }
        const list = node('ul', null, 'ops-register-movements');
        for (const movement of movements) {
            const row = node('li', null, 'ops-wrap');
            row.append(
                node('strong', `${movement.quantity_before} → ${movement.quantity_after} · ${movement.reason}`),
                node('div', `${utc(movement.recorded_at)} · ${movement.operator}`, 'hint')
            );
            list.append(row);
        }
        details.append(list);
    }

    function renderRecords() {
        const kind = registerKind;
        const options = [['', 'All records'], ...registers[kind].statuses];
        const filter = el('ops-register-filter').value;
        const terms = el('ops-register-search').value.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean);
        const overview = el('ops-register-overview');
        const list = el('ops-record-list');
        list.replaceChildren();
        overview.replaceChildren();
        if (!registerRecords) return;

        const rows = [];
        const totals = new Map(options.map(([status]) => [status, 0]));
        for (const record of registerRecords) {
            const status = registerStatus(kind, record);
            totals.set(status, (totals.get(status) || 0) + 1);
            if (filter && status !== filter) continue;
            const searchText = [...registers[kind].fields.map(([field]) => record[field]), options.find(([key]) => key === status)?.[1]]
                .filter(entry => entry != null).join(' ').toLocaleLowerCase();
            if (terms.every(term => searchText.includes(term))) rows.push({record, status});
        }
        totals.set('', registerRecords.length);
        for (const [status, label] of options) {
            const metric = button('', () => {
                el('ops-register-filter').value = status;
                renderRecords();
                el('ops-register-filter').focus();
            });
            metric.className = 'ops-register-stat';
            metric.setAttribute('aria-pressed', String(filter === status));
            metric.append(node('strong', totals.get(status).toLocaleString()), node('span', label));
            overview.append(metric);
        }

        const priority = status => ['out', 'missing'].includes(status) ? 0 : status === 'restock' ? 1 : 2;
        rows.sort((first, second) => priority(first.status) - priority(second.status));

        el('ops-register-count').textContent = `Showing ${rows.length.toLocaleString()} of ${registerRecords.length.toLocaleString()} records`;
        if (!rows.length) {
            list.append(node('div', registerRecords.length
                ? 'No matching records. Try a different search or status.'
                : `No ${kind === 'inventory' ? 'inventory items' : kind} recorded yet. Use ${registers[kind].add} to get started.`, 'ops-card ops-register-empty'));
        }
        for (const {record: item, status} of rows) {
            const row = node('article', null, 'ops-card ops-register-record');
            row.dataset.priority = String(['restock', 'out', 'missing'].includes(status));
            const heading = node('div', null, 'ops-row');
            const label = options.find(([key]) => key === status)?.[1] || item.status;
            heading.append(node('strong', item.name || item.item_name, 'ops-wrap'), node('span', label, 'chip'));
            row.append(heading);
            if (kind === 'inventory') {
                row.append(
                    node('div', `${Number(item.quantity).toLocaleString()} on hand · ${item.location}`, 'ops-wrap'),
                    node('div', item.reorder_level == null ? 'Restock level not set' : `Restock at ${Number(item.reorder_level).toLocaleString()}`, 'hint')
                );
                const updated = Date.parse(item.last_updated);
                if (Number.isFinite(updated)) row.append(node('div', `Updated ${utc(updated)}`, 'hint'));
            } else {
                const description = registers[kind].fields.filter(([key]) => !['name', 'status'].includes(key) && item[key] != null && item[key] !== '')
                    .map(([key, caption]) => `${caption.replace(' (optional)', '')} · ${item[key]}`).join('  ·  ');
                row.append(node('div', description || 'No assignment details recorded', 'ops-wrap hint'));
                const missingShelter = kind === 'evacuees' && status === 'evacuated' && !isRecordedPlace(item.shelter_id);
                const missingZone = kind === 'personnel' && status === 'deployed' && !isRecordedPlace(item.assigned_zone);
                if (missingShelter || missingZone) {
                    row.dataset.priority = 'true';
                    row.append(node('div', missingShelter ? 'Shelter not recorded' : 'Deployment location not recorded', 'hint'));
                }
            }
            const actions = node('div', null, 'ops-row');
            if (kind === 'inventory') actions.append(
                button('Adjust stock', () => stockForm(item)),
                button('History', event => run(event.currentTarget, () => showMovements(item)))
            );
            actions.append(button('Edit', () => recordForm(kind, item)), button('Delete', event => {
                if (!window.confirm('Delete this register entry?')) return;
                run(event.currentTarget, async () => {
                    await request(`/api/${kind}/${item.id}`, {method: 'DELETE'});
                    if (registerKind === kind) {
                        closeRegisterEditor();
                        await loadRecords();
                    }
                    message('Register entry deleted.');
                });
            }, 'danger'));
            row.append(actions);
            list.append(row);
        }
    }

    function isRecordedPlace(location) {
        return typeof location === 'string' && !['', 'unknown', 'unassigned'].includes(location.trim().toLowerCase());
    }

    async function loadRecords() {
        const kind = registerKind;
        const load = ++registerLoad;
        el('ops-register-count').textContent = `Loading ${registers[kind].title.toLocaleLowerCase()}…`;
        try {
            const records = await request('/api/' + kind);
            if (load !== registerLoad) return;
            registerRecords = records;
            renderRecords();
        } catch (error) {
            if (load === registerLoad) {
                registerRecords = null;
                renderRecords();
                el('ops-register-count').textContent = 'Register data unavailable. Click Refresh to retry.';
            }
            throw error;
        }
    }

    async function changeRegister(kind) {
        registerKind = kind;
        registerRecords = null;
        closeRegisterEditor();
        for (const tab of el('ops-register-tabs').querySelectorAll('button')) {
            tab.setAttribute('aria-pressed', String(tab.dataset.register === kind));
        }
        const config = registers[kind];
        el('ops-register-description').textContent = config.description;
        el('ops-register-search').value = '';
        el('ops-register-add').textContent = config.add;
        addChoices(el('ops-register-filter'), config.statuses.map(([value, label]) => ({value, label})), 'All records');
        renderRecords();
        await loadRecords();
    }

    async function refreshWorkspace() {
        const results = await Promise.allSettled([refreshHandovers(), refreshEvidence()]);
        const failure = results.find(result => result.status === 'rejected');
        if (failure) throw failure.reason;
    }

    window.loadMgmt = function () {
        if (initialized) return;
        initialized = true;
        lock();
        el('ops-lock').onclick = lock;
        el('ops-connect').onsubmit = event => {
            event.preventDefault();
            run(event.submitter, async () => {
                token = el('ops-token').value.trim();
                el('ops-token').value = '';
                await refreshHandovers();
                el('ops-workspace').hidden = false;
                el('ops-lock').hidden = false;
                el('ops-connect').hidden = true;
                el('ops-show-shifts').click();
                addTask();
                message('Agency Ops unlocked.');
                await refreshEvidence();
            });
        };
        el('ops-show-shifts').onclick = () => {
            el('ops-shifts').hidden = false;
            el('ops-registers').hidden = true;
            el('ops-show-shifts').setAttribute('aria-pressed', 'true');
            el('ops-show-records').setAttribute('aria-pressed', 'false');
        };
        el('ops-show-records').onclick = event => run(event.currentTarget, async () => {
            el('ops-shifts').hidden = true;
            el('ops-registers').hidden = false;
            el('ops-show-shifts').setAttribute('aria-pressed', 'false');
            el('ops-show-records').setAttribute('aria-pressed', 'true');
            message('');
            await changeRegister(registerKind);
        });
        for (const tab of el('ops-register-tabs').querySelectorAll('button')) {
            tab.onclick = event => run(event.currentTarget, () => changeRegister(tab.dataset.register));
        }
        el('ops-register-search').oninput = renderRecords;
        el('ops-register-filter').onchange = renderRecords;
        el('ops-register-add').onclick = () => recordForm(registerKind);
        el('ops-register-refresh').onclick = event => run(event.currentTarget, loadRecords);
        el('ops-refresh').onclick = event => run(event.currentTarget, refreshWorkspace);
        el('ops-shift-list').onchange = event => {
            el('ops-handover').replaceChildren();
            return run(event.currentTarget, () => openHandover(event.currentTarget.value));
        };
        el('ops-add-task').onclick = addTask;
        el('ops-evidence').onchange = showEvidencePreview;
        el('ops-create').onsubmit = event => {
            event.preventDefault();
            const form = event.currentTarget;
            const data = new FormData(form);
            const tasks = data.getAll('objective').map((objective, i) => ({objective, team: data.getAll('team')[i]}));
            const body = {title: data.get('title'), briefing: data.get('briefing'), shift_hours: Number(data.get('shift_hours')), evidence_id: data.get('evidence_id'), tasks};
            const fingerprint = JSON.stringify(body);
            if (draftRequest?.fingerprint !== fingerprint) {
                draftRequest = {fingerprint, id: makeRequestId()};
            }
            run(event.submitter, async () => {
                const report = await request(prefix + '/handovers', {method: 'POST', body: {...body, request_id: draftRequest.id}});
                form.reset();
                showEvidencePreview();
                el('ops-task-drafts').replaceChildren();
                addTask();
                draftRequest = undefined;
                el('ops-new').open = false;
                await refreshHandovers(report.id);
                message('Shift handover saved.');
            });
        };
    };
})();
