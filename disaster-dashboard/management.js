const Database = require('better-sqlite3');
const path     = require('path');

const DB_PATH = path.join(__dirname, 'management.db');
const db = new Database(DB_PATH);
db.pragma('journal_mode = WAL');

// ── Table Initialization ──────────────────────────────────────────────────
db.exec(`
    CREATE TABLE IF NOT EXISTS inventory (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        item_name    TEXT NOT NULL,
        quantity     INTEGER NOT NULL DEFAULT 0,
        location     TEXT NOT NULL,
        last_updated TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS evacuees (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        name         TEXT NOT NULL,
        age          INTEGER,
        status       TEXT NOT NULL,
        shelter_id   TEXT
    );

    CREATE TABLE IF NOT EXISTS personnel (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        name          TEXT NOT NULL,
        role          TEXT NOT NULL,
        status        TEXT NOT NULL,
        assigned_zone TEXT
    );

    CREATE TABLE IF NOT EXISTS ops_handover (
        id INTEGER PRIMARY KEY,
        operator TEXT NOT NULL,
        request_id TEXT NOT NULL,
        title TEXT NOT NULL,
        briefing TEXT NOT NULL,
        started_at TEXT NOT NULL,
        ends_at TEXT NOT NULL,
        evidence TEXT,
        UNIQUE(operator, request_id)
    );

    CREATE TABLE IF NOT EXISTS ops_task (
        id INTEGER PRIMARY KEY,
        handover_id INTEGER NOT NULL REFERENCES ops_handover(id),
        objective TEXT NOT NULL,
        team TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('open','in_progress','blocked','done')),
        version INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS ops_activity (
        id INTEGER PRIMARY KEY,
        handover_id INTEGER NOT NULL REFERENCES ops_handover(id),
        task_id INTEGER REFERENCES ops_task(id),
        operator TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        from_state TEXT,
        to_state TEXT,
        note TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS ops_task_handover ON ops_task(handover_id);
    CREATE INDEX IF NOT EXISTS ops_activity_handover ON ops_activity(handover_id, id);

    CREATE TABLE IF NOT EXISTS inventory_movement (
        id INTEGER PRIMARY KEY,
        inventory_id INTEGER NOT NULL,
        operator TEXT NOT NULL,
        request_id TEXT,
        recorded_at TEXT NOT NULL,
        quantity_before INTEGER NOT NULL,
        quantity_after INTEGER NOT NULL,
        reason TEXT NOT NULL,
        UNIQUE (inventory_id, operator, request_id)
    );
    CREATE INDEX IF NOT EXISTS inventory_movement_item ON inventory_movement(inventory_id, id);
`);
db.transaction(() => {
    if (!db.pragma('table_info(inventory)').some(column => column.name === 'reorder_level')) {
        db.exec('ALTER TABLE inventory ADD COLUMN reorder_level INTEGER CHECK (reorder_level >= 0)');
    }
}).immediate();
console.log(`📦 Management DB ready: ${DB_PATH}`);

// Management tables initialized without artificial seed data

// ── Inventory CRUD ───────────────────────────────────────────────────────
const insertInv = db.prepare(`INSERT INTO inventory (item_name, quantity, location, last_updated, reorder_level) VALUES (@item_name, @quantity, @location, @last_updated, @reorder_level)`);
const updateInv = db.prepare(`UPDATE inventory SET item_name=@item_name, quantity=@quantity, location=@location, last_updated=@last_updated, reorder_level=@reorder_level WHERE id=@id`);
const getInv = db.prepare(`SELECT * FROM inventory ORDER BY id DESC`);
const deleteInv = db.prepare(`DELETE FROM inventory WHERE id = ?`);
const findInv = db.prepare('SELECT * FROM inventory WHERE id = ?');
const updateBalance = db.prepare('UPDATE inventory SET quantity = ?, last_updated = ? WHERE id = ?');
const insertMovement = db.prepare(`INSERT INTO inventory_movement
    (inventory_id, operator, request_id, recorded_at, quantity_before, quantity_after, reason) VALUES (?, ?, ?, ?, ?, ?, ?)`);
const findAdjustment = db.prepare('SELECT * FROM inventory_movement WHERE inventory_id = ? AND operator = ? AND request_id = ?');
const getInventoryMovements = db.prepare(`SELECT id, operator, recorded_at, quantity_before, quantity_after, reason
    FROM inventory_movement WHERE inventory_id = ? ORDER BY id DESC LIMIT 50`);

function addInventory(item) { return insertInv.run({ reorder_level: null, ...item, last_updated: new Date().toISOString() }).lastInsertRowid; }
const editInventory = db.transaction((item, operator) => {
    const current = findInv.get(item.id);
    if (!current) return false;
    const quantity = item.quantity ?? current.quantity;
    const timestamp = new Date().toISOString();
    updateInv.run({ ...current, ...item, quantity, last_updated: timestamp });
    if (quantity !== current.quantity) {
        insertMovement.run(item.id, operator, null, timestamp, current.quantity, quantity, 'Balance corrected in register');
    }
    return true;
});

const adjustInventory = db.transaction((id, delta, reason, operator, requestId, expectedQuantity) => {
    const item = findInv.get(id);
    if (!item) return { status: 'missing' };
    const prior = findAdjustment.get(id, operator, requestId);
    if (prior) {
        if (prior.quantity_after - prior.quantity_before !== delta || prior.reason !== reason) return { status: 'conflict' };
        return { status: 'saved', item };
    }
    if (item.quantity !== expectedQuantity) return { status: 'conflict' };
    const next = item.quantity + delta;
    if (!Number.isSafeInteger(next) || next < 0 || next > 1000000000) return { status: 'invalid_stock' };
    const timestamp = new Date().toISOString();
    updateBalance.run(next, timestamp, id);
    insertMovement.run(id, operator, requestId, timestamp, item.quantity, next, reason);
    return { status: 'saved', item: { ...item, quantity: next, last_updated: timestamp } };
});
function listInventory() { return getInv.all(); }
function removeInventory(id) { return deleteInv.run(id).changes > 0; }

// ── Evacuees CRUD ────────────────────────────────────────────────────────
const insertEvac = db.prepare(`INSERT INTO evacuees (name, age, status, shelter_id) VALUES (@name, @age, @status, @shelter_id)`);
const updateEvac = db.prepare(`UPDATE evacuees SET name=@name, age=@age, status=@status, shelter_id=@shelter_id WHERE id=@id`);
const getEvac = db.prepare(`SELECT * FROM evacuees ORDER BY id DESC`);
const deleteEvac = db.prepare(`DELETE FROM evacuees WHERE id = ?`);

function addEvacuee(person) { return insertEvac.run(person).lastInsertRowid; }
function editEvacuee(person) { return updateEvac.run(person).changes > 0; }
function listEvacuees() { return getEvac.all(); }
function removeEvacuee(id) { return deleteEvac.run(id).changes > 0; }

// ── Personnel CRUD ───────────────────────────────────────────────────────
const insertPers = db.prepare(`INSERT INTO personnel (name, role, status, assigned_zone) VALUES (@name, @role, @status, @assigned_zone)`);
const updatePers = db.prepare(`UPDATE personnel SET name=@name, role=@role, status=@status, assigned_zone=@assigned_zone WHERE id=@id`);
const getPers = db.prepare(`SELECT * FROM personnel ORDER BY id DESC`);
const deletePers = db.prepare(`DELETE FROM personnel WHERE id = ?`);

function addPersonnel(person) { return insertPers.run(person).lastInsertRowid; }
function editPersonnel(person) { return updatePers.run(person).changes > 0; }
function listPersonnel() { return getPers.all(); }
function removePersonnel(id) { return deletePers.run(id).changes > 0; }

module.exports = {
    addInventory, editInventory, listInventory, removeInventory, adjustInventory,
    inventoryMovements: id => findInv.get(id) ? getInventoryMovements.all(id) : null,
    addEvacuee, editEvacuee, listEvacuees, removeEvacuee,
    addPersonnel, editPersonnel, listPersonnel, removePersonnel
};

const findHandover = db.prepare('SELECT * FROM ops_handover WHERE id = ?');
const findHandoverRequest = db.prepare('SELECT id FROM ops_handover WHERE operator = ? AND request_id = ?');
const getTasks = db.prepare('SELECT * FROM ops_task WHERE handover_id = ? ORDER BY id');
const getActivity = db.prepare('SELECT * FROM ops_activity WHERE handover_id = ? ORDER BY id');
const insertHandover = db.prepare(`INSERT INTO ops_handover
    (operator, request_id, title, briefing, started_at, ends_at, evidence)
    VALUES (@operator, @request_id, @title, @briefing, @started_at, @ends_at, @evidence)`);
const insertTask = db.prepare(`INSERT INTO ops_task (handover_id, objective, team, state)
    VALUES (?, ?, ?, 'open')`);
const insertActivity = db.prepare(`INSERT INTO ops_activity
    (handover_id, task_id, operator, timestamp, from_state, to_state, note) VALUES (?, ?, ?, ?, ?, ?, ?)`);
const findTask = db.prepare('SELECT * FROM ops_task WHERE handover_id = ? AND id = ?');
const updateTask = db.prepare('UPDATE ops_task SET state = ?, version = version + 1 WHERE id = ? AND version = ?');
const taskTransitions = {
    open: ['in_progress', 'blocked'], in_progress: ['blocked', 'done'],
    blocked: ['in_progress'], done: [],
};

function getHandover(id) {
    const row = findHandover.get(id);
    if (!row) return null;
    const { request_id, evidence, ...handover } = row;
    return { ...handover, evidence: evidence ? JSON.parse(evidence) : null, tasks: getTasks.all(id), activity: getActivity.all(id) };
}

const createHandover = db.transaction((record, tasks) => {
    const existing = findHandoverRequest.get(record.operator, record.request_id);
    if (existing) return { id: existing.id, created: false };
    const id = insertHandover.run(record).lastInsertRowid;
    for (const task of tasks) insertTask.run(id, task.objective, task.team);
    insertActivity.run(id, null, record.operator, record.started_at, null, null, 'Handover created');
    return { id, created: true };
});

const transitionTask = db.transaction((handoverId, taskId, version, state, note, operator) => {
    const task = findTask.get(handoverId, taskId);
    if (!task) return 'missing';
    if (version !== task.version || !taskTransitions[task.state].includes(state)) return 'conflict';
    if (!updateTask.run(state, taskId, version).changes) return 'conflict';
    insertActivity.run(handoverId, taskId, operator, new Date().toISOString(), task.state, state, note);
    return 'saved';
});

const handovers = db.prepare(`SELECT h.id, h.title, h.operator, h.started_at, h.ends_at,
    COUNT(t.id) AS total, SUM(t.state = 'done') AS done, SUM(t.state = 'blocked') AS blocked
    FROM ops_handover h JOIN ops_task t ON t.handover_id = h.id
    GROUP BY h.id ORDER BY h.id DESC LIMIT 50`);

Object.assign(module.exports, {
    findHandoverRequest: (operator, requestId) => findHandoverRequest.get(operator, requestId),
    listHandovers: () => handovers.all(), getHandover, createHandover, transitionTask,
});
