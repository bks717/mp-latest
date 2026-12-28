const express = require('express');
const { timingSafeEqual } = require('node:crypto');
const { MongoClient } = require('mongodb');
const { COST_LOSS_THRESHOLD } = require('./policy_engine');
const { buildExerciseCap } = require('./cap');

const router = express.Router();
const MAX_AGE_MS = 48 * 60 * 60 * 1000;
const MAX_RESULTS = 100;
const transitions = {
  APPROVE: { from: 'PENDING', to: 'APPROVED' },
  REJECT: { from: 'PENDING', to: 'REJECTED' },
  CANCEL: { from: 'APPROVED', to: 'CANCELLED' },
};
const newest = { issue_timestamp_utc: -1, created_at: -1, _id: -1 };
const operatorTokens = readOperators(process.env.ALERT_OPERATOR_TOKENS);
let collectionPromise;

function readOperators(config) {
  if (!config) return [];
  try {
    const operators = JSON.parse(config);
    if (!operators || typeof operators !== 'object' || Array.isArray(operators)) {
      throw new Error('Invalid operator configuration');
    }
    const entries = Object.entries(operators);
    const tokens = new Set();
    for (const [id, token] of entries) {
      if (!/^[\w.-]{1,64}$/.test(id) || typeof token !== 'string' ||
          !/^[A-Za-z0-9_.~-]{32,256}$/.test(token) || tokens.has(token)) {
        throw new Error('Invalid operator configuration');
      }
      tokens.add(token);
    }
    return entries.map(([id, token]) => [id, Buffer.from(token)]);
  } catch {
    console.error('ALERT_OPERATOR_TOKENS must map operator IDs to unique bearer tokens of at least 32 characters.');
    return [];
  }
}

function requireOperator(req, res, next) {
  res.set('Cache-Control', 'no-store');
  if (!operatorTokens.length) {
    return res.status(503).json({ error: 'Alert review has no configured operators.' });
  }
  const match = /^Bearer ([A-Za-z0-9_.~-]{32,256})$/i.exec(req.get('authorization') || '');
  const supplied = match && Buffer.from(match[1]);
  const operator = supplied && operatorTokens.find(([, token]) =>
    token.length === supplied.length && timingSafeEqual(token, supplied)
  );
  if (!operator) {
    res.set('WWW-Authenticate', 'Bearer');
    return res.status(401).json({ error: 'A valid alert operator token is required.' });
  }
  req.alertOperator = operator[0];
  next();
}

async function getCollection() {
  if (!collectionPromise) {
    const client = new MongoClient(process.env.MONGODB_URI || 'mongodb://127.0.0.1:27017', {
      serverSelectionTimeoutMS: 5000,
    });
    collectionPromise = client.connect()
      .then(() => client.db(process.env.MONGODB_DB || 'floodwatch').collection('global_mesh_alert_candidates'))
      .catch(async error => {
        await client.close();
        collectionPromise = undefined;
        throw error;
      });
  }
  return collectionPromise;
}

function timestamp(value) {
  if (typeof value !== 'string') return NaN;
  // Provider timestamps without an offset use UTC.
  const utc = value.includes('T') && !/(?:Z|[+-]\d\d:\d\d)$/i.test(value) ? value + 'Z' : value;
  return Date.parse(utc);
}

function hasOnsetProbability(candidate) {
  return candidate.probability_source === 'validated_flood_onset_forecast' &&
    Number.isFinite(candidate.predicted_flood_probability) &&
    candidate.predicted_flood_probability >= 0 && candidate.predicted_flood_probability <= 1;
}

function approvalBlock(candidate, now) {
  if (!hasOnsetProbability(candidate) || candidate.risk_tier_source !== 'onset_probability') {
    return 'Approval requires a validated flood-onset forecast. This candidate is for review only.';
  }
  if (candidate.data_available !== true || !Array.isArray(candidate.missing_factors) ||
      candidate.missing_factors.length) {
    return 'Complete weather and discharge evidence is required.';
  }
  if (candidate.model_status !== 'trained' || !Number.isFinite(candidate.epistemic_std) ||
      candidate.epistemic_std < 0 || candidate.epistemic_std > 0.25) {
    return 'A trained model and forecast uncertainty within the approval limit are required.';
  }
  const probability = candidate.predicted_flood_probability;
  const requiredProbability = { WARNING: 0.5, IMMINENT: 0.7 }[candidate.risk_tier];
  if (!Number.isFinite(requiredProbability) || !Number.isFinite(probability) ||
      probability < requiredProbability || probability > 1 || probability <= COST_LOSS_THRESHOLD ||
      !Number.isFinite(candidate.lat) || Math.abs(candidate.lat) > 90 ||
      !Number.isFinite(candidate.lon) || Math.abs(candidate.lon) > 180) {
    return 'The candidate needs an actionable flood probability and valid coordinates.';
  }
  const issue = timestamp(candidate.issue_timestamp_utc);
  const valid = timestamp(candidate.target_valid_time_utc);
  if (!Number.isFinite(issue) || !Number.isFinite(valid) || issue > now ||
      now - issue > MAX_AGE_MS || valid <= now || valid <= issue) {
    return 'The forecast has expired or its issue and valid times are unavailable.';
  }
  for (const [source, field] of [
    ['ecmwf_observation', 'observation_time'], ['ecmwf_forecast', 'forecast_issue_time'],
    ['glofas_discharge', 'observation_time'], ['glofas_forecast', 'forecast_issue_time'],
  ]) {
    const evidence = candidate.freshness?.[source];
    const observedAt = timestamp(evidence?.timestamps?.[field]);
    if (field === 'forecast_issue_time' && evidence?.timestamp_basis !== 'provider_issue_time') {
      return 'Verified provider forecast issue times are required.';
    }
    const extendedHours = evidence?.thresholds?.extended_hours;
    const maxAge = Number.isFinite(extendedHours) && extendedHours > 0
      ? Math.min(MAX_AGE_MS, extendedHours * 60 * 60 * 1000) : MAX_AGE_MS;
    if (evidence?.is_valid_for_operations !== true || !Number.isFinite(observedAt) ||
        observedAt > issue || now - observedAt > maxAge) {
      return 'The weather or discharge evidence is stale or unavailable.';
    }
  }
  if (candidate.trust_flag !== true) {
    return 'This forecast did not pass the model trust check.';
  }
  return null;
}

function validId(id) {
  return typeof id === 'string' && /^[\w.-]{1,128}$/.test(id);
}

function reportError(res, error) {
  console.error('Alert review failed:', error.name);
  return res.status(503).json({ error: 'Alert review storage is unavailable.' });
}

router.use(requireOperator);

router.get('/candidates', async (req, res) => {
  try {
    const { status, tier, limit = '50' } = req.query;
    const count = Number(limit);
    if (!Number.isInteger(count) || count < 1 || count > MAX_RESULTS ||
        (status !== undefined && typeof status !== 'string') ||
        (tier !== undefined && typeof tier !== 'string')) {
      return res.status(400).json({ error: 'Invalid alert filters.' });
    }
    const filter = { candidate_id: { $type: 'string' } };
    if (status) filter.status = status;
    if (tier) filter.risk_tier = tier;
    const col = await getCollection();
    const now = Date.now();
    const candidates = await col.find(filter).sort(newest).limit(count).toArray();
    res.json({
      candidates: candidates.map(candidate => {
        const hasProbability = hasOnsetProbability(candidate);
        return {
          ...candidate,
          predicted_flood_probability: hasProbability ? candidate.predicted_flood_probability : null,
          probability_ci: hasProbability ? candidate.probability_ci : null,
          epistemic_std: hasProbability ? candidate.epistemic_std : null,
          approval_block: approvalBlock(candidate, now),
        };
      }),
      count: candidates.length,
    });
  } catch (error) {
    reportError(res, error);
  }
});

router.post('/decide', async (req, res) => {
  const { candidate_id, action } = req.body || {};
  if (!validId(candidate_id) || typeof action !== 'string' || !Object.hasOwn(transitions, action)) {
    return res.status(400).json({ error: 'A valid candidate_id and action are required.' });
  }
  try {
    const col = await getCollection();
    const candidate = await col.findOne({ candidate_id }, { sort: newest });
    if (!candidate) return res.status(404).json({ error: 'Candidate not found.' });
    const transition = transitions[action];
    if (candidate.status !== transition.from) {
      return res.status(409).json({ error: 'This decision is not allowed from the current status.' });
    }
    const now = new Date();
    const block = action === 'APPROVE' && approvalBlock(candidate, now.getTime());
    if (block) return res.status(409).json({ error: block });
    const timestamp = now.toISOString();
    const reason = 'Exercise decision recorded by an authenticated operator.';
    const decision = { action: transition.to, operator_id: req.alertOperator, timestamp, reason };
    const result = await col.updateOne({ _id: candidate._id, status: transition.from }, {
      $set: {
        status: transition.to,
        operator_decision: transition.to,
        decision_operator_id: req.alertOperator,
        decision_timestamp: timestamp,
        decision_reason: reason,
      },
      $push: { decision_history: decision },
    });
    if (!result.modifiedCount) {
      return res.status(409).json({ error: 'Candidate changed. Refresh and try again.' });
    }
    res.json({ candidate_id, action: transition.to, reason });
  } catch (error) {
    reportError(res, error);
  }
});

router.post('/cap/export', async (req, res) => {
  const { candidate_ids } = req.body || {};
  if (candidate_ids !== undefined && (!Array.isArray(candidate_ids) || !candidate_ids.length ||
      candidate_ids.length > MAX_RESULTS || !candidate_ids.every(validId))) {
    return res.status(400).json({ error: 'Provide between 1 and 100 valid candidate IDs.' });
  }
  try {
    const col = await getCollection();
    const now = new Date();
    const ids = candidate_ids && [...new Set(candidate_ids)];
    const filter = { status: 'APPROVED', operator_decision: 'APPROVED', decision_operator_id: { $type: 'string' } };
    if (ids) filter.candidate_id = { $in: ids };
    const rows = await col.find(filter).sort(newest).limit(MAX_RESULTS).toArray();
    const approvedById = new Map();
    for (const row of rows) {
      if (!approvalBlock(row, now.getTime()) && !approvedById.has(row.candidate_id)) {
        approvedById.set(row.candidate_id, {
          ...row,
          target_valid_time_utc: new Date(timestamp(row.target_valid_time_utc)).toISOString(),
        });
      }
    }
    if (ids && ids.some(id => !approvedById.has(id))) {
      return res.status(409).json({ error: 'Every selected candidate must be approved, trusted, and current.' });
    }
    const approved = [...approvedById.values()];
    if (!approved.length) {
      return res.status(409).json({ error: 'No approved, current candidates are available for export.' });
    }
    res.json({ count: approved.length, cap_xml: buildExerciseCap(approved, now) });
  } catch (error) {
    reportError(res, error);
  }
});

module.exports = router;
module.exports.requireOperator = requireOperator;
