/**
 * MongoDB Prediction Store & History Engine for Flood Disaster Management
 * Persists complete unified prediction snapshots, forecast evaluations,
 * explainability breakdowns, satellite evidence, and response actions.
 */

const { MongoClient, ObjectId } = require('mongodb');

const MONGO_URI = process.env.MONGO_URI || 'mongodb://mongodb:27017/floodwatch';
const DB_NAME = 'floodwatch';
const COLLECTION_NAME = 'predictions';
const GLOBAL_COLLECTION_NAME = 'global_predictions';
const VERIFICATIONS_COLLECTION_NAME = 'forecast_verifications';
const ACTION_PLANS_COLLECTION_NAME = 'action_plans';
const IMPACT_COLLECTION_NAME = 'impact_assessments';

let actionPlansCol = null;
const actionPlanMemoryFallback = [];

let impactCol = null;
const impactMemoryFallback = [];

let client = null;
let db = null;
let predictionsCol = null;
let globalPredictionsCol = null;
let verificationsCol = null;
let isConnected = false;

// In-memory fallback if MongoDB connection is pending or unavailable
const memoryFallback = [];
const globalMemoryFallback = [];
const verificationMemoryFallback = [];

async function initMongo() {
    try {
        console.log(`🍃 Connecting to MongoDB at ${MONGO_URI}...`);
        client = new MongoClient(MONGO_URI, {
            serverSelectionTimeoutMS: 5000,
            connectTimeoutMS: 5000
        });

        await client.connect();
        db = client.db(DB_NAME);
        predictionsCol = db.collection(COLLECTION_NAME);
        globalPredictionsCol = db.collection(GLOBAL_COLLECTION_NAME);
        verificationsCol = db.collection(VERIFICATIONS_COLLECTION_NAME);
        actionPlansCol = db.collection(ACTION_PLANS_COLLECTION_NAME);
        await actionPlansCol.createIndex({ timestamp: -1 });
        await actionPlansCol.createIndex({ 'coordinates.lat': 1, 'coordinates.lng': 1 });

        impactCol = db.collection(IMPACT_COLLECTION_NAME);
        await impactCol.createIndex({ timestamp: -1 });
        await impactCol.createIndex({ 'coordinates.lat': 1, 'coordinates.lng': 1 });

        // Create indexes for efficient querying
        await predictionsCol.createIndex({ timestamp: -1 });
        await predictionsCol.createIndex({ 'location.lat': 1, 'location.lng': 1 });
        await predictionsCol.createIndex({ 'prediction.severity': 1 });

        await globalPredictionsCol.createIndex({ timestamp: -1 });
        await verificationsCol.createIndex({ target_horizon_time: 1 });
        await verificationsCol.createIndex({ status: 1 });

        isConnected = true;
        console.log('✅ Connected to MongoDB. Prediction history database ready.');

        // If there are any pending memory fallback items, flush to Mongo
        if (memoryFallback.length > 0) {
            console.log(`🔄 Flushing ${memoryFallback.length} cached predictions to MongoDB...`);
            await predictionsCol.insertMany(memoryFallback);
            memoryFallback.length = 0;
        }
        if (globalMemoryFallback.length > 0) {
            console.log(`🔄 Flushing ${globalMemoryFallback.length} cached global predictions to MongoDB...`);
            await globalPredictionsCol.insertMany(globalMemoryFallback);
            globalMemoryFallback.length = 0;
        }

        return true;
    } catch (err) {
        console.warn(`⚠️ MongoDB connection warning: ${err.message}. Operating with in-memory persistence fallback.`);
        isConnected = false;
        return false;
    }
}

/**
 * Saves a unified flood disaster prediction document
 */
async function savePrediction(doc) {
    const timestamp = doc.timestamp ? new Date(doc.timestamp) : new Date();
    const record = {
        ...doc,
        timestamp,
        created_at: new Date(),
        storage: 'mongodb',
    };

    if (isConnected && predictionsCol) {
        try {
            const result = await predictionsCol.insertOne(record);
            return { ...record, _id: result.insertedId };
        } catch (err) {
            console.error('Failed to insert prediction in MongoDB:', err.message);
        }
    }

    // Fallback to in-memory store
    const fallbackRecord = { ...record, _id: new ObjectId(), storage: 'temporary_memory' };
    memoryFallback.unshift(fallbackRecord);
    if (memoryFallback.length > 100) memoryFallback.pop();
    return fallbackRecord;
}

/**
 * Retrieves prediction history for a coordinate with optional radius and limit
 */
async function getHistory(query = {}) {
    const { lat, lng, limit = 20, maxDistanceDeg = 0.5 } = query;
    const filter = {};

    if (lat != null && lng != null) {
        const numLat = parseFloat(lat);
        const numLng = parseFloat(lng);
        filter['location.lat'] = { $gte: numLat - maxDistanceDeg, $lte: numLat + maxDistanceDeg };
        filter['location.lng'] = { $gte: numLng - maxDistanceDeg, $lte: numLng + maxDistanceDeg };
    }

    if (isConnected && predictionsCol) {
        try {
            const results = await predictionsCol
                .find(filter)
                .sort({ timestamp: -1 })
                .limit(parseInt(limit, 10))
                .toArray();
            return results;
        } catch (err) {
            console.error('Failed to fetch prediction history from MongoDB:', err.message);
        }
    }

    // Fallback search in memory
    let results = [...memoryFallback];
    if (lat != null && lng != null) {
        const numLat = parseFloat(lat);
        const numLng = parseFloat(lng);
        results = results.filter(item => {
            const itemLat = item.location?.lat;
            const itemLng = item.location?.lng;
            return Number.isFinite(itemLat) && Number.isFinite(itemLng) &&
                Math.abs(itemLat - numLat) <= maxDistanceDeg &&
                Math.abs(itemLng - numLng) <= maxDistanceDeg;
        });
    }
    return results.slice(0, parseInt(limit, 10));
}

/**
 * Retrieves prediction by ObjectId
 */
async function getPredictionById(id) {
    if (!ObjectId.isValid(id)) return null;
    if (isConnected && predictionsCol) {
        try {
            const record = await predictionsCol.findOne({ _id: new ObjectId(id) });
            if (record) return record;
        } catch (err) {
            console.error('Error fetching prediction by ID:', err.message);
        }
    }
    return memoryFallback.find(item => item._id && item._id.toString() === id.toString()) || null;
}

/**
 * Summary stats across stored predictions
 */
async function getStats() {
    if (isConnected && predictionsCol) {
        try {
            const total = await predictionsCol.countDocuments();
            const highRisk = await predictionsCol.countDocuments({
                'prediction.risk_score': { $gte: 50 }
            });
            const recent = await predictionsCol
                .find({})
                .sort({ timestamp: -1 })
                .limit(5)
                .project({ location: 1, timestamp: 1, 'prediction.risk_score': 1, 'prediction.severity': 1 })
                .toArray();

            return {
                total_predictions: total,
                high_risk_predictions: highRisk,
                storage_backend: 'MongoDB',
                recent_samples: recent
            };
        } catch (err) {
            console.error('Error fetching stats from MongoDB:', err.message);
        }
    }

    return {
        total_predictions: memoryFallback.length,
        high_risk_predictions: memoryFallback.filter(p => (p.prediction?.risk_score || 0) >= 50).length,
        storage_backend: 'In-Memory Fallback',
        recent_samples: memoryFallback.slice(0, 5)
    };
}

/**
 * Saves an autonomous global flood prediction snapshot
 */
async function saveGlobalPrediction(doc) {
    const timestamp = doc.timestamp ? new Date(doc.timestamp) : new Date();
    const record = {
        scan_id: doc.scan_id || `global_${Date.now()}`,
        status: doc.status,
        timestamp,
        created_at: new Date(),
        summary: doc.summary,
        top_emerging_regions: (doc.top_emerging_regions || []).map(r => ({
            id: r.id,
            name: r.name,
            country: r.country,
            continent: r.continent,
            lat: r.lat,
            lon: r.lon,
            basin: r.basin,
            flood_risk_score: r.flood_risk_score || r.current_risk_score,
            peak_risk_score: r.peak_risk_score,
            discharge_exceedance_p_q2: r.discharge_exceedance_p_q2,
            discharge_exceedance_p_q5: r.discharge_exceedance_p_q5,
            discharge_exceedance_p_q20: r.discharge_exceedance_p_q20,
            flood_occurrence_probability: r.flood_occurrence_probability,
            probability_source: r.probability_source,
            gru_susceptibility_score: r.gru_susceptibility_score,
            severity: r.severity,
            risk_trend: r.risk_trend,
            is_emerging: r.is_emerging,
            peak_time_hours: r.peak_time_hours,
            primary_driver: r.primary_driver,
            flood_typology: r.flood_typology,
            upstream_routing: r.upstream_routing,
            forecast_rain_24h_mm: r.forecast_rain_24h_mm,
            forecast_rain_72h_mm: r.forecast_rain_72h_mm,
            river_discharge_m3s: r.river_discharge_m3s,
            discharge_ratio: r.discharge_ratio,
            soil_moisture: r.soil_moisture,
            affected_area_km2: r.affected_area_km2,
            estimated_exposed_pop: r.estimated_exposed_pop,
            recommended_action: r.recommended_action,
            data_provenance: r.data_provenance
        })),
        global_forecast_trajectory: doc.global_forecast_trajectory || [],
        rainfall_outlook: doc.rainfall_outlook || [],
        coverage_gaps: doc.coverage_gaps || [],
        metadata: doc.metadata || {},
        geojson: doc.geojson || { type: 'FeatureCollection', features: [] }
    };

    if (isConnected && globalPredictionsCol) {
        try {
            const result = await globalPredictionsCol.insertOne(record);
            
            // Register future forecast verification checkpoints in MongoDB
            if (verificationsCol && (doc.top_emerging_regions || []).length > 0) {
                const now = new Date();
                const verifDocs = doc.top_emerging_regions.slice(0, 8).map(r => ({
                    scan_id: record.scan_id,
                    region_id: r.id,
                    region_name: r.name,
                    country: r.country,
                    forecast_timestamp: timestamp,
                    target_horizon_hours: r.peak_time_hours || 24,
                    target_horizon_time: new Date(timestamp.getTime() + (r.peak_time_hours || 24) * 3600 * 1000),
                    predicted: {
                        risk_score: r.peak_risk_score || r.flood_risk_score,
                        discharge_exceedance_q2: r.discharge_exceedance_p_q2,
                        flood_occurrence_prob: r.flood_occurrence_probability,
                        probability_source: r.probability_source,
                        typology: r.flood_typology?.code || 'FLUVIAL_RIVERINE'
                    },
                    observed: null,
                    verification_status: 'PENDING',
                    verified_at: null,
                    created_at: now
                }));
                await verificationsCol.insertMany(verifDocs);
            }

            return { ...record, _id: result.insertedId };
        } catch (err) {
            console.error('Failed to insert global prediction in MongoDB:', err.message);
        }
    }

    const fallbackRecord = { ...record, _id: new ObjectId() };
    globalMemoryFallback.unshift(fallbackRecord);
    if (globalMemoryFallback.length > 50) globalMemoryFallback.pop();
    return fallbackRecord;
}

/**
 * Retrieves the latest global prediction scan
 */
async function getLatestGlobalPrediction() {
    if (isConnected && globalPredictionsCol) {
        try {
            return await globalPredictionsCol.findOne({}, { sort: { timestamp: -1 } });
        } catch (err) {
            console.error('Failed to fetch latest global prediction from MongoDB:', err.message);
        }
    }
    return globalMemoryFallback[0] || null;
}

/**
 * Retrieves global prediction history to observe how planetary flood risk evolves over time
 */
async function getGlobalHistory(limit = 10) {
    if (isConnected && globalPredictionsCol) {
        try {
            return await globalPredictionsCol
                .find({})
                .sort({ timestamp: -1 })
                .limit(parseInt(limit, 10))
                .project({
                    scan_id: 1,
                    timestamp: 1,
                    summary: 1,
                    top_emerging_regions: { $slice: 3 },
                    global_forecast_trajectory: 1
                })
                .toArray();
        } catch (err) {
            console.error('Failed to fetch global history from MongoDB:', err.message);
        }
    }
    return globalMemoryFallback.slice(0, parseInt(limit, 10));
}


const VERIFICATION_METHOD = 'TIMESTAMPED_WINDOW';

// Only score matured forecasts with time-matched, independent evidence.
async function auditAndEvaluateVerifications(observedMeshMap = new Map()) {
    if (!isConnected || !verificationsCol) return 0;
    const now = new Date();
    let updatedCount = 0;
    const pending = await verificationsCol.find({
        verification_status: 'PENDING',
        target_horizon_time: { $lte: now },
    }).toArray();

    for (const item of pending) {
        const windowStart = item.forecast_timestamp instanceof Date ? item.forecast_timestamp.getTime() : NaN;
        const windowEnd = item.target_horizon_time.getTime();
        const observations = observedMeshMap.get(item.region_id) || [];
        const usable = observations.find(obs => {
            const time = Date.parse(obs.observed_at);
            if (!(windowStart < windowEnd && time > windowStart && time <= windowEnd)) return false;
            if (obs.flood_detected === true) return true;
            // A single normal reading cannot establish absence over the whole forecast window.
            return obs.flood_detected === false && Date.parse(obs.coverage_start) <= windowStart
                && Date.parse(obs.coverage_end) >= windowEnd && Date.parse(obs.coverage_end) <= now.getTime();
        });
        const risk = item.predicted?.risk_score;
        const probability = item.predicted?.probability_source === 'validated_flood_onset_forecast'
            ? item.predicted.flood_occurrence_prob : null;
        const predHigh = (Number.isFinite(risk) && risk >= 50)
            || (Number.isFinite(probability) && probability >= 0.45);
        let update = {
            verification_method: VERIFICATION_METHOD,
            verification_status: 'DATA_UNAVAILABLE',
            observation_type: 'NONE_AVAILABLE',
            verification_note: 'No independent, time-matched outcome was available for the forecast window.',
            verified_at: now,
        };
        if (usable && (Number.isFinite(risk) || Number.isFinite(probability))) {
            update = {
                verification_method: VERIFICATION_METHOD,
                verification_status: usable.flood_detected
                    ? (predHigh ? 'HIT' : 'MISS') : (predHigh ? 'FALSE_ALARM' : 'CORRECT_NEGATIVE'),
                observation_type: usable.source,
                observed: usable,
                verified_at: now,
            };
        }
        const result = await verificationsCol.updateOne(
            { _id: item._id, verification_status: 'PENDING' },
            { $set: update },
        );
        updatedCount += result.modifiedCount;
    }
    return updatedCount;
}

/**
 * Retrieves aggregate closed-loop verification metrics from MongoDB
 */
async function getVerificationMetrics() {
    if (isConnected && verificationsCol) {
        try {
            const allAudited = await verificationsCol.find({
                verification_method: VERIFICATION_METHOD,
                verification_status: { $in: ['HIT', 'MISS', 'FALSE_ALARM', 'CORRECT_NEGATIVE', 'DATA_UNAVAILABLE'] }
            }).toArray();

            const hits = allAudited.filter(a => a.verification_status === 'HIT').length;
            const misses = allAudited.filter(a => a.verification_status === 'MISS').length;
            const falseAlarms = allAudited.filter(a => a.verification_status === 'FALSE_ALARM').length;
            const correctNegatives = allAudited.filter(a => a.verification_status === 'CORRECT_NEGATIVE').length;
            const unavailable = allAudited.filter(a => a.verification_status === 'DATA_UNAVAILABLE').length;

            const totalEvaluated = hits + misses + falseAlarms + correctNegatives;
            const csiDenom = hits + misses + falseAlarms;
            const csi = csiDenom > 0 ? roundNum(hits / csiDenom, 3) : null;
            const hitRate = (hits + misses) > 0 ? roundNum(hits / (hits + misses), 3) : null;
            const far = (hits + falseAlarms) > 0 ? roundNum(falseAlarms / (hits + falseAlarms), 3) : null;

            const recent = await verificationsCol
                .find({ $or: [{ verification_method: VERIFICATION_METHOD }, { verification_status: 'PENDING' }] })
                .sort({ forecast_timestamp: -1 })
                .limit(8)
                .toArray();

            return {
                status: 'success',
                verification_scope: 'OPERATIONAL_SAMPLE_AUDIT',
                sample_disclaimer: 'Initial operational verification sample across active monitoring checkpoints (N=' + totalEvaluated + ' evaluated). Does not represent global climatological model accuracy.',
                total_audits: allAudited.length,
                total_evaluated: totalEvaluated,
                hits,
                misses,
                false_alarms: falseAlarms,
                correct_negatives: correctNegatives,
                data_unavailable: unavailable,
                critical_success_index: csi,
                hit_rate: hitRate,
                false_alarm_ratio: far,
                storage_backend: 'MongoDB (forecast_verifications)',
                recent_audits: recent
            };
        } catch (err) {
            console.error('Error retrieving verification metrics from MongoDB:', err.message);
        }
    }

    // Metrics require persisted observations.
    return {
        status: 'success',
        total_audits: 0,
        total_evaluated: 0,
        hits: 0,
        misses: 0,
        false_alarms: 0,
        correct_negatives: 0,
        data_unavailable: 0,
        critical_success_index: null,
        hit_rate: null,
        false_alarm_ratio: null,
        storage_backend: 'Pending Initial Verification Cycle',
        recent_audits: []
    };
}

function roundNum(n, d) {
    const factor = Math.pow(10, d);
    return Math.round(n * factor) / factor;
}


/**
 * Saves a flood evacuation action plan document
 */
async function saveActionPlan(doc) {
    const timestamp = doc.timestamp ? new Date(doc.timestamp) : new Date();
    const record = {
        ...doc,
        timestamp,
        created_at: new Date()
    };

    if (isConnected && actionPlansCol) {
        try {
            const result = await actionPlansCol.insertOne(record);
            return { ...record, _id: result.insertedId };
        } catch (err) {
            console.error('Failed to insert action plan in MongoDB:', err.message);
        }
    }

    const fallbackRecord = { ...record, _id: new ObjectId() };
    actionPlanMemoryFallback.unshift(fallbackRecord);
    if (actionPlanMemoryFallback.length > 50) actionPlanMemoryFallback.pop();
    return fallbackRecord;
}

/**
 * Retrieves action plan history
 */
async function getActionPlanHistory(query = {}) {
    const { lat, lng, limit = 10 } = query;
    const filter = {};

    if (lat != null && lng != null) {
        const numLat = parseFloat(lat);
        const numLng = parseFloat(lng);
        filter['coordinates.lat'] = { $gte: numLat - 0.25, $lte: numLat + 0.25 };
        filter['coordinates.lng'] = { $gte: numLng - 0.25, $lte: numLng + 0.25 };
    }

    if (isConnected && actionPlansCol) {
        try {
            return await actionPlansCol.find(filter).sort({ timestamp: -1 }).limit(parseInt(limit, 10)).toArray();
        } catch (err) {
            console.error('Failed to fetch action plans from MongoDB:', err.message);
        }
    }

    return actionPlanMemoryFallback.slice(0, parseInt(limit, 10));
}

/**
 * Saves an authentic multi-scale impact assessment document
 */
async function saveImpactAssessment(doc) {
    const timestamp = doc.timestamp ? new Date(doc.timestamp) : new Date();
    const record = {
        ...doc,
        timestamp,
        created_at: new Date()
    };

    if (isConnected && impactCol) {
        try {
            const result = await impactCol.insertOne(record);
            return { ...record, _id: result.insertedId };
        } catch (err) {
            console.error('Failed to insert impact assessment in MongoDB:', err.message);
        }
    }

    const fallbackRecord = { ...record, _id: new ObjectId() };
    impactMemoryFallback.unshift(fallbackRecord);
    if (impactMemoryFallback.length > 50) impactMemoryFallback.pop();
    return fallbackRecord;
}

/**
 * Retrieves impact assessment history
 */
async function getImpactAssessmentHistory(query = {}) {
    const { lat, lng, limit = 10 } = query;
    const filter = {};

    if (lat != null && lng != null) {
        const numLat = parseFloat(lat);
        const numLng = parseFloat(lng);
        filter['coordinates.lat'] = { $gte: numLat - 0.25, $lte: numLat + 0.25 };
        filter['coordinates.lng'] = { $gte: numLng - 0.25, $lte: numLng + 0.25 };
    }

    if (isConnected && impactCol) {
        try {
            return await impactCol.find(filter).sort({ timestamp: -1 }).limit(parseInt(limit, 10)).toArray();
        } catch (err) {
            console.error('Failed to fetch impact assessments from MongoDB:', err.message);
        }
    }

    return impactMemoryFallback.slice(0, parseInt(limit, 10));
}

async function getImpactAssessmentById(id) {
    if (!/^[a-f0-9]{24}$/.test(id)) return null;
    if (isConnected && impactCol) {
        const record = await impactCol.findOne({ _id: new ObjectId(id) });
        if (record) return record;
    }
    return impactMemoryFallback.find(record => String(record._id) === id) || null;
}

module.exports = {
    saveImpactAssessment,
    getImpactAssessmentHistory,
    getImpactAssessmentById,
    saveActionPlan,
    getActionPlanHistory,
    initMongo,
    savePrediction,
    getHistory,
    getPredictionById,
    getStats,
    saveGlobalPrediction,
    getLatestGlobalPrediction,
    getGlobalHistory,
    auditAndEvaluateVerifications,
    getVerificationMetrics
};
