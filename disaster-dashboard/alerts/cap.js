const { randomUUID } = require('node:crypto');

const XML_ENTITIES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' };
const SEVERITY = {
  CRITICAL: 'Extreme', EXTREME: 'Extreme', HIGH: 'Severe', SEVERE: 'Severe',
  MODERATE: 'Moderate', LOW: 'Minor', MINOR: 'Minor',
};
const SEVERITY_ORDER = ['Unknown', 'Minor', 'Moderate', 'Severe', 'Extreme'];

function xml(value) {
  return String(value).replace(/[^\u0009\u000A\u000D\u0020-\uD7FF\uE000-\uFFFD\u{10000}-\u{10FFFF}]/gu, '')
    .replace(/[&<>"']/g, char => XML_ENTITIES[char]);
}

function capTime(date) {
  return date.toISOString().replace(/\.\d{3}Z$/, '-00:00');
}

function buildExerciseCap(candidates, now) {
  const areas = [];
  const descriptions = [];
  let highestSeverity = 0;
  let expires = Infinity;
  for (const candidate of candidates) {
    const name = xml(candidate.region_name || candidate.cell_id || candidate.candidate_id);
    const basin = xml(candidate.basin || 'Unknown basin');
    const probability = (candidate.predicted_flood_probability * 100).toFixed(1);
    const severity = SEVERITY[String(candidate.severity || '').toUpperCase()] || 'Unknown';
    highestSeverity = Math.max(highestSeverity, SEVERITY_ORDER.indexOf(severity));
    expires = Math.min(expires, Date.parse(candidate.target_valid_time_utc));
    descriptions.push(`${name} (${basin}): ${probability}%. ${xml(candidate.primary_driver || '')}`.trim());
    areas.push(`    <area>
      <areaDesc>${name}, ${basin}</areaDesc>
      <circle>${candidate.lat.toFixed(6)},${candidate.lon.toFixed(6)} 0</circle>
    </area>`);
  }
  return `<?xml version="1.0" encoding="UTF-8"?>
<alert xmlns="urn:oasis:names:tc:emergency:cap:1.2">
  <identifier>floodwatch-exercise-${randomUUID()}</identifier>
  <sender>global-mesh@floodwatch.ai</sender>
  <sent>${capTime(now)}</sent>
  <status>Exercise</status>
  <msgType>Alert</msgType>
  <scope>Restricted</scope>
  <restriction>FloodWatch exercise participants only.</restriction>
  <note>FloodWatch Global Mesh forecast exercise.</note>
  <info>
    <language>en</language>
    <category>Met</category>
    <event>Flood forecast exercise</event>
    <responseType>Monitor</responseType>
    <urgency>${candidates.some(candidate => candidate.risk_tier === 'IMMINENT') ? 'Immediate' : 'Expected'}</urgency>
    <severity>${SEVERITY_ORDER[highestSeverity]}</severity>
    <certainty>${candidates.every(candidate => candidate.predicted_flood_probability > 0.5) ? 'Likely' : 'Possible'}</certainty>
    <expires>${capTime(new Date(expires))}</expires>
    <headline>Flood forecast exercise</headline>
    <description>Forecast flood probabilities: ${descriptions.join(' ')}</description>
    <instruction>For exercise participants only. No public action requested.</instruction>
${areas.join('\n')}
  </info>
</alert>`;
}

module.exports = { buildExerciseCap };
