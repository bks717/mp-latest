from docx import Document
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph
from pathlib import Path

src=Path('FloodWatch_BE_Project_Report_Formatted.docx')
out=Path('FloodWatch_BE_Project_Report_60_Pages.docx')
doc=Document(src)

def find(starts):
    for p in doc.paragraphs:
        if p.text.strip().startswith(starts): return p
    raise ValueError(starts)

def add_after(p, style, text):
    el=OxmlElement('w:p'); p._p.addnext(el)
    q=Paragraph(el,p._parent); q.style=style; q.add_run(text); return q

def add_blocks(p, blocks):
    for style,text in blocks: p=add_after(p,style,text)
    return p

# Additional material is based on repository code, manifests, and reports.
add_blocks(find('1.4 Scope and Limitations'),[
('Heading 2','1.5 Research Questions and Report Organization'),
('Normal','This project is examined through four implementation questions: can the dashboard, API server, and AI service exchange spatial flood information; can ingestion preserve source identity and freshness while handling missing values; do the model components produce outputs supported by repository manifests and evaluation artifacts; and do the alert controls keep an operator between a candidate and an external warning? These questions follow the actual component boundaries in the repository.'),
('Normal','The report proceeds from the problem and related methods to architecture, requirements, implementation, testing, results, and limitations. Chapter 6 describes the testing phase, including the scripts and stored evidence that exist and the checks that remain unverified. Chapter 7 interprets the model and scan results. Appendices provide reproducibility notes, a test execution checklist, a glossary, and file-level traceability.'),
('Normal','A component file proves that an implementation exists, not that it is accurate in every setting. A metric in a model manifest applies to its stated split and label procedure. A reported endpoint response establishes availability at a particular time, not continuous availability. The distinction between implemented, tested, and field-validated behavior is maintained throughout this report.'),
])

add_blocks(find('2.4 Summary of Literature Gaps'),[
('Heading 2','2.5 Design Implications for FloodWatch'),
('Normal','The literature review leads to design choices visible in the repository. Since the system combines sources with different temporal and spatial properties, ingestion records source class, product, retrieval time, and payload hash. The Global Mesh label method uses a discharge-ratio proxy and documents its limits. GDACS remains external alert evidence and is not used as a training label. These policies constrain what can be concluded from model evaluation.'),
('Normal','The model suite is divided by task. SAR segmentation works on image tiles; temporal models use sequences; static terrain features are handled alongside dynamic variables; and the deterministic risk engine provides an interpretable analytical path. The output of an end-to-end prediction may therefore depend on several services and cannot be attributed to one neural network without tracing each field.'),
('Normal','Safety controls are part of the architecture. Forecast cycles write alert candidates, policy code applies decision rules, an alert review page presents candidates to an operator, and CAP export serializes an approved decision. Each boundary supports separate checks of data fields, decisions, audit records, and message structure.'),
])

add_blocks(find('3.4 Safety Containment and Alert Policy Architecture'),[
('Heading 2','3.5 Data Flow from Request to Stored Result'),
('Normal','An interactive request begins in the dashboard. The browser sends a location, analysis mode, and optional uploaded raster to an Express route. The server validates the request and either handles dashboard-side work or forwards it to FastAPI using the configured AI API URL. FastAPI validates inputs, selects a service path, gathers relevant factors, runs inference or scoring, and returns structured output. The dashboard renders the result and stores selected records in MongoDB or SQLite according to the feature.'),
('Normal','The Global Mesh path begins with a scan configuration. The grid system creates cells; ingestion retrieves weather, discharge, elevation, and alert evidence; freshness logic evaluates timestamps; and the prediction engine computes cell-level risk. Scan, observation, model-version, verification, and candidate records are stored in dedicated collections. Forecast cycles can create alert candidates with identifiers, issue times, model status, trust state, and provenance.'),
('Normal','A matching payload hash supports replay integrity: it indicates that the payload used in a replay matches the stored digest. It does not prove that the source was correct or the prediction was accurate. The testing chapter therefore treats provenance integrity and predictive validity as separate objectives.'),
('Heading 2','3.6 Persistence and Record Lifecycles'),
('Normal','MongoDB stores document-shaped records such as predictions, global scans, verifications, action plans, impact assessments, and Global Mesh artifacts. SQLite supports local history and management features. The Docker Compose file defines MongoDB, the Python API, and the Node dashboard; the API and dashboard connect to MongoDB through the Compose service name. Local development can use localhost configuration.'),
('Normal','A useful prediction record retains its location, issue time, model status, source freshness, and factor availability. Global Mesh uses separate collections for scans, per-cell history, training data, model versions, verifications, and candidates. This helps reviewers reconstruct a result and distinguish scan observations from alert decisions.'),
('Heading 2','3.7 Failure Handling and Degraded Operation'),
('Normal','External data services can be unavailable, slow, rate-limited, or incomplete. The ingestion code includes batching, caching, deduplication, retries, and exponential backoff. Cache lifetimes differ by source, with longer caching for static elevation than changing forecasts. If data remain unavailable, the system should preserve that state rather than silently substituting a fabricated normal reading.'),
('Normal','Background scanning returns a job identifier before all cells are processed and persists progress incrementally. A client can poll for progress and distinguish completed work from an interrupted scan. This design avoids holding a long request open and supports recovery of completed work. The code documents this behavior; Chapter 6 separates the implementation from independently recorded test results.'),
])

add_blocks(find('4.4 Hardware, Software, and System Environment Specifications'),[
('Heading 2','4.5 Data Quality, Freshness, and Missing-Value Rules'),
('Normal','Source class identifies how a value was obtained or interpreted. The repository uses categories including model analysis, model forecast, modelled reanalysis, static reference, satellite retrieval, external alert evidence, and historical record. A value may be present but stale, unavailable, or model-derived rather than sensor-observed. The freshness validator assigns states and warnings based on data-type age thresholds. Consumers should use those states when deciding whether an input is suitable for scoring.'),
('Normal','Missingness is not a zero measurement. Missing rainfall does not mean no rainfall; missing discharge does not mean normal flow. The ingestion pipeline preserves availability information so output completeness and trust can be reviewed. If a composite score uses only a subset of inputs, the incomplete factor set should remain visible.'),
('Heading 2','4.6 Requirement Traceability'),
('Normal','The functional requirements map to concrete modules: telemetry ingestion to the Global Mesh ingestion pipeline and real-data collector; SAR inference to the AI API and U-Net model code; scanning to grid and prediction modules; forecasting to TCN and StreamFlow modules; and alerting to policy, route, and review components. Chapter 6 selects test cases at these boundaries.'),
('Normal','Non-functional requirements need defined measurements. Latency tests must state hardware, input size, cache state, warm-up, and concurrency. Interoperability tests should parse actual API and CAP outputs. Safety tests should check dry-run containment and trust gating. A stated target is not a measured result until a dated measurement and method are recorded.'),
])

add_blocks(find('5.4 System User Interface Screenshots'),[
('Heading 2','5.5 Prediction Workflow in the Dashboard'),
('Normal','The dashboard provides a GIS entry point to prediction, forecast, satellite, impact, and response services. A user selects a location or map region and submits supported parameters. The Express route checks the request and either performs dashboard-side work or delegates to FastAPI. The returned risk, forecast, geometry, or factor values are displayed in the interface.'),
('Normal','For live analysis, location-specific requests retrieve environmental factors and retain their source and time metadata before scoring. The resulting view can expose rainfall, soil moisture, discharge, terrain, and related variables. An unavailable or stale factor limits the interpretation; it must not be read as evidence that a location is safe.'),
('Heading 2','5.6 Global Mesh and Operator Review Workflow'),
('Normal','A Global Mesh scan evaluates multiple cells and creates a scan summary with cell-level results. A forecast cycle can form alert candidates from these results. The review page displays fields such as probability, tier, trust flag, severity, primary driver, and exposure context when present. An operator can approve, reject, or cancel a candidate under the policy rules.'),
('Normal','Trust state constrains approval. The policy engine checks probability, trust, alert mode, and other conditions; a high score alone does not make an untrusted candidate eligible. The configuration defaults to dry-run and the repository describes the FCM sender as mocked. Review or export therefore does not imply that a real warning was transmitted.'),
('Heading 2','5.7 CAP Export and Agency Operations'),
('Normal','The CAP route builds XML from an approved candidate. Its message includes an alert envelope, information fields, response guidance, and an area description. Phase 7 evidence documents required elements and namespace structure, while explicitly stating that automated XSD validation was not performed.'),
('Normal','Impact assessment code can use OpenStreetMap-derived infrastructure and population products when available. Response optimization and action-planning modules generate potential routes or prioritized actions using hazard context. These are decision-support outputs and do not replace local emergency plans, field checks, or agency authority.'),
])

# Shift Results/Conclusion chapter numbers to make room for a dedicated testing chapter.
for p in list(doc.paragraphs):
    s=p.text.strip()
    if s.startswith('CHAPTER 6') and 'RESULTS AND DISCUSSION' in s: p.text='CHAPTER 7\nRESULTS AND DISCUSSION'
    elif s.startswith('CHAPTER 7') and 'CONCLUSION AND FUTURE SCOPE' in s: p.text='CHAPTER 8\nCONCLUSION AND FUTURE SCOPE'
    elif s.startswith(('6.1 Deep Learning','6.2 Global Mesh','6.3 End-to-End','6.4 Closed-Loop')): p.text=p.text.replace('6.','7.',1)
    elif s.startswith(('7.1 Summary','7.2 System','7.3 Future')): p.text=p.text.replace('7.','8.',1)
    elif s.startswith(('Table 6.','Fig 6.')): p.text=p.text.replace('6.','7.',1)

# Current repository final report records a different scan snapshot than an older report table.
for p in doc.paragraphs:
    if p.text.strip().startswith('In an end-to-end benchmark scan across 50 high-risk global grid cells'):
        p.text=('The repository final report records a benchmark scan of 50 grid cells, all 50 with data, with 36 alert candidates generated and 0 candidates trusted in that run. The source does not provide a row-by-row rejection breakdown, so Table 7.4 reports only documented counts.')
t=doc.tables[10]
rows=[('Audit Stage / Safety Filter','Cell Count / Outcome','Operational Significance'),('Cells evaluated','50 cells','Recorded Global Mesh benchmark scan.'),('Cells with data','50 cells','All evaluated cells were marked data_available=true.'),('Alert candidates generated','36 candidates','Candidates recorded by the Global Mesh report.'),('Trusted candidates','0 candidates','No candidate passed the trust gate in that run.'),('Rejection breakdown','Not reported','The evidence does not provide counts by rejection reason.'),('External transmission','Dry-run only','Default mode and mocked sender prevent a public delivery claim.')]
for ri,row in enumerate(rows):
    for ci,val in enumerate(row): t.cell(ri,ci).text=val

# Add Chapter 6 testing before Results.
anchor=find('CHAPTER 7')
test=[
('Heading 1','CHAPTER 6\nTESTING AND VALIDATION'),
('Heading 2','6.1 Objectives and Scope'),
('Normal','Testing is organized around the failure boundaries in the project: source ingestion, feature preparation, model inference, API orchestration, persistence, map presentation, alert policy, and CAP serialization. The goal is to establish whether each stage handles valid input, incomplete input, and failure conditions in a traceable way. Repository evidence includes a leakage test, a phase-gate script, endpoint audit notes, model manifests and metric files, API test scripts, and CAP structure notes. Each artifact has a different evidentiary strength.'),
('Normal','This chapter reports repository evidence; no test suite was run while preparing this document. Where a script exists but no output is stored, the check is identified as available but not freshly verified. Where a phase report records a result, that result is attributed to the report. A planned test is not presented as a passed test.'),
('Heading 2','6.2 Test Levels and Strategy'),
('Normal','Unit tests should target deterministic functions such as label thresholds, grid identifiers, risk-factor normalization, freshness classification, and policy decisions. Integration tests should verify that ingestion output is accepted by risk scoring, scan outputs become candidates, candidate records reach the review page, and approved decisions become CAP XML. API tests should check request validation, response schemas, status codes, and error handling at both FastAPI and Express boundaries.'),
('Normal','Model evaluation is distinct from API testing. SAR segmentation uses overlap metrics such as intersection over union and Dice. Flood classification uses discrimination and calibration measures recorded in the model manifest. Hydrological surrogate metrics are explicitly described as simulator-fitting fidelity and cannot be treated as demonstrated real-world streamflow accuracy.'),
('Normal','System testing follows a complete user flow from location selection to displayed result and, for alerts, from candidate generation through operator review and export. Operational testing should also check source freshness, retry behavior, scan progress, and dry-run containment. The repository documents some of these behaviors and records selected benchmark outputs; exhaustive load, resilience, security, and field tests are not evidenced as completed.'),
('Heading 2','6.3 Environment and Configuration'),
('Normal','The project defines a Python FastAPI service on port 8000 and a Node.js Express dashboard on port 3000. MongoDB stores document records and SQLite supports local history or management data. Docker Compose defines MongoDB, the API, and dashboard services. Python requirements include FastAPI, Uvicorn, PyTorch model libraries, rasterio and geospatial packages, requests, and PyMongo. The dashboard dependencies include Express, MongoDB, SQLite, Axios, CORS, sessions, uploads, and form-data.'),
('Normal','Configuration is read from environment variables. .env.example sets ALERT_MODE=dry_run and lists optional external credentials separately. Testing should use a non-production database, avoid exposing secrets, and keep external alert delivery disabled. A reproducible test record should include commit ID, operating system, Python and Node versions, dependency versions, model hashes, data retrieval time, and GPU status, because weights, preprocessing, data snapshots, and libraries affect results.'),
('Heading 2','6.4 Ingestion and Provenance Tests'),
('Normal','The phase 0 endpoint audit records successful HTTP responses for Open-Meteo weather, the Open-Meteo Flood API, elevation, GDACS, and the Dartmouth Flood Observatory archive. It records example response times and source classes. It also notes that WorldPop returned no value for one tested Bangladesh point and that NASA GPM was not probed because credentials were unavailable. These are checks recorded at one point in time, not evidence of continuous availability.'),
('Normal','Phase 1 evidence documents source_class tagging, payload hashes, timestamps, request batching, retry and backoff handling, and replay verification with zero hash mismatches in the recorded gate evidence. Appropriate tests should verify provenance retention, stale timestamps, missing fields, 429 and 5xx responses, malformed JSON, and cache behavior. The implementation includes retry and caching code; a fresh failure-injection run is not reported here.'),
('Heading 2','6.5 Label Quality and Leakage Tests'),
('Normal','disaster-ai-api/tests/leakage_test.py defines two checks. One asserts GDACS does not appear in label reasons because it is reserved for external alert evidence, not training labels. The other asserts train, validation, and test index sets are pairwise disjoint. If assertions complete, the script prints pass messages. The test source exists, but no captured output in this report proves a fresh execution.'),
('Normal','The label fusion method uses GloFAS discharge ratio thresholds: above 1.5 is labelled flood, at or below 1.2 is normal, and the interval between is ambiguous and skipped. This is a modelled-reanalysis proxy rather than a field-confirmed flood label. Boundary tests should exercise each threshold and ensure ambiguous records are excluded. The later model manifest records 352 samples, 61 positive and 291 negative labels.'),
('Heading 2','6.6 Model Evaluation and Regression Checks'),
('Normal','The Global Mesh GRU manifest records 352 samples and a held-out evaluation of 70 samples containing 8 flood events. It records ROC-AUC 0.8952, Brier score 0.0469, reliability slope 1.0073, and AUC confidence interval [0.75, 1.00]. Threshold-specific results include false alarms at some operating points. Metrics depend on the manifest’s label procedure and split, and the small number of flood events makes uncertainty material.'),
('Normal','check_manifest.py, verify_final.py, and final_verify.py compare selected values in manifests with expected values or documentation strings. They are consistency aids, not independent model evaluations. Independent regression testing would recompute metrics from frozen predictions and labels and compare output distributions with a versioned baseline. Prediction-level held-out data for full independent recomputation are not identified in the reviewed evidence.'),
('Normal','The report’s SAR table records Sen1Floods11 metrics for two baselines and the EfficientNet-B3 U-Net: M1 IoU 0.5142 and Dice 0.6572. These measures summarize pixel overlap and should be read with class balance, acquisition conditions, and georeferencing in mind. Image tests should include flood and non-flood scenes, edge tiles, nodata regions, and coordinate checks. SAR API scripts exist, but execution logs for every such case were not found.'),
('Normal','The M2, M3, M4, and M5 metrics in the report use simulator or benchmark suites. They measure agreement with their stated evaluation targets. They do not establish field accuracy without independent observed outcomes. Test reports should preserve dataset identity, split, preprocessing version, threshold, model checkpoint, and metric calculation.'),
('Heading 2','6.7 API and Dashboard Integration Tests'),
('Normal','test_api2.py, test_api3.py, test_sar.py, and test_sar2.py are present as project-specific probes. Their presence identifies intended API and satellite test surfaces, but not a formal automated suite. The dashboard package’s npm test command is a placeholder that exits with “no test specified”; therefore a working standard npm test suite is not configured.'),
('Normal','API coverage should include health routes, required and optional fields, malformed geometry, missing model files, upstream failure, response type, and error messages. Upload routes should be checked for unsupported extensions, oversized input, invalid raster metadata, empty files, and valid GeoTIFFs. Proxy routes should be checked for timeout and upstream errors. These are recommended tests derived from implemented route behavior and are not claimed as completed unless an evidence artifact records them.'),
('Normal','Dashboard integration checks should confirm that Express forwards the configured AI URL, browser requests receive valid JSON, and map components handle missing coordinates or risk fields. Persistence tests should confirm completed records can be retrieved and interrupted scans are not labelled complete. MongoDB and SQLite require separate setup and cleanup in a test database.'),
('Heading 2','6.8 Alert Policy, Review, and CAP Tests'),
('Normal','Alert tests should cover below-threshold candidates, above-threshold but untrusted candidates, trusted candidates in dry-run mode, repeated cell candidates, fatigue limits, and operator rejection or cancellation. Expected behavior must follow the alert policy implementation. The review page disables approval when trust is false, and the policy engine checks trust before accepting approval.'),
('Normal','Phase 7 evidence documents CAP namespace and fields including identifier, sender, time, status, message type, scope, information, event, response, and area geometry. It explicitly says automated XSD validation was not performed. A well-formed XML check, required-element check, and XSD validation are separate test levels; only the first two are represented in the available evidence.'),
('Normal','Dry-run containment should be tested at the point where a sender would be invoked. Use a mock and assert that no external delivery occurs in dry-run mode; also verify that decisions and reasons reach the audit record. The example configuration defaults to dry_run and project notes describe a mocked sender. No public alert transmission is reported.'),
('Heading 2','6.9 End-to-End and Performance Tests'),
('Normal','The repository final report records a 50-cell scan with data available for all 50 cells, 36 candidates generated, and zero trusted candidates. This is a documented benchmark snapshot. The scan identifier, cell records, candidate records, and provenance should remain associated. Candidate count is not a forecast-accuracy metric; the zero-trust outcome is a policy-gate result for that run.'),
('Normal','The requirements chapter sets targets of 250 ms for single-point inference and 15 seconds for a 50-cell scan. Endpoint audit timings for selected external services do not establish that these end-to-end targets were met on the deployment hardware. A performance run needs hardware, warm-up, concurrency, cache state, input dimensions, and percentile statistics. No reproducible full-scan timing artifact is identified here.'),
('Heading 2','6.10 Test Case Matrix'),
('Normal','Table 6.1 lists checks visible in or derived from the project. “Evidence recorded” means a repository report contains a result or explicit verification statement. “Script present” means an executable check exists but a fresh pass log is not included. “Recommended” means the case is relevant to implemented behavior but is not evidenced as executed.'),
('Normal','Table 6.1 Testing Phase Case Matrix'),
('Heading 2','6.11 Defect Handling and Exit Criteria'),
('Normal','A defect record should contain a reproducible input, expected and actual results, affected route or model version, source timestamps, logs, and severity. Data defects should distinguish absent, stale, invalid, and inconsistent values. Model defects should identify the evaluation split and threshold. Alert defects should include the candidate ID, trust state, policy result, and dry-run status. A fix should be followed by a regression case that reproduces the original problem.'),
('Normal','A component is ready for the next stage when required checks pass, failure behavior is defined, and limitations are visible downstream. Current repository evidence supports a model manifest, provenance records, policy code, and CAP structure checks. It does not document exhaustive automated coverage or field validation. Future work should add repeatable unit and integration tests, store outputs in the repository, and evaluate forecasts against independent observed outcomes.'),
('Heading 2','6.12 Testing Summary'),
('Normal','Testing assets are meaningful but uneven. The most inspectable evidence includes the leakage-test source, phase gate runner, model manifests, endpoint audit, and CAP validation note. The model manifest provides the clearest numeric evaluation record. API probes exist, but the dashboard has no working npm test suite. CAP structure was checked manually; XSD validation and live delivery were not. This is the project’s documented testing position.'),
]
add_blocks(anchor,test)

# Insert a matrix table directly after its caption.
caption=find('Table 6.1 Testing Phase Case Matrix')
data=[
['ID','Area','Test purpose','Evidence / status'],
['T-01','Sources','Check endpoint status, source class, response time','Phase 0 endpoint audit recorded'],
['T-02','Ingestion','Check metadata, timestamps, hashes, replay','Phase 1 evidence reports zero hash mismatches'],
['T-03','Leakage','Exclude GDACS labels; disjoint splits','Script present; fresh execution not recorded'],
['T-04','Label rules','Exercise flood, normal, ambiguous thresholds','Method documented; boundary unit test recommended'],
['T-05','Global model','Evaluate held-out discrimination and calibration','Manifest: N=70, 8 positive, AUC .8952, Brier .0469'],
['T-06','SAR','Check mask overlap and geospatial output','Report table gives benchmark values; case logs not reviewed'],
['T-07','API','Check valid, malformed, incomplete requests','Probe scripts present; no consolidated report'],
['T-08','Dashboard','Check response rendering and missing fields','Recommended; no browser test suite found'],
['T-09','Alerts','Check trust, threshold, duplicate, fatigue policy','Policy code and review UI present'],
['T-10','CAP','Check required elements and geometry','Manual structure check; no XSD validation'],
['T-11','Dry-run','Ensure no external sender delivery','Default and mocked sender documented'],
['T-12','Performance','Measure end-to-end latency under fixed setup','Targets stated; reproducible timing artifact not identified'],
['T-13','Recovery','Exercise 429, 5xx, timeout, scan interruption','Implementation documented; injection results absent'],
['T-14','Verification','Classify HIT/MISS/FA/CN/DATA_UNAVAILABLE','Categories documented; independent outcomes needed'],
]
table=doc.add_table(rows=1,cols=4)
for i,v in enumerate(data[0]): table.rows[0].cells[i].text=v
for row in data[1:]:
    cells=table.add_row().cells
    for i,v in enumerate(row): cells[i].text=v
caption._p.addnext(table._tbl)
table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))

# Append practical material after references.
appendix=[
('Heading 1','APPENDIX A\nREPRODUCIBILITY AND RUN RECORD'),
('Normal','A repeatable local run begins from the repository root. Start MongoDB, FastAPI, and the Express dashboard using the documented environment or Compose configuration. Check service health before opening the dashboard. Keep ALERT_MODE=dry_run. Do not copy .env secrets into test output or commit them.'),
('Normal','Record the Git commit, OS, Python and Node versions, dependency versions, CPU/GPU, model checkpoint hashes, retrieval time, and scan configuration. Preserve command output and machine-readable results. Live providers can revise data, so a later request may not reproduce an earlier measurement; retain the original payload and its hash when replay is required.'),
('Normal','scripts/verify_gates.ps1 checks selected evidence files and source features by phase. It is useful for confirming the presence of phase artifacts, but several checks inspect file existence or text rather than run the complete application. A gate result should be reported with phase, command, date, exit code, and output, and should not be described as a full system test.'),
('Normal','check_manifest.py, verify_final.py, and final_verify.py compare stored fields with documentation or expected strings. They are consistency tools. Independent evaluation requires frozen predictions and labels and a fresh metric calculation. Where these prediction artifacts are not identified, report the manifest values with that limitation.'),
('Heading 1','APPENDIX B\nTEST EXECUTION CHECKLIST'),
('Normal','For ingestion changes, use a small fixed coordinate set and save raw responses. Include normal, empty, and controlled error responses. Check source metadata, retrieval times, hashes, stale values, and missing-value handling. For model changes, freeze the evaluation split and preprocessing, calculate task-appropriate metrics, and compare against the previous manifest. For alert changes, exercise trust and fatigue conditions with local candidate records and verify the XML without external delivery.'),
('Normal','For a release candidate, open the dashboard, check AI service health, submit one location analysis, inspect factors and freshness labels, run a small scan, open the review page, confirm untrusted candidates cannot be approved, export a CAP document in dry-run conditions, and retrieve stored records by identifier. Capture logs without credentials or private data. This is a future checklist, not a claim that all steps have been completed.'),
('Heading 1','APPENDIX C\nPROJECT DATA AND OUTPUT GLOSSARY'),
('Normal','Cell identifier: a stable textual key connecting a grid location, observations, scan results, and candidates. Source class: a category describing the origin or interpretation of a field, such as MODEL_ANALYSIS, MODEL_FORECAST, MODELLED_REANALYSIS, STATIC_REFERENCE, or EXTERNAL_ALERT_EVIDENCE. Fetched time: the time when a source payload was retrieved. Payload SHA-256: a digest used to verify payload identity during replay.'),
('Normal','Risk index: a normalized composite score. Flood probability: a model probability output subject to model status and validation rules. Physical hazard: a hazard estimate derived from hydrological factors. Exposure or impact: people or assets potentially affected. These outputs have different meanings and should not be substituted for one another.'),
('Normal','Trust flag: the result of implemented evidence and model conditions for candidate review. Alert candidate: a structured proposal, not itself a public warning. CAP message: XML generated for an approved decision. Dry-run: a contained mode in which the configured sender does not deliver an alert to real recipients.'),
('Normal','Verification outcomes include HIT, MISS, FALSE_ALARM, CORRECT_NEGATIVE, and DATA_UNAVAILABLE. The unavailable class matters because missing follow-up data cannot be counted as either success or failure. Forecast horizon indicates the future period to which an output applies; project components support multi-horizon forecasts up to 72 hours.'),
('Heading 1','APPENDIX D\nREQUIREMENT TO REPOSITORY TRACEABILITY'),
('Normal','FR-1 telemetry ingestion maps to disaster-ai-api/global_mesh/ingestion_pipeline.py, data_ingestion.py, and real_data_collector.py. FR-2 SAR inference maps to main.py and the U-Net model code and checkpoint. FR-3 Global Mesh scanning maps to global_grid_system.py and global_prediction_engine.py. FR-4 forecasting maps to forecast_model.py, tcn_attention_forecaster.py, and train_streamflow_lstm.py. FR-5 trust-gated alerting maps to the Global Mesh alerting package, disaster-dashboard/alerts/policy_engine.js, alerts/routes.js, and public/alert_review.html.'),
('Normal','Persistence maps to MongoDB stores and SQLite history modules. Operator review and CAP export map to Express alert routes and phase 7 evidence. Configuration and startup map to .env.example, docker-compose.yml, Dockerfiles, and package manifests. This list is a navigation aid; source files remain authoritative for exact behavior.'),
('Heading 1','APPENDIX E\nLIMITATIONS AFFECTING TEST INTERPRETATION'),
('Normal','The Global Mesh manifest uses recent GloFAS discharge ratios as modelled-reanalysis proxy labels. It records that only recent weather history is available through the documented source window and that historical DFO events cannot be paired with historical weather through that window. The held-out metrics therefore describe the manifest’s constructed evaluation dataset, not a prospective flood-warning trial.'),
('Normal','Optional sources can require credentials. The endpoint audit states NASA GPM was not probed and WorldPop returned no result for one tested point. Availability may vary across dates and locations. An unavailable optional source must remain marked unavailable and be handled by the implemented policy.'),
('Normal','The 0.25-degree Global Mesh is a broad screening grid, not street-level hydraulic modelling. Satellite acquisition timing and radar conditions constrain SAR analysis, and external model products have uncertainty. Outputs are decision support and require local observations and agency procedures before operational action.'),
]
add_blocks(doc.paragraphs[-1],appendix)

# Update the manual contents to make the inserted testing chapter visible and renumber later chapters.
toc=doc.tables[0]
for row in toc.rows:
    label=row.cells[0].text.strip()
    if label.startswith('6. Results'): row.cells[0].text='6. Testing and Validation'
    elif label.startswith('6.1 Deep Learning'): row.cells[0].text='6.1 Objectives and Scope'
    elif label.startswith('6.2 Global Mesh'): row.cells[0].text='6.2 Test Levels and Strategy'
    elif label.startswith('6.3 End-to-End'): row.cells[0].text='6.3 Environment and Configuration'
    elif label.startswith('6.4 Closed-Loop'): row.cells[0].text='6.4 Ingestion and Provenance Tests'
    elif label.startswith('7. Conclusion'): row.cells[0].text='7. Results and Discussion'
    elif label.startswith('7.1 Summary'): row.cells[0].text='7.1 Deep Learning Model Evaluation'
    elif label.startswith('7.2 System'): row.cells[0].text='7.2 Global Mesh Evaluation'
    elif label.startswith('7.3 Future'): row.cells[0].text='7.3 End-to-End Scan and Alert Audit'
for label in ['6.5 Label Quality and Leakage Tests','6.6 Model Evaluation and Regression Checks','6.7 API and Dashboard Integration Tests','6.8 Alert Policy, Review, and CAP Tests','6.9 End-to-End and Performance Tests','6.10 Test Case Matrix','6.11 Defect Handling and Exit Criteria','6.12 Testing Summary','8. Conclusion and Future Scope','Appendix A Reproducibility','Appendix B Test Checklist','Appendix C Data Glossary','Appendix D Requirement Traceability','Appendix E Testing Limitations']:
    cells=toc.add_row().cells; cells[0].text=label; cells[1].text=''
for row in doc.tables[1].rows:
    for cell in row.cells:
        if cell.text.startswith('Fig 6.'): cell.text=cell.text.replace('Fig 6.','Fig 7.',1)
for row in doc.tables[2].rows:
    for cell in row.cells:
        if cell.text.startswith('Table 6.'): cell.text=cell.text.replace('Table 6.','Table 7.',1)
cells=doc.tables[2].add_row().cells; cells[0].text='Table 6.1 Testing Phase Case Matrix'; cells[1].text=''

doc.save(out)
print(out.resolve())
print('paragraphs',len(doc.paragraphs),'tables',len(doc.tables))
