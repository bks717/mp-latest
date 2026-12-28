# Predict and 72h Timeline audit

## Findings and changes

| Area | Finding | Change |
| --- | --- | --- |
| Predict rainfall guidance | A single comparison request could lose both weather models. The T+0 selection silently displayed T+72 comparison values. | Fetch ECMWF IFS and NOAA GFS independently through Open-Meteo. Require matching UTC hours, millimetres, and complete windows. Plot both screening scenarios and show their range only for the selected future horizon. |
| Discharge provenance | Predict displayed GloFAS modeled flow without a nearby measured reading. | Show an independent USGS reading where available, with station ID, distance, time and approval status. Persist it with the assessment. GloFAS still supplies the modeled flow used in screening. |
| Predict-to-Timeline workflow | The operator had to rescan in SAR Radar after Predict had already obtained usable Sentinel‑1 detections. | The Predict evidence card can open a Timeline directly with the same recent, timestamped footprint. The Timeline keeps that selection separate from the shared SAR Radar scan. |
| Timeline spatial uncertainty | The map displayed only the ECMWF-driven footprint even when both models returned rain. | Run both rainfall series on the same 30 m terrain grid. Compare common inundation, model-specific areas and common recession, or inspect either scenario individually. A single available model still produces a clearly identified scenario. |
| Neural model readiness | Repository TCN, multifactor and streamflow research benchmarks use synthetic labels or simulator targets. | Train separate TCN and GRU candidates on approved USGS data and test them against persistence and ridge regression. Live Sentinel‑1 evidence continues to use the existing EfficientNet-B3 U-Net. |

The map compares two deterministic rainfall scenarios. Both share the same soil, land-cover, elevation and drainage assumptions. Agreement describes overlapping modeled footprints. It does not express flood likelihood. An operational inundation model would also require calibrated river stage or flow, routing and, where relevant, coastal boundary conditions. See [USGS Flood Inundation Mapping Science](https://www.usgs.gov/mission-areas/water-resources/science/flood-inundation-mapping-science) and [ECMWF’s review of ensemble techniques](https://www.ecmwf.int/sites/default/files/elibrary/2008/8742-operational-flood-forecasting-review-ensemble-techniques.pdf).

## Verification

- Esmeraldas, Ecuador, at 0.9592°, −79.6540°. Predict used a Sentinel‑1 acquisition from 27 December 2026 at 23:37 UTC and returned 157 potential inundation zones. The screening index moved from 34.2 to 46.1. The T+72h ECMWF and NOAA scenarios returned 17.4 mm and 24.5 mm, with index values of 44.8 and 46.6 respectively.
- The 30 m Timeline baseline was 0.373 km². At T+48h, the ECMWF-driven footprint was 0.256 km² and the NOAA-driven footprint was 0.266 km². The footprints differed over 0.011 km². Both modeled scenarios receded by T+72h. These outcomes depend on the retrieved forecast cycle.
- A separate live Predict request near the Potomac displayed USGS station 01646500. Its provisional reading was 1,101.525 m³/s at 13:50 UTC on 28 December 2026, separate from modeled GloFAS discharge.
- Regression checks cover complete timestamps, provider outages, single-model operation, permanent-water exclusion, high-terrain barriers, wet expansion, dry recession, agreement geometry and prediction history. Run `python -B -m pytest -q tests/test_terrain_spread.py tests/test_sar_water_mask.py tests/test_critical_workflows.py`.

## Observed-flow model benchmark

The research TCN and GRU estimate daily mean discharge 1, 2 and 3 days ahead from 30 days of prior discharge. The study used approved daily records from eight USGS gauges, 11,461 training windows through 2022, and 1,255 validation windows in 2023. The GRU had lower validation loss. Testing used 2024–2025 records, including 1,131 windows at two gauges excluded from all training and validation. Window inputs and targets stay inside their assigned date splits. The dataset used approved mean discharge, parameter 00060 and statistic 00003. [USGS daily observations](https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily)

| 72-hour metric at held-out gauges | GRU | TCN | Ridge | Persistence |
| --- | ---: | ---: | ---: | ---: |
| Overall mean absolute error (m³/s) | 170.18 | 174.47 | 196.56 | 208.87 |
| Mean absolute error for observed top-decile flows (m³/s) | 825.49 | 846.97 | 836.64 | 964.72 |

The GRU reduced overall error by 18.5% relative to persistence at 72 hours. Ridge had lower error on top-decile flows at 24 hours at the held-out gauges. Both candidates remain research-only. Daily discharge targets provide evidence for streamflow accuracy. Hourly inundation and flood onset require their own labels and evaluation.

Repeat training with `python -B disaster-ai-api/train_observed_streamflow.py <approved-usgs.csv> <output-directory> --hold-out 01570500 08066500`. The CSV columns are `station,date,discharge_m3s`. The script saves both checkpoints and split-level metrics.

## Next validation

1. Benchmark an hourly candidate using observed river data and archived, issue-time weather forecasts across more basins and extreme events. Compare high-flow error and peak timing against persistence, a statistical baseline and an available operational flow forecast. [Caravan MultiMet](https://neuralhydrology.github.io/post/datasets/shalev2024multimet/)
2. Verify Timeline extent, expansion and recession against later independent SAR imagery. Use measured stage, discharge and inundation extent to evaluate geographic coverage and rainfall–runoff assumptions.
3. In the defense, present Predict’s values as a screening index and the Timeline as a comparison of terrain-screened scenarios. Present neural model performance using the real held-out benchmark separately from live inference.
