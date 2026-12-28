# Flood Spread Timeline field validation

## Deployment decision

The Timeline remains a rainfall-and-drainage scenario. The GRU remains a research checkpoint. The replays show some skill in recession and weak agreement with newly detected inundation. The GRU also missed the direction and magnitude of the Helene discharge surge. Its output is daily discharge at a gauge and does not locate new inundation on the map.

## Replay method

1. Select two catalogued Sentinel‑1 RTC acquisitions over the same local footprint, with the later pass within the 72-hour horizon.
2. Use the earlier capture to seed the existing Timeline algorithm. Run the scenario for the nearest hour to the second capture using an archived ECMWF IFS run initialized at least eight hours before the first capture hour. The archive exposes IFS at a different grid from the live IFS 0.25° series. The replay tests the spread algorithm under archived forecast forcing. [Open-Meteo Single Runs](https://open-meteo.com/en/docs/single-runs-api)
3. Run the same U-Net and permanent-water screening on the later capture. Score only the land cells with elevation and coverage in both radar acquisitions. Compare the scenario with a persistence baseline that keeps the first footprint fixed. Intersection over union (IoU) measures spatial overlap on a scale from 0 to 1.
4. Retrieve measured USGS stage near each acquisition. Use the gauge as river-level context. The scored radar pairs use different viewing geometries, and the later SAR masks share the same segmentation model, so mapped changes are proxies. A point gauge measures stage at one location and cannot verify every pixel. [USGS continuous data](https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous)

## Confirmed flood episodes

| Replay | Lead | Observed stage, first → later | Forecast IoU | Persistence IoU | New area detected in the later SAR mask |
| --- | ---: | --- | ---: | ---: | ---: |
| Skagit, December 2025 rising limb | 60 h | 20.45 → 26.87 ft, approved | 0.000 | 0.000 | 0.107 km² |
| Snoqualmie, December 2025 flood | 24 h | 58.06 → 58.49 ft, provisional | 0.146 | 0.146 | 0.103 km² |
| Snoqualmie, March 2026 flood | 60 h | 56.28 → 50.58 ft, provisional | 0.227 | 0.185 | 0.218 km² |

The scenario projected zero new area in these three replays. In the March Snoqualmie recession, it projected 0.535 km² remaining against 0.459 km² inferred from the second pass. Its recession IoU was 0.548. In December on the Skagit, the forecast footprint shrank while both the observed stage and later radar-derived inundation area increased. The gauge reached flood stage later in that episode. [Washington December 2025 event record](https://governor.wa.gov/sites/default/files/2026-03/WA_PA%20Major%20Disaster%20Declaration-December%202025%20Winter%20Storms%20with%20Enclosures.pdf#page=73) · [King County March 2026 event report](https://kingcountyfloodcontrol.org/march-17-21-2026-flood-event-report/)

Additional March 11–13 and December 21–24 Pacific Northwest windows were lower-stage checks. One December 2026 case was unscored after a Copernicus tile read failed. At Kaukonahua Stream in Waialua, Hawaiʻi, the T+61h replay used the later pass at 04:39 UTC on 20 March 2026, before the main reported flash flooding. Stage rose from 19.31 to 19.69 ft, both provisional. The forecast IoU was 0.000 versus 0.053 for persistence. That pair evaluates conditions leading into the flood. It misses the peak. The historical scores cover available acquisition times from T+24h to T+61h. An exact T+72 footprint and geographic generalization remain unverified. [FEMA Hawaiʻi flood event](https://gis-fema.hub.arcgis.com/pages/incident-page-hawaii-flooding-march2026) · [USGS Waialua stream gauge](https://waterdata.usgs.gov/monitoring-location/USGS-16210500/)

The offline runner is `validate_timeline_replay.py`. From `disaster-ai-api`, run `python -B validate_timeline_replay.py CASES.json RESULTS.json`. Each case supplies `name`, `lat`, `lng`, a USGS `station` ID, and two `scenes` in acquisition order. The runner records unscored cases and their reasons.

## Frozen GRU stress test

Use 30 daily USGS mean-discharge observations and verify the following three days against approved observations. Keep the previous checkpoint frozen and compare against persistence. The tested issue windows were chosen around known events, so this is a stress test with no claim of average future skill.

| Event | GRU 3-day mean absolute error | Persistence error |
| --- | ---: | ---: |
| Hurricane Helene, French Broad at Asheville | 1,389.2 m³/s | 1,356.1 m³/s |
| December 2025 Skagit flood | 1,040.4 m³/s | 1,073.2 m³/s |

At Asheville the GRU estimated 69.4 m³/s for 27 September 2024 against an approved daily mean of 1,951.0 m³/s. Three other attempted windows lacked a complete approved daily series. The model does not take issued rainfall or upstream observations as inputs, so rapid event onset is a known weakness. [USGS Helene field report](https://water.usgs.gov/alerts/item_2024-09-30_21%3A46%3A06.html)

## Live demo

Catacaos, Peru, **latitude −5.2660, longitude −80.6750**. The 28 December 2026 browser test followed **SAR Radar → Set → Run Multi-Scale SAR Radar Scan → 72h Timeline → Generate Forecast**. In **Map scenario**, select **NOAA GFS**. At T+6h, the model shows the 3.685 km² screened baseline. At T+48h, it shows 6.790 km² total and 3.106 km² of possible new inundation. At T+72h, it shows 5.737 km² total and 2.053 km² of possible new inundation. Teal shows potential expansion. Compare with ECMWF IFS to show the effect of using a different rain forecast.

The satellite baseline was captured 23 December at 11:02 UTC. It predates the most recent flood reports, and the forecast footprint reaches the edge of the analysis area. Use it as a live-data scenario with a dated baseline. [Piura river gauge reporting from SENAMHI](https://andina.pe/agencia/noticia-rio-piura-se-mantiene-el-umbral-naranja-y-su-caudal-sigue-ascenso-1105205.aspx)

The browser workflow and 25 regression tests passed. This work added the offline replay runner and report. The dashboard and its model routing were left as they were.

## Skagit follow-up

The original Timeline computes local rainfall retention and drainage from the detected footprint. It cannot produce a new river-driven connection when runoff arriving from upstream raises the water level. At Skagit the archived rainfall input was 46.0 mm, and the local rainfall model projected no expansion as measured stage rose from 20.45 to 26.87 ft.

A separate sensitivity run used the measured rise, USGS 3DEP bare-earth elevations and the documented +3.80 ft NAVD88 datum correction. Cells had to connect to the gauge channel along shared edges below the stage-derived water level. The rain-and-soil scenario remained the baseline. The higher-resolution terrain was aggregated by the maximum elevation per 30 m cell to retain barriers where possible. The result uses a uniform water surface across this local reach and does not resolve structures, culverts, levee failures, or the hydraulic water-surface slope. [USGS 3DEP](https://www.usgs.gov/3d-elevation-program/about-3dep-products-services) · [USGS Mount Vernon gauge datum](https://waterdata.usgs.gov/nwis/uv?agency_cd=USGS&legacy=1&site_no=12200500)

| Skagit T+60 replay | Rain-only | Rain with the observed-stage sensitivity | Later radar mask |
| --- | ---: | ---: | ---: |
| New mapped area | 0.000 km² | 0.123 km² | 0.107 km² |
| New-area IoU | 0.000 | 0.049 | Reference |
| Whole-footprint IoU | 0.000 | 0.044 | Reference |

The stage experiment improved the direction of change and aggregate area. Spatial overlap was too low to deploy the combined footprint. It also used the later observed gauge level, so it is a diagnostic replay, not an issue-time forecast. The Timeline now shows the Mount Vernon USGS observation and the issued NOAA stage at covered horizons as separate context. The satellite baseline was December 7, 2025 at 14:21:54 UTC. The score uses the December 10 pass at 02:01:50 UTC, 59 hours 40 minutes later. The catalogue had no pass at T+72 around December 10 at 14:21:54 UTC and no other pass before the December 17 acquisition.

The separate Skagit GRU uses 14 days of approved discharge from Mount Vernon and two upstream gauges. Training ended in 2022, validation used 2023, and the test used 2024–25, including the December flood. There were 2,914 training windows, 349 validation windows, and 663 test windows. Day-three mean absolute error was 78.9 m³/s, versus 82.6 for ridge and 92.8 for persistence. Day-three error on the highest flows was 410.7 m³/s, worse than ridge at 380.0 m³/s. After the December 7 daily input, the GRU predicted 591.7 m³/s against an observed day-three daily mean of 1,755.6 m³/s. It remains offline.
