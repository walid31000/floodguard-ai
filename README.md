# FloodGuard AI

**Short-term river-level forecasting and sensor-outage resilience for the River Boyne, Ireland**

![Python 3.11.9](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white) ![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white) ![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Tests](https://img.shields.io/badge/Windows_tests-116_passed-2E7D32) ![Status](https://img.shields.io/badge/Status-Research_prototype-lightgrey)

FloodGuard AI investigates hourly water-level forecasting at Navan Weir, 3 and 6 hours ahead. It integrates upstream river levels at Trim, observed rainfall at Dunsany and ERA5 reanalysis rainfall and soil moisture from four representative points in the Boyne catchment. The system combines a reproducible SQLite data pipeline, classical machine learning, neural networks, uncertainty estimation and interactive historical scenario analysis.

Developed for the **Programming for Artificial Intelligence** continuous assessment, MSc Artificial Intelligence, National College of Ireland (2026).

> **Research prototype only.** This project is not an official flood-warning system, does not provide live forecasts and must not be used for operational or emergency decisions.

## Contents

- [Research questions](#research-questions)
- [Key results](#key-results)
- [System architecture](#system-architecture)
- [Environment and installation](#environment-and-installation)
- [Configuration](#configuration)
- [Database setup](#database-setup)
- [Inputs and data provenance](#inputs-and-data-provenance)
- [Feature engineering and evaluation](#feature-engineering-and-evaluation)
- [Execution order](#execution-order)
- [Expected outputs and report reproduction](#expected-outputs-and-report-reproduction)
- [Experimental findings](#experimental-findings)
- [Automated tests](#automated-tests)
- [Dashboard](#dashboard)
- [Limitations and future work](#limitations-and-future-work)
- [Data sources and attribution](#data-sources-and-attribution)

## Research questions

- **RQ1:** Do upstream river levels, rainfall and soil moisture improve 3-hour and 6-hour forecasts at Navan Weir compared with persistence?
- **RQ2:** How does forecasting accuracy change when upstream level or rainfall measurements are missing for 1, 3 or 6 consecutive hours, and can fallback models mitigate the resulting loss?

A complementary investigation compares classical machine learning with MLP and LSTM neural networks to assess the trade-off between model complexity and forecasting accuracy.

## Key results

The results below come from the project's **Windows experiments**, not the reference implementation's reported macOS runs.

| Measure | Result |
|---|---:|
| Study period (UTC) | 2020–2025 |
| Raw measurement records | 3,945,383 |
| Aligned hourly timestamps | 52,608 |
| Engineered features | 29 |
| Forecasting methods | 7 |
| Forecast horizons | 3 h, 6 h |
| Highest observed 3 h RMSE reduction vs persistence | 58.2% (Random Forest) |
| Highest observed 6 h RMSE reduction vs persistence | 56.5% (Histogram Gradient Boosting) |
| V5 automated tests | 116 passed |

On common test timestamps, all six alternative methods outperform persistence at both horizons. Paired block-bootstrap comparisons did not establish statistically significant superiority over Ridge Regression for any more complex model. During a simulated three-hour Trim outage, the six-hour Ridge reduced-model fallback lowers RMSE from 1.74 cm to 1.23 cm compared with carrying the last measurement forward.

See the [E4 comparison](reports/results_e4.md), [E3 sensor-outage results](reports/results_e3.md), [uncertainty analysis](reports/uncertainty.md) and [test evidence](reports/test_results.txt).

## System architecture

![FloodGuard data processing and model evaluation pipeline](reports/figures/pipeline.png)

```text
OPW river levels     Met Eireann rainfall     Open-Meteo ERA5 JSON
          \                   |                       /
                    Programmatic acquisition
                              |
                      SQLite raw tables
                              |
                Cleaning, quality log, UTC alignment
                              |
                   Hourly inputs and features
                              |
            Chronological training / validation / test
                              |
              Baselines, ML and neural network models
                              |
           Stored forecasts, metrics and uncertainty
                              |
               Reports and Streamlit dashboard
```

Raw values and provenance are preserved before processing. Cleaned records, engineered features, experiment settings, metrics and forecast outputs are stored in SQLite. Reports are generated programmatically from the pipeline and stored results.

## Environment and installation

### Tested environment

| Component | Configuration |
|---|---|
| Operating system | Windows (win32) |
| Python | 3.11.9 |
| Execution | CPU; no GPU required |
| Database | SQLite (Python standard library) |
| Data processing | Pandas, NumPy, Requests, PyYAML |
| Classical ML | scikit-learn |
| Deep learning | PyTorch |
| Visualisation | Matplotlib, Plotly 7.2.0 |
| Dashboard | Streamlit |
| Testing | pytest 9.2.0 |

Direct dependencies are declared in `pyproject.toml`; `requirements.txt` records the Windows environment. V5 adds Plotly for interactive visualisations.

### Windows installation (Command Prompt)

Clone the repository and create an isolated environment:

```cmd
git clone https://github.com/walid31000/floodguard-ai.git
cd floodguard-ai
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
```

The editable installation makes the `floodguard` package under `src/` importable. If a pinned package is unavailable on the default index (for example a platform-specific PyTorch CPU build), use the matching package provider's installation instructions and document any environment changes before comparing results. All subsequent commands assume the environment is active and the terminal is at the repository root.

## Configuration

The central configuration file is [`config.yaml`](config.yaml). It contains source settings, paths, feature windows, model grids and evaluation parameters.

| Setting | Purpose |
|---|---|
| `paths` | Raw data, database and report locations |
| `study_period` | 1 January 2020 to 31 December 2025, UTC |
| `split_fractions` | Chronological 70/15/15 partition |
| `opw`, `met`, `openmeteo` | Source URLs, station IDs and requested ERA5 points |
| `clean` | Data-quality and anomaly-handling rules |
| `features` | Lag windows, rainfall accumulations and ablation sets |
| `evaluation`, `models`, `deep` | Horizons, hyperparameter grids, seeds and training settings |
| `ablation`, `dropout`, `uncertainty` | E2, E3 and uncertainty configurations |
| `error_analysis`, `dashboard` | Error grouping and dashboard settings |

## Database setup

The SQLite database is `data/floodguard.db`. No separate database server is required. The ingestion stage creates the database from [`sql/schema.sql`](sql/schema.sql). The ER diagram is documented in [`reports/er_diagram.md`](reports/er_diagram.md).

![FloodGuard SQLite database schema](reports/figures/schema.png)

| Table(s) | Contents |
|---|---|
| `sources`, `stations` | Source metadata, station identifiers and ERA5 cells |
| `raw_files` | Ingested file paths, URLs, retrieval timestamps and checksums |
| `raw_levels`, `raw_weather`, `raw_reanalysis` | Source measurement records retained in their raw representation |
| `dq_log` | Data-quality rules, affected readings and actions |
| `clean_levels`, `clean_weather`, `clean_reanalysis` | Typed and checked observations |
| `hourly_inputs` | Integrated UTC hourly observations |
| `hourly_features` | 29 features, missing-data flag and two forecast targets |
| `model_runs` | Experiment configuration, provenance and performance metrics |
| `forecasts` | Stored predictions, observations and calibrated interval bounds where applicable |

The ingestion stage skips unchanged files using checksums and replaces the corresponding raw rows when a file changes. Cleaning preserves raw tables and records quality decisions in `dq_log`. The dashboard uses a read-only database connection.

## Inputs and data provenance

Three core data sources are used. OPW supplies two gauges, Met Éireann supplies one weather station, and the Open-Meteo API supplies four ERA5 grid-cell time series.

| Dataset | Station / grid | Raw records | Role |
|---|---|---:|---|
| OPW water levels | Navan Weir (07009) | 1,756,471 | Prediction target and recent level history |
| OPW water levels | Trim (07005) | 1,798,216 | Upstream predictor |
| Met Éireann hourly data | Dunsany (1375) | 180,264 | Observed rainfall |
| Open-Meteo ERA5 | Four grid cells | 210,432 | Reanalysis rainfall and soil moisture |
| **Total** | | **3,945,383** | |

Raw record counts are from [`reports/data_quality.md`](reports/data_quality.md), summed across the seven ingested measurement files. The raw historical OPW and Met Éireann files extend beyond the modelling period. After integration, the study grid contains 52,608 hourly timestamps.

### Raw file layout

| Path | Format / content |
|---|---|
| `data/raw/opw/07005_waterlevel_complete.zip` | Trim historical archive |
| `data/raw/opw/07005_tsvalues.csv` | Trim level measurements |
| `data/raw/opw/07009_waterlevel_complete.zip` | Navan historical archive |
| `data/raw/opw/07009_tsvalues.csv` | Navan level measurements |
| `data/raw/met/hly1375.csv` | Dunsany hourly weather |
| `data/raw/openmeteo/era5_*.json` | Four ERA5 API responses |

The [provenance manifest](data/manifest.csv) records the source URL, licence information, retrieval time, SHA-256 checksum, file size and notes for each of the nine files. The Windows acquisition timestamps recorded in the manifest are **10 December 2026, 18:51:17–18:51:29 UTC**. The requested ERA5 points are Upper Boyne, Deel, Mid Boyne and Lower Boyne; the API-returned cells are validated during acquisition.

Raw files and the generated database are excluded from Git. To reproduce the recorded snapshot exactly, retain the original raw files and verify their checksums against the committed manifest. A fresh acquisition can return updated historical files, so record counts or fitted results may differ. Redistribution, if any, must comply with the applicable source licences.

### Data quality and alignment

- Source timestamps are interpreted in UTC; river levels use the last valid measurement in the hour ending at the issue time.
- Rainfall accumulation uses hourly totals; missing observations are represented as `NULL` rather than silently replaced by zeros.
- Missing values, duplicates, irregular timestamps and suspect measurements are checked and logged. Configured suspect Navan readings are excluded; flagged level steps may be retained according to the quality rules.
- The full feature pipeline retains an explicit gap flag and excludes unusable rows during standard model evaluation.

See [data quality](reports/data_quality.md) and [feature engineering](reports/features.md) for the recorded decisions and coverage checks.

## Feature engineering and evaluation

### Feature groups

| Cumulative feature set | Added information | Features |
|---|---|---:|
| `navan_only` | Navan lags, recent changes, cyclical hour and month | 13 |
| `plus_trim` | Trim lags and Trim–Navan level difference | 17 |
| `plus_dunsany` | Dunsany rain totals over 3, 6, 12, 24 and 48 hours | 22 |
| `plus_era5` | ERA5 mean rain totals and two soil-moisture z-scores | 29 |

Learned regression models predict the future change in Navan level rather than the absolute level. The predicted change is added to the observed level at issue time to obtain the level forecast. LSTM instead processes a complete 48-hour sequence of 10 channels.

### Chronological evaluation

| Partition | Start (UTC) | End (UTC) | Grid rows |
|---|---|---|---:|
| Training | 2020-01-01 00:00 | 2024-03-14 09:00 | 36,826 |
| Validation | 2024-03-14 10:00 | 2025-02-06 04:00 | 7,891 |
| Test | 2025-02-06 05:00 | 2025-12-31 23:00 | 7,891 |

The splits are not randomly shuffled. Forecast targets crossing partition boundaries are purged, transformations are fitted on training data only, and hyperparameters and early stopping are selected using validation performance. Final test metrics use unseen historical outcomes. The common-row comparison restricts all seven methods to the same usable timestamps per horizon.

The primary metric is root mean squared error (RMSE), with mean absolute error (MAE), high-water RMSE, peak timing and peak magnitude errors also reported. Forecasting skill is defined as:

```text
Skill = 1 - RMSE(model) / RMSE(persistence)
```

Positive skill indicates lower RMSE than persistence. It is not classification accuracy. The high-water threshold of 31.893 m OD is the training-period 95th percentile, not an official flood-warning threshold.

## Execution order

Run one command per stage from the repository root. Start from the retained raw snapshot to reproduce the recorded analysis; run the acquisition command if raw inputs are absent. Do not delete the working database simply to launch the dashboard.

| Stage | Command |
|---|---|
| Acquire raw files and manifest | `python -m floodguard.download` |
| Ingest raw measurements | `python -m floodguard.ingest` |
| Generate ER diagram | `python -m floodguard.ingest --er` |
| Clean and align data | `python -m floodguard.clean` |
| Build features and targets | `python -m floodguard.features` |
| E1: baselines and classical ML | `python -m floodguard.train_eval` |
| E4: MLP and LSTM | `python -m floodguard.deep` |
| E2: feature ablation | `python -m floodguard.ablation` |
| E3: sensor outages and fallbacks | `python -m floodguard.dropout` |
| Prediction intervals and bootstrap | `python -m floodguard.uncertainty` |
| Grouped errors and event peaks | `python -m floodguard.error_analysis` |
| Pipeline diagram | `python -m floodguard.pipeline_figure` |
| Schema figure | `python -m floodguard.schema_figure` |
| Automated tests | `python -m pytest -v` |

E4 follows E1 so its common-row comparison can use the stored baseline predictions. E2 and E3 use the E1 evaluation methodology and configurations. Uncertainty and error analysis depend on stored forecasts from the earlier stages.

**Optional availability report:** `python -m floodguard.availability` requires additional recent OPW gauge files (`07005_recent.csv` and `07009_recent.csv`). These are not in the recorded nine-file Windows manifest. The earlier Windows attempt did not complete because a recent gauge file was missing. The historical modelling pipeline and its reported experiments do not depend on this optional report. Acquire and document those separate inputs if reproducing it.

The verified Windows results were generated through individual pipeline stages. No full post-V5 clean rebuild time is claimed. The reference archive's `run_all.ps1` and `run_all.sh` are not relied upon here; the checked GitHub repository does not contain them. The steps above document the intended reconstruction path. Preserve the existing database and raw inputs before re-running any stages that replace derived tables or reports.

## Expected outputs and report reproduction

The following files connect the research report to reproducible code. Paths are relative to the repository root.

| Research output | Generating module | Main artefact |
|---|---|---|
| Data pipeline | `pipeline_figure` | [pipeline.png](reports/figures/pipeline.png) |
| Database schema | `ingest --er`, `schema_figure` | [ER diagram](reports/er_diagram.md), [schema.png](reports/figures/schema.png) |
| Data quality | `clean` | [data_quality.md](reports/data_quality.md) |
| Features and exploratory analysis | `features` | [features.md](reports/features.md), [level overview](reports/figures/navan_level_overview.png) |
| E1: classical model comparison | `train_eval` | [results_e1.md](reports/results_e1.md), [event plot](reports/figures/e1_event.png) |
| E4: deep learning | `deep` | [results_e4.md](reports/results_e4.md), [training curves](reports/figures/e4_training_curves.png) |
| E2: feature ablation | `ablation` | [results_e2.md](reports/results_e2.md), [ablation plot](reports/figures/e2_ablation.png) |
| E3: sensor outages | `dropout` | [results_e3.md](reports/results_e3.md), [outage plot](reports/figures/e3_gap_length.png) |
| Statistical uncertainty | `uncertainty` | [uncertainty.md](reports/uncertainty.md) |
| Error analysis | `error_analysis` | [error_analysis.md](reports/error_analysis.md), [grouped errors](reports/figures/error_groups.png) |
| Validation evidence | `pytest -v` | [test_results.txt](reports/test_results.txt) |

Run the modules using `python -m floodguard.<module>` as shown in the execution table. Experiment reports preserve run timestamps and recorded Git provenance where available. Existing reports retain the experimental code versions at which they were generated; V5 is a dashboard and fallback-code integration update, not a new experimental dataset or a new training benchmark.

## Experimental findings

### E1 and E4 — Forecasting model comparison

The E1 experiment compares persistence, an upstream rule, Ridge Regression, Random Forest and Histogram Gradient Boosting (HGB). E4 adds the Multi-Layer Perceptron (MLP) and Long Short-Term Memory (LSTM) model.

The following results are from the Windows [E4 common-row comparison](reports/results_e4.md): 7,702 shared test timestamps at 3 h and 7,699 at 6 h, including 198 high-water observations per horizon. All errors are expressed in centimetres (cm), converted from metres in the generated report.

| Model | 3 h RMSE | 3 h MAE | 3 h skill | 6 h RMSE | 6 h MAE | 6 h skill |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 1.19 | 0.59 | 0.0% | 2.29 | 1.14 | 0.0% |
| Upstream rule | 0.81 | 0.40 | 31.9% | 1.76 | 0.79 | 23.3% |
| Ridge Regression | 0.52 | 0.26 | 56.3% | 1.01 | 0.57 | 56.0% |
| Random Forest | 0.50 | 0.22 | **58.2%** | 1.05 | 0.46 | 54.3% |
| HGB | 0.52 | 0.23 | 56.1% | **1.00** | 0.47 | **56.5%** |
| MLP | 0.50 | 0.24 | 57.7% | 1.11 | 0.49 | 51.3% |
| LSTM | 0.69 | 0.33 | 41.8% | 1.37 | 0.63 | 40.2% |

Skill is calculated using unrounded errors. RF and MLP have the same displayed 3-hour RMSE after rounding, but RF has the higher reported skill. HGB has the lowest observed 6-hour overall RMSE. These rankings alone do not establish significant differences between the most competitive models.

On high-water observations, HGB achieves a 3-hour RMSE of 0.74 cm and MLP a 6-hour RMSE of 1.91 cm, compared with persistence at 3.24 cm and 6.49 cm respectively. Only three high-water events occur in the test block, limiting conclusions about extreme events.

![Classical model event forecasts](reports/figures/e1_event.png)

### E2 — Feature-set ablation (RQ1)

Four cumulative feature sets are evaluated for Ridge and HGB at both horizons (16 runs). The models are retuned using validation data and compared on identical E1 test rows (7,781 at 3 h and 7,778 at 6 h).

| Feature set | Ridge 3 h skill | Ridge 6 h skill | HGB 3 h skill | HGB 6 h skill |
|---|---:|---:|---:|---:|
| Navan only | 49.2% | 44.3% | 56.5% | 49.6% |
| + Trim | 52.0% | 49.8% | 54.1% | 47.9% |
| + Dunsany rainfall | 56.8% | 56.1% | 54.2% | 50.1% |
| + ERA5 rainfall and soil moisture | 56.2% | 55.6% | 56.1% | 56.3% |

Three of twelve incremental skill gains have individual 95% bootstrap intervals excluding zero: Trim for Ridge at 6 h (+5.5 percentage points), and ERA5 for HGB at 3 h (+1.9 pp) and 6 h (+6.2 pp). The intervals are not adjusted for multiple comparisons. ERA5 rain and soil moisture enter together, so their separate contributions are not identified.

![Feature ablation results](reports/figures/e2_ablation.png)

Source: [E2 report](reports/results_e2.md) and [uncertainty report](reports/uncertainty.md).

### E3 — Sensor resilience (RQ2)

E3 simulates gaps of 1, 3 and 6 hours in Trim measurements or the combined Dunsany/ERA5 rainfall feeds. It uses 500 shared historical test issue times and compares last-value filling, a reduced-feature model and abstention. The 76 runs include four no-gap control cases.

Example: **Ridge, 6-hour horizon, 3-hour Trim outage**.

| Strategy | RMSE (cm) | Forecast availability |
|---|---:|---:|
| No gap (control) | 0.96 | 100% |
| Last value | 1.74 | 100% |
| Reduced model | 1.23 | 100% |
| Abstain | Not applicable | 0% |

Using the rounded reported RMSE values, the last-value error increases by approximately 81%, while the reduced model cuts the degraded error by approximately 29%. Fallback performance varies across models, sources and gap lengths. The 100% availability is a result of these simulated cases, not a guarantee of operational availability.

![Sensor outage experiment](reports/figures/e3_gap_length.png)

Source: [E3 report](reports/results_e3.md).

### Uncertainty and error analysis

- Paired moving-block bootstrap: 2,000 resamples, 168 consecutive usable rows per block, seed 42, individual 95% percentile intervals. All alternative models outperform persistence under these comparisons; no complex model establishes overall superiority over Ridge. LSTM performs worse than Ridge at both horizons.
- Split-conformal-style intervals target 90% coverage using validation residuals. Observed test coverage is 81.1–86.1% overall and 16.2–57.6% during high water. The interval calibration is inadequate for operational use.
- Six-hour Ridge RMSE is 2.06 cm during rising conditions versus 0.54 cm during steady conditions. Its largest six-hour error is an underprediction of 19.05 cm at the 21 July 2025, 05:00 UTC issue time.

See [uncertainty.md](reports/uncertainty.md) and [error_analysis.md](reports/error_analysis.md).

![Error analysis by hydrological condition](reports/figures/error_groups.png)

## Automated tests

```cmd
python -m pytest -v
```

**V5 Windows validation, 15 December 2026:** `116 passed in 40.07s` in the observed terminal run (Python 3.11.9; pytest 9.2.0). A separate saved run may have a different elapsed time; see [`reports/test_results.txt`](reports/test_results.txt). V4 passed 106 tests; V5 adds ten dashboard tests.

| Test module | Scope |
|---|---|
| `test_sources.py`, `test_download.py` | Raw/typed parsing and distinct ERA5 cell checks |
| `test_ingest.py` | Row counts, repeat ingestion, changed files, foreign keys and schema |
| `test_clean.py`, `test_episodes.py` | Quality rules, logged actions, alignment and suspect periods |
| `test_features.py`, `test_leakage.py` | Lags, rainfall windows, training statistics, target alignment and no future-input leakage |
| `test_train_eval.py`, `test_deep.py` | Purging, metrics, deterministic seeds, test isolation, sequence windows and early stopping |
| `test_ablation.py`, `test_dropout.py` | Matched evaluation rows, masking, fallback logic and abstention |
| `test_uncertainty.py`, `test_error_analysis.py` | Conformal rank, block bootstrap, error grouping and peak timing |
| `test_figures.py` | Database and pipeline figure generation |
| `test_dashboard.py` | Read-only access, freshness, KPIs, chart rendering, HGB scenarios, outage comparison and manual input consistency |

The tests include synthetic fixtures and checks of stored results. Passing tests establish the tested software properties, not the absence of all modelling or operational risks.

## Dashboard

Launch V5 after the historical pipeline has populated the database:

```cmd
python -m streamlit run app.py
```

Open <http://localhost:8501> in a browser. The dashboard reads `data/floodguard.db` without modifying it or downloading live data. The sidebar selects a historical test issue time, the forecast horizon and source freshness. Four KPI cards display the observed Navan level, the stored Ridge forecasts at +3 h and +6 h, and the status relative to the research threshold.

| Tab | Function |
|---|---|
| **Event replay** | Interactive Plotly charts of stored predictions and observed levels around a test event or selected date range. Shows nominal prediction intervals and the research threshold. |
| **Forecast at a time** | Compare all available stored model predictions at a selected historical issue time, with the key inputs and realised errors. |
| **What-if scenario** | Compare Ridge and HGB under hypothetical additional recent rainfall or changed Trim levels, against the historical baseline. These are scenarios, not validated counterfactual forecasts. |
| **Sensor outage** | Simulate missing Trim or rainfall measurements for 1, 3 or 6 hours. Compare full-model, last-value, reduced-model and abstention strategies against the historical observed target. |
| **Manual forecast** | Edit selected Navan, Trim and rainfall values from a stored historical feature row. Ridge and HGB estimate 3-hour and 6-hour levels with nominal intervals and out-of-training-range warnings. |

V5 adds a consistent theme in `.streamlit/config.toml`, interactive Plotly visualisations, shared issue-time controls, KPI cards and the E3 fallback demonstration. The new sensor-outage tab was manually exercised on Windows using the 8 March 2025, 12:00 UTC historical issue time.

## Limitations and future work

FloodGuard is restricted to one downstream prediction location and a finite historical study period. The small number of held-out high-water events limits evaluation of extremes. ERA5 retrospective reanalysis may not be available at the original forecast issue time in a live system. Its use must be reassessed against operationally available weather observations or forecast products. Standard split conformal assumptions may not hold for temporally dependent river data; validation is also used for model selection, so the interval estimates lack an independent calibration block.

Possible extensions include evaluation on other Irish catchments, prospective monitoring with timestamped operational inputs, adaptive or regime-aware prediction intervals, and additional simulations of simultaneous or prolonged sensor failures. A lightweight Ridge-based embedded implementation on STM32 could be investigated, with measured inference latency, memory, power and communication reliability. Hardware deployment has not been implemented or validated here.

## Data sources and attribution

Licence labels below are those recorded in the project's manifest and reference documentation. Check the providers' current terms before redistribution.

| Provider | Data | Recorded licence | Source |
|---|---|---|---|
| Office of Public Works (OPW) | Navan Weir 07009 and Trim 07005 | CC BY 4.0 | [Hydro-Data](https://waterlevel.ie/hydro-data/) |
| Met Éireann | Dunsany 1375 hourly observations | CC BY 4.0 | [Historical data](https://www.met.ie/climate/available-data) · [CSV](https://clidata.met.ie/cli/climate_data/webdata/hly1375.csv) |
| Open-Meteo / ECMWF / Copernicus | ERA5 precipitation and soil moisture | CC BY 4.0 (as recorded for API data) | [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) |

Water level data: Office of Public Works, waterlevel.ie. Contains Irish Public Sector Information licensed under a Creative Commons Attribution 4.0 International licence. Rainfall data: Met Éireann, Dunsany station 1375. Met Éireann does not accept liability for loss or damage arising from use of the data. Reanalysis data: Open-Meteo.com Weather API; ERA5 reanalysis from the Copernicus Climate Change Service (C3S). Contains modified Copernicus Climate Change Service information. See [Open-Meteo citation](https://doi.org/10.5281/zenodo.7970649) and the [data manifest](data/manifest.csv) for provenance.

## Disclaimer

**Academic research prototype — not for flood warning or any operational use.** Predictions and scenarios are historical research outputs. The research threshold and nominal prediction intervals must not be interpreted as official flood alerts or guaranteed safety bounds.
