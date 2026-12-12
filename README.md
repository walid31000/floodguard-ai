# FloodGuard AI

Short-term river-level forecasting and sensor failure resilience for the River Boyne in Ireland. The project aims to predict water levels at Navan Weir 3 and 6 hours ahead using upstream river-level measurements, rainfall and soil moisture data.

## Research questions

- RQ1: Can the integration of upstream river levels, rainfall and soil moisture improve short-term forecasts at Navan Weir compared with a persistence baseline?
- RQ2: How does forecasting accuracy change during sensor outages of 1, 3 and 6 consecutive hours, and can fallback models reduce the resulting prediction errors?

## Setup

Requirements:

- Python 3.11 or newer
- Git
- SQLite (included with Python)

Create and activate a virtual environment on Windows, then install the project:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
pip install -e ".[dev]"
```

## Usage

Run the pipeline steps in this order:

```cmd
python -m floodguard.download
python -m floodguard.ingest
python -m floodguard.ingest --er
python -m floodguard.clean
python -m floodguard.features
python -m floodguard.availability
```

1. `download` fetches the raw files into `data/raw/` and records each one in `data/manifest.csv`.
2. `ingest` loads every raw file into the SQLite database `data/floodguard.db`, as received.
3. `ingest --er` writes the database diagram to `reports/er_diagram.md`.
4. `clean` builds the cleaned tables, the data-quality log and the hourly table, and writes `reports/data_quality.md`.
5. `features` builds the feature table `hourly_features` and writes `reports/features.md`.
6. `availability` writes `reports/data_availability.md`.

Run the tests:

```cmd
pytest
```

Still to come: forecasting model training and evaluation, sensor outage and fallback experiments, and forecast visualisation and error analysis.

## Data sources

| Source | Used for | Link |
|---|---|---|
| OPW Hydro-Data, Navan Weir (07009) | Target river level | https://waterlevel.ie/hydro-data/ |
| OPW Hydro-Data, Trim (07005) | Upstream river level | https://waterlevel.ie/hydro-data/ |
| Met Éireann, Dunsany (1375) | Hourly rainfall | https://www.met.ie/climate/available-data |
| Open-Meteo Historical Weather API (ERA5) | Rainfall and soil moisture | https://open-meteo.com/en/docs/historical-weather-api |

Raw files are stored under `data/raw/` and the database at `data/floodguard.db`; both are git-ignored.

## Disclaimer

FloodGuard AI is an academic research prototype developed for the MSc Artificial Intelligence programme at the National College of Ireland. It is not an official flood forecasting or emergency warning service.
