\# FloodGuard AI



Short-term river-level forecasting and sensor failure resilience for the River Boyne in Ireland. The project aims to predict water levels at Navan Weir 3 and 6 hours ahead using upstream river-level measurements, rainfall and soil moisture data.



\## Research questions



\- RQ1: Can the integration of upstream river levels, rainfall and soil moisture improve short-term forecasts at Navan Weir compared with a persistence baseline?

\- RQ2: How does forecasting accuracy change during sensor outages of 1, 3 and 6 consecutive hours, and can fallback models reduce the resulting prediction errors?



\## Setup



Requirements:



\- Python 3.11 or newer

\- Git

\- SQLite (included with Python)



Create and activate a virtual environment on Windows:



```cmd

py -3.11 -m venv .venv

.venv\\Scripts\\activate.bat

```



\## Usage



The project is currently under development.



The planned processing pipeline consists of:



1\. Automated data acquisition.

2\. Raw data ingestion into SQLite.

3\. Data cleaning, integration and validation.

4\. Time-series feature engineering.

5\. Forecasting model training and evaluation.

6\. Sensor outage and fallback model experiments.

7\. Forecast visualisation and error analysis.



Execution commands will be documented as each module is implemented and tested.



\## Data sources



| Source | Used for | Link |

|---|---|---|

| OPW Hydro-Data, Navan Weir (07009) | Target river level | https://waterlevel.ie/hydro-data/ |

| OPW Hydro-Data, Trim (07005) | Upstream river level | https://waterlevel.ie/hydro-data/ |

| Met Éireann, Dunsany (1375) | Hourly rainfall | https://www.met.ie/climate/available-data |

| Open-Meteo Historical Weather API (ERA5) | Rainfall and soil moisture | https://open-meteo.com/en/docs/historical-weather-api |



Dataset coverage, record counts, licensing and measurement quality will be verified during data acquisition.







\## Disclaimer



FloodGuard AI is an academic research prototype developed for the MSc Artificial Intelligence programme at the National College of Ireland. It is not an official flood forecasting or emergency warning service.

