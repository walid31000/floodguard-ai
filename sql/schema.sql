-- floodguard database: raw files as received, with provenance, plus tables
-- for features, model runs and forecasts (filled later).
-- Raw tables store every value as TEXT exactly as read from the file.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    provider TEXT,
    licence TEXT,
    homepage TEXT
);

CREATE TABLE IF NOT EXISTS raw_files (
    file_id INTEGER PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources (source_id),
    path TEXT NOT NULL,
    url TEXT,
    retrieved_at TEXT,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER,
    loaded_at TEXT,
    row_count INTEGER,
    UNIQUE (path, sha256)
);

CREATE TABLE IF NOT EXISTS stations (
    station_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources (source_id),
    name TEXT,
    kind TEXT NOT NULL CHECK (kind IN ('level_gauge', 'met_station', 'era5_cell')),
    latitude REAL,
    longitude REAL,
    -- point asked for in the API request; NULL except for ERA5 cells
    requested_latitude REAL,
    requested_longitude REAL
);

CREATE TABLE IF NOT EXISTS raw_levels (
    file_id INTEGER NOT NULL REFERENCES raw_files (file_id),
    station_id TEXT NOT NULL REFERENCES stations (station_id),
    line_no INTEGER NOT NULL,
    timestamp_text TEXT,
    value_text TEXT,
    quality_code_text TEXT,
    PRIMARY KEY (file_id, line_no)
);

CREATE TABLE IF NOT EXISTS raw_weather (
    file_id INTEGER NOT NULL REFERENCES raw_files (file_id),
    station_id TEXT NOT NULL REFERENCES stations (station_id),
    line_no INTEGER NOT NULL,
    date_text TEXT,
    irain TEXT,
    rain TEXT,
    itemp TEXT,
    temp TEXT,
    iwetb TEXT,
    wetb TEXT,
    dewpt TEXT,
    vappr TEXT,
    rhum TEXT,
    msl TEXT,
    iwdsp TEXT,
    wdsp TEXT,
    iwddir TEXT,
    wddir TEXT,
    PRIMARY KEY (file_id, line_no)
);

CREATE TABLE IF NOT EXISTS raw_reanalysis (
    file_id INTEGER NOT NULL REFERENCES raw_files (file_id),
    station_id TEXT NOT NULL REFERENCES stations (station_id),
    idx INTEGER NOT NULL,
    time_text TEXT,
    precipitation_text TEXT,
    soil_moisture_0_7cm_text TEXT,
    soil_moisture_7_28cm_text TEXT,
    PRIMARY KEY (file_id, idx)
);

CREATE TABLE IF NOT EXISTS dq_log (
    log_id INTEGER PRIMARY KEY,
    stage TEXT NOT NULL,
    source_id TEXT REFERENCES sources (source_id),
    station_id TEXT REFERENCES stations (station_id),
    timestamp_text TEXT,
    rule TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT,
    logged_at TEXT NOT NULL
);

-- Typed copies of the raw tables inside the cleaning window. A NULL value was
-- empty, excluded or flagged in the raw data; dq_log says which.
CREATE TABLE IF NOT EXISTS clean_levels (
    station_id TEXT NOT NULL REFERENCES stations (station_id),
    timestamp_utc TEXT NOT NULL,
    level_m REAL,
    quality_code INTEGER,
    spike_flag INTEGER NOT NULL DEFAULT 0,
    -- 1 where the level jumps and then stays flat; the value is kept
    step_flag INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (station_id, timestamp_utc)
);

CREATE TABLE IF NOT EXISTS clean_weather (
    station_id TEXT NOT NULL REFERENCES stations (station_id),
    timestamp_utc TEXT NOT NULL,
    rain_mm REAL,
    irain INTEGER,
    PRIMARY KEY (station_id, timestamp_utc)
);

CREATE TABLE IF NOT EXISTS clean_reanalysis (
    station_id TEXT NOT NULL REFERENCES stations (station_id),
    timestamp_utc TEXT NOT NULL,
    precip_mm REAL,
    soil_0_7cm REAL,
    soil_7_28cm REAL,
    PRIMARY KEY (station_id, timestamp_utc)
);

-- One row per hour of the study grid; column names follow
-- floodguard.features.input_columns.
CREATE TABLE IF NOT EXISTS hourly_inputs (
    timestamp_utc TEXT PRIMARY KEY,
    navan_level_m REAL,
    trim_level_m REAL,
    dunsany_rain_mm REAL,
    upper_boyne_precip_mm REAL,
    upper_boyne_soil_0_7cm REAL,
    upper_boyne_soil_7_28cm REAL,
    deel_precip_mm REAL,
    deel_soil_0_7cm REAL,
    deel_soil_7_28cm REAL,
    mid_boyne_precip_mm REAL,
    mid_boyne_soil_0_7cm REAL,
    mid_boyne_soil_7_28cm REAL,
    lower_boyne_precip_mm REAL,
    lower_boyne_soil_0_7cm REAL,
    lower_boyne_soil_7_28cm REAL
);

-- Column names and order follow floodguard.features.hourly_features_columns:
-- the features from config.yaml, gap_flag (1 when any feature is NULL) and
-- the targets. Written by python -m floodguard.features.
CREATE TABLE IF NOT EXISTS hourly_features (
    timestamp_utc TEXT PRIMARY KEY,
    navan_level_m_lag0h REAL,
    navan_level_m_lag1h REAL,
    navan_level_m_lag2h REAL,
    navan_level_m_lag3h REAL,
    navan_level_m_lag6h REAL,
    navan_level_m_lag12h REAL,
    navan_level_m_lag24h REAL,
    navan_change_1h REAL,
    navan_change_3h REAL,
    trim_level_m_lag1h REAL,
    trim_level_m_lag3h REAL,
    trim_level_m_lag6h REAL,
    trim_minus_navan_m REAL,
    dunsany_rain_3h_mm REAL,
    dunsany_rain_6h_mm REAL,
    dunsany_rain_12h_mm REAL,
    dunsany_rain_24h_mm REAL,
    dunsany_rain_48h_mm REAL,
    era5_mean_rain_3h_mm REAL,
    era5_mean_rain_6h_mm REAL,
    era5_mean_rain_12h_mm REAL,
    era5_mean_rain_24h_mm REAL,
    era5_mean_rain_48h_mm REAL,
    soil_0_7cm_z REAL,
    soil_7_28cm_z REAL,
    hour_sin REAL,
    hour_cos REAL,
    month_sin REAL,
    month_cos REAL,
    gap_flag INTEGER NOT NULL,
    navan_target_3h REAL,
    navan_target_6h REAL
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    git_commit TEXT,
    model TEXT NOT NULL,
    horizon_h INTEGER NOT NULL,
    feature_set TEXT,
    scenario TEXT,
    config_json TEXT,
    metrics_json TEXT
);

CREATE TABLE IF NOT EXISTS forecasts (
    run_id TEXT NOT NULL REFERENCES model_runs (run_id),
    timestamp_utc TEXT NOT NULL,
    horizon_h INTEGER NOT NULL,
    y_true REAL,
    y_pred REAL,
    lower REAL,
    upper REAL,
    PRIMARY KEY (run_id, timestamp_utc, horizon_h)
);

CREATE INDEX IF NOT EXISTS raw_levels_station_time ON raw_levels (station_id, timestamp_text);
CREATE INDEX IF NOT EXISTS raw_weather_station_time ON raw_weather (station_id, date_text);
CREATE INDEX IF NOT EXISTS raw_reanalysis_station_time ON raw_reanalysis (station_id, time_text);
CREATE INDEX IF NOT EXISTS dq_log_stage_rule ON dq_log (stage, rule);
