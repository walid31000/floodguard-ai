# Database schema

Generated from `sql/schema.sql` by `python -m floodguard.ingest --er`. PK primary key, FK foreign key, UK part of a unique constraint.

```mermaid
erDiagram
    sources {
        TEXT source_id PK
        TEXT name
        TEXT provider
        TEXT licence
        TEXT homepage
    }
    raw_files {
        INTEGER file_id PK
        TEXT source_id FK
        TEXT path UK
        TEXT url
        TEXT retrieved_at
        TEXT sha256 UK
        INTEGER size_bytes
        TEXT loaded_at
        INTEGER row_count
    }
    stations {
        TEXT station_id PK
        TEXT source_id FK
        TEXT name
        TEXT kind
        REAL latitude
        REAL longitude
        REAL requested_latitude
        REAL requested_longitude
    }
    raw_levels {
        INTEGER file_id PK, FK
        TEXT station_id FK
        INTEGER line_no PK
        TEXT timestamp_text
        TEXT value_text
        TEXT quality_code_text
    }
    raw_weather {
        INTEGER file_id PK, FK
        TEXT station_id FK
        INTEGER line_no PK
        TEXT date_text
        TEXT irain
        TEXT rain
        TEXT itemp
        TEXT temp
        TEXT iwetb
        TEXT wetb
        TEXT dewpt
        TEXT vappr
        TEXT rhum
        TEXT msl
        TEXT iwdsp
        TEXT wdsp
        TEXT iwddir
        TEXT wddir
    }
    raw_reanalysis {
        INTEGER file_id PK, FK
        TEXT station_id FK
        INTEGER idx PK
        TEXT time_text
        TEXT precipitation_text
        TEXT soil_moisture_0_7cm_text
        TEXT soil_moisture_7_28cm_text
    }
    dq_log {
        INTEGER log_id PK
        TEXT stage
        TEXT source_id FK
        TEXT station_id FK
        TEXT timestamp_text
        TEXT rule
        TEXT action
        TEXT detail
        TEXT logged_at
    }
    clean_levels {
        TEXT station_id PK, FK
        TEXT timestamp_utc PK
        REAL level_m
        INTEGER quality_code
        INTEGER spike_flag
        INTEGER step_flag
    }
    clean_weather {
        TEXT station_id PK, FK
        TEXT timestamp_utc PK
        REAL rain_mm
        INTEGER irain
    }
    clean_reanalysis {
        TEXT station_id PK, FK
        TEXT timestamp_utc PK
        REAL precip_mm
        REAL soil_0_7cm
        REAL soil_7_28cm
    }
    hourly_inputs {
        TEXT timestamp_utc PK
        REAL navan_level_m
        REAL trim_level_m
        REAL dunsany_rain_mm
        REAL upper_boyne_precip_mm
        REAL upper_boyne_soil_0_7cm
        REAL upper_boyne_soil_7_28cm
        REAL deel_precip_mm
        REAL deel_soil_0_7cm
        REAL deel_soil_7_28cm
        REAL mid_boyne_precip_mm
        REAL mid_boyne_soil_0_7cm
        REAL mid_boyne_soil_7_28cm
        REAL lower_boyne_precip_mm
        REAL lower_boyne_soil_0_7cm
        REAL lower_boyne_soil_7_28cm
    }
    hourly_features {
        TEXT timestamp_utc PK
        INTEGER gap_flag
        REAL target_3h
        REAL target_6h
        REAL navan_level_m
        REAL trim_level_m
        REAL dunsany_rain_mm
        REAL upper_boyne_precip_mm
        REAL upper_boyne_soil_0_7cm
        REAL upper_boyne_soil_7_28cm
        REAL deel_precip_mm
        REAL deel_soil_0_7cm
        REAL deel_soil_7_28cm
        REAL mid_boyne_precip_mm
        REAL mid_boyne_soil_0_7cm
        REAL mid_boyne_soil_7_28cm
        REAL lower_boyne_precip_mm
        REAL lower_boyne_soil_0_7cm
        REAL lower_boyne_soil_7_28cm
        REAL trim_level_m_lag1h
        REAL trim_level_m_lag3h
        REAL trim_level_m_lag6h
    }
    model_runs {
        TEXT run_id PK
        TEXT created_at
        TEXT git_commit
        TEXT model
        INTEGER horizon_h
        TEXT feature_set
        TEXT scenario
        TEXT config_json
        TEXT metrics_json
    }
    forecasts {
        TEXT run_id PK, FK
        TEXT timestamp_utc PK
        INTEGER horizon_h PK
        REAL y_true
        REAL y_pred
        REAL lower
        REAL upper
    }
    sources ||--o{ raw_files : "source_id"
    sources ||--o{ stations : "source_id"
    stations ||--o{ raw_levels : "station_id"
    raw_files ||--o{ raw_levels : "file_id"
    stations ||--o{ raw_weather : "station_id"
    raw_files ||--o{ raw_weather : "file_id"
    stations ||--o{ raw_reanalysis : "station_id"
    raw_files ||--o{ raw_reanalysis : "file_id"
    stations ||--o{ dq_log : "station_id"
    sources ||--o{ dq_log : "source_id"
    stations ||--o{ clean_levels : "station_id"
    stations ||--o{ clean_weather : "station_id"
    stations ||--o{ clean_reanalysis : "station_id"
    model_runs ||--o{ forecasts : "run_id"
```
