import copy
import csv
import json
import sqlite3

import pytest

from floodguard.config import PROJECT_ROOT, load_config
from floodguard.features import feature_columns
from floodguard.ingest import er_diagram, run_ingest

OPW_TEXT = (
    "#station_name;Navan Weir\n"
    "#station_no;07009\n"
    "#station_latitude;53.64355944\n"
    "#station_longitude;-6.6720575\n"
    "#rows;3\n"
    "#Timestamp;Value;Quality Code\n"
    "2020-01-01T00:00:00.000Z;31.199;31\n"
    "2020-01-01T00:15:00.000Z;;-1\n"
    "2020-01-01T00:30:00.000Z;31.207;31"
)

MET_TEXT = (
    "Station Name: DUNSANY\n"
    "Latitude:53.516  ,Longitude: -6.660\n"
    "\n"
    "date,ind,rain,ind,temp,ind,wetb,dewpt,vappr,rhum,msl,ind,wdsp,ind,wddir\n"
    "01-jan-2020 00:00,0,0.0,0,5.1,0,4.5,3.6,7.9,90,1010,2,6,2,240\n"
    "01-jan-2020 01:00,0,0.2,0,5.0,0,4.4,3.5,7.9,91,1010,2,7,2,250\n"
)

ERA5_PAYLOAD = {
    "latitude": 53.25,
    "longitude": -7.0,
    "elevation": 80.0,
    "utc_offset_seconds": 0,
    "timezone": "GMT",
    "hourly": {
        "time": ["2020-01-01T00:00", "2020-01-01T01:00"],
        "precipitation": [0.0, 0.3],
        "soil_moisture_0_to_7cm": [0.41, 0.42],
        "soil_moisture_7_to_28cm": [0.40, 0.40],
    },
}

FILES = {
    "data/raw/opw/07009_tsvalues.csv": OPW_TEXT,
    "data/raw/met/hly1375.csv": MET_TEXT,
    "data/raw/openmeteo/era5_upper_boyne.json": json.dumps(ERA5_PAYLOAD),
}


@pytest.fixture
def project(tmp_path):
    for relative, text in FILES.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    with (tmp_path / "data" / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "file_path", "url", "retrieved_at"])
        writer.writeheader()
        for relative in FILES:
            writer.writerow({"source": "test", "file_path": relative, "url": "https://example.org",
                             "retrieved_at": "2026-01-01T00:00:00Z"})
        # files the database does not hold must be ignored
        writer.writerow({"source": "test", "file_path": "data/raw/opw/07009_recent.csv"})
    config = copy.deepcopy(load_config())
    return tmp_path, config


def query(root, config, sql, params=()):
    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def counts(root, config):
    return {table: query(root, config, f"SELECT COUNT(*) FROM {table}")[0][0]
            for table in ("raw_files", "raw_levels", "raw_weather", "raw_reanalysis")}


def test_rows_loaded_equal_data_rows(project):
    root, config = project

    summary = run_ingest(config, root=root)

    assert {row["file"]: row["status"] for row in summary} == {key: "loaded" for key in FILES}
    assert all(row["rows_in_file"] == row["rows_loaded"] for row in summary)
    assert counts(root, config) == {"raw_files": 3, "raw_levels": 3, "raw_weather": 2, "raw_reanalysis": 2}
    assert query(root, config, "SELECT path, row_count FROM raw_files WHERE path LIKE '%07009%'") == [
        ("data/raw/opw/07009_tsvalues.csv", 3)
    ]


def test_second_run_skips_and_adds_no_rows(project):
    root, config = project
    run_ingest(config, root=root)
    first = counts(root, config)

    summary = run_ingest(config, root=root)

    assert {row["status"] for row in summary} == {"skipped"}
    assert counts(root, config) == first


def test_changed_file_replaces_old_rows(project):
    root, config = project
    run_ingest(config, root=root)
    opw_path = root / "data/raw/opw/07009_tsvalues.csv"
    opw_path.write_text(OPW_TEXT + "\n2020-01-01T00:45:00.000Z;31.210;31", encoding="utf-8")

    summary = run_ingest(config, root=root)

    status = {row["file"]: row["status"] for row in summary}
    assert status["data/raw/opw/07009_tsvalues.csv"] == "replaced"
    assert counts(root, config)["raw_levels"] == 4
    assert query(root, config, "SELECT COUNT(*) FROM raw_files WHERE path LIKE '%07009%'")[0][0] == 1
    assert query(root, config, "SELECT COUNT(DISTINCT file_id) FROM raw_levels")[0][0] == 1


def test_empty_opw_value_is_empty_string(project):
    root, config = project
    run_ingest(config, root=root)

    rows = query(root, config, "SELECT line_no, value_text, quality_code_text FROM raw_levels ORDER BY line_no")

    assert rows[1] == (8, "", "-1")
    assert rows[0][1] == "31.199"


def test_foreign_keys_hold(project):
    root, config = project
    run_ingest(config, root=root)

    assert query(root, config, "PRAGMA foreign_key_check") == []
    conn = sqlite3.connect(root / config["paths"]["database"])
    conn.execute("PRAGMA foreign_keys = ON")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO raw_levels (file_id, station_id, line_no) VALUES (999, '07009', 1)")
    conn.close()


def test_hourly_features_schema_equals_feature_list():
    config = load_config()
    schema = (PROJECT_ROOT / config["paths"]["schema"]).read_text(encoding="utf-8")
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema)
    columns = [row[1] for row in conn.execute("PRAGMA table_info(hourly_features)")]
    conn.close()

    assert columns == ["timestamp_utc", *feature_columns(config), "gap_flag", "navan_target_3h", "navan_target_6h"]


def test_er_diagram_lists_every_table_and_relation():
    config = load_config()
    diagram = er_diagram((PROJECT_ROOT / config["paths"]["schema"]).read_text(encoding="utf-8"))

    for table in ("sources", "raw_files", "stations", "raw_levels", "raw_weather", "raw_reanalysis",
                  "dq_log", "hourly_features", "model_runs", "forecasts"):
        assert f"    {table} {{" in diagram
    assert 'raw_files ||--o{ raw_levels : "file_id"' in diagram
    assert 'model_runs ||--o{ forecasts : "run_id"' in diagram
