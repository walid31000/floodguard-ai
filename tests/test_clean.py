import copy
import csv
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from floodguard import clean
from floodguard.config import PROJECT_ROOT, load_config
from floodguard.features import build_hourly_table, hourly_last_valid, input_columns, read_hourly_inputs
from floodguard.ingest import run_ingest

WINDOW = (pd.Timestamp("2019-12-31T23:00:00Z"), pd.Timestamp("2020-01-01T23:59:59Z"))


def small_config():
    config = copy.deepcopy(load_config())
    config["study_period"] = {"start": "2020-01-01", "end": "2020-01-01"}
    config["clean"]["start"] = "2019-12-31T23:00:00Z"
    config["clean"]["end"] = "2020-01-01T23:59:59Z"
    config["clean"]["suspect_periods"] = []
    return config


def opw_raw(rows):
    return pd.DataFrame(
        [(8 + i, t, v, q) for i, (t, v, q) in enumerate(rows)],
        columns=["position", "time_text", "value_text", "quality_code_text"],
    )


def file_log(kind="levels"):
    return clean.FileLog("opw", "07009", "data/raw/opw/07009_tsvalues.csv", kind, "2026-01-01T00:00:00Z")


def test_empty_opw_value_becomes_null_and_is_logged():
    raw = opw_raw([("2020-01-01T00:00:00.000Z", "31.199", "31"),
                   ("2020-01-01T00:15:00.000Z", "", "-1"),
                   ("2020-01-01T00:30:00.000Z", "31.207", "31")])
    log = file_log()

    frame, _, _ = clean.clean_levels(raw, WINDOW, small_config(), log)

    assert frame["level_m"].isna().tolist() == [False, True, False]
    assert frame["quality_code"].tolist() == [31, -1, 31]
    assert log.counts["empty_value"] == 1
    stage, source, station, timestamp, rule, action, detail, _ = log.rows[0]
    assert (stage, source, station, timestamp, rule, action) == (
        "clean", "opw", "07009", "2020-01-01T00:15:00.000Z", "empty_value", "set_null")
    assert detail.endswith(":9 value_text")


def test_duplicate_timestamp_is_caught_and_later_row_dropped():
    raw = opw_raw([("2020-01-01T00:00:00.000Z", "31.199", "31"),
                   ("2020-01-01T00:15:00.000Z", "31.200", "31"),
                   ("2020-01-01T00:15:00.000Z", "31.900", "31"),
                   ("2020-01-01T00:30:00.000Z", "31.201", "31")])
    log = file_log()

    frame, times, _ = clean.clean_levels(raw, WINDOW, small_config(), log)

    assert log.counts["duplicate_timestamp"] == 1
    assert len(times) == 4 and len(frame) == 3
    assert frame["level_m"].tolist() == [31.199, 31.2, 31.201]
    assert log.counts["irregular_step"] == 0


def test_irregular_step_and_out_of_window_are_logged():
    raw = opw_raw([("2019-12-01T00:00:00.000Z", "30.0", "31"),
                   ("2020-01-01T00:00:00.000Z", "31.0", "31"),
                   ("2020-01-01T01:00:00.000Z", "31.0", "31"),
                   ("not a time", "31.0", "31")])
    log = file_log()

    frame, _, _ = clean.clean_levels(raw, WINDOW, small_config(), log)

    assert len(frame) == 2
    assert log.counts["out_of_window"] == 1
    assert log.counts["unparseable_timestamp"] == 1
    assert log.counts["irregular_step"] == 1
    assert sum(row[4] == "out_of_window" for row in log.rows) == 1


def test_spike_above_threshold_is_flagged():
    config = small_config()
    config["opw"]["max_step_m"] = 0.5
    raw = opw_raw([("2020-01-01T00:00:00.000Z", "31.000", "31"),
                   ("2020-01-01T00:15:00.000Z", "31.010", "31"),
                   ("2020-01-01T00:30:00.000Z", "31.700", "31"),
                   ("2020-01-01T00:45:00.000Z", "31.710", "31")])
    log = file_log()

    frame, _, changes = clean.clean_levels(raw, WINDOW, config, log)

    assert frame["spike_flag"].tolist() == [0, 0, 1, 0]
    assert pd.isna(frame["level_m"].iloc[2])
    assert frame["level_read"].iloc[2] == pytest.approx(31.7)
    assert changes.iloc[2] == pytest.approx(0.69)
    assert log.counts["spike"] == 1
    assert [row[4] for row in log.rows] == ["spike"]


def test_suspect_period_sets_null_and_logs_reason():
    config = small_config()
    config["clean"]["suspect_periods"] = [{
        "station": "07009", "start": "2020-01-01T00:15:00Z", "end": "2020-01-01T00:45:00Z",
        "end_rule": "next_gap", "reason": "rises with no rain"}]
    raw = opw_raw([("2020-01-01T00:00:00.000Z", "31.000", "31"),
                   ("2020-01-01T00:15:00.000Z", "31.300", "31"),
                   ("2020-01-01T00:30:00.000Z", "31.600", "31"),
                   ("2020-01-01T00:45:00.000Z", "", "-1"),
                   ("2020-01-01T01:00:00.000Z", "31.010", "31")])
    log = file_log()

    frame, _, _ = clean.clean_levels(raw, WINDOW, config, log)

    assert frame["level_m"].isna().tolist() == [False, True, True, True, False]
    assert log.counts["suspect_period"] == 2
    assert {row[6] for row in log.rows if row[4] == "suspect_period"} == {"rises with no rain"}
    assert log.periods[0]["computed_end"] == pd.Timestamp("2020-01-01T00:45:00Z")


def test_suspect_period_end_must_match_its_rule():
    config = small_config()
    config["clean"]["suspect_periods"] = [{
        "station": "07009", "start": "2020-01-01T00:15:00Z", "end": "2020-01-01T01:00:00Z",
        "end_rule": "next_gap", "reason": "x"}]
    raw = opw_raw([("2020-01-01T00:00:00.000Z", "31.0", "31"),
                   ("2020-01-01T00:15:00.000Z", "31.3", "31"),
                   ("2020-01-01T00:30:00.000Z", "", "-1"),
                   ("2020-01-01T00:45:00.000Z", "31.0", "31")])

    with pytest.raises(ValueError):
        clean.clean_levels(raw, WINDOW, config, file_log())


def test_period_end_return_rule_waits_until_the_level_comes_back():
    times = pd.date_range("2020-01-01T00:00Z", periods=7, freq="15min")
    frame = pd.DataFrame({"timestamp": times, "level_m": [30.80, 30.82, 31.50, 32.00, 31.00, 30.84, 30.80]})

    end = clean.period_end(frame, times[0], {"return_within_m": 0.05})

    assert end == times[5]


def test_level_step_flags_jump_then_flat_and_keeps_value():
    config = small_config()
    raw = opw_raw([(f"2020-01-01T0{h}:{m:02d}:00.000Z", value, "31") for (h, m), value in zip(
        [(0, 0), (0, 15), (0, 30), (0, 45), (1, 0), (1, 15), (1, 30)],
        ["30.000", "30.000", "30.100", "30.101", "30.100", "30.101", "30.100"])])
    log = file_log()

    frame, _, _ = clean.clean_levels(raw, WINDOW, config, log)

    assert frame["step_flag"].tolist() == [0, 0, 1, 0, 0, 0, 0]
    assert frame["level_m"].iloc[2] == pytest.approx(30.1)
    assert log.counts["level_step"] == 1


def test_level_steps_need_four_flat_changes_present():
    rising = pd.Series([np.nan, 0.1, 0.1, 0.1, 0.1, 0.1])
    with_gap = pd.Series([np.nan, 0.1, 0.0, np.nan, 0.0, 0.0])
    falling = pd.Series([np.nan, -0.1, 0.0, 0.001, -0.001, 0.0])

    assert not clean.level_steps(rising, 0.05, 0.002, 4).any()
    assert not clean.level_steps(with_gap, 0.05, 0.002, 4).any()
    assert clean.level_steps(falling, 0.05, 0.002, 4).tolist() == [False, True, False, False, False, False]


def test_excluded_quality_code_sets_null():
    config = small_config()
    config["opw"]["exclude_quality_codes"] = [101]
    raw = opw_raw([("2020-01-01T00:00:00.000Z", "31.000", "101"),
                   ("2020-01-01T00:15:00.000Z", "31.010", "31")])
    log = file_log()

    frame, _, _ = clean.clean_levels(raw, WINDOW, config, log)

    assert frame["level_m"].isna().tolist() == [True, False]
    assert log.counts["excluded_quality_code"] == 1


def test_hourly_level_is_last_valid_reading_in_hour_ending_at_t():
    times = pd.to_datetime(["2019-12-31T23:15Z", "2019-12-31T23:45Z", "2020-01-01T00:00Z",
                            "2020-01-01T00:15Z", "2020-01-01T00:45Z", "2020-01-01T01:00Z"], utc=True)
    values = [1.0, 2.0, 3.0, 4.0, 5.0, np.nan]
    grid = pd.date_range("2020-01-01T00:00Z", periods=3, freq="1h")

    hourly = hourly_last_valid(pd.Series(values, index=times), grid)

    # 00:00 takes the reading at exactly 00:00; 01:00 skips the missing reading at 01:00
    assert hourly.tolist()[:2] == [3.0, 5.0]
    assert pd.isna(hourly.iloc[2])


def test_rain_is_taken_as_labelled_not_averaged():
    config = small_config()
    grid = pd.date_range("2020-01-01T00:00Z", periods=24, freq="1h")
    rain = np.zeros(24)
    rain[[3, 4]] = [1.0, 3.0]
    levels = {s["station_no"]: pd.DataFrame({"timestamp": grid, "level_m": 30.0})
              for s in config["opw"]["stations"].values()}
    weather = {config["met"]["station_id"]: pd.DataFrame({"timestamp": grid, "rain_mm": rain})}
    reanalysis = {point: pd.DataFrame({"timestamp": grid, "precip_mm": rain * 2, "soil_0_7cm": 0.3,
                                       "soil_7_28cm": 0.3}) for point in config["openmeteo"]["points"]}

    table, joins = clean.align(config, levels, weather, reanalysis)

    assert len(table) == 24
    assert table["dunsany_rain_mm"].tolist()[2:6] == [0.0, 1.0, 3.0, 0.0]
    assert table["upper_boyne_precip_mm"].tolist()[2:6] == [0.0, 2.0, 6.0, 0.0]
    assert all(join["before"] == join["after"] == 24 for join in joins)
    assert list(table.columns) == ["timestamp", *input_columns(config)]


def test_join_that_changes_row_count_is_an_error():
    grid = pd.DataFrame({"timestamp": pd.date_range("2020-01-01T00:00Z", periods=3, freq="1h")})
    repeated = pd.Series([1.0, 2.0], index=pd.DatetimeIndex([grid["timestamp"][0]] * 2))

    with pytest.raises(Exception):
        clean.left_join(grid, repeated, "rain", [])


def test_hourly_inputs_columns_match_input_columns():
    config = load_config()
    conn = sqlite3.connect(":memory:")
    conn.executescript((PROJECT_ROOT / config["paths"]["schema"]).read_text(encoding="utf-8"))
    columns = [row[1] for row in conn.execute("PRAGMA table_info(hourly_inputs)")]
    conn.close()

    assert columns == ["timestamp_utc", *input_columns(config)]


# --- end to end on a small project -----------------------------------------

MET_HEADER = (
    "Station Name: DUNSANY\n"
    "date:  -  Date and Time (utc)\n"
    "rain:  -  Precipitation Amount (mm)   \n"
    "\n"
    "Code  irainfall                    ittt              iwb                    itabspeed / itabdir\n"
    "----  -------------------------    --------------    ---------------------  -------------------------\n"
    "0     satisfactory                 positive          positive               \n"
    "8     not available                                  est. frozen positive   \n"
    "\n"
    "date,ind,rain,ind,temp,ind,wetb,dewpt,vappr,rhum,msl,ind,wdsp,ind,wddir\n"
)


@pytest.fixture
def project(tmp_path):
    config = small_config()
    times = pd.date_range("2019-12-31T22:00Z", "2020-01-02T00:00Z", freq="15min")
    files = {}
    for station in config["opw"]["stations"].values():
        lines = [f"#station_no;{station['station_no']}", "#station_latitude;53.6", "#station_longitude;-6.6",
                 f"#rows;{len(times)}", "#Timestamp;Value;Quality Code"]
        for i, t in enumerate(times):
            value = "" if i == 10 else f"{31 + 0.001 * i:.3f}"
            lines.append(f"{t:%Y-%m-%dT%H:%M:%S}.000Z;{value};{-1 if i == 10 else 31}")
        files[f"data/raw/opw/{station['station_no']}_tsvalues.csv"] = "\n".join(lines)
    hours = pd.date_range("2019-12-31T22:00Z", "2020-01-02T00:00Z", freq="1h")
    met = [f"{t:%d-%b-%Y %H:%M}".lower() + f",0,{0.1 * (i % 3):.1f},0,5.0,0,4.5,3.6,7.9,90,1010,2,6,2,240"
           for i, t in enumerate(hours)]
    met[5] = f"{hours[5]:%d-%b-%Y %H:%M}".lower() + ",-1, ,0,5.0,0,4.5,3.6,7.9,90,1010,2,6,2,240"
    files["data/raw/met/hly1375.csv"] = MET_HEADER + "\n".join(met) + "\n"
    grid = pd.date_range("2020-01-01T00:00Z", periods=24, freq="1h")
    for point in config["openmeteo"]["points"]:
        payload = {"latitude": 53.5, "longitude": -7.0, "elevation": 80.0, "utc_offset_seconds": 0,
                   "timezone": "GMT", "hourly": {"time": [f"{t:%Y-%m-%dT%H:%M}" for t in grid],
                                                 "precipitation": [0.1] * 24, "soil_moisture_0_to_7cm": [0.4] * 24,
                                                 "soil_moisture_7_to_28cm": [0.4] * 24}}
        files[f"data/raw/openmeteo/era5_{point}.json"] = json.dumps(payload)
    for relative, text in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    with (tmp_path / "data" / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "file_path", "url", "retrieved_at"])
        writer.writeheader()
        for relative in files:
            writer.writerow({"source": "test", "file_path": relative})
    (tmp_path / "reports").mkdir()
    run_ingest(config, root=tmp_path)
    return tmp_path, config


def table_counts(root, config):
    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        counts = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for table in ("clean_levels", "clean_weather", "clean_reanalysis", "hourly_inputs")}
        counts["dq_log"] = conn.execute(
            "SELECT stage, rule, COUNT(*) FROM dq_log GROUP BY stage, rule ORDER BY stage, rule").fetchall()
        counts["raw_levels"] = conn.execute("SELECT COUNT(*) FROM raw_levels").fetchone()[0]
        return counts
    finally:
        conn.close()


def test_run_clean_twice_gives_the_same_tables(project):
    root, config = project

    clean.run_clean(config, root=root)
    first = table_counts(root, config)
    result = clean.run_clean(config, root=root)
    second = table_counts(root, config)

    assert first == second
    assert second["hourly_inputs"] == 24
    # window 2019-12-31 23:00 .. 2020-01-01 23:59:59 holds 100 readings per gauge
    assert second["clean_levels"] == 2 * 100
    assert second["raw_levels"] == 2 * 105
    rules = {(stage, rule): count for stage, rule, count in second["dq_log"]}
    assert rules[("clean", "empty_value")] == 2 + 1
    assert rules[("clean", "out_of_window")] == 2 + 1
    assert rules[("align", "join_row_count")] == 7
    assert all(join["before"] == join["after"] == 24 for join in result["joins"])


def test_report_is_written(project):
    root, config = project
    result = clean.run_clean(config, root=root)

    report = clean.write_report(result, config, root=root).read_text(encoding="utf-8")

    assert "## Decisions" in report
    assert "## Level spikes" in report
    assert "| 8 | not available |" in report
    assert "| -1 | 1 | 1 | not listed in the preamble |" in report


# --- the real database ------------------------------------------------------

REAL_DB = PROJECT_ROOT / load_config()["paths"]["database"]


def real_hourly_inputs_rows():
    if not REAL_DB.exists():
        return 0
    conn = sqlite3.connect(REAL_DB)
    try:
        return conn.execute("SELECT COUNT(*) FROM hourly_inputs").fetchone()[0]
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()


@pytest.mark.skipif(real_hourly_inputs_rows() == 0, reason="no cleaned database; run python -m floodguard.clean")
def test_feature_table_inputs_equal_hourly_inputs():
    config = load_config()

    table = build_hourly_table(config)
    inputs = read_hourly_inputs(config)

    pd.testing.assert_frame_equal(table[input_columns(config)], inputs, check_names=False, check_freq=False)


def test_feature_table_reads_hourly_inputs_of_the_small_project(project):
    root, config = project
    clean.run_clean(config, root=root)

    table = build_hourly_table(config, root=root)
    inputs = read_hourly_inputs(config, root=root)

    pd.testing.assert_frame_equal(table[input_columns(config)], inputs, check_names=False, check_freq=False)
    assert table["trim_level_m_lag1h"].iloc[1] == table["trim_level_m"].iloc[0]
    # the hours before hourly_inputs starts count as missing for the gap flag
    assert table["gap_flag"].iloc[:6].tolist() == [1] * 6
