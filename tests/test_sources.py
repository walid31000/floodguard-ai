import json

import pandas as pd
import pytest

from floodguard import sources

OPW_TEXT = (
    "#station_name;Navan Weir\n"
    "#station_no;07009\n"
    "#station_latitude;53.64355944\n"
    "#station_longitude;-6.6720575\n"
    "#ts_unitsymbol;m\n"
    "#rows;3\n"
    "#Timestamp;Value;Quality Code\n"
    "2020-01-01T00:00:00.000Z;31.199;31\n"
    "2020-01-01T00:15:00.000Z;;-1\n"
    "2020-01-01T00:30:00.000Z;31.207;31"
)

MET_TEXT = (
    "Station Name: DUNSANY\n"
    "Station Height: 83 M \n"
    "Latitude:53.516  ,Longitude: -6.660\n"
    "\n"
    "date:  -  Date and Time (utc)\n"
    "ind:   -  irainfall   Rainfall indicator\n"
    "\n"
    "date,ind,rain,ind,temp,ind,wetb,dewpt,vappr,rhum,msl,ind,wdsp,ind,wddir\n"
    "09-may-2006 01:00,-1, ,4, ,4, , , , , ,7, ,7, \n"
    "09-may-2006 02:00,0,0.4,4,9.1,4,8.0,6.5,10.2,88,1012,7,5.5,7,240\n"
)

ERA5_PAYLOAD = {
    "latitude": 53.532513,
    "longitude": -7.227539,
    "elevation": 97.0,
    "utc_offset_seconds": 0,
    "timezone": "GMT",
    "hourly": {
        "time": ["2020-01-01T00:00", "2020-01-01T01:00"],
        "precipitation": [0.0, 0.2],
        "soil_moisture_0_to_7cm": [0.31, 0.32],
        "soil_moisture_7_to_28cm": [0.30, None],
    },
}


def test_opw_levels_parses_commented_header_and_missing_value(tmp_path):
    path = tmp_path / "07009_tsvalues.csv"
    path.write_text(OPW_TEXT, encoding="utf-8")

    frame, meta = sources.read_opw_levels(path)

    assert list(frame.columns) == ["level_m", "quality_code"]
    assert len(frame) == 3
    assert str(frame.index.tz) == "UTC"
    assert frame.index[0] == pd.Timestamp("2020-01-01T00:00:00Z")
    assert pd.isna(frame["level_m"].iloc[1])
    assert frame["quality_code"].tolist() == [31, -1, 31]
    assert meta["station_no"] == "07009"
    assert meta["station_latitude"] == pytest.approx(53.64355944)
    assert meta["rows"] == 3


def test_met_hourly_detects_header_and_renames_indicators(tmp_path):
    path = tmp_path / "hly1375.csv"
    path.write_text(MET_TEXT, encoding="utf-8")

    frame, meta = sources.read_met_hourly(path)

    assert {"irain", "itemp", "iwetb", "iwdsp", "iwddir"} <= set(frame.columns)
    assert "rain_mm" in frame.columns and "wdsp_kt" in frame.columns
    assert str(frame.index.tz) == "UTC"
    assert frame.index[0] == pd.Timestamp("2006-05-09T01:00:00Z")
    assert pd.isna(frame["rain_mm"].iloc[0])
    assert frame["rain_mm"].iloc[1] == pytest.approx(0.4)
    assert frame["irain"].tolist() == [-1, 0]
    assert str(frame["irain"].dtype) == "Int64"
    assert meta["station_name"] == "DUNSANY"
    assert meta["latitude"] == pytest.approx(53.516)
    assert meta["longitude"] == pytest.approx(-6.66)


def test_met_hourly_without_data_header_raises(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("Station Name: X\nno header here\n", encoding="utf-8")

    with pytest.raises(ValueError):
        sources.read_met_hourly(path)


def test_era5_reads_hourly_json_and_returned_cell(tmp_path):
    path = tmp_path / "era5_deel.json"
    path.write_text(json.dumps(ERA5_PAYLOAD), encoding="utf-8")

    frame, meta = sources.read_era5(path)

    assert list(frame.columns) == ["precip_mm", "soil_moisture_0_7cm", "soil_moisture_7_28cm"]
    assert str(frame.index.tz) == "UTC"
    assert frame.index[1] == pd.Timestamp("2020-01-01T01:00:00Z")
    assert frame["precip_mm"].tolist() == [0.0, 0.2]
    assert pd.isna(frame["soil_moisture_7_28cm"].iloc[1])
    assert meta["point"] == "deel"
    assert meta["latitude"] == pytest.approx(53.532513)
    assert meta["longitude"] == pytest.approx(-7.227539)


def test_era5_rejects_non_utc_output(tmp_path):
    payload = dict(ERA5_PAYLOAD, utc_offset_seconds=3600)
    path = tmp_path / "era5_upper_boyne.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        sources.read_era5(path)


def test_opw_recent_reads_naive_timestamps_as_utc(tmp_path):
    path = tmp_path / "07009_recent.csv"
    path.write_text("datetime,value\n2026-10-28 21:00,1.016\n2026-10-28 21:15,1.015\n", encoding="utf-8")

    frame = sources.read_opw_recent(path)

    assert list(frame.columns) == ["staff_m"]
    assert str(frame.index.tz) == "UTC"
    assert frame.index[1] == pd.Timestamp("2026-10-28T21:15:00Z")
    assert frame["staff_m"].iloc[1] == pytest.approx(1.015)


def test_opw_raw_mode_keeps_text_and_line_numbers(tmp_path):
    path = tmp_path / "07009_tsvalues.csv"
    path.write_text(OPW_TEXT, encoding="utf-8")

    frame, meta = sources.read_opw_levels(path, raw=True)

    assert list(frame.columns) == ["line_no", "timestamp", "value", "quality_code"]
    assert frame["line_no"].tolist() == [8, 9, 10]
    assert frame.iloc[0].tolist() == [8, "2020-01-01T00:00:00.000Z", "31.199", "31"]
    assert frame["value"].iloc[1] == ""
    assert frame["quality_code"].iloc[1] == "-1"
    assert meta["station_no"] == "07009"


def test_met_raw_mode_keeps_file_names_and_blank_fields(tmp_path):
    path = tmp_path / "hly1375.csv"
    path.write_text(MET_TEXT, encoding="utf-8")

    frame, _ = sources.read_met_hourly(path, raw=True)

    assert list(frame.columns) == [
        "line_no", "date", "irain", "rain", "itemp", "temp", "iwetb", "wetb",
        "dewpt", "vappr", "rhum", "msl", "iwdsp", "wdsp", "iwddir", "wddir",
    ]
    assert frame["line_no"].tolist() == [9, 10]
    assert frame["date"].iloc[0] == "09-may-2006 01:00"
    assert frame["rain"].iloc[0] == " "
    assert frame["rain"].iloc[1] == "0.4"
    assert frame["irain"].tolist() == ["-1", "0"]


def test_era5_raw_mode_keeps_json_number_text(tmp_path):
    path = tmp_path / "era5_deel.json"
    path.write_text(json.dumps(ERA5_PAYLOAD), encoding="utf-8")

    frame, meta = sources.read_era5(path, raw=True)

    assert list(frame.columns) == ["idx", "time", "precipitation", "soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm"]
    assert frame["idx"].tolist() == [0, 1]
    assert frame["time"].iloc[0] == "2020-01-01T00:00"
    assert frame["precipitation"].tolist() == ["0.0", "0.2"]
    assert frame["soil_moisture_7_to_28cm"].iloc[1] is None
    assert meta["latitude"] == pytest.approx(53.532513)
