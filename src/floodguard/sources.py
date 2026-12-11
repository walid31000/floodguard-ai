"""Readers for the raw source files.

Each reader parses one file into a DataFrame indexed by tz-aware UTC timestamps.
No cleaning, filtering, resampling or imputation happens here.

With raw=True the OPW, Met and ERA5 readers instead return every data row as
the text found in the file, with its line number (or array index for ERA5) and
no type conversion. This is what the database loader stores.
"""

import json
import re
from pathlib import Path

import pandas as pd

MET_COLUMN_NAMES = {
    "rain": "rain_mm",
    "temp": "temp_c",
    "wetb": "wetb_c",
    "dewpt": "dewpt_c",
    "vappr": "vappr_hpa",
    "rhum": "rhum_pct",
    "msl": "msl_hpa",
    "wdsp": "wdsp_kt",
    "wddir": "wddir_deg",
}

ERA5_COLUMN_NAMES = {
    "precipitation": "precip_mm",
    "soil_moisture_0_to_7cm": "soil_moisture_0_7cm",
    "soil_moisture_7_to_28cm": "soil_moisture_7_28cm",
}


def read_opw_levels(path, raw=False):
    """Read an OPW tsvalues.csv export: levels in metres OD, plus station metadata.

    The column header line starts with "#", so it is skipped with the other
    comment lines and the column names are given explicitly. With raw=True the
    frame holds line_no, timestamp, value and quality_code as file text.
    """
    if raw:
        return _read_opw_raw(path), _opw_metadata(path)
    frame = pd.read_csv(
        path,
        sep=";",
        comment="#",
        header=None,
        names=["timestamp", "level_m", "quality_code"],
        dtype={"level_m": float, "quality_code": int},
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="ISO8601", utc=True)
    return frame.set_index("timestamp"), _opw_metadata(path)


def _read_opw_raw(path):
    rows = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.rstrip("\r\n")
            if text.startswith("#") or not text.strip():
                continue
            fields = text.split(";")
            if len(fields) != 3:
                raise ValueError(f"{path}:{line_no}: expected 3 fields, found {len(fields)}")
            rows.append((line_no, *fields))
    return pd.DataFrame(rows, columns=["line_no", "timestamp", "value", "quality_code"], dtype=object)


def _opw_metadata(path):
    meta = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            key, separator, value = line[1:].rstrip("\r\n").partition(";")
            if separator and key != "Timestamp":
                meta[key] = value
    meta["station_latitude"] = float(meta["station_latitude"])
    meta["station_longitude"] = float(meta["station_longitude"])
    meta["rows"] = int(meta["rows"])
    return meta


def read_opw_recent(path):
    """Read the OPW 35-day export. Values are staff gauge readings, not OD.

    The file states no timezone; timestamps are read as UTC.
    """
    frame = pd.read_csv(path)
    timestamps = pd.to_datetime(frame["datetime"], format="%Y-%m-%d %H:%M").dt.tz_localize("UTC")
    return pd.DataFrame(
        {"staff_m": frame["value"].to_numpy()},
        index=pd.DatetimeIndex(timestamps.to_numpy(), tz="UTC", name="timestamp"),
    )


def read_met_hourly(path, raw=False):
    """Read a Met Eireann hourly climate CSV: free-text preamble, then a data header.

    The header repeats "ind" for the indicator columns. Each indicator is named
    after the variable that follows it: irain, itemp, iwetb, iwdsp, iwddir.
    With raw=True the frame holds line_no and every column as file text, under
    the file's own names (rain, temp, ...) with the indicators renamed.
    """
    preamble, header, header_line = _met_preamble(path)
    if raw:
        return _read_met_raw(path, header, header_line), _met_metadata(preamble)
    names, indicator_names = _met_column_names(header)

    frame = pd.read_csv(
        path,
        skiprows=header_line + 1,
        header=None,
        names=names,
        skipinitialspace=True,
    )
    frame["date"] = pd.to_datetime(frame["date"], format="%d-%b-%Y %H:%M", utc=True)
    frame = frame.set_index("date")
    frame.index.name = "timestamp"
    for column in indicator_names:
        frame[column] = frame[column].astype("Int64")
    return frame, _met_metadata(preamble)


def _met_preamble(path):
    preamble = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle):
            if line.startswith("date,"):
                return preamble, line.rstrip("\r\n"), number
            preamble.append(line.rstrip("\r\n"))
    raise ValueError(f"no data header line starting with 'date,' in {path}")


def _read_met_raw(path, header, header_line):
    names, _ = _met_column_names(header, rename=False)
    rows = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.rstrip("\r\n")
            # header_line counts from 0, line_no from 1: data starts after the header
            if line_no <= header_line + 1 or not text.strip():
                continue
            fields = text.split(",")
            if len(fields) != len(names):
                raise ValueError(f"{path}:{line_no}: expected {len(names)} fields, found {len(fields)}")
            rows.append((line_no, *fields))
    return pd.DataFrame(rows, columns=["line_no", *names], dtype=object)


def _met_column_names(header, rename=True):
    fields = header.strip().split(",")
    names = []
    indicator_names = []
    for position, field in enumerate(fields):
        if field == "ind":
            name = "i" + fields[position + 1]
            indicator_names.append(name)
        else:
            name = MET_COLUMN_NAMES.get(field, field) if rename else field
        names.append(name)
    return names, indicator_names


def _met_metadata(preamble):
    text = "\n".join(preamble)
    name = re.search(r"Station Name:\s*(.+)", text)
    height = re.search(r"Station Height:\s*([\d.]+)", text)
    position = re.search(r"Latitude:\s*([-\d.]+)\s*,\s*Longitude:\s*([-\d.]+)", text)
    return {
        "station_name": name.group(1).strip() if name else None,
        "station_height_m": float(height.group(1)) if height else None,
        "latitude": float(position.group(1)) if position else None,
        "longitude": float(position.group(2)) if position else None,
    }


def read_era5(path, raw=False):
    """Read one Open-Meteo historical (ERA5) hourly JSON response for one point.

    Returns the frame and the grid cell coordinates the API actually returned.
    With raw=True the frame holds idx, time and the hourly arrays with numbers
    as their JSON text; JSON null stays None.
    """
    text = Path(path).read_text(encoding="utf-8")
    payload = json.loads(text)
    if payload["utc_offset_seconds"] != 0:
        raise ValueError(f"expected UTC output in {path}, got offset {payload['utc_offset_seconds']} s")
    if raw:
        return _read_era5_raw(path, text), _era5_metadata(path, payload)

    hourly = payload["hourly"]
    index = pd.DatetimeIndex(
        pd.to_datetime(hourly["time"], format="%Y-%m-%dT%H:%M", utc=True), name="timestamp"
    )
    frame = pd.DataFrame(
        {column: hourly[source] for source, column in ERA5_COLUMN_NAMES.items()},
        index=index,
    )
    return frame, _era5_metadata(path, payload)


def _read_era5_raw(path, text):
    # parse_float/parse_int keep each number as the text the API sent
    hourly = json.loads(text, parse_float=str, parse_int=str)["hourly"]
    columns = ["time", *ERA5_COLUMN_NAMES]
    lengths = {column: len(hourly[column]) for column in columns}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{path}: hourly arrays differ in length: {lengths}")
    frame = pd.DataFrame({column: hourly[column] for column in columns}, dtype=object)
    frame.insert(0, "idx", range(len(frame)))
    return frame


def _era5_metadata(path, payload):
    return {
        "point": Path(path).stem.removeprefix("era5_"),
        "latitude": payload["latitude"],
        "longitude": payload["longitude"],
        "elevation_m": payload["elevation"],
        "timezone": payload["timezone"],
    }