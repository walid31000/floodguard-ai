"""Hourly feature table: aligned inputs, Trim lags, gap flag and forecast targets.

The inputs come from hourly_inputs in the database, written by
`python -m floodguard.clean`; this module does not read the raw files. Values
are not filled or interpolated. A missing value stays missing and marks every
hour whose input window contains it.
"""

import sqlite3

import pandas as pd

from floodguard.config import PROJECT_ROOT, study_grid, study_period


def dedupe(frame):
    return frame[~frame.index.duplicated(keep="first")]


def hourly_last_valid(series, grid):
    """Last valid value in (t-1h, t] for each hour t of grid. Hours without one stay NaN.

    A reading at exactly t belongs to hour t, and no reading after t is used, so
    the value at t is known at time t. This is the only definition of the hourly
    level rule; the database cleaning uses it too.
    """
    hourly = dedupe(series).dropna().resample("1h", closed="right", label="right").last()
    return hourly.reindex(grid)


def input_gap_flag(raw, lookback):
    """1 for each hour whose window (t-lookback .. t) holds a missing value in any input column."""
    window_missing = raw.isna().astype(int).rolling(lookback + 1, min_periods=1).max()
    return window_missing.max(axis=1).astype(int)


def block_bounds(n, split_fractions):
    """Positional (first, end) bounds of the train, validation and test blocks."""
    cut_train = round(n * split_fractions[0])
    cut_validation = cut_train + round(n * split_fractions[1])
    return {
        "train": (0, cut_train),
        "validation": (cut_train, cut_validation),
        "test": (cut_validation, n),
    }


def read_hourly_inputs(config, root=PROJECT_ROOT):
    """hourly_inputs from the database, indexed by UTC timestamp."""
    columns = input_columns(config)
    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        frame = pd.read_sql(f"SELECT timestamp_utc, {', '.join(columns)} FROM hourly_inputs ORDER BY timestamp_utc", conn)
    finally:
        conn.close()
    if frame.empty:
        raise RuntimeError("hourly_inputs is empty; run python -m floodguard.clean first")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("timestamp_utc"), utc=True), name="timestamp")
    return frame.astype(float)


def build_hourly_table(config, root=PROJECT_ROOT):
    """Hourly table on the study grid with inputs, Trim lags, gap_flag and Navan targets.

    hourly_inputs starts at the first grid hour, so the hours before it that the
    lags and the gap flag look back to count as missing.
    """
    features = config["features"]
    horizons = config["evaluation"]["horizons_h"]
    lookback = features["input_lookback_h"]

    start, end = study_period(config)
    grid = study_grid(config, "1h")
    extended = pd.date_range(start - pd.Timedelta(hours=lookback), end, freq="1h", inclusive="left")

    inputs = read_hourly_inputs(config, root)
    if not inputs.index.equals(grid):
        raise RuntimeError("hourly_inputs does not cover the study grid; run python -m floodguard.clean")
    raw = inputs.reindex(extended)
    table = pd.DataFrame(index=grid)
    for column in raw.columns:
        table[column] = raw[column].reindex(grid)
    for lag in features["trim_lags_h"]:
        table[f"trim_level_m_lag{lag}h"] = raw["trim_level_m"].shift(lag).reindex(grid)

    table["gap_flag"] = input_gap_flag(raw, lookback).reindex(grid)

    for horizon in horizons:
        table[f"navan_target_{horizon}h"] = raw["navan_level_m"].shift(-horizon).reindex(grid)

    table.index.name = "timestamp"
    # Selecting by feature_columns fails loudly if the two ever drift apart.
    return table[[*feature_columns(config), "gap_flag", *target_columns(config)]]


def input_columns(config):
    """Aligned input series of the hourly table, before lags are added."""
    columns = ["navan_level_m", "trim_level_m", "dunsany_rain_mm"]
    for point in config["openmeteo"]["points"]:
        columns += [f"{point}_precip_mm", f"{point}_soil_0_7cm", f"{point}_soil_7_28cm"]
    return columns


def feature_columns(config):
    """Input feature column names of the hourly table, in table order."""
    return input_columns(config) + [f"trim_level_m_lag{lag}h" for lag in config["features"]["trim_lags_h"]]


def target_columns(config):
    return [f"navan_target_{horizon}h" for horizon in config["evaluation"]["horizons_h"]]


def usable_mask(table, horizon):
    """Rows with no gap in the input window and a valid target at this horizon."""
    target = table[f"navan_target_{horizon}h"]
    return (table["gap_flag"] == 0) & target.notna()
