"""Hourly feature table built from hourly_inputs, plus the availability hourly table.

Run `python -m floodguard.features` to build hourly_features in the database and
write reports/features.md with its figures. The inputs come from hourly_inputs,
written by `python -m floodguard.clean`; this module does not read the raw files.

Every feature at hour t uses inputs at t or earlier. The targets are the Navan
level at t + 3 h and t + 6 h. Values are not filled or interpolated; a feature
whose window holds a missing hour is NULL, and gap_flag = 1 on that row. Soil
moisture is standardised with train block statistics only.
"""

import argparse
import re
import sqlite3
import time

import numpy as np
import pandas as pd

from floodguard.config import PROJECT_ROOT, load_config, study_grid, study_period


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
    # Selecting by hourly_table_columns fails loudly if the two ever drift apart.
    return table[[*hourly_table_columns(config), "gap_flag", *target_columns(config)]]


def input_columns(config):
    """Aligned input series of the hourly table, before lags are added."""
    columns = ["navan_level_m", "trim_level_m", "dunsany_rain_mm"]
    for point in config["openmeteo"]["points"]:
        columns += [f"{point}_precip_mm", f"{point}_soil_0_7cm", f"{point}_soil_7_28cm"]
    return columns


def hourly_table_columns(config):
    """Input columns of the availability hourly table (build_hourly_table), in table order."""
    return input_columns(config) + [f"trim_level_m_lag{lag}h" for lag in config["features"]["trim_lags_h"]]


def target_columns(config):
    return [f"navan_target_{horizon}h" for horizon in config["evaluation"]["horizons_h"]]


def usable_mask(table, horizon):
    """Rows with no gap in the input window and a valid target at this horizon."""
    target = table[f"navan_target_{horizon}h"]
    return (table["gap_flag"] == 0) & target.notna()


# ---------------------------------------------------------------------------
# Feature table


def era5_cells(config, suffix):
    return [f"{point}_{suffix}" for point in config["openmeteo"]["points"]]


def feature_definitions(config):
    """Every feature from config.yaml: name, source, window and meaning, in table order."""
    spec = config["features"]
    rows = []
    for lag in spec["navan_lags_h"]:
        rows.append((f"navan_level_m_lag{lag}h", "navan_level_m", f"t-{lag} h" if lag else "t",
                     f"Navan level {lag} h before t (m OD)" if lag else "Navan level at t (m OD)"))
    for hours in spec["navan_changes_h"]:
        rows.append((f"navan_change_{hours}h", "navan_level_m", f"t-{hours} h to t",
                     f"Navan level at t minus level at t-{hours} h (m)"))
    for lag in spec["trim_lags_h"]:
        rows.append((f"trim_level_m_lag{lag}h", "trim_level_m", f"t-{lag} h", f"Trim level {lag} h before t (m OD)"))
    if spec["trim_minus_navan"]:
        rows.append(("trim_minus_navan_m", "trim_level_m, navan_level_m", "t", "Trim level minus Navan level at t (m)"))
    sources = {
        "dunsany": ("dunsany_rain_mm", "Dunsany rain"),
        "era5_mean": (", ".join(era5_cells(config, "precip_mm")), "mean ERA5 precipitation of the four cells"),
    }
    for source in spec["rain_sources"]:
        columns, text = sources[source]
        for hours in spec["rain_sums_h"]:
            rows.append((f"{source}_rain_{hours}h_mm", columns, f"t-{hours} h to t",
                         f"{text}, sum of the {hours} hourly values ending at t (mm)"))
    for depth in spec["soil_depths"]:
        rows.append((f"soil_{depth}_z", ", ".join(era5_cells(config, f"soil_{depth}")), "t",
                     f"ERA5 soil moisture {depth.replace('_', '-')}: z-score per cell with train block mean "
                     "and std, then the mean of the four cells"))
    calendar = {"hour": "hour of day (UTC)", "month": "month"}
    for part in spec["calendar"]:
        rows.append((f"{part}_sin", "timestamp", "t", f"sine of {calendar[part]} on the unit circle"))
        rows.append((f"{part}_cos", "timestamp", "t", f"cosine of {calendar[part]} on the unit circle"))
    return [dict(zip(("name", "source", "window", "meaning"), row)) for row in rows]


def feature_columns(config):
    """Feature column names of hourly_features, in table order."""
    return [row["name"] for row in feature_definitions(config)]


def hourly_features_columns(config):
    """Every column of hourly_features, in table order."""
    return ["timestamp_utc", *feature_columns(config), "gap_flag", *target_columns(config)]


def train_index(index, config):
    first, last = block_bounds(len(index), config["split_fractions"])["train"]
    return index[first:last]


def soil_train_stats(inputs, config):
    """Train block mean and std (ddof 1) of each ERA5 soil moisture column."""
    train = inputs.loc[train_index(inputs.index, config)]
    stats = {}
    for depth in config["features"]["soil_depths"]:
        for column in era5_cells(config, f"soil_{depth}"):
            stats[column] = {"mean": float(train[column].mean()), "std": float(train[column].std())}
    return stats


def build_features(inputs, config, soil_stats=None):
    """Feature table on the index of inputs (hourly_inputs). Returns (table, soil_stats).

    soil_stats defaults to the train block statistics of inputs; passing them in
    keeps the standardisation fixed when inputs are changed.
    """
    spec = config["features"]
    if soil_stats is None:
        soil_stats = soil_train_stats(inputs, config)
    navan, trim = inputs["navan_level_m"], inputs["trim_level_m"]
    columns = {}
    for lag in spec["navan_lags_h"]:
        columns[f"navan_level_m_lag{lag}h"] = navan.shift(lag)
    for hours in spec["navan_changes_h"]:
        columns[f"navan_change_{hours}h"] = navan - navan.shift(hours)
    for lag in spec["trim_lags_h"]:
        columns[f"trim_level_m_lag{lag}h"] = trim.shift(lag)
    if spec["trim_minus_navan"]:
        columns["trim_minus_navan_m"] = trim - navan
    rain = {
        "dunsany": inputs["dunsany_rain_mm"],
        # skipna=False: a missing cell makes the catchment hour missing
        "era5_mean": inputs[era5_cells(config, "precip_mm")].mean(axis=1, skipna=False),
    }
    for source in spec["rain_sources"]:
        for hours in spec["rain_sums_h"]:
            # min_periods = window: any missing hour in the window gives NaN
            columns[f"{source}_rain_{hours}h_mm"] = rain[source].rolling(hours, min_periods=hours).sum()
    for depth in spec["soil_depths"]:
        cells = era5_cells(config, f"soil_{depth}")
        scores = pd.DataFrame({cell: (inputs[cell] - soil_stats[cell]["mean"]) / soil_stats[cell]["std"]
                               for cell in cells})
        columns[f"soil_{depth}_z"] = scores.mean(axis=1, skipna=False)
    hour = inputs.index.hour.to_numpy()
    month = inputs.index.month.to_numpy() - 1
    cycles = {"hour": (hour, 24), "month": (month, 12)}
    for part in spec["calendar"]:
        value, period = cycles[part]
        columns[f"{part}_sin"] = pd.Series(np.sin(2 * np.pi * value / period), index=inputs.index)
        columns[f"{part}_cos"] = pd.Series(np.cos(2 * np.pi * value / period), index=inputs.index)

    names = feature_columns(config)
    table = pd.DataFrame(columns, index=inputs.index)[names]
    table["gap_flag"] = table.isna().any(axis=1).astype(int)
    for horizon in config["evaluation"]["horizons_h"]:
        table[f"navan_target_{horizon}h"] = navan.shift(-horizon)
    return table, soil_stats


def check_grid(index, config):
    """The table index must be the study grid: hourly, unique, no gaps."""
    grid = study_grid(config, "1h")
    if not index.is_unique or not pd.DatetimeIndex(index).equals(grid):
        raise RuntimeError("hourly_features index is not the hourly study grid")


def hourly_features_ddl(config):
    """CREATE TABLE statement for hourly_features, taken from sql/schema.sql."""
    schema = (PROJECT_ROOT / config["paths"]["schema"]).read_text(encoding="utf-8")
    match = re.search(r"CREATE TABLE IF NOT EXISTS hourly_features \(.*?\n\);", schema, re.S)
    if match is None:
        raise RuntimeError("no hourly_features table in the schema")
    return match.group(0)


def write_features(table, config, root=PROJECT_ROOT):
    """Drop and rebuild hourly_features from table in one transaction."""
    check_grid(table.index, config)
    columns = hourly_features_columns(config)
    rows = table.astype(object).where(table.notna(), None)
    values = zip(table.index.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 *(rows[column].tolist() for column in columns[1:]))
    conn = sqlite3.connect(root / config["paths"]["database"], isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN")
        conn.execute("DROP TABLE IF EXISTS hourly_features")
        conn.execute(hourly_features_ddl(config))
        stored = [row[1] for row in conn.execute("PRAGMA table_info(hourly_features)")]
        if stored != columns:
            raise RuntimeError(f"schema columns of hourly_features differ from the feature list: {stored}")
        conn.executemany(f"INSERT INTO hourly_features ({', '.join(columns)}) "
                         f"VALUES ({', '.join('?' for _ in columns)})", values)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def gap_by_block(table, config):
    rows = []
    for block, (first, last) in block_bounds(len(table), config["split_fractions"]).items():
        part = table["gap_flag"].iloc[first:last]
        rows.append({"block": block, "rows": len(part), "gap_flag": int(part.sum()),
                     "pct": round(100 * part.mean(), 2)})
    return rows


def main():
    argparse.ArgumentParser(description="Build hourly_features from hourly_inputs and write reports/features.md.").parse_args()
    from floodguard import feature_report

    config = load_config()
    started = time.perf_counter()
    inputs = read_hourly_inputs(config)
    table, soil_stats = build_features(inputs, config)
    write_features(table, config)
    report = feature_report.write(inputs, table, soil_stats, config)
    print(f"hourly_features: {len(table)} rows, {len(feature_columns(config))} features")
    print(f"{'block':<12}{'rows':>8}{'gap_flag':>10}{'%':>8}")
    for row in gap_by_block(table, config):
        print(f"{row['block']:<12}{row['rows']:>8}{row['gap_flag']:>10}{row['pct']:>8.2f}")
    print(f"wrote {report.relative_to(PROJECT_ROOT)} and 3 figures, {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
