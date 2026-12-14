"""Logic behind the Streamlit dashboard in app.py.

Everything reads the SQLite database through a read-only connection; nothing
is downloaded or written. The what-if scenario refits ridge with its stored E1
settings and rebuilds one row's features with the code used by
floodguard.dropout, from hourly_inputs up to the chosen hour only. The manual
forecast starts from one stored feature row, applies the values the user
entered, and runs ridge and hgb refitted with their stored E1 settings.
"""

import csv
import json
import sqlite3
from pathlib import Path

import pandas as pd

from floodguard.config import PROJECT_ROOT
from floodguard.deep_report import ALL_MODELS
from floodguard.dropout import row_features, source_columns, window
from floodguard.features import input_columns, soil_train_stats
from floodguard.train_eval import LEVEL, block_data, make_estimator, rmse, split_rows

# label: (hourly_inputs columns, manifest source, text the manifest file path must contain)
SOURCES = {
    "Navan Weir, OPW 07009": (["navan_level_m"], "opw_waterlevel_complete", "07009"),
    "Trim, OPW 07005": (["trim_level_m"], "opw_waterlevel_complete", "07005"),
    "Dunsany rain, Met Eireann": (["dunsany_rain_mm"], "met_eireann_hourly", ""),
    "ERA5, Open-Meteo": (None, "open_meteo_era5", ""),
}


def readonly_uri(path):
    """SQLite URI that opens an absolute path read-only: file:///C:/... on Windows, file:///... elsewhere."""
    return path.as_uri() + "?mode=ro"


def connect(path):
    """Read-only connection; any write raises sqlite3.OperationalError."""
    return sqlite3.connect(readonly_uri(Path(path).resolve()), uri=True, check_same_thread=False)


def database(config, root=PROJECT_ROOT):
    return root / config["paths"]["database"]


def era5_columns(config):
    return [c for c in input_columns(config) if any(c.startswith(f"{p}_") for p in config["openmeteo"]["points"])]


def freshness(conn, config, root=PROJECT_ROOT):
    """Last timestamp with a value per source in hourly_inputs, and when its files were retrieved."""
    manifest_path = root / config["paths"]["manifest"]
    manifest = []
    if manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            manifest = list(csv.DictReader(handle))
    rows = []
    for label, (columns, source, part) in SOURCES.items():
        columns = columns or era5_columns(config)
        where = " OR ".join(f"{c} IS NOT NULL" for c in columns)
        last = conn.execute(f"SELECT MAX(timestamp_utc) FROM hourly_inputs WHERE {where}").fetchone()[0]
        retrieved = [row["retrieved_at"] for row in manifest if row["source"] == source and part in row["file_path"]]
        rows.append({"source": label, "last_timestamp_utc": last, "retrieved_at": max(retrieved) if retrieved else None})
    return pd.DataFrame(rows)


def _times(frame, column="timestamp_utc"):
    return pd.DatetimeIndex(pd.to_datetime(frame.pop(column), utc=True), name="timestamp")


def read_table(conn, table, columns="*"):
    frame = pd.read_sql(f"SELECT {columns} FROM {table} ORDER BY timestamp_utc", conn)
    frame.index = _times(frame)
    return frame.astype(float)


def runs(conn):
    """E1 and E4 runs with their stored config."""
    frame = pd.read_sql("SELECT run_id, model, horizon_h, scenario, config_json FROM model_runs "
                        "WHERE scenario IN ('E1', 'E4')", conn)
    frame["config"] = frame.pop("config_json").map(json.loads)
    return frame


def e1_settings(conn):
    run = runs(conn)
    return run[run["scenario"] == "E1"]["config"].iloc[0]


def events(conn):
    return list(pd.to_datetime(e1_settings(conn)["test_events"], utc=True))


def test_range(conn):
    first, last = e1_settings(conn)["blocks"]["test"]
    return pd.Timestamp(first), pd.Timestamp(last)


def threshold(conn):
    return float(e1_settings(conn)["high_water_threshold_m"])


def forecasts(conn, horizon, models, start, end):
    """Stored forecasts whose target time t + horizon falls in [start, end]."""
    selected = runs(conn)
    selected = selected[(selected["horizon_h"] == horizon) & selected["model"].isin(models)]
    if selected.empty:
        return pd.DataFrame(columns=["model", "issue", "target", "y_true", "y_pred", "lower", "upper"])
    shift = pd.Timedelta(hours=horizon)
    frame = pd.read_sql(
        "SELECT run_id, timestamp_utc, y_true, y_pred, lower, upper FROM forecasts "
        f"WHERE run_id IN ({', '.join('?' for _ in selected['run_id'])}) AND timestamp_utc BETWEEN ? AND ?",
        conn, params=[*selected["run_id"], (start - shift).strftime("%Y-%m-%dT%H:%M:%SZ"),
                      (end - shift).strftime("%Y-%m-%dT%H:%M:%SZ")])
    frame["issue"] = pd.to_datetime(frame.pop("timestamp_utc"), utc=True)
    frame["target"] = frame["issue"] + shift
    frame["model"] = frame.pop("run_id").map(dict(zip(selected["run_id"], selected["model"])))
    return frame


def observed(conn, start, end):
    frame = pd.read_sql("SELECT timestamp_utc, navan_level_m FROM hourly_inputs WHERE timestamp_utc BETWEEN ? AND ? "
                        "ORDER BY timestamp_utc", conn,
                        params=[start.strftime("%Y-%m-%dT%H:%M:%SZ"), end.strftime("%Y-%m-%dT%H:%M:%SZ")])
    frame.index = _times(frame)
    return frame["navan_level_m"]


def window_metrics(frame):
    """RMSE and interval coverage per model for the forecasts shown."""
    rows = []
    for model, part in frame.groupby("model", sort=False):
        inside = (part["y_true"] >= part["lower"]) & (part["y_true"] <= part["upper"])
        rows.append({"model": model, "forecasts": len(part), "rmse_m": rmse(part["y_true"], part["y_pred"]),
                     "coverage": float(inside.mean()) if part["lower"].notna().any() else None})
    table = pd.DataFrame(rows)
    if len(table):
        table["order"] = table["model"].map(lambda m: ALL_MODELS.index(m) if m in ALL_MODELS else len(ALL_MODELS))
        table = table.sort_values("order").drop(columns="order").reset_index(drop=True)
    return table


def at_time(conn, t, horizon):
    """Every model's stored forecast issued at t for the horizon, with its interval and error."""
    frame = forecasts(conn, horizon, list(ALL_MODELS), t + pd.Timedelta(hours=horizon),
                      t + pd.Timedelta(hours=horizon))
    frame["error_m"] = frame["y_pred"] - frame["y_true"]
    frame["order"] = frame["model"].map(ALL_MODELS.index)
    return frame.sort_values("order")[["model", "y_pred", "lower", "upper", "y_true", "error_m"]].reset_index(drop=True)


def key_inputs(conn, t):
    stamp = t.strftime("%Y-%m-%dT%H:%M:%SZ")
    row = pd.read_sql("SELECT navan_level_m_lag0h, trim_minus_navan_m, navan_change_1h, navan_change_3h, "
                      "dunsany_rain_6h_mm, dunsany_rain_24h_mm, era5_mean_rain_6h_mm, era5_mean_rain_24h_mm "
                      "FROM hourly_features WHERE timestamp_utc = ?", conn, params=[stamp])
    if row.empty:
        return None
    r = row.iloc[0]
    return pd.DataFrame([
        ("Navan level (m OD)", r["navan_level_m_lag0h"]),
        ("Trim level (m OD)", r["navan_level_m_lag0h"] + r["trim_minus_navan_m"]),
        ("Navan change over the last 1 h (m)", r["navan_change_1h"]),
        ("Navan change over the last 3 h (m)", r["navan_change_3h"]),
        ("Dunsany rain, last 6 h (mm)", r["dunsany_rain_6h_mm"]),
        ("Dunsany rain, last 24 h (mm)", r["dunsany_rain_24h_mm"]),
        ("ERA5 catchment rain, last 6 h (mm)", r["era5_mean_rain_6h_mm"]),
        ("ERA5 catchment rain, last 24 h (mm)", r["era5_mean_rain_24h_mm"]),
    ], columns=["input", "value"])


# ---------------------------------------------------------------------------
# What-if


def fit_model(conn, config, model, horizon, frame):
    """An E1 model refitted on the train block with its stored settings. Returns (estimator, features)."""
    run = runs(conn)
    settings = run[(run["scenario"] == "E1") & (run["model"] == model) & (run["horizon_h"] == horizon)]
    settings = settings["config"].iloc[0]
    kept, _ = split_rows(frame, horizon, config)
    data = block_data(frame, kept, settings["features"], horizon)
    estimator = make_estimator(model, settings["chosen_params"], config)
    return estimator.fit(data["train"]["X"], data["train"]["change"]), settings["features"]


def fit_ridge(conn, config, horizon, frame):
    return fit_model(conn, config, "ridge", horizon, frame)


def scenario(inputs, t, model, config, soil_stats, rain_mm=0.0, trim_m=0.0):
    """Ridge forecast at t after adding rain_mm (spread evenly) to every rain input and trim_m to the Trim level
    over the last whatif_hours hours. Reads hourly_inputs up to t only. None when a feature is missing."""
    estimator, features = model
    hours = config["dashboard"]["whatif_hours"]
    part = window(inputs, t, config)
    recent = part.index > t - pd.Timedelta(hours=hours)
    rain = source_columns(config, "rain")
    part.loc[recent, rain] = part.loc[recent, rain] + rain_mm / hours
    part.loc[recent, "trim_level_m"] = part.loc[recent, "trim_level_m"] + trim_m
    row = row_features(part, t, config, soil_stats)[features]
    if row.isna().any():
        return None
    return float(row[LEVEL] + estimator.predict(row.to_frame().T.astype(float))[0])


def load_frames(conn, config):
    """hourly_features, hourly_inputs and the train soil statistics, read through conn."""
    frame = read_table(conn, "hourly_features")
    inputs = read_table(conn, "hourly_inputs", "timestamp_utc, " + ", ".join(input_columns(config)))
    return frame, inputs, soil_train_stats(inputs, config)


def replay_figure(obs, frame, level, interval_model, horizon):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    ax.plot(obs.index, obs.to_numpy(), color="black", linewidth=2, label="observed Navan level")
    for model, part in frame.groupby("model", sort=False):
        part = part.sort_values("target")
        line, = ax.plot(part["target"], part["y_pred"], linewidth=1, label=model)
        if model == interval_model and part["lower"].notna().any():
            ax.fill_between(part["target"], part["lower"], part["upper"], color=line.get_color(), alpha=0.2,
                            label=f"{model} 90% interval")
    ax.axhline(level, color="tab:red", linestyle="--", linewidth=1, label=f"flood threshold {level:.3f} m OD")
    ax.set_ylabel("Navan level (m OD)")
    ax.set_xlabel("UTC (forecasts at the time they forecast)")
    ax.set_title(f"{horizon} h ahead")
    ax.legend(fontsize=8, ncols=3, loc="upper left")
    ax.grid(alpha=0.3)
    return fig



# ---------------------------------------------------------------------------
# Manual forecast

MANUAL_MODELS = ["ridge", "hgb"]
NAVAN_LAGS = ["navan_level_m_lag0h", "navan_level_m_lag1h", "navan_level_m_lag2h", "navan_level_m_lag3h",
              "navan_level_m_lag6h", "navan_level_m_lag12h", "navan_level_m_lag24h"]
SUMS_H = [3, 6, 12, 24, 48]

# input: (label, features it sets). Rain inputs also move the other sums of the same source, only as far as
# needed to keep 3 h <= 6 h <= 12 h <= 24 h <= 48 h.
INPUTS = {
    "navan_now": ("Navan level now (m OD)", NAVAN_LAGS + ["trim_minus_navan_m"]),
    "navan_change_1h": ("Navan change over the last 1 h (m)", ["navan_change_1h", "navan_level_m_lag1h"]),
    "navan_change_3h": ("Navan change over the last 3 h (m)", ["navan_change_3h", "navan_level_m_lag3h"]),
    "trim_now": ("Trim level now (m OD)", ["trim_minus_navan_m"]),
    "dunsany_rain_6h_mm": ("Dunsany rain, last 6 h (mm)", ["dunsany_rain_6h_mm"]),
    "dunsany_rain_24h_mm": ("Dunsany rain, last 24 h (mm)", ["dunsany_rain_24h_mm"]),
    "era5_mean_rain_6h_mm": ("ERA5 mean rain, last 6 h (mm)", ["era5_mean_rain_6h_mm"]),
    "era5_mean_rain_24h_mm": ("ERA5 mean rain, last 24 h (mm)", ["era5_mean_rain_24h_mm"]),
}


def input_values(row):
    """The eight editable inputs as they stand in a feature row."""
    values = {name: float(row[name]) for name in INPUTS if name in row.index}
    values["navan_now"] = float(row[LEVEL])
    values["trim_now"] = float(row[LEVEL] + row["trim_minus_navan_m"])
    return values


def manual_row(row, values):
    """The feature row with the entered values applied and the features that depend on them recomputed.

    Returns (row, notes); notes say which rain sums were moved to keep the sums non-decreasing.
    """
    row = row.astype(float).copy()
    values = {**input_values(row), **values}
    now = values["navan_now"]
    row[NAVAN_LAGS] = row[NAVAN_LAGS] + (now - row[LEVEL])
    for h in (1, 3):
        row[f"navan_change_{h}h"] = values[f"navan_change_{h}h"]
        row[f"navan_level_m_lag{h}h"] = now - values[f"navan_change_{h}h"]
    row["trim_minus_navan_m"] = values["trim_now"] - now
    notes = []
    for source in ("dunsany", "era5_mean"):
        sums = {h: f"{source}_rain_{h}h_mm" for h in SUMS_H}
        short, long = values[sums[6]], values[sums[24]]
        if long < short:
            notes.append(f"{sums[24]} raised from {long:.2f} to {short:.2f} mm so it is not below the 6 h sum.")
            long = short
        target = {6: short, 24: long, 3: clip(row[sums[3]], None, short), 12: clip(row[sums[12]], short, long),
                  48: clip(row[sums[48]], long, None)}
        for h in (3, 12, 48):
            if target[h] != row[sums[h]]:
                notes.append(f"{sums[h]} moved from {row[sums[h]]:.2f} to {target[h]:.2f} mm to keep the sums "
                             "non-decreasing.")
        for h, value in target.items():
            row[sums[h]] = value
    return row, notes


def clip(value, low, high, tol=1e-9):
    """value moved into [low, high]; left alone when it is outside by less than tol (rounding in the sums)."""
    if low is not None and value < low - tol:
        return low
    if high is not None and value > high + tol:
        return high
    return value


def train_ranges(frame, conn):
    """Lowest and highest value of each input in the train block."""
    first, last = (pd.Timestamp(x) for x in e1_settings(conn)["blocks"]["train"])
    train = frame[(frame.index >= first) & (frame.index <= last)]
    values = pd.DataFrame({name: train[name] for name in INPUTS if name in train.columns})
    values["navan_now"] = train[LEVEL]
    values["trim_now"] = train[LEVEL] + train["trim_minus_navan_m"]
    return {name: (float(values[name].min()), float(values[name].max())) for name in INPUTS}


def out_of_range(values, ranges):
    """Inputs outside the train range: {input: (low, high)}."""
    return {name: ranges[name] for name, value in values.items()
            if name in ranges and not ranges[name][0] <= value <= ranges[name][1]}


def default_start(frame, conn):
    """The last test hour whose feature row is complete."""
    first, last = test_range(conn)
    test = frame[(frame.index >= first) & (frame.index <= last)]
    return test.index[test["gap_flag"] == 0][-1]


def stored_q(conn, model, horizon):
    """The conformal half-width stored with an E1 run (upper - y_pred), or None."""
    run = runs(conn)
    run_id = run[(run["scenario"] == "E1") & (run["model"] == model) & (run["horizon_h"] == horizon)]["run_id"].item()
    q = conn.execute("SELECT AVG(upper - y_pred) FROM forecasts WHERE run_id = ? AND upper IS NOT NULL",
                     (run_id,)).fetchone()[0]
    return None if q is None else float(q)


def manual_forecast(row, fitted, q, level):
    """Forecast, change from now, interval and threshold check per model and horizon.

    fitted and q are keyed by (model, horizon)."""
    out = []
    for (model, horizon), (estimator, features) in fitted.items():
        x = row[features].to_frame().T.astype(float)
        value = float(row[LEVEL] + estimator.predict(x)[0])
        half = q.get((model, horizon))
        out.append({"model": model, "horizon (h)": horizon, "forecast (m OD)": value,
                    "change from now (m)": value - float(row[LEVEL]),
                    "90% interval (m OD)": "not stored" if half is None
                    else f"{value - half:.3f} to {value + half:.3f}",
                    "flood threshold": f"above {level:.3f} m OD" if value > level else f"below {level:.3f} m OD"})
    return pd.DataFrame(out)
