"""Logic behind the Streamlit dashboard in app.py.

Everything reads the SQLite database through a read-only connection; nothing
is downloaded or written. The what-if scenario refits ridge and hgb with their
stored E1 settings and rebuilds one row's features with the code used by
floodguard.dropout, from hourly_inputs up to the chosen hour only. The manual
forecast starts from one stored feature row, applies the values the user
entered, and runs ridge and hgb refitted with their stored E1 settings. The
sensor outage removes one source's readings before the chosen hour and applies
the E3 fallbacks with floodguard.dropout's own functions.
"""

import csv
import json
import sqlite3
from pathlib import Path

import pandas as pd

from floodguard.config import PROJECT_ROOT
from floodguard.deep_report import ALL_MODELS
from floodguard.dropout import drop, fill_last, fit_reduced, rebuild, row_features, source_columns, window
from floodguard.features import input_columns, soil_train_stats
from floodguard.train_eval import LEVEL, block_data, make_estimator, rmse, split_rows

# label: (hourly_inputs columns, manifest source, text the manifest file path must contain)
SOURCES = {
    "Navan Weir, OPW 07009": (["navan_level_m"], "opw_waterlevel_complete", "07009"),
    "Trim, OPW 07005": (["trim_level_m"], "opw_waterlevel_complete", "07005"),
    "Dunsany rain, Met Eireann": (["dunsany_rain_mm"], "met_eireann_hourly", ""),
    "ERA5, Open-Meteo": (None, "open_meteo_era5", ""),
}

# the theme in .streamlit/config.toml uses the same colours
PALETTE = {"dark": "#0F2A3A", "accent": "#13766F", "warm": "#B4561C", "background": "#F4F7F6",
           "secondary": "#E4ECEA", "text": "#43545C"}

MODEL_NAMES = {"persistence": "Persistence", "upstream_rule": "Upstream rule", "ridge": "Ridge",
               "rf": "Random forest", "hgb": "Gradient boosting", "mlp": "MLP", "lstm": "LSTM"}
MODEL_COLOURS = {"persistence": "#8A969C", "upstream_rule": "#7B6FA8", "ridge": "#13766F", "rf": "#2F6DB5",
                 "hgb": "#B4561C", "mlp": "#C9A227", "lstm": "#A04A6C"}
OBSERVED = "#0F2A3A"

# column: (label, number format or None)
COLUMNS = {
    "model": ("Model", None), "horizon (h)": ("Horizon (h)", None), "forecasts": ("Forecasts", None),
    "rmse_m": ("RMSE (m)", "%.3f"), "coverage": ("90% interval coverage", "%.2f"),
    "y_pred": ("Forecast (m OD)", "%.3f"), "lower": ("90% lower (m OD)", "%.3f"),
    "upper": ("90% upper (m OD)", "%.3f"), "y_true": ("Observed (m OD)", "%.3f"), "error_m": ("Error (m)", "%.3f"),
    "input": ("Input", None), "value": ("Value", "%.3f"),
    "baseline (m OD)": ("Baseline (m OD)", "%.3f"), "scenario (m OD)": ("Scenario (m OD)", "%.3f"),
    "difference (m)": ("Difference (m)", "%.3f"),
    "fallback": ("Fallback", None), "features": ("Features", None), "forecast (m OD)": ("Forecast (m OD)", "%.3f"),
    "observed (m OD)": ("Observed (m OD)", "%.3f"), "error (m)": ("Error (m)", "%.3f"),
    "change from now (m)": ("Change from now (m)", "%.3f"), "90% interval (m OD)": ("90% interval (m OD)", None),
    "flood threshold": ("Flood threshold", None),
    "source": ("Source", None), "last_timestamp_utc": ("Last reading (UTC)", None),
    "retrieved_at": ("Retrieved (UTC)", None),
}


def named(table):
    """The table with readable model names."""
    out = table.copy()
    if "model" in out.columns:
        out["model"] = out["model"].map(lambda m: MODEL_NAMES.get(m, m))
    return out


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


def kpis(conn, t, horizons, level):
    """Cards for the issue time t as (label, value, delta): the Navan level, the stored ridge forecasts with their
    change from now, and the flood status in words ("Below" with "flood threshold (... m OD)" under it)."""
    reading = observed(conn, t, t)
    now = float(reading.iloc[0]) if len(reading) and pd.notna(reading.iloc[0]) else None
    cards = [("Navan level now (m OD)", "no reading" if now is None else f"{now:.3f}", None)]
    for h in horizons:
        table = at_time(conn, t, h)
        ridge = table[table["model"] == "ridge"]["y_pred"]
        if ridge.empty or pd.isna(ridge.iloc[0]):
            cards.append((f"Ridge forecast at +{h} h (m OD)", "no forecast", None))
        else:
            value = float(ridge.iloc[0])
            cards.append((f"Ridge forecast at +{h} h (m OD)", f"{value:.3f}",
                          None if now is None else f"{value - now:+.3f} m from now"))
    if now is None:
        cards.append(("Flood status now", "no reading", None))
    else:
        cards.append(("Flood status now", "Above" if now > level else "Below", f"flood threshold ({level:.3f} m OD)"))
    return cards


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


def model_settings(conn, model, horizon):
    run = runs(conn)
    return run[(run["scenario"] == "E1") & (run["model"] == model) & (run["horizon_h"] == horizon)]["config"].iloc[0]


def fit_model(conn, config, model, horizon, frame):
    """An E1 model refitted on the train block with its stored settings. Returns (estimator, features)."""
    settings = model_settings(conn, model, horizon)
    kept, _ = split_rows(frame, horizon, config)
    data = block_data(frame, kept, settings["features"], horizon)
    estimator = make_estimator(model, settings["chosen_params"], config)
    return estimator.fit(data["train"]["X"], data["train"]["change"]), settings["features"]


def scenario(inputs, t, model, config, soil_stats, rain_mm=0.0, trim_m=0.0):
    """Forecast at t after adding rain_mm (spread evenly) to every rain input and trim_m to the Trim level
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


def whatif_table(baseline, changed):
    """One row per model and horizon; baseline and changed: {model: {horizon: m OD or None}}."""
    rows = []
    for model, values in baseline.items():
        for h, b in values.items():
            c = changed[model][h]
            rows.append({"model": model, "horizon (h)": h, "baseline (m OD)": b, "scenario (m OD)": c,
                         "difference (m)": None if b is None or c is None else c - b})
    return pd.DataFrame(rows)


def load_frames(conn, config):
    """hourly_features, hourly_inputs and the train soil statistics, read through conn."""
    frame = read_table(conn, "hourly_features")
    inputs = read_table(conn, "hourly_inputs", "timestamp_utc, " + ", ".join(input_columns(config)))
    return frame, inputs, soil_train_stats(inputs, config)


def rgba(colour, alpha):
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {alpha})"


def style(fig, xtitle, ytitle="Navan level (m OD)"):
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                      font={"color": PALETTE["text"]}, margin={"l": 60, "r": 20, "t": 90, "b": 50},
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "title": None},
                      hoverlabel={"namelength": -1})
    fig.update_xaxes(gridcolor=PALETTE["secondary"], linecolor=PALETTE["secondary"], title=xtitle)
    fig.update_yaxes(gridcolor=PALETTE["secondary"], linecolor=PALETTE["secondary"], title=ytitle)
    return fig


def band(fig, x, low, high, colour, name, alpha=0.2, edge=0):
    """A shaded 90% interval: the lower edge, then the upper edge filled down to it. edge is the edge line width."""
    import plotly.graph_objects as go

    line = {"width": edge, "color": colour}
    fig.add_trace(go.Scatter(x=x, y=low, mode="lines", line=line, showlegend=False, hoverinfo="skip",
                             legendgroup=name, name=name))
    fig.add_trace(go.Scatter(x=x, y=high, mode="lines", line=line, fill="tonexty",
                             fillcolor=rgba(colour, alpha), name=name, legendgroup=name, hoverinfo="skip"))


def replay_figure(obs, frame, level, interval_model, horizon):
    import plotly.graph_objects as go

    fig = go.Figure()
    time = "%{x|%Y-%m-%d %H:%M} UTC"
    for model, part in frame.groupby("model", sort=False):
        part = part.sort_values("target")
        if model == interval_model and part["lower"].notna().any():
            band(fig, part["target"], part["lower"], part["upper"], MODEL_COLOURS.get(model, PALETTE["text"]),
                 f"{MODEL_NAMES.get(model, model)} 90% interval")
    fig.add_trace(go.Scatter(x=obs.index, y=obs.to_numpy(), mode="lines", name="Observed Navan level",
                             line={"color": OBSERVED, "width": 2.5},
                             hovertemplate=f"{time}<br>Observed<br>%{{y:.3f}} m OD<extra></extra>"))
    for model, part in frame.groupby("model", sort=False):
        part = part.sort_values("target")
        name = MODEL_NAMES.get(model, model)
        fig.add_trace(go.Scatter(x=part["target"], y=part["y_pred"], mode="lines", name=name,
                                 line={"color": MODEL_COLOURS.get(model, PALETTE["text"]), "width": 1.5},
                                 hovertemplate=f"{time}<br>{name}<br>%{{y:.3f}} m OD<extra></extra>"))
    if len(obs):
        fig.add_trace(go.Scatter(x=[obs.index[0], obs.index[-1]], y=[level, level], mode="lines",
                                 name=f"flood threshold {level:.3f} m OD", hoverinfo="skip",
                                 line={"color": PALETTE["warm"], "dash": "dash", "width": 1}))
    style(fig, f"UTC, forecasts {horizon} h ahead shown at the time they forecast")
    return fig


def level_figure(now, lines, level, xtitle):
    """Level now and at each horizon.

    lines: [(name, {horizon: m OD}, colour, dash, {horizon: half-width} or None)]; a line with a missing value
    is left out, and a half-width for every horizon shades that line's 90% interval. The y axis fits the lines
    and intervals; the flood threshold is a line inside that range and a note outside it."""
    import plotly.graph_objects as go

    fig = go.Figure()
    ticks = sorted({h for _, values, *_ in lines for h in values})
    x, text = [0, *ticks], ["now", *(f"+{h} h" for h in ticks)]
    shown = []
    for name, values, colour, dash, half in lines:
        if now is None or pd.isna(now) or any(values.get(h) is None for h in ticks):
            continue
        y = [now, *(values[h] for h in ticks)]
        if half and all(half.get(h) is not None for h in ticks):
            low, high = [now, *(values[h] - half[h] for h in ticks)], [now, *(values[h] + half[h] for h in ticks)]
            band(fig, x, low, high, colour, f"{name} 90% interval", alpha=0.15, edge=0.75)
            shown += low + high
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=name, customdata=text,
                                 line={"color": colour, "dash": dash, "width": 2},
                                 hovertemplate=f"%{{customdata}}<br>{name}<br>%{{y:.3f}} m OD<extra></extra>"))
        shown += y
    label = f"flood threshold {level:.3f} m OD"
    inside = True
    if shown:
        margin = max(0.1 * (max(shown) - min(shown)), 0.005)
        bottom, top = min(shown) - margin, max(shown) + margin
        fig.update_yaxes(range=[bottom, top])
        inside = bottom <= level <= top
    if inside:
        fig.add_trace(go.Scatter(x=[0, x[-1]], y=[level, level], mode="lines", name=label, hoverinfo="skip",
                                 line={"color": PALETTE["warm"], "dash": "dash", "width": 1}))
    else:
        fig.add_annotation(text=f"{label}, {'above' if level > top else 'below'} this range", xref="paper",
                           yref="paper", x=1, y=0, xanchor="right", yanchor="bottom", showarrow=False,
                           font={"size": 11, "color": PALETTE["warm"]})
    fig.update_xaxes(tickvals=x, ticktext=text, range=[-0.3, x[-1] + 0.3])
    return style(fig, xtitle)


def whatif_figure(now, baseline, changed, q, level):
    """baseline and changed: {model: {horizon: m OD}}; q: {(model, horizon): half-width}, shaded on the scenario."""
    lines = []
    for model in baseline:
        name, colour = MODEL_NAMES.get(model, model), MODEL_COLOURS.get(model, PALETTE["text"])
        lines.append((f"{name} baseline", baseline[model], colour, "dot", None))
        lines.append((f"{name} scenario", changed[model], colour, "solid",
                      {h: q.get((model, h)) for h in changed[model]}))
    return level_figure(now, lines, level, "Time after the issue time")


def manual_figure(now, table, q, level):
    """One line per model from a manual_forecast table; q: {(model, horizon): half-width}."""
    lines = []
    for model, part in table.groupby("model", sort=False):
        values = dict(zip(part["horizon (h)"], part["forecast (m OD)"]))
        lines.append((MODEL_NAMES.get(model, model), values, MODEL_COLOURS.get(model, PALETTE["text"]), "solid",
                      {h: q.get((model, h)) for h in values}))
    return level_figure(now, lines, level, "Time after the entered values")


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


# ---------------------------------------------------------------------------
# Sensor outage


def fit_outage(conn, config, model, horizon, source, frame):
    """The E1 model and the E3 reduced model without the source: (estimator, features, reduced, reduced features)."""
    estimator, features = fit_model(conn, config, model, horizon, frame)
    kept, _ = split_rows(frame, horizon, config)
    _, reduced_features, reduced = fit_reduced(frame, kept, features, source, model, horizon, config)
    return estimator, features, reduced, reduced_features


def outage(inputs, t, source, gap, fitted, config, soil_stats):
    """Forecasts at t when the source has no readings in hours t-gap+1 .. t, per horizon and fallback, as in E3.

    fitted is keyed by horizon (see fit_outage). Forecasts and errors are NaN where none is issued."""
    columns = source_columns(config, source)
    valid = {column: inputs[column].dropna() for column in columns}
    times = pd.DatetimeIndex([t])
    plain = rebuild(inputs, times, config, soil_stats).iloc[0]
    masked = rebuild(inputs, times, config, soil_stats, lambda w, s: drop(w, s, gap, columns)).iloc[0]
    filled = rebuild(inputs, times, config, soil_stats, lambda w, s: fill_last(w, s, gap, columns, valid)).iloc[0]

    def issue(estimator, row, features):
        if estimator is None or row[features].isna().any():
            return float("nan")
        return float(row[LEVEL] + estimator.predict(row[features].to_frame().T.astype(float))[0])

    out = []
    for horizon, (full, features, reduced, reduced_features) in fitted.items():
        actual = float(inputs["navan_level_m"].get(t + pd.Timedelta(hours=horizon), float("nan")))
        cases = [("no gap", "all", issue(full, plain, features)),
                 ("last value", "all", issue(full, filled, features)),
                 ("reduced model", f"without {source}", issue(reduced, masked, reduced_features)),
                 ("abstain", "none", float("nan"))]
        for fallback, used, value in cases:
            out.append({"horizon (h)": horizon, "fallback": fallback, "features": used, "forecast (m OD)": value,
                        "observed (m OD)": actual, "error (m)": value - actual})
    return pd.DataFrame(out)
