"""FloodGuard dashboard: streamlit run app.py. Reads data/floodguard.db read-only."""

import pandas as pd
import streamlit as st

from floodguard import dashboard as d
from floodguard.config import load_config
from floodguard.deep_report import ALL_MODELS

config = load_config()
settings = config["dashboard"]
st.set_page_config(page_title="FloodGuard", layout="wide")


@st.cache_resource
def connection():
    return d.connect(d.database(config))


@st.cache_resource
def frames():
    return d.load_frames(connection(), config)


@st.cache_resource
def whatif_model(model, horizon):
    return d.fit_model(connection(), config, model, horizon, frames()[0])


@st.cache_resource
def outage_models(model, source):
    return {h: d.fit_outage(connection(), config, model, h, source, frames()[0])
            for h in config["evaluation"]["horizons_h"]}


@st.cache_resource
def intervals():
    return {(m, h): d.stored_q(connection(), m, h) for m in d.MANUAL_MODELS for h in config["evaluation"]["horizons_h"]}


@st.cache_resource
def manual_models():
    fitted = {(m, h): d.fit_model(connection(), config, m, h, frames()[0])
              for m in d.MANUAL_MODELS for h in config["evaluation"]["horizons_h"]}
    return fitted, intervals(), d.train_ranges(frames()[0], connection())


def name(model):
    return d.MODEL_NAMES.get(model, model)


def show(table):
    """st.dataframe with readable model names, labels with units and levels to 3 decimals."""
    columns = {}
    for column in table.columns:
        label, number = d.COLUMNS.get(column, (column, None))
        columns[column] = st.column_config.NumberColumn(label, format=number) if number else label
    st.dataframe(d.named(table), hide_index=True, column_config=columns)


conn = connection()
horizons = config["evaluation"]["horizons_h"]
level = d.threshold(conn)
first, last = d.test_range(conn)
peaks = d.events(conn)

with st.sidebar:
    st.header("Issue time")
    day = st.date_input("Date (test block)", first.date() + pd.Timedelta(days=30), min_value=first.date(),
                        max_value=last.date(), key="side_day")
    hour = st.selectbox("Hour (UTC)", list(range(24)), index=12, key="side_hour")
    horizon_at = st.radio("Horizon (h)", horizons, horizontal=True, key="side_horizon")
    st.caption("Forecast at a time, What-if scenario and Sensor outage use this time; Manual forecast starts "
               "from it. The horizon applies to Forecast at a time. Event replay has its own controls.")
    with st.expander("Data freshness"):
        show(d.freshness(conn, config))
t = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=hour)

st.title("FloodGuard: Navan Weir level, 3 h and 6 h ahead")
st.caption(settings["banner"])
for column, (label, value, delta) in zip(st.columns(4), d.kpis(conn, t, horizons, level)):
    column.metric(label, value, delta, delta_color="off", border=True,
                  delta_arrow="off" if label.startswith("Flood") else "auto")
st.caption(f"Cards: {t:%Y-%m-%d %H:%M} UTC from the sidebar, stored Ridge forecasts.")

replay, at_hour, whatif, outage, manual = st.tabs(["Event replay", "Forecast at a time", "What-if scenario",
                                                   "Sensor outage", "Manual forecast"])

with replay:
    with st.container(border=True):
        st.subheader("Window and models")
        left, right = st.columns(2)
        labels = [f"Test event, peak {p:%Y-%m-%d %H:%M} UTC" for p in peaks]
        choice = left.selectbox("Window", labels + ["Date range"], key="replay_window")
        if choice == "Date range":
            span = left.date_input("Dates (test block)", (first.date(), first.date() + pd.Timedelta(days=7)),
                                   min_value=first.date(), max_value=last.date(), key="replay_dates")
            start, end = None, None
            if len(span) == 2:
                start = pd.Timestamp(span[0], tz="UTC")
                end = pd.Timestamp(span[1], tz="UTC") + pd.Timedelta(hours=23)
        else:
            peak = peaks[labels.index(choice)]
            start, end = peak - pd.Timedelta(hours=72), peak + pd.Timedelta(hours=72)
        horizon = right.radio("Horizon (h)", horizons, horizontal=True, key="replay_horizon")
        models = right.multiselect("Models", list(ALL_MODELS), default=["persistence", "ridge", "hgb", "mlp", "lstm"],
                                   format_func=name)
        shaded = right.selectbox("90% interval for", models or ["none"], format_func=name,
                                 index=models.index(settings["interval_model"])
                                 if settings["interval_model"] in models else 0)
    if start is None:
        st.info("Pick a second date to close the range.")
    else:
        shown = d.forecasts(conn, horizon, models, start, end)
        with st.container(border=True):
            st.subheader("Observed and forecast level")
            st.plotly_chart(d.replay_figure(d.observed(conn, start, end), shown, level, shaded, horizon),
                            width="stretch")
        with st.container(border=True):
            st.subheader("Scores in this window")
            show(d.window_metrics(shown))

with at_hour:
    with st.container(border=True):
        st.subheader(f"Forecasts issued at {t:%Y-%m-%d %H:%M} UTC for {t + pd.Timedelta(hours=horizon_at):%H:%M}")
        table = d.at_time(conn, t, horizon_at)
        if table.empty:
            st.info("No stored forecast at this hour (a gap in the inputs or the target).")
        else:
            show(table)
    inputs_now = d.key_inputs(conn, t)
    if inputs_now is not None:
        with st.container(border=True):
            st.subheader("Key inputs at the issue time")
            show(inputs_now)

with whatif:
    st.header("Scenario, not a forecast")
    st.caption(f"Ridge and Gradient boosting (hgb), refitted with their stored E1 settings; shading is the stored 90% interval around "
               f"each scenario. Starts from {t:%Y-%m-%d %H:%M} UTC picked in "
               f"the sidebar; only hours up to then are read.")
    with st.container(border=True):
        st.subheader("Scenario")
        rain = st.slider(f"Extra rain over the last {settings['whatif_hours']} h at Dunsany and every ERA5 cell (mm)",
                         0.0, float(settings["rain_max_mm"]), 0.0, 0.5)
        shift = st.slider(f"Shift to the Trim level over the last {settings['whatif_hours']} h (m)",
                          -float(settings["trim_shift_m"]), float(settings["trim_shift_m"]), 0.0, 0.01)
    _, inputs, soil = frames()
    base = {m: {h: d.scenario(inputs, t, whatif_model(m, h), config, soil) for h in horizons}
            for m in d.MANUAL_MODELS}
    changed = {m: {h: d.scenario(inputs, t, whatif_model(m, h), config, soil, rain, shift) for h in horizons}
               for m in d.MANUAL_MODELS}
    with st.container(border=True):
        st.subheader("Baseline and scenario")
        st.plotly_chart(d.whatif_figure(inputs["navan_level_m"].get(t), base, changed, intervals(), level),
                        width="stretch")
    with st.container(border=True):
        st.subheader("By model and horizon")
        show(d.whatif_table(base, changed))

with outage:
    st.header("Sensor outage at forecast time")
    note = st.empty()
    with st.container(border=True):
        st.subheader("Outage")
        left, middle, right = st.columns(3)
        source = left.radio("Source", list(config["dropout"]["sources"]), horizontal=True, key="outage_source",
                            format_func=str.capitalize)
        gap = middle.radio("Gap (h)", config["dropout"]["gaps_h"], horizontal=True, key="outage_gap")
        model = right.radio("Model", config["dropout"]["models"], horizontal=True, key="outage_model",
                            format_func=name)
    note.caption(f"Starts from {t:%Y-%m-%d %H:%M} UTC picked in the sidebar; only hours up to then are read. "
                 f"The source has no readings in the last {gap} {'hour' if gap == 1 else 'hours'}, as in E3. "
                 "Rain means Dunsany and every ERA5 cell. "
                 "The reduced model is tuned without the source's features, the same way as in E3.")
    frame = frames()[0]
    if t not in frame.index or frame.loc[t, "gap_flag"] != 0:
        st.info(f"{t:%Y-%m-%d %H:%M} UTC has no complete inputs; pick another hour in the sidebar.")
    else:
        table = d.outage(frames()[1], t, source, gap, outage_models(model, source), config, frames()[2])
        with st.container(border=True):
            st.subheader("Fallbacks against the observed level")
            table["error size (m)"] = table["error (m)"].abs()
            shown = table.copy()
            for column in ("forecast (m OD)", "error (m)"):
                shown[column] = table[column].map(lambda v: "no forecast" if pd.isna(v) else f"{v:.3f}")
            st.dataframe(shown, hide_index=True, column_config={
                **{c: st.column_config.NumberColumn(d.COLUMNS[c][0], format=d.COLUMNS[c][1]) if d.COLUMNS[c][1]
                   else d.COLUMNS[c][0] for c in table.columns if c in d.COLUMNS},
                **{c: st.column_config.TextColumn(d.COLUMNS[c][0], alignment="right") for c in ("forecast (m OD)", "error (m)")},
                "error size (m)": st.column_config.ProgressColumn(
                    "Error size (m)", format="%.3f", min_value=0.0,
                    max_value=max(float(table["error size (m)"].fillna(0).max()), 1e-3))})

with manual:
    st.subheader("Manual forecast")
    st.caption("A forecast for the values you entered, not for the river now. The 90% intervals are known to be too narrow on rising water (see reports/error_analysis.md).")
    frame = frames()[0]
    fitted, q, ranges = manual_models()
    with st.container(border=True):
        st.subheader("Inputs")
        left, right = st.columns(2)
        start_day = left.date_input("Starting date (test block)", t.date(), min_value=first.date(),
                                    max_value=last.date(), key=f"manual_day_{t:%Y%m%d%H}")
        start_hour = right.selectbox("Starting hour (UTC)", list(range(24)), index=t.hour,
                                     key=f"manual_hour_{t:%Y%m%d%H}")
        start = pd.Timestamp(start_day, tz="UTC") + pd.Timedelta(hours=start_hour)
        if start not in frame.index or frame.loc[start, "gap_flag"] != 0:
            st.info(f"{start:%Y-%m-%d %H:%M} UTC has no complete feature row; pick another hour.")
            st.stop()
        base = frame.loc[start]
        current = d.input_values(base)
        values = {}
        columns = st.columns(2)
        for i, (name, (label, _)) in enumerate(d.INPUTS.items()):
            box = columns[i % 2]
            values[name] = box.number_input(label, value=current[name], format="%.3f",
                                            key=f"manual_{name}_{start:%Y%m%d%H}")
            low, high = ranges[name]
            if not low <= values[name] <= high:
                box.warning(f"Outside the train range {low:.3f} to {high:.3f}: the models were not trained on "
                            "such values.")
        row, notes = d.manual_row(base, values)
        for note in notes:
            st.info(note)
        predict = st.button("Predict", key="manual_predict")
    if predict:
        table = d.manual_forecast(row, fitted, q, level)
        with st.container(border=True):
            st.subheader("Forecast")
            st.plotly_chart(d.manual_figure(float(row[d.LEVEL]), table, q, level), width="stretch")
        with st.container(border=True):
            st.subheader("By model and horizon")
            show(table)
