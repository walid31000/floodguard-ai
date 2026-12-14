"""FloodGuard dashboard: streamlit run app.py. Reads data/floodguard.db read-only."""

import pandas as pd
import streamlit as st

from floodguard import dashboard as d
from floodguard.config import load_config
from floodguard.deep_report import ALL_MODELS

config = load_config()
settings = config["dashboard"]
st.set_page_config(page_title="FloodGuard", layout="wide")
st.error(settings["banner"])


@st.cache_resource
def connection():
    return d.connect(d.database(config))


@st.cache_resource
def frames():
    return d.load_frames(connection(), config)


@st.cache_resource
def ridge(horizon):
    return d.fit_ridge(connection(), config, horizon, frames()[0])


@st.cache_resource
def manual_models():
    fitted = {(m, h): d.fit_model(connection(), config, m, h, frames()[0])
              for m in d.MANUAL_MODELS for h in config["evaluation"]["horizons_h"]}
    q = {key: d.stored_q(connection(), *key) for key in fitted}
    return fitted, q, d.train_ranges(frames()[0], connection())


conn = connection()
horizons = config["evaluation"]["horizons_h"]
level = d.threshold(conn)
first, last = d.test_range(conn)
peaks = d.events(conn)

st.title("FloodGuard: Navan Weir water level, 3 h and 6 h ahead")
with st.expander("Data freshness"):
    st.dataframe(d.freshness(conn, config), hide_index=True)

replay, at_hour, whatif, manual = st.tabs(["Event replay", "Forecast at a time", "What-if scenario",
                                           "Manual forecast"])

with replay:
    left, right = st.columns(2)
    choice = left.selectbox("Window", [f"Test event, peak {p:%Y-%m-%d %H:%M} UTC" for p in peaks] + ["Date range"])
    if choice == "Date range":
        span = left.date_input("Dates (test block)", (first.date(), first.date() + pd.Timedelta(days=7)),
                               min_value=first.date(), max_value=last.date(), key="replay_dates")
        start, end = None, None
        if len(span) == 2:
            start = pd.Timestamp(span[0], tz="UTC")
            end = pd.Timestamp(span[1], tz="UTC") + pd.Timedelta(hours=23)
    else:
        peak = peaks[[f"Test event, peak {p:%Y-%m-%d %H:%M} UTC" for p in peaks].index(choice)]
        start, end = peak - pd.Timedelta(hours=72), peak + pd.Timedelta(hours=72)
    horizon = right.radio("Horizon (h)", horizons, horizontal=True, key="replay_horizon")
    models = right.multiselect("Models", list(ALL_MODELS), default=["persistence", "ridge", "hgb", "mlp", "lstm"])
    shaded = right.selectbox("90% interval for", models or ["none"],
                             index=models.index(settings["interval_model"]) if settings["interval_model"] in models else 0)
    if start is None:
        st.info("Pick a second date to close the range.")
    else:
        shown = d.forecasts(conn, horizon, models, start, end)
        st.pyplot(d.replay_figure(d.observed(conn, start, end), shown, level, shaded, horizon))
        st.dataframe(d.window_metrics(shown), hide_index=True)

with at_hour:
    left, middle, right = st.columns(3)
    day = left.date_input("Date (test block)", first.date() + pd.Timedelta(days=30), min_value=first.date(),
                          max_value=last.date())
    hour = middle.selectbox("Hour (UTC)", list(range(24)), index=12)
    horizon_at = right.radio("Horizon (h)", horizons, horizontal=True, key="at_horizon")
    t = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=hour)
    st.subheader(f"Forecasts issued at {t:%Y-%m-%d %H:%M} UTC for {t + pd.Timedelta(hours=horizon_at):%H:%M}")
    table = d.at_time(conn, t, horizon_at)
    if table.empty:
        st.info("No stored forecast at this hour (a gap in the inputs or the target).")
    else:
        st.dataframe(table, hide_index=True)
    inputs_now = d.key_inputs(conn, t)
    if inputs_now is not None:
        st.dataframe(inputs_now, hide_index=True)

with whatif:
    st.header("Scenario, not a forecast")
    st.caption(f"Ridge only, refitted with its stored E1 settings. Starts from {t:%Y-%m-%d %H:%M} UTC picked in "
               f"'Forecast at a time'; only hours up to then are read.")
    rain = st.slider(f"Extra rain over the last {settings['whatif_hours']} h at Dunsany and every ERA5 cell (mm)",
                     0.0, float(settings["rain_max_mm"]), 0.0, 0.5)
    shift = st.slider(f"Shift to the Trim level over the last {settings['whatif_hours']} h (m)",
                      -float(settings["trim_shift_m"]), float(settings["trim_shift_m"]), 0.0, 0.01)
    _, inputs, soil = frames()
    rows = []
    for h in horizons:
        base = d.scenario(inputs, t, ridge(h), config, soil)
        changed = d.scenario(inputs, t, ridge(h), config, soil, rain, shift)
        rows.append({"horizon (h)": h, "baseline ridge (m OD)": base, "scenario ridge (m OD)": changed,
                     "difference (m)": None if base is None or changed is None else changed - base})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

with manual:
    st.header("Manual input. A forecast for the values you entered, not for the river now.")
    st.caption("The 90% intervals are known to be too narrow on rising water (see reports/error_analysis.md).")
    frame = frames()[0]
    fitted, q, ranges = manual_models()
    start_default = d.default_start(frame, conn)
    left, right = st.columns(2)
    start_day = left.date_input("Starting date (test block)", start_default.date(), min_value=first.date(),
                                max_value=last.date(), key="manual_day")
    start_hour = right.selectbox("Starting hour (UTC)", list(range(24)), index=start_default.hour, key="manual_hour")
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
            box.warning(f"Outside the train range {low:.3f} to {high:.3f}: the models were not trained on such "
                        "values.")
    row, notes = d.manual_row(base, values)
    for note in notes:
        st.info(note)
    if st.button("Predict", key="manual_predict"):
        st.dataframe(d.manual_forecast(row, fitted, q, level), hide_index=True)
