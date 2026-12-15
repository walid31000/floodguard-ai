import csv
import shutil
import sqlite3
from pathlib import PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd
import pytest

from floodguard import dashboard as d
from floodguard.config import PROJECT_ROOT
from floodguard.dropout import source_features
from floodguard.features import build_features, input_columns
from floodguard.train_eval import run_experiment, write_runs
from test_train_eval import small_config, synthetic_inputs

STAMP = "%Y-%m-%dT%H:%M:%SZ"


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """A small project: schema, hourly_inputs, hourly_features, E1 runs and a manifest."""
    root = tmp_path_factory.mktemp("site")
    config = small_config()
    (root / "sql").mkdir()
    (root / "data").mkdir()
    shutil.copy(PROJECT_ROOT / config["paths"]["schema"], root / config["paths"]["schema"])
    inputs = synthetic_inputs(config)
    inputs.iloc[-30:, inputs.columns.get_loc("trim_level_m")] = np.nan
    frame, _ = build_features(inputs, config)
    runs, context = run_experiment(frame, config, importance=False)
    write_runs(runs, context, config, root=root, commit="abc")

    conn = sqlite3.connect(root / config["paths"]["database"])
    table = inputs[input_columns(config)].copy()
    table.insert(0, "timestamp_utc", table.index.strftime(STAMP))
    table.to_sql("hourly_inputs", conn, if_exists="append", index=False)
    features = frame.copy()
    features.insert(0, "timestamp_utc", features.index.strftime(STAMP))
    features.to_sql("hourly_features", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()

    with (root / config["paths"]["manifest"]).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "file_path", "url", "licence", "retrieved_at", "sha256", "size_bytes", "notes"])
        writer.writerow(["opw_waterlevel_complete", "data/raw/opw/07009_tsvalues.csv", "", "", "2026-01-02T00:00:00Z",
                         "", "", ""])
        writer.writerow(["opw_waterlevel_complete", "data/raw/opw/07005_tsvalues.csv", "", "", "2026-01-03T00:00:00Z",
                         "", "", ""])
    return root, config, inputs, frame, runs


def test_readonly_uri_form():
    assert d.readonly_uri(PureWindowsPath(r"C:\floodguard\data\floodguard.db")) == \
        "file:///C:/floodguard/data/floodguard.db?mode=ro"
    assert d.readonly_uri(PureWindowsPath(r"D:\My Projects\flood#1\f.db")) == \
        "file:///D:/My%20Projects/flood%231/f.db?mode=ro"
    assert d.readonly_uri(PurePosixPath("/srv/floodguard/data/floodguard.db")) == \
        "file:///srv/floodguard/data/floodguard.db?mode=ro"


def test_theme_uses_the_palette():
    import tomllib

    theme = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text())["theme"]
    assert theme["primaryColor"] == d.PALETTE["accent"]
    assert theme["backgroundColor"] == d.PALETTE["background"]
    assert theme["secondaryBackgroundColor"] == d.PALETTE["secondary"]
    assert theme["textColor"] == d.PALETTE["dark"]
    assert theme["font"] == "sans serif"


def test_connection_is_read_only(site):
    root, config, *_ = site
    conn = d.connect(d.database(config, root))
    assert conn.execute("SELECT COUNT(*) FROM hourly_inputs").fetchone()[0] > 0
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("INSERT INTO model_runs (run_id, created_at, model, horizon_h) VALUES ('x', 'y', 'z', 3)")
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("CREATE TABLE scratch (a INTEGER)")


def test_freshness_gives_the_last_timestamp_per_source(site):
    root, config, inputs, *_ = site
    conn = d.connect(d.database(config, root))
    table = d.freshness(conn, config, root).set_index("source")
    assert table.loc["Navan Weir, OPW 07009", "last_timestamp_utc"] == inputs.index[-1].strftime(STAMP)
    assert table.loc["Trim, OPW 07005", "last_timestamp_utc"] == inputs.index[-31].strftime(STAMP)
    assert table.loc["Trim, OPW 07005", "retrieved_at"] == "2026-01-03T00:00:00Z"
    assert table.loc["Navan Weir, OPW 07009", "retrieved_at"] == "2026-01-02T00:00:00Z"
    assert pd.isna(table.loc["ERA5, Open-Meteo", "retrieved_at"])


def test_whatif_without_changes_returns_the_stored_ridge_forecast(site):
    root, config, inputs, frame, runs = site
    conn = d.connect(d.database(config, root))
    loaded, read_inputs, soil = d.load_frames(conn, config)
    for horizon in config["evaluation"]["horizons_h"]:
        model = d.fit_model(conn, config, "ridge", horizon, loaded)
        stored = next(r for r in runs if r["model"] == "ridge" and r["horizon_h"] == horizon)["predictions"]["test"]
        for t in stored.index[::40]:
            value = d.scenario(read_inputs, t, model, config, soil)
            assert value == pytest.approx(stored.loc[t, "y_pred"], abs=1e-6)
        t = stored.index[0]
        assert d.scenario(read_inputs, t, model, config, soil, rain_mm=20.0) != pytest.approx(
            d.scenario(read_inputs, t, model, config, soil), abs=1e-9)


def test_whatif_reads_no_hour_after_t(site):
    root, config, inputs, frame, runs = site
    conn = d.connect(d.database(config, root))
    loaded, read_inputs, soil = d.load_frames(conn, config)
    model = d.fit_model(conn, config, "ridge", 3, loaded)
    t = runs[0]["predictions"]["test"].index[5]
    before = d.scenario(read_inputs, t, model, config, soil, rain_mm=10.0, trim_m=0.1)

    later = read_inputs.copy()
    later.loc[later.index > t] = np.random.default_rng(0).uniform(0, 100, later.loc[later.index > t].shape)
    assert d.scenario(later, t, model, config, soil, rain_mm=10.0, trim_m=0.1) == before


def test_whatif_shows_hgb_beside_ridge(site):
    root, config, inputs, frame, runs = site
    conn = d.connect(d.database(config, root))
    loaded, read_inputs, soil = d.load_frames(conn, config)
    horizons = config["evaluation"]["horizons_h"]
    fitted = {(m, h): d.fit_model(conn, config, m, h, loaded) for m in ("ridge", "hgb") for h in horizons}
    t = next(r for r in runs if r["model"] == "hgb")["predictions"]["test"].index[20]
    base = {m: {h: d.scenario(read_inputs, t, fitted[(m, h)], config, soil) for h in horizons} for m in ("ridge", "hgb")}
    changed = {m: {h: d.scenario(read_inputs, t, fitted[(m, h)], config, soil, rain_mm=20.0) for h in horizons}
               for m in ("ridge", "hgb")}
    table = d.whatif_table(base, changed)
    assert list(zip(table["model"], table["horizon (h)"])) == [(m, h) for m in ("ridge", "hgb") for h in horizons]
    for h in horizons:
        stored = next(r for r in runs if r["model"] == "hgb" and r["horizon_h"] == h)["predictions"]["test"]
        hgb = table[(table["model"] == "hgb") & (table["horizon (h)"] == h)].iloc[0]
        assert hgb["baseline (m OD)"] == pytest.approx(stored.loc[t, "y_pred"], abs=1e-6)
        assert hgb["difference (m)"] == pytest.approx(hgb["scenario (m OD)"] - hgb["baseline (m OD)"])


@pytest.fixture(scope="module")
def manual(site):
    root, config, inputs, frame, runs = site
    conn = d.connect(d.database(config, root))
    loaded, *_ = d.load_frames(conn, config)
    fitted = {(m, h): d.fit_model(conn, config, m, h, loaded)
              for m in d.MANUAL_MODELS for h in config["evaluation"]["horizons_h"]}
    return conn, loaded, fitted, runs


def test_manual_without_edits_returns_the_stored_forecasts(manual):
    conn, loaded, fitted, runs = manual
    for (model, horizon), pair in fitted.items():
        stored = next(r for r in runs if r["model"] == model and r["horizon_h"] == horizon)["predictions"]["test"]
        for t in stored.index[::50]:
            row, notes = d.manual_row(loaded.loc[t], {})
            assert notes == []
            value = d.manual_forecast(row, {(model, horizon): pair}, {}, 99.0)["forecast (m OD)"].item()
            assert value == pytest.approx(stored.loc[t, "y_pred"], abs=1e-6)


def test_moving_navan_now_moves_every_lag_and_keeps_the_changes(manual):
    _, loaded, _, _ = manual
    base = loaded[loaded["gap_flag"] == 0].iloc[100].astype(float)
    row, _ = d.manual_row(base, {"navan_now": base[d.LEVEL] + 0.25})
    assert (row[d.NAVAN_LAGS] - base[d.NAVAN_LAGS]).to_numpy() == pytest.approx([0.25] * len(d.NAVAN_LAGS))
    assert row["navan_change_1h"] == base["navan_change_1h"]
    assert row["navan_change_3h"] == base["navan_change_3h"]
    trim_now = base[d.LEVEL] + base["trim_minus_navan_m"]
    assert row[d.LEVEL] + row["trim_minus_navan_m"] == pytest.approx(trim_now)


def test_setting_the_1h_change_sets_the_1h_lag(manual):
    _, loaded, _, _ = manual
    base = loaded[loaded["gap_flag"] == 0].iloc[100].astype(float)
    row, _ = d.manual_row(base, {"navan_change_1h": 0.04})
    assert row["navan_change_1h"] == 0.04
    assert row["navan_level_m_lag1h"] == pytest.approx(row[d.LEVEL] - 0.04)
    assert row["navan_level_m_lag3h"] == base["navan_level_m_lag3h"]


def test_edited_rain_sums_stay_non_decreasing(manual):
    _, loaded, _, _ = manual
    base = loaded[loaded["gap_flag"] == 0].iloc[100].astype(float)
    for edit in ({"dunsany_rain_6h_mm": 40.0}, {"dunsany_rain_24h_mm": 0.0, "era5_mean_rain_6h_mm": 15.0},
                 {"era5_mean_rain_24h_mm": 0.0}, {"dunsany_rain_6h_mm": 5.0, "dunsany_rain_24h_mm": 2.0}):
        row, notes = d.manual_row(base, edit)
        for source in ("dunsany", "era5_mean"):
            sums = [row[f"{source}_rain_{h}h_mm"] for h in d.SUMS_H]
            assert all(a <= b for a, b in zip(sums, sums[1:])), (edit, sums)
        for name, value in edit.items():
            raised = name.endswith("24h_mm") and any(n.startswith(f"{name} raised") for n in notes)
            assert row[name] == value or raised
        moved = [n for n in row.index if "rain" in n and n not in edit and row[n] != base[n]]
        assert all(any(n.startswith(name) for n in notes) for name in moved)
    row, notes = d.manual_row(base, {"dunsany_rain_6h_mm": 5.0, "dunsany_rain_24h_mm": 2.0})
    assert row["dunsany_rain_24h_mm"] == 5.0 and any("raised" in n for n in notes)


def test_out_of_range_flags_values_outside_the_train_block(manual):
    conn, loaded, _, _ = manual
    ranges = d.train_ranges(loaded, conn)
    low, high = ranges["navan_now"]
    assert d.out_of_range({"navan_now": high + 0.01}, ranges) == {"navan_now": (low, high)}
    assert d.out_of_range({"navan_now": (low + high) / 2}, ranges) == {}
    low, high = ranges["dunsany_rain_24h_mm"]
    assert "dunsany_rain_24h_mm" in d.out_of_range({"dunsany_rain_24h_mm": high + 1}, ranges)


def test_kpis_read_the_stored_ridge_forecasts(site):
    root, config, inputs, frame, runs = site
    conn = d.connect(d.database(config, root))
    horizons = config["evaluation"]["horizons_h"]
    stored = {h: next(r for r in runs if r["model"] == "ridge" and r["horizon_h"] == h)["predictions"]["test"]
              for h in horizons}
    t = stored[3].index[30]
    now = inputs.loc[t, "navan_level_m"]
    cards = d.kpis(conn, t, horizons, now + 1.0)
    assert cards[0] == ("Navan level now (m OD)", f"{now:.3f}", None)
    for (label, value, delta), h in zip(cards[1:], horizons):
        assert label == f"Ridge forecast at +{h} h (m OD)"
        assert value == f"{stored[h].loc[t, 'y_pred']:.3f}"
        assert delta == f"{stored[h].loc[t, 'y_pred'] - now:+.3f} m from now"
    assert cards[-1] == ("Flood status now", "Below", f"flood threshold ({now + 1.0:.3f} m OD)")
    assert d.kpis(conn, t, horizons, now - 1.0)[-1][1] == "Above"

    before = inputs.index[0] - pd.Timedelta(hours=5)
    empty = d.kpis(conn, before, horizons, 30.0)
    assert [c[1] for c in empty] == ["no reading", "no forecast", "no forecast", "no reading"]


def test_model_names_cover_every_model():
    from floodguard.deep_report import ALL_MODELS

    assert set(d.MODEL_NAMES) == set(ALL_MODELS)
    table = d.named(pd.DataFrame({"model": ["rf", "upstream_rule"], "y_pred": [1.0, 2.0]}))
    assert list(table["model"]) == ["Random forest", "Upstream rule"]
    assert d.COLUMNS["y_pred"] == ("Forecast (m OD)", "%.3f") and d.COLUMNS["error_m"] == ("Error (m)", "%.3f")


def traces(fig):
    """Legend names of the lines, names of the shaded bands, and the notes."""
    lines = [t.name for t in fig.data if t.showlegend is not False and t.fill != "tonexty"]
    bands = [t.name for t in fig.data if t.fill == "tonexty"]
    return lines, bands, [a.text for a in fig.layout.annotations]


def trace(fig, name):
    return next(t for t in fig.data if t.name == name and t.fill != "tonexty" and t.showlegend is not False)


def test_replay_figure_draws_observed_forecasts_band_and_threshold():
    times = pd.date_range("2025-03-01", periods=6, freq="1h", tz="UTC")
    obs = pd.Series(np.linspace(31.0, 31.2, 6), index=times)
    frame = pd.concat([pd.DataFrame({"model": m, "target": times, "y_pred": obs.to_numpy() + shift,
                                     "lower": obs.to_numpy() + shift - 0.01, "upper": obs.to_numpy() + shift + 0.01})
                       for m, shift in (("ridge", 0.01), ("hgb", -0.01))])
    fig = d.replay_figure(obs, frame, 31.893, "ridge", 3)
    lines, bands, notes = traces(fig)
    assert lines == ["Observed Navan level", "Ridge", "Gradient boosting", "flood threshold 31.893 m OD"]
    assert bands == ["Ridge 90% interval"]
    assert trace(fig, "Ridge").line.color == d.MODEL_COLOURS["ridge"]
    assert trace(fig, "Gradient boosting").line.color == d.MODEL_COLOURS["hgb"]
    assert trace(fig, "Observed Navan level").line.color == d.OBSERVED
    assert "%{y:.3f} m OD" in trace(fig, "Ridge").hovertemplate and "Ridge" in trace(fig, "Ridge").hovertemplate
    assert fig.layout.legend.orientation == "h" and fig.layout.plot_bgcolor == "white"


def test_whatif_figure_draws_baseline_scenario_and_threshold():
    base = {"ridge": {3: 31.0, 6: 31.1}, "hgb": {3: 31.02, 6: None}}
    changed = {"ridge": {3: 31.2, 6: 31.4}, "hgb": {3: 31.25, 6: 31.5}}
    q = {("ridge", 3): 0.01, ("ridge", 6): 0.02}
    fig = d.whatif_figure(30.9, base, changed, q, 31.3)
    lines, bands, notes = traces(fig)
    assert lines == ["Ridge baseline", "Ridge scenario", "Gradient boosting scenario", "flood threshold 31.300 m OD"]
    assert bands == ["Ridge scenario 90% interval"]
    edge = next(t for t in fig.data if t.fill == "tonexty")
    assert edge.fillcolor == "rgba(19, 118, 111, 0.15)" and edge.line.width > 0
    assert edge.line.color == d.MODEL_COLOURS["ridge"]
    assert notes == []
    assert list(fig.layout.xaxis.ticktext) == ["now", "+3 h", "+6 h"]
    assert list(trace(fig, "Ridge scenario").y) == [30.9, 31.2, 31.4]
    assert trace(fig, "Ridge scenario").line.color == trace(fig, "Ridge baseline").line.color == d.MODEL_COLOURS["ridge"]
    assert "+3 h" in trace(fig, "Ridge scenario").customdata
    bottom, top = fig.layout.yaxis.range
    assert bottom == pytest.approx(30.84) and top == pytest.approx(31.56)


def test_threshold_outside_the_range_is_a_note():
    base, changed = {"ridge": {3: 31.0, 6: 31.01}}, {"ridge": {3: 31.02, 6: 31.03}}
    q = {("ridge", 3): 0.004, ("ridge", 6): 0.008}
    fig = d.whatif_figure(31.0, base, changed, q, 31.893)
    lines, _, notes = traces(fig)
    assert lines == ["Ridge baseline", "Ridge scenario"]
    assert notes == ["flood threshold 31.893 m OD, above this range"]
    bottom, top = fig.layout.yaxis.range
    assert bottom < 31.0 and 31.038 < top < 31.1
    _, _, notes = traces(d.whatif_figure(31.0, base, changed, q, 30.0))
    assert notes == ["flood threshold 30.000 m OD, below this range"]


def test_manual_figure_draws_one_line_per_model(manual):
    conn, loaded, fitted, runs = manual
    row = loaded[loaded["gap_flag"] == 0].iloc[100].astype(float)
    q = {key: 0.01 for key in fitted if key[0] == "ridge"}
    table = d.manual_forecast(row, fitted, q, 99.0)
    fig = d.manual_figure(row[d.LEVEL], table, q, 99.0)
    lines, bands, notes = traces(fig)
    assert lines == ["Ridge", "Gradient boosting"]
    assert bands == ["Ridge 90% interval"]
    assert notes == ["flood threshold 99.000 m OD, above this range"]
    bottom, top = fig.layout.yaxis.range
    values = [row[d.LEVEL], *table["forecast (m OD)"]]
    assert bottom < min(values) and max(values) < top < 99.0


@pytest.fixture(scope="module")
def outage(site):
    root, config, inputs, frame, runs = site
    conn = d.connect(d.database(config, root))
    loaded, read_inputs, soil = d.load_frames(conn, config)
    fitted = {source: {h: d.fit_outage(conn, config, "ridge", h, source, loaded)
                       for h in config["evaluation"]["horizons_h"]} for source in config["dropout"]["sources"]}
    stored = next(r for r in runs if r["model"] == "ridge" and r["horizon_h"] == 3)["predictions"]["test"]
    t = next(t for t in stored.index[10:] if loaded.loc[t, "gap_flag"] == 0)
    return config, loaded, read_inputs, soil, fitted, runs, t


def test_outage_table_on_a_test_hour(outage):
    config, loaded, inputs, soil, fitted, runs, t = outage
    for source in config["dropout"]["sources"]:
        for gap in config["dropout"]["gaps_h"]:
            table = d.outage(inputs, t, source, gap, fitted[source], config, soil).set_index(["horizon (h)",
                                                                                              "fallback"])
            for horizon in config["evaluation"]["horizons_h"]:
                part = table.loc[horizon]
                issued = part.drop(index="abstain")
                assert np.isfinite(issued[["forecast (m OD)", "observed (m OD)", "error (m)"]].to_numpy()).all()
                assert part.loc["abstain", ["forecast (m OD)", "error (m)"]].isna().all()
                assert part["observed (m OD)"].iloc[0] == inputs.loc[t + pd.Timedelta(hours=horizon), "navan_level_m"]
                stored = next(r for r in runs if r["model"] == "ridge" and r["horizon_h"] == horizon)
                assert part.loc["no gap", "forecast (m OD)"] == pytest.approx(
                    stored["predictions"]["test"].loc[t, "y_pred"], abs=1e-6)


def test_reduced_model_is_used_only_when_its_source_is_missing(outage):
    config, loaded, inputs, soil, fitted, runs, t = outage
    for source in config["dropout"]["sources"]:
        table = d.outage(inputs, t, source, 3, fitted[source], config, soil)
        assert list(table.loc[table["features"] != "all", "fallback"].unique()) == ["reduced model", "abstain"]
        for horizon, (_, features, _, reduced) in fitted[source].items():
            assert not set(reduced) & set(source_features(config, source))
            assert set(reduced) | set(source_features(config, source)) >= set(features)

        noisy = inputs.copy()
        columns = config["dropout"]["sources"][source]
        noisy[columns] = noisy[columns] * 1.5 + 1.0
        changed = d.outage(noisy, t, source, 3, fitted[source], config, soil)
        mask = table["fallback"] == "reduced model"
        assert changed.loc[mask, "forecast (m OD)"].to_numpy() == pytest.approx(
            table.loc[mask, "forecast (m OD)"].to_numpy())
        mask = table["fallback"] == "no gap"
        assert changed.loc[mask, "forecast (m OD)"].to_numpy() != pytest.approx(
            table.loc[mask, "forecast (m OD)"].to_numpy())


REAL_DB = PROJECT_ROOT / small_config()["paths"]["database"]


@pytest.mark.skipif(not REAL_DB.exists(), reason="no database; run ./run_all.sh")
def test_all_tabs_render_with_a_one_date_range():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=300).run()
    app.selectbox(key="replay_window").set_value("Date range").run()
    app.date_input(key="replay_dates").set_value((pd.Timestamp("2025-03-01").date(),)).run()

    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Event replay", "Forecast at a time", "What-if scenario",
                                              "Sensor outage", "Manual forecast"]
    assert "Pick a second date to close the range." in [i.value for i in app.info]
    assert "Scenario, not a forecast" in [h.value for h in app.header]
    assert "Manual forecast" in [h.value for h in app.main.subheader]
    assert any(c.value.startswith("A forecast for the values you entered, not for the river now.")
               for c in app.main.caption)
    assert any("no readings in the last 1 hour," in c.value for c in app.main.caption)
    assert app.button(key="manual_predict") is not None
    assert "Sensor outage at forecast time" in [h.value for h in app.header]

    assert len(app.error) == 0
    assert app.main.caption[0].value == small_config()["dashboard"]["banner"]

    # sidebar: issue time, horizon and data freshness; no time pickers left in the tabs
    assert [w.key for w in app.sidebar.date_input] == ["side_day"]
    assert [w.key for w in app.sidebar.selectbox] == ["side_hour"]
    assert [w.key for w in app.sidebar.radio] == ["side_horizon"]
    assert list(app.sidebar.dataframe[0].value.columns)[0] == "source"
    assert [w.key for w in app.main.date_input if not w.key.startswith(("replay", "manual"))] == []

    tables = [df.value for df in app.main.dataframe]
    assert len(tables) == 4                  # forecast at a time, key inputs, what-if, outage; no replay table
    assert list(tables[2]["model"]) == ["Ridge", "Ridge", "Gradient boosting", "Gradient boosting"]
    assert list(tables[3]["fallback"]) == ["no gap", "last value", "reduced model", "abstain"] * 2
    assert list(tables[3].loc[tables[3]["fallback"] == "abstain", "forecast (m OD)"]) == ["no forecast"] * 2

    app.radio(key="outage_source").set_value("rain").run()
    app.radio(key="outage_gap").set_value(6).run()
    assert not app.exception
    assert app.main.dataframe[3].value.loc[2, "features"] == "without rain"
    assert any("no readings in the last 6 hours," in c.value for c in app.main.caption)

    cards = app.main.metric
    assert [m.label for m in cards] == ["Navan level now (m OD)", "Ridge forecast at +3 h (m OD)",
                                        "Ridge forecast at +6 h (m OD)", "Flood status now"]
    assert cards[3].value == "Below" and cards[3].delta == "flood threshold (31.893 m OD)"

    first = [m.value for m in app.main.metric]
    app.selectbox(key="side_hour").set_value(3).run()
    assert not app.exception
    assert [m.value for m in app.main.metric] != first
    assert "03:00 UTC" in app.main.caption[1].value
    app.radio(key="side_horizon").set_value(6).run()
    assert not app.exception
    assert any(h.value.startswith("Forecasts issued at") and h.value.endswith("for 09:00") for h in app.main.subheader)
    assert any(h.value.startswith("Forecasts issued at") and "03:00 UTC" in h.value for h in app.main.subheader)

    app.button(key="manual_predict").click().run()
    assert not app.exception
    assert list(app.main.dataframe[-1].value["model"]) == ["Ridge", "Ridge", "Gradient boosting",
                                                          "Gradient boosting"]
    assert {"Window and models", "Scenario", "Baseline and scenario", "Outage", "Inputs"} <= {
        h.value for h in app.main.subheader}
