import csv
import shutil
import sqlite3
from pathlib import PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd
import pytest

from floodguard import dashboard as d
from floodguard.config import PROJECT_ROOT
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
        model = d.fit_ridge(conn, config, horizon, loaded)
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
    model = d.fit_ridge(conn, config, 3, loaded)
    t = runs[0]["predictions"]["test"].index[5]
    before = d.scenario(read_inputs, t, model, config, soil, rain_mm=10.0, trim_m=0.1)

    later = read_inputs.copy()
    later.loc[later.index > t] = np.random.default_rng(0).uniform(0, 100, later.loc[later.index > t].shape)
    assert d.scenario(later, t, model, config, soil, rain_mm=10.0, trim_m=0.1) == before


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


REAL_DB = PROJECT_ROOT / small_config()["paths"]["database"]


@pytest.mark.skipif(not REAL_DB.exists(), reason="no database; run ./run_all.sh")
def test_all_tabs_render_with_a_one_date_range():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=300).run()
    app.selectbox[0].set_value("Date range").run()
    app.date_input(key="replay_dates").set_value((pd.Timestamp("2025-03-01").date(),)).run()

    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Event replay", "Forecast at a time", "What-if scenario",
                                              "Manual forecast"]
    assert "Pick a second date to close the range." in [i.value for i in app.info]
    assert "Scenario, not a forecast" in [h.value for h in app.header]
    assert any(h.value.startswith("Manual input.") for h in app.header)
    assert app.button(key="manual_predict") is not None
    assert len(app.dataframe) == 4           # freshness, forecast at a time, key inputs, what-if; no replay table
