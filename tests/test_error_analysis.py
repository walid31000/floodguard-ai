import numpy as np
import pandas as pd
import pytest

from floodguard import error_analysis as ea
from floodguard.deep_report import ALL_MODELS
from test_train_eval import small_config

HOUR = pd.Timedelta(hours=1)


def test_season_labels():
    times = pd.to_datetime(["2025-01-15", "2025-03-01", "2025-06-30", "2025-09-01", "2025-11-30", "2025-12-01"],
                           utc=True)
    assert list(ea.season(times)) == ["DJF", "MAM", "JJA", "SON", "SON", "DJF"]


def test_limb_labels():
    change = [0.006, 0.005, 0.0, -0.005, -0.0051, np.nan]
    assert list(ea.limb(change, 0.005)) == ["rising", "steady", "steady", "steady", "falling", "steady"]


def test_recent_gap_looks_at_the_24_hours_before_t():
    index = pd.date_range("2025-01-01", periods=100, freq="1h", tz="UTC")
    inputs = pd.DataFrame({"trim_level_m": 1.0, "dunsany_rain_mm": 0.0}, index=index)
    t = index[60]
    cases = {t - 24 * HOUR: True, t - HOUR: True, t: False, t - 25 * HOUR: False, t + HOUR: False}
    for missing, expected in cases.items():
        frame = inputs.copy()
        frame.loc[missing, "dunsany_rain_mm"] = np.nan
        assert ea.recent_gap(frame, [t], ["trim_level_m", "dunsany_rain_mm"], 24)[0] == expected, missing


def test_peak_search_stays_inside_the_window_and_signs_timing():
    config = small_config()
    issue = pd.date_range("2025-11-10", periods=120, freq="1h", tz="UTC")
    horizon = 3
    peak = issue[60] + horizon * HOUR
    observed = pd.Series(31.0, index=issue.append(issue[-horizon:] + horizon * HOUR))
    observed[peak] = 32.0
    parts = {model: pd.DataFrame({"y_true": 31.0, "y_pred": 31.0}, index=issue) for model in ALL_MODELS}
    parts["ridge"].loc[issue[60 - 2], "y_pred"] = 31.9   # forecast peak 2 h before the observed peak
    parts["ridge"].loc[issue[60 + 30], "y_pred"] = 35.0  # higher, but 30 h after the peak: outside +/-24 h
    data = {"parts": {horizon: parts}, "level": observed, "peaks": [peak]}

    table = ea.peak_table(data, config).set_index(["model", "horizon_h"])

    row = table.loc[("ridge", horizon)]
    assert row["timing_h"] == -2.0
    assert row["magnitude_cm"] == pytest.approx(-10.0, abs=1e-9)
    assert table.loc[("persistence", horizon), "timing_h"] == -24.0   # flat forecast: earliest in the window


def test_near_events():
    peak = pd.Timestamp("2025-11-15 18:00", tz="UTC")
    times = [peak - 72 * HOUR, peak + 73 * HOUR, peak]
    assert list(ea.near_events(times, [peak], 72)) == [True, False, True]


def test_groups_use_each_model_own_rows():
    config = small_config()
    times = pd.date_range("2025-07-01", periods=200, freq="1h", tz="UTC")
    inputs = pd.DataFrame({c: 0.0 for c in ea.gap_columns(config)}, index=times)
    inputs.iloc[100, 0] = np.nan                       # rows issued at hours 101 .. 124 have a recent gap
    level = pd.Series(31.0, index=times)
    issue = times[50:150]
    parts = {}
    for model in ALL_MODELS:
        frame = pd.DataFrame({"y_true": 31.0, "y_pred": 31.0}, index=issue)
        frame.loc[issue[issue > times[100]], "y_pred"] = 31.1
        parts[model] = frame
    parts["lstm"] = parts["lstm"][(parts["lstm"].index <= times[100]) | (parts["lstm"].index > times[124])]
    data = {"parts": {3: parts}, "level": level, "inputs": inputs, "threshold": 32.0}

    table = ea.group_table(data, config).set_index(["model", "group", "value"])

    assert table.loc[("ridge", "recent_gap", "gap"), "rows"] == 24
    assert table.loc[("ridge", "recent_gap", "gap"), "rmse"] == pytest.approx(0.1)
    assert table.loc[("ridge", "season", "JJA"), "rows"] == 100
    assert table.loc[("lstm", "season", "JJA"), "rows"] == 76
    assert table.loc[("lstm", "recent_gap", "gap"), "rows"] == 0
    assert pd.isna(table.loc[("lstm", "recent_gap", "gap"), "rmse"])
    assert table.loc[("lstm", "recent_gap", "none"), "share"] == pytest.approx(100.0)
    assert [m for m, _ in ea.row_sets(parts)] == [[m for m in ALL_MODELS if m != "lstm"], ["lstm"]]
