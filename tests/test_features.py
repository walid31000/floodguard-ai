import numpy as np
import pandas as pd
import pytest

from floodguard.config import load_config
from floodguard.evaluation import persistence_reference
from floodguard.features import (block_bounds, build_features, feature_columns, feature_definitions, input_gap_flag,
                                 usable_mask)


def test_gap_flag_covers_six_hours_back_and_not_forward():
    index = pd.date_range("2020-01-01", periods=20, freq="1h", tz="UTC")
    raw = pd.DataFrame({"navan_level_m": np.arange(20.0), "rain_mm": np.zeros(20)}, index=index)
    raw.iloc[10, raw.columns.get_loc("rain_mm")] = np.nan

    flag = input_gap_flag(raw, lookback=6)

    assert flag.iloc[10:17].tolist() == [1] * 7
    assert flag.iloc[:10].sum() == 0
    assert flag.iloc[17:].sum() == 0


def test_block_bounds_follow_split_fractions():
    bounds = block_bounds(100, [0.70, 0.15, 0.15])

    assert bounds == {"train": (0, 70), "validation": (70, 85), "test": (85, 100)}


def test_usable_mask_drops_flagged_rows_and_missing_targets():
    table = pd.DataFrame(
        {"gap_flag": [0, 1, 0, 0], "navan_target_3h": [1.0, 2.0, np.nan, 4.0]},
        index=pd.date_range("2020-01-01", periods=4, freq="1h", tz="UTC"),
    )

    assert usable_mask(table, 3).tolist() == [True, False, False, True]


def test_persistence_reference_counts_and_rmse():
    index = pd.date_range("2020-01-01", periods=10, freq="1h", tz="UTC")
    table = pd.DataFrame(
        {
            "navan_level_m": np.arange(10.0),
            "gap_flag": [0] * 10,
            "navan_target_3h": np.arange(10.0) + 2.0,
        },
        index=index,
    )
    config = {"evaluation": {"horizons_h": [3]}, "split_fractions": [1.0, 0.0, 0.0]}

    rows = persistence_reference(table, config)
    train = rows[0]

    assert train["block"] == "train"
    assert train["kept"] == 10
    assert train["persistence_rmse_m"] == 2.0


# --- feature table -----------------------------------------------------------


import pytest

from floodguard.config import load_config, study_grid
from floodguard.features import build_features, feature_columns, feature_definitions


def small_inputs(config, hours=72):
    index = pd.date_range("2020-01-01", periods=hours, freq="1h", tz="UTC")
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({
        "navan_level_m": 31 + np.arange(hours) * 0.01,
        "trim_level_m": 51 + np.arange(hours) * 0.02,
        "dunsany_rain_mm": np.ones(hours),
    }, index=index)
    for point in config["openmeteo"]["points"]:
        frame[f"{point}_precip_mm"] = 2.0
        frame[f"{point}_soil_0_7cm"] = 0.4 + rng.normal(0, 0.01, hours)
        frame[f"{point}_soil_7_28cm"] = 0.4 + rng.normal(0, 0.01, hours)
    return frame


def test_feature_sets_grow_and_the_largest_holds_every_feature():
    config = load_config()
    sets = list(config["features"]["sets"].values())
    names = feature_columns(config)

    for smaller, larger in zip(sets, sets[1:]):
        assert set(smaller) < set(larger)
    assert set(sets[-1]) == set(names)
    assert len(names) == len(set(names)) == len(feature_definitions(config))


def test_rain_sum_is_null_when_any_hour_in_the_window_is_missing():
    config = load_config()
    inputs = small_inputs(config)
    inputs.iloc[30, inputs.columns.get_loc("dunsany_rain_mm")] = np.nan

    table, _ = build_features(inputs, config)

    rain = table["dunsany_rain_3h_mm"]
    assert rain.iloc[29] == pytest.approx(3.0)
    assert rain.iloc[30:33].isna().all()
    assert rain.iloc[33] == pytest.approx(3.0)
    assert table["gap_flag"].iloc[30:33].tolist() == [1, 1, 1]
    assert table["era5_mean_rain_3h_mm"].iloc[10] == pytest.approx(6.0)


def test_level_lags_changes_and_calendar_use_t_and_earlier():
    config = load_config()
    inputs = small_inputs(config)

    table, _ = build_features(inputs, config)

    row = table.iloc[30]
    assert row["navan_level_m_lag0h"] == pytest.approx(inputs["navan_level_m"].iloc[30])
    assert row["navan_level_m_lag24h"] == pytest.approx(inputs["navan_level_m"].iloc[6])
    assert row["navan_change_3h"] == pytest.approx(0.03)
    assert row["trim_level_m_lag6h"] == pytest.approx(inputs["trim_level_m"].iloc[24])
    assert row["trim_minus_navan_m"] == pytest.approx(inputs["trim_level_m"].iloc[30] - inputs["navan_level_m"].iloc[30])
    assert row["hour_sin"] == pytest.approx(np.sin(2 * np.pi * 6 / 24))
    assert row["month_cos"] == pytest.approx(1.0)


def test_soil_z_score_uses_given_statistics_and_averages_cells():
    config = load_config()
    inputs = small_inputs(config)
    stats = {column: {"mean": 0.4, "std": 0.01} for column in inputs.columns if "soil" in column}

    table, used = build_features(inputs, config, soil_stats=stats)

    cells = [f"{point}_soil_0_7cm" for point in config["openmeteo"]["points"]]
    expected = ((inputs[cells] - 0.4) / 0.01).mean(axis=1)
    assert used is stats
    np.testing.assert_allclose(table["soil_0_7cm_z"].to_numpy(), expected.to_numpy())
