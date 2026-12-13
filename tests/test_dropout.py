import numpy as np
import pandas as pd
import pytest

from floodguard import dropout
from floodguard.features import block_bounds, build_features, soil_train_stats
from test_train_eval import small_config, synthetic_inputs

HOUR = pd.Timedelta(hours=1)


def config_():
    config = small_config()
    config["dropout"]["times"] = 20
    return config


@pytest.fixture(scope="module")
def data():
    config = config_()
    inputs = synthetic_inputs(config)
    frame, _ = build_features(inputs, config)
    return config, inputs, frame


def test_gap_removes_exactly_the_hours_up_to_t(data):
    config, inputs, _ = data
    t = inputs.index[700]
    part = dropout.window(inputs, t, config)
    columns = dropout.source_columns(config, "rain")
    for gap in config["dropout"]["gaps_h"]:
        masked = dropout.drop(part, t, gap, columns)
        hours = pd.date_range(t - (gap - 1) * HOUR, t, freq="1h")
        assert masked.loc[hours, columns].isna().all().all()
        others = masked.index.difference(hours)
        pd.testing.assert_frame_equal(masked.loc[others], part.loc[others])
        rest = [c for c in part.columns if c not in columns]
        pd.testing.assert_frame_equal(masked[rest], part[rest])


def test_rebuilt_features_never_read_past_t(data):
    config, inputs, frame = data
    t = inputs.index[700]
    stats = soil_train_stats(inputs, config)
    part = dropout.window(inputs, t, config)
    assert part.index.max() == t

    row = dropout.row_features(part, t, config, stats)
    features = list(config["features"]["sets"]["plus_era5"])
    pd.testing.assert_series_equal(row[features], frame.loc[t, features], check_names=False)
    # targets need hours after t, which the window does not hold
    assert row[["navan_target_3h", "navan_target_6h"]].isna().all()

    later = inputs.copy()
    later.loc[later.index > t] = np.random.default_rng(1).uniform(0, 99, later.loc[later.index > t].shape)
    again = dropout.rebuild(later, pd.DatetimeIndex([t]), config, stats)
    pd.testing.assert_series_equal(again.iloc[0], row, check_names=False)


def test_masked_rows_change_only_source_features(data):
    config, inputs, frame = data
    t = inputs.index[700]
    stats = soil_train_stats(inputs, config)
    for source in config["dropout"]["sources"]:
        columns = dropout.source_columns(config, source)
        masked = dropout.rebuild(inputs, pd.DatetimeIndex([t]), config, stats,
                                 lambda w, s: dropout.drop(w, s, 3, columns)).iloc[0]
        kept = [name for name in masked.index if name not in dropout.source_features(config, source)
                and not name.startswith("navan_target") and name != "gap_flag"]
        pd.testing.assert_series_equal(masked[kept], frame.loc[t, kept], check_names=False)
        assert masked[dropout.source_features(config, source)].isna().any()


def test_last_value_fills_only_from_readings_before_the_gap(data):
    config, inputs, _ = data
    t = inputs.index[700]
    gap = 3
    changed = inputs.copy()
    changed.loc[t - gap * HOUR, "trim_level_m"] = np.nan          # hour just before the gap is missing
    expected = changed.loc[t - (gap + 1) * HOUR, "trim_level_m"]
    changed.loc[t - (gap - 1) * HOUR:t, "trim_level_m"] = 99.0      # values inside the gap must not be used
    changed.loc[changed.index > t, "trim_level_m"] = -99.0
    valid = {"trim_level_m": changed["trim_level_m"].dropna()}

    filled = dropout.fill_last(dropout.window(changed, t, config), t, gap, ["trim_level_m"], valid)

    assert (filled.loc[t - (gap - 1) * HOUR:t, "trim_level_m"] == expected).all()
    assert np.isnan(filled.loc[t - gap * HOUR, "trim_level_m"])
    assert dropout.last_before(pd.Series([1.0, 2.0], index=[t - 5 * HOUR, t]), t - 4 * HOUR) == 1.0
    assert np.isnan(dropout.last_before(pd.Series([2.0], index=[t]), t))


def test_abstain_and_coverage(data):
    config, inputs, frame = data
    settings = {(model, h): {"chosen_params": dict(zip(grid := config["models"][model]["grid"],
                                                        (values[0] for values in grid.values()))),
                             "features": list(config["features"]["sets"]["plus_era5"])}
                for model in config["dropout"]["models"] for h in config["evaluation"]["horizons_h"]}
    runs, times = dropout.run_experiment(frame, inputs, config, settings)

    assert len(times) == config["dropout"]["times"]
    test_first, test_last = block_bounds(len(frame), config["split_fractions"])["test"]
    assert (times >= frame.index[test_first]).all()
    for run in runs:
        m = run["metrics"]
        assert m["coverage"] == pytest.approx(m["issued"] / len(times))
        if run["fallback"] == "abstain":
            assert m["issued"] == 0 and m["coverage"] == 0.0 and m["rmse"] is None
    assert dropout.coverage(3, 4) == 0.75
    assert dropout.coverage(0, 0) == 0.0

    # the reduced models' choices ignore the test block
    first = block_bounds(len(frame), config["split_fractions"])["test"][0]
    shuffled = inputs.copy()
    shuffled.iloc[first:] = np.random.default_rng(4).permutation(shuffled.iloc[first:].to_numpy())
    changed, _ = build_features(shuffled, config)
    again, _ = dropout.run_experiment(changed, shuffled, config, settings)
    assert [run["chosen"] for run in again] == [run["chosen"] for run in runs]
