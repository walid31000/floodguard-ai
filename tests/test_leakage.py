"""No feature at time t may depend on hourly_inputs after t.

Runs on hourly_inputs from the database when it exists, otherwise on random
inputs over the study grid.
"""

import sqlite3

import numpy as np
import pandas as pd
import pytest

from floodguard.config import PROJECT_ROOT, load_config, study_grid
from floodguard.features import (block_bounds, build_features, feature_columns, input_columns,
                                 read_hourly_inputs, soil_train_stats)

CONFIG = load_config()
DATABASE = PROJECT_ROOT / CONFIG["paths"]["database"]


def stored_rows(table):
    if not DATABASE.exists():
        return 0
    conn = sqlite3.connect(DATABASE)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()


@pytest.fixture(scope="module")
def inputs():
    if stored_rows("hourly_inputs"):
        return read_hourly_inputs(CONFIG)
    grid = study_grid(CONFIG, "1h")
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0.4, 0.05, (len(grid), len(input_columns(CONFIG)))),
                        index=grid, columns=input_columns(CONFIG))


def block_starts(index):
    bounds = block_bounds(len(index), CONFIG["split_fractions"])
    # a point well inside each block
    return {block: index[first + (last - first) // 2] for block, (first, last) in bounds.items()}


def perturb_after(inputs, t0, seed):
    changed = inputs.copy()
    later = changed.index > t0
    rng = np.random.default_rng(seed)
    changed.loc[later] = rng.uniform(-100, 100, (int(later.sum()), changed.shape[1]))
    return changed


def assert_same(left, right):
    pd.testing.assert_frame_equal(left, right, check_freq=False)


@pytest.mark.parametrize("block", ["train", "validation", "test"])
def test_features_up_to_t0_ignore_inputs_after_t0(inputs, block):
    t0 = block_starts(inputs.index)[block]
    columns = [*feature_columns(CONFIG), "gap_flag"]
    original, stats = build_features(inputs, CONFIG)

    # train statistics held fixed: they are fitted once on the train block, not per hour
    changed, _ = build_features(perturb_after(inputs, t0, seed=1), CONFIG, soil_stats=stats)

    assert_same(original.loc[:t0, columns], changed.loc[:t0, columns])
    # the perturbation is real: features after t0 and targets before t0 do change
    assert not original.loc[original.index > t0, columns].equals(changed.loc[changed.index > t0, columns])
    assert not original.loc[:t0, "navan_target_3h"].equals(changed.loc[:t0, "navan_target_3h"])


@pytest.mark.parametrize("block", ["validation", "test"])
def test_features_up_to_t0_ignore_later_inputs_with_statistics_recomputed(inputs, block):
    t0 = block_starts(inputs.index)[block]
    columns = [*feature_columns(CONFIG), "gap_flag"]
    original, _ = build_features(inputs, CONFIG)

    changed, _ = build_features(perturb_after(inputs, t0, seed=2), CONFIG)

    assert_same(original.loc[:t0, columns], changed.loc[:t0, columns])


def test_targets_are_navan_level_three_and_six_hours_later(inputs):
    table, _ = build_features(inputs, CONFIG)
    navan = inputs["navan_level_m"]
    picks = [inputs.index[i] for i in (100, 20000, 40000, 50000)]

    for t in picks:
        for horizon in (3, 6):
            later = t + pd.Timedelta(hours=horizon)
            expected = navan[later]
            actual = table.loc[t, f"navan_target_{horizon}h"]
            assert (pd.isna(expected) and pd.isna(actual)) or actual == expected
    assert table["navan_target_6h"].iloc[-6:].isna().all()


def test_validation_and_test_values_do_not_change_train_z_scores(inputs):
    first_validation = block_bounds(len(inputs), CONFIG["split_fractions"])["validation"][0]
    t_last_train = inputs.index[first_validation - 1]
    original, stats = build_features(inputs, CONFIG)

    changed_inputs = perturb_after(inputs, t_last_train, seed=3)
    changed, changed_stats = build_features(changed_inputs, CONFIG)

    assert changed_stats == stats
    soil = [column for column in feature_columns(CONFIG) if column.startswith("soil_")]
    assert_same(original.loc[:t_last_train, soil], changed.loc[:t_last_train, soil])
    assert soil_train_stats(changed_inputs, CONFIG) == soil_train_stats(inputs, CONFIG)


def test_keys_are_unique_hourly_and_cover_the_grid(inputs):
    table, _ = build_features(inputs, CONFIG)
    grid = study_grid(CONFIG, "1h")

    assert table.index.is_unique
    assert table.index.equals(grid)
    assert (table.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()


@pytest.mark.skipif(stored_rows("hourly_features") == 0, reason="run python -m floodguard.features first")
def test_stored_hourly_features_keys():
    conn = sqlite3.connect(DATABASE)
    try:
        times = pd.to_datetime([row[0] for row in conn.execute(
            "SELECT timestamp_utc FROM hourly_features ORDER BY timestamp_utc")], utc=True)
    finally:
        conn.close()

    assert times.is_unique
    assert pd.DatetimeIndex(times).equals(study_grid(CONFIG, "1h"))
