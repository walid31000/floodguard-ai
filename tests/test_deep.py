import copy
import shutil
import sqlite3

import numpy as np
import pandas as pd
import pytest

from floodguard import deep
from floodguard.config import PROJECT_ROOT, load_config
from floodguard.deep_report import ALL_MODELS, common_comparison
from floodguard.features import block_bounds, build_features
from floodguard.train_eval import run_experiment as run_e1, store_runs, write_runs
from test_train_eval import small_config as small_e1_config, synthetic_inputs

CONFIG = load_config()


def small_config():
    config = small_e1_config()
    settings = config["deep"]
    settings["threads"] = 1
    for name, sizes in (("mlp", [8, 16]), ("lstm", [4, 8])):
        settings[name]["grid"]["hidden_size"] = sizes
        settings[name]["max_epochs"] = 6
        settings[name]["patience"] = 2
        settings[name]["batch_size"] = 64
    settings["lstm"]["window_h"] = 12
    return config


@pytest.fixture(scope="module")
def data():
    config = small_config()
    inputs = synthetic_inputs(config, hours=1200)
    frame, _ = build_features(inputs, config)
    return config, inputs, frame


@pytest.fixture(scope="module")
def experiment(data):
    config, inputs, frame = data
    runs, context = deep.run_experiment(frame, inputs, config)
    return runs, context


def test_lstm_window_uses_only_hours_up_to_t(data):
    config, inputs, _ = data
    window = config["deep"]["lstm"]["window_h"]
    t = 600
    channels = deep.sequence_channels(inputs, config).to_numpy(dtype=np.float32)
    before = deep.windows(channels, [t], window)

    changed = channels.copy()
    changed[t + 1:] = np.random.default_rng(0).uniform(-50, 50, changed[t + 1:].shape)
    after = deep.windows(changed, [t], window)

    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(before[0], channels[t - window + 1:t + 1])
    # one hour earlier is in the window, so changing it does change the input
    changed[t - window + 1] += 1.0
    assert not np.array_equal(deep.windows(changed, [t], window), before)


def test_lstm_rows_need_every_hour_of_the_window(data):
    config, inputs, _ = data
    channels = deep.sequence_channels(inputs, config)
    complete = deep.complete_windows(channels, 12)
    missing = channels.isna().any(axis=1).to_numpy()

    for t in range(len(channels)):
        assert complete[t] == (t >= 11 and not missing[t - 11:t + 1].any())


def test_scaling_statistics_come_from_the_train_block_only(data):
    config, inputs, frame = data
    train_end = block_bounds(len(frame), config["split_fractions"])["train"][1]
    channels = deep.sequence_channels(inputs, config).to_numpy()
    mean, std = deep.train_stats(channels, len(channels), config)

    changed = channels.copy()
    changed[train_end:] = 1e6
    mean_after, std_after = deep.train_stats(changed, len(changed), config)

    np.testing.assert_array_equal(mean, mean_after)
    np.testing.assert_array_equal(std, std_after)
    np.testing.assert_allclose(mean, np.nanmean(channels[:train_end], axis=0), atol=1e-12)

    _, _, scale = deep.prepare("mlp", frame, 3, config)
    later = frame.copy()
    later.iloc[train_end:, later.columns.get_loc("navan_target_3h")] += 5.0
    _, _, scale_after = deep.prepare("mlp", later, 3, config)
    assert scale == scale_after


def test_early_stopping_restores_the_best_validation_epoch(data):
    config, inputs, frame = data
    config = copy.deepcopy(config)
    config["deep"]["mlp"]["max_epochs"] = 12
    config["deep"]["mlp"]["patience"] = 3
    deep.configure_torch(config)
    data_, _, scale = deep.prepare("mlp", frame, 3, config)

    model, history, best_epoch, epochs, _ = deep.fit("mlp", 8, data_, scale, config)

    scores = [row["val_rmse"] for row in history]
    assert best_epoch == int(np.argmin(scores)) + 1
    assert epochs == len(history)
    assert epochs == config["deep"]["mlp"]["max_epochs"] or epochs - best_epoch == config["deep"]["mlp"]["patience"]
    validation = data_["validation"]
    y_pred = deep.to_level(deep.predict(model, validation["x"], 512), validation, scale)
    restored = float(np.sqrt(np.mean((y_pred - validation["y"].to_numpy()) ** 2)))
    assert restored == pytest.approx(scores[best_epoch - 1], rel=1e-9)


def test_same_seed_gives_same_metrics(data, experiment):
    config, inputs, frame = data
    runs, _ = experiment
    again, _ = deep.run_experiment(frame, inputs, config)

    for before, after in zip(runs, again):
        assert after["chosen"] == before["chosen"]
        assert after["metrics"]["best_epoch"] == before["metrics"]["best_epoch"]
        for block in ("validation", "test"):
            for key in ("rmse", "mae", "skill"):
                assert after["metrics"][block][key] == pytest.approx(before["metrics"][block][key], abs=1e-6)


def test_scrambled_test_block_changes_only_test_metrics(data, experiment):
    config, inputs, frame = data
    runs, _ = experiment
    first = block_bounds(len(frame), config["split_fractions"])["test"][0]
    rng = np.random.default_rng(7)
    inputs_changed = inputs.copy()
    inputs_changed.iloc[first:] = rng.uniform(0, 60, inputs_changed.iloc[first:].shape)
    frame_changed = frame.copy()
    values = [column for column in frame.columns if column != "gap_flag"]
    frame_changed.iloc[first:, frame.columns.get_indexer(values)] = rng.uniform(0, 60, (len(frame) - first, len(values)))

    again, _ = deep.run_experiment(frame_changed, inputs_changed, config)

    for before, after in zip(runs, again):
        assert after["chosen"] == before["chosen"]
        assert after["metrics"]["best_epoch"] == before["metrics"]["best_epoch"]
        assert after["metrics"]["validation"] == pytest.approx(before["metrics"]["validation"], rel=1e-9)
        assert after["metrics"]["test"]["rmse"] != pytest.approx(before["metrics"]["test"]["rmse"], rel=1e-6)


def test_common_rows_comparison_from_database(data, experiment, tmp_path):
    config, inputs, frame = data
    runs, context = experiment
    (tmp_path / "sql").mkdir()
    (tmp_path / "data").mkdir()
    shutil.copy(PROJECT_ROOT / config["paths"]["schema"], tmp_path / config["paths"]["schema"])
    e1_runs, e1_context = run_e1(frame, config, importance=False)
    write_runs(e1_runs, e1_context, config, root=tmp_path, commit="abc")
    store_runs(deep.SCENARIO, deep.records(runs, context, config), config, root=tmp_path, commit="abc")
    store_runs(deep.SCENARIO, deep.records(runs, context, config), config, root=tmp_path, commit="abc")

    conn = sqlite3.connect(tmp_path / config["paths"]["database"])
    try:
        frame_db = frame.copy()
        frame_db.index = frame_db.index.strftime("%Y-%m-%dT%H:%M:%SZ")
        frame_db.to_sql("hourly_features", conn, if_exists="replace", index_label="timestamp_utc")
        table, common = common_comparison(conn)
        e4_rows = conn.execute("SELECT COUNT(*) FROM model_runs WHERE scenario = 'E4'").fetchone()[0]
    finally:
        conn.close()

    assert e4_rows == 4
    assert list(table["model"].unique()) == list(ALL_MODELS)
    for horizon, n in common.items():
        part = table[table["horizon_h"] == horizon]
        assert (part["rows"] == n).all()
        test_rows = [len(run["predictions"]["test"]) for run in runs if run["horizon_h"] == horizon]
        assert n <= min(test_rows)
        assert part.loc[part["model"] == "persistence", "test_skill"].item() == 0.0
