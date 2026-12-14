import copy
import json
import shutil
import sqlite3
import subprocess

import numpy as np
import pandas as pd
import pytest

from floodguard.config import PROJECT_ROOT, load_config
from floodguard.features import block_bounds, build_features, input_columns
from floodguard.results_report import memory_table, results_table
from floodguard.train_eval import (MODELS, SCENARIO, baseline_change, block_metrics, git_commit, mae, peak_errors, rmse,
                                   run_experiment, skill, split_rows, write_runs)

CONFIG = load_config()


def small_config():
    config = copy.deepcopy(CONFIG)
    models = config["models"]
    models["ridge"]["grid"] = {"alpha": [0.1, 10]}
    models["rf"]["n_estimators"] = 10
    models["rf"]["grid"] = {"max_depth": [None, 5], "min_samples_leaf": [5], "max_features": [1.0]}
    models["hgb"]["grid"] = {"learning_rate": [0.1], "max_iter": [20, 40], "max_leaf_nodes": [15],
                             "min_samples_leaf": [20]}
    models["permutation_repeats"] = 2
    return config


def synthetic_frame(config, hours=2000, seed=0):
    """Feature table built by floodguard.features from smooth random inputs, with a few gaps."""
    table, _ = build_features(synthetic_inputs(config, hours, seed), config)
    return table


def synthetic_inputs(config, hours=2000, seed=0):
    """hourly_inputs-shaped frame: rain drives both levels, Navan about 10 h behind, a short Navan gap."""
    index = pd.date_range("2020-01-01", periods=hours, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    rain = np.clip(rng.gamma(0.3, 1.5, hours) - 0.3, 0, None)
    wet = np.convolve(rain, np.exp(-np.arange(96) / 30.0), mode="full")[:hours]
    inputs = pd.DataFrame(index=index)
    inputs["navan_level_m"] = 31 + 0.02 * np.concatenate([[0] * 10, wet[:-10]]) + rng.normal(0, 0.002, hours)
    inputs["trim_level_m"] = 52 + 0.03 * wet + rng.normal(0, 0.002, hours)
    inputs["dunsany_rain_mm"] = rain
    for point in config["openmeteo"]["points"]:
        inputs[f"{point}_precip_mm"] = rain * rng.uniform(0.8, 1.2)
        inputs[f"{point}_soil_0_7cm"] = 0.35 + 0.002 * wet + rng.normal(0, 0.005, hours)
        inputs[f"{point}_soil_7_28cm"] = 0.35 + 0.001 * wet + rng.normal(0, 0.005, hours)
    inputs.iloc[500:505, 0] = np.nan
    return inputs[input_columns(config)]


@pytest.fixture(scope="module")
def experiment():
    config = small_config()
    frame = synthetic_frame(config)
    runs, context = run_experiment(frame, config)
    return config, frame, runs, context


def assert_close(left, right):
    """Equal up to the last bits; rf sums its trees in parallel threads, in no fixed order."""
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_close(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_close(a, b)
    elif isinstance(left, float):
        assert left == pytest.approx(right, rel=1e-12, abs=1e-15)
    else:
        assert left == right


def by_feature(metrics):
    """Permutation importance keyed by feature: features tied near zero may swap places between runs."""
    metrics = dict(metrics)
    if "permutation_importance_validation" in metrics:
        metrics["permutation_importance_validation"] = {
            row["feature"]: row for row in metrics["permutation_importance_validation"]}
    return metrics


def by_name(runs, model, horizon):
    return next(run for run in runs if run["model"] == model and run["horizon_h"] == horizon)


def test_purging_keeps_no_row_whose_target_leaves_its_block():
    config = small_config()
    frame = synthetic_frame(config)
    bounds = block_bounds(len(frame), config["split_fractions"])
    for horizon in config["evaluation"]["horizons_h"]:
        kept, counts = split_rows(frame, horizon, config)
        for block, (first, last) in bounds.items():
            positions = frame.index.get_indexer(kept[block])
            assert positions.min() >= first
            assert (positions + horizon < last).all()
            assert (frame.loc[kept[block], "gap_flag"] == 0).all()
            assert frame.loc[kept[block], f"navan_target_{horizon}h"].notna().all()
        assert [row["purged"] for row in counts] == [horizon] * 3


def test_persistence_predicts_the_current_level_with_zero_skill(experiment):
    _, frame, runs, _ = experiment
    for horizon in (3, 6):
        run = by_name(runs, "persistence", horizon)
        for block in ("validation", "test"):
            part = run["predictions"][block]
            np.testing.assert_array_equal(part["y_pred"].to_numpy(), frame.loc[part.index, "navan_level_m_lag0h"])
            assert run["metrics"][block]["skill"] == 0.0


def test_upstream_rule_is_trim_change_over_the_horizon():
    features = pd.DataFrame({
        "navan_level_m_lag0h": [31.0, 31.5],
        "trim_minus_navan_m": [21.0, 21.2],
        "trim_level_m_lag3h": [51.9, 52.5],
        "trim_level_m_lag6h": [51.5, 52.0],
    })

    np.testing.assert_allclose(baseline_change("upstream_rule", features, 3), [0.1, 0.2])
    np.testing.assert_allclose(baseline_change("upstream_rule", features, 6), [0.5, 0.7])
    np.testing.assert_array_equal(baseline_change("persistence", features, 3), [0.0, 0.0])


def test_metric_functions_on_known_values():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 3.0, 6.0])
    persistence = np.array([0.0, 1.0, 2.0, 3.0])

    assert rmse(y_true, y_pred) == pytest.approx(1.0)
    assert mae(y_true, y_pred) == pytest.approx(0.5)
    assert skill(0.5, 2.0) == pytest.approx(0.75)
    metrics = block_metrics(y_true, y_pred, persistence, threshold=2.5)
    assert metrics["persistence_rmse"] == pytest.approx(1.0)
    assert metrics["skill"] == pytest.approx(0.0)
    assert metrics["high_water_rows"] == 2
    assert metrics["high_water_rmse"] == pytest.approx(np.sqrt(2.0))


def test_peak_errors_use_target_time_and_window():
    times = pd.date_range("2025-03-01", periods=10, freq="1h", tz="UTC")
    observed = pd.Series(np.arange(10.0) + 10, index=times + pd.Timedelta(hours=3))
    peak = times[5] + pd.Timedelta(hours=3)
    y_pred = np.array([0, 0, 0, 0, 1, 9, 2, 0, 0, 0], dtype=float) + 10

    errors = peak_errors(times, y_pred, 3, observed, [peak], window_h=2)

    assert errors[0]["magnitude_error_m"] == pytest.approx(19 - 15)
    assert errors[0]["timing_error_h"] == 0.0
    assert errors[0]["predictions"] == 5


def test_results_table_from_database_equals_metrics_in_memory(experiment, tmp_path):
    config, _, runs, context = experiment
    (tmp_path / "sql").mkdir()
    shutil.copy(PROJECT_ROOT / config["paths"]["schema"], tmp_path / config["paths"]["schema"])
    (tmp_path / "data").mkdir()

    write_runs(runs, context, config, root=tmp_path, commit="abc")
    write_runs(runs, context, config, root=tmp_path, commit="abc")

    conn = sqlite3.connect(tmp_path / config["paths"]["database"])
    try:
        stored = results_table(conn)
        count = conn.execute("SELECT COUNT(*) FROM model_runs WHERE scenario = ?", (SCENARIO,)).fetchone()[0]
        forecasts = conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]
    finally:
        conn.close()
    pd.testing.assert_frame_equal(stored, memory_table(runs), rtol=1e-12)
    assert count == len(MODELS) * 2
    assert forecasts == sum(len(part) for run in runs for part in run["predictions"].values())


def test_same_seed_gives_same_metrics(experiment):
    config, frame, runs, _ = experiment
    again, _ = run_experiment(frame, config)
    assert_close([by_feature(run["metrics"]) for run in runs], [by_feature(run["metrics"]) for run in again])
    assert [run["chosen"] for run in runs] == [run["chosen"] for run in again]


def test_test_block_rows_do_not_reach_fitting_or_choice(experiment):
    config, frame, runs, _ = experiment
    first = block_bounds(len(frame), config["split_fractions"])["test"][0]
    changed = frame.copy()
    values = [column for column in changed.columns if column != "gap_flag"]
    rng = np.random.default_rng(5)
    changed.iloc[first:, changed.columns.get_indexer(values)] = rng.uniform(0, 100, (len(changed) - first, len(values)))

    again, _ = run_experiment(changed, config, importance=False)

    for before, after in zip(runs, again):
        assert after["chosen"] == before["chosen"]
        assert_close(after["grid_results"], before["grid_results"])
        assert_close(after["metrics"]["validation"], before["metrics"]["validation"])
        assert after["metrics"]["test"]["rmse"] != before["metrics"]["test"]["rmse"]


def stored_e1():
    path = PROJECT_ROOT / CONFIG["paths"]["database"]
    if not path.exists():
        return 0
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT COUNT(*) FROM model_runs WHERE scenario = ?", (SCENARIO,)).fetchone()[0]
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()


@pytest.mark.skipif(stored_e1() == 0, reason="run python -m floodguard.train_eval first")
def test_stored_e1_table_matches_stored_metrics():
    conn = sqlite3.connect(PROJECT_ROOT / CONFIG["paths"]["database"])
    try:
        table = results_table(conn)
        stored = {(model, horizon): json.loads(metrics) for model, horizon, metrics in conn.execute(
            "SELECT model, horizon_h, metrics_json FROM model_runs WHERE scenario = ?", (SCENARIO,))}
    finally:
        conn.close()
    assert len(table) == len(MODELS) * len(CONFIG["evaluation"]["horizons_h"])
    for row in table.itertuples():
        metrics = stored[(row.model, row.horizon_h)]
        assert row.val_rmse == pytest.approx(metrics["validation"]["rmse"], rel=1e-12)
        assert row.test_rmse == pytest.approx(metrics["test"]["rmse"], rel=1e-12)
        assert row.test_skill == pytest.approx(metrics["test"]["skill"], rel=1e-9, abs=1e-12)


def test_git_commit_ignores_reports_and_data(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    for name in ("src/floodguard/a.py", "reports/r.md", "reports/figures/f.png", "data/manifest.csv"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x\n")
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "first")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()

    assert git_commit(tmp_path) == head
    for name in ("reports/r.md", "reports/figures/f.png", "data/manifest.csv"):
        (tmp_path / name).write_text("changed\n")
    assert git_commit(tmp_path) == head
    (tmp_path / "src/floodguard/a.py").write_text("changed\n")
    assert git_commit(tmp_path) == head + "-dirty"
