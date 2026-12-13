import numpy as np
import pytest

from floodguard import ablation
from floodguard.features import block_bounds
from test_train_eval import small_config, synthetic_frame


@pytest.fixture(scope="module")
def experiment():
    config = small_config()
    frame = synthetic_frame(config)
    runs, _ = ablation.run_experiment(frame, config)
    return config, frame, runs


def test_every_set_is_scored_on_identical_rows(experiment):
    config, _, runs = experiment
    for horizon in config["evaluation"]["horizons_h"]:
        part = [run for run in runs if run["horizon_h"] == horizon]
        assert len(part) == len(config["ablation"]["sets"]) * len(config["ablation"]["models"])
        for block in ("validation", "test"):
            first = part[0]["predictions"][block].index
            assert all(run["predictions"][block].index.equals(first) for run in part)
            assert all(run["metrics"][block]["rows"] == len(first) for run in part)


def test_sets_use_their_own_features(experiment):
    config, _, runs = experiment
    records = ablation.records(runs, {"threshold_m": 0.0, "blocks": {}}, config)
    for record in records:
        assert record["config"]["features"] == config["features"]["sets"][record["feature_set"]]
        assert record["key"] == f"{record['model']}_{record['feature_set']}"


def test_scrambled_test_block_leaves_choices_unchanged(experiment):
    config, frame, runs = experiment
    first = block_bounds(len(frame), config["split_fractions"])["test"][0]
    changed = frame.copy()
    columns = [c for c in frame.columns if c != "gap_flag"]
    rng = np.random.default_rng(3)
    changed.iloc[first:, frame.columns.get_indexer(columns)] = rng.permutation(changed.iloc[first:][columns].to_numpy())

    again, _ = ablation.run_experiment(changed, config)

    for before, after in zip(runs, again):
        assert after["chosen"] == before["chosen"]
        assert after["metrics"]["validation"]["rmse"] == pytest.approx(before["metrics"]["validation"]["rmse"],
                                                                        rel=1e-12)
