import math

import numpy as np
import pandas as pd
import pytest

from floodguard import uncertainty
from floodguard.deep_report import ALL_MODELS

SETTINGS = {"block_h": 168, "resamples": 200, "level": 0.95, "seed": 42}


def test_conformal_q_follows_the_finite_sample_rank():
    residuals = np.random.default_rng(0).permutation(np.arange(1.0, 20.0)) * np.where(np.arange(19) % 2, 1, -1)
    assert uncertainty.conformal_q(residuals, 0.90) == 18.0          # ceil(20 * 0.9) = 18th smallest
    assert uncertainty.conformal_q(np.arange(1.0, 101.0), 0.90) == 91.0   # ceil(101 * 0.9) = 91
    assert uncertainty.conformal_q([0.1, 0.2, 0.3, 0.4, 0.5], 0.90) == math.inf


def test_conformal_coverage_is_close_to_target_on_exchangeable_data():
    rng = np.random.default_rng(1)
    q = uncertainty.conformal_q(rng.standard_t(4, 5000), 0.90)
    test = rng.standard_t(4, 50000)
    assert np.mean(np.abs(test) <= q) == pytest.approx(0.90, abs=0.01)


def test_q_ignores_test_rows():
    times = pd.date_range("2024-01-01", periods=300, freq="1h", tz="UTC")
    blocks = {"train": ["2024-01-01T00:00:00Z", "2024-01-05T03:00:00Z"],
              "validation": ["2024-01-05T04:00:00Z", "2024-01-09T03:00:00Z"],
              "test": ["2024-01-09T04:00:00Z", "2024-01-13T11:00:00Z"]}
    rng = np.random.default_rng(2)
    rows = pd.DataFrame({"timestamp": times, "y_true": rng.normal(size=300), "y_pred": rng.normal(size=300)})
    q, n = uncertainty.run_q(rows, blocks, 0.9)

    changed = rows.copy()
    test = changed["timestamp"] >= pd.Timestamp(blocks["test"][0])
    changed.loc[test, ["y_true", "y_pred"]] = rng.uniform(-50, 50, (int(test.sum()), 2))
    assert uncertainty.run_q(changed, blocks, 0.9) == (q, n)
    assert n == 96


def test_resampled_blocks_are_contiguous_and_168_long():
    n = 1000
    idx = uncertainty.block_indices(n, 168, np.random.default_rng(3))
    assert len(idx) == n
    chunks = [idx[i:i + 168] for i in range(0, n, 168)]
    assert [len(c) for c in chunks] == [168] * 5 + [160]
    for chunk in chunks:
        assert (np.diff(chunk) == 1).all()
        assert 0 <= chunk[0] <= n - 168
    assert uncertainty.resamples(n, SETTINGS).shape == (200, n)


def shared(seed=4, n=900):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"y_true": rng.normal(31, 0.2, n)})
    for i, model in enumerate(ALL_MODELS):
        frame[model] = frame["y_true"] + rng.normal(0, 0.01 * (1 + i % 3), n)
    return {3: frame}


def test_bootstrap_with_the_same_seed_gives_the_same_intervals():
    first = uncertainty.bootstrap_table(shared(), SETTINGS)
    again = uncertainty.bootstrap_table(shared(), SETTINGS)
    pd.testing.assert_frame_equal(first, again)
    row = first[first["model"] == "ridge"].iloc[0]
    assert row["rmse_ci"][0] <= row["rmse"] <= row["rmse_ci"][1]
    assert first[first["model"] == "persistence"]["skill_ci"].item() == (0.0, 0.0)
