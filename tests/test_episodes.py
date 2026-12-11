import copy

import numpy as np
import pandas as pd
import pytest

from floodguard import episodes
from floodguard.config import load_config


def levels(values, start="2020-01-01T00:00Z"):
    index = pd.date_range(start, periods=len(values), freq="15min")
    return pd.DataFrame({"level_m": values, "quality_code": 31}, index=index)


def test_episode_rows_measure_changes_rain_and_gap_after():
    config = copy.deepcopy(load_config())
    config["clean"]["episodes"]["list"] = [{"start": "2020-01-02T00:30:00Z", "end": "2020-01-02T00:45:00Z"}]
    config["clean"]["episodes"]["trim_after_h"] = 1
    navan = levels([30.0] * 98 + [30.5, 30.9] + [np.nan] * 4 + [30.9], start="2020-01-01T00:00Z")
    trim = levels(list(np.linspace(50.0, 50.2, 105)), start="2020-01-01T00:00Z")
    hours = pd.date_range("2020-01-01T00:00Z", "2020-01-02T02:00Z", freq="1h")
    rain = pd.Series(0.5, index=hours)
    series = {"navan": navan, "trim": trim, "rain": rain, "era5": rain * 2}

    (row,) = episodes.episode_rows(series, config)

    assert row["navan_change"] == pytest.approx(0.9)
    assert row["navan_range"] == pytest.approx(0.9)
    assert row["trim_change"] == pytest.approx(trim["level_m"].iloc[99] - trim["level_m"].iloc[97])
    assert row["trim_change_after"] == pytest.approx(trim["level_m"].iloc[103] - trim["level_m"].iloc[99])
    # 24 hourly values ending at 2020-01-02 00:00, the hour that holds the start
    assert row["rain_24h"] == pytest.approx(12.0)
    assert row["era5_24h"] == pytest.approx(24.0)
    assert row["gap_after"] == pd.Timedelta(hours=1)
    assert episodes.describe_gap(row["gap_after"]) == "yes, 4 readings (1.00 h)"
