"""Experiment E1: two baselines and three fitted models at each forecast horizon.

Run `python -m floodguard.train_eval`. It reads hourly_features, fits on the
train block, chooses parameters on validation RMSE, then predicts the test block
once with the chosen model. Every run is stored in model_runs, its validation
and test predictions in forecasts, and reports/results_e1.md is generated from
those tables.

Models predict the change navan_target_{h}h - navan_level_m_lag0h; predictions
are turned back into levels before any metric, so every metric is in metres of
level. A row at issue time t belongs to a block only when t + h is in the same
block (purging), has gap_flag = 0 and a target.

In forecasts, timestamp_utc is the issue time t; y_true and y_pred are Navan
levels at t + horizon_h.
"""

import argparse
import itertools
import json
import sqlite3
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from floodguard.availability import navan_events
from floodguard.config import PROJECT_ROOT, load_config
from floodguard.features import block_bounds

SCENARIO = "E1"
BASELINES = ("persistence", "upstream_rule")
FITTED = ("ridge", "rf", "hgb")
MODELS = BASELINES + FITTED
BLOCKS = ("train", "validation", "test")
LEVEL = "navan_level_m_lag0h"
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def read_features(config, root=PROJECT_ROOT):
    """hourly_features from the database, indexed by UTC issue time."""
    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        frame = pd.read_sql("SELECT * FROM hourly_features ORDER BY timestamp_utc", conn)
    finally:
        conn.close()
    if frame.empty:
        raise RuntimeError("hourly_features is empty; run python -m floodguard.features first")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("timestamp_utc"), utc=True), name="timestamp")
    return frame.astype(float)


def feature_list(config):
    return list(config["features"]["sets"][config["models"]["feature_set"]])


def high_water(frame, config):
    """Threshold and events from the availability report's own function, on the same Navan series."""
    return navan_events(frame[LEVEL], frame.index, config["events"], config["split_fractions"])


def block_times(index, config):
    return {block: (index[first], index[last - 1])
            for block, (first, last) in block_bounds(len(index), config["split_fractions"]).items()}


def split_rows(frame, horizon, config, usable=None, label="gap_flag"):
    """Issue times kept per block, and the row counts behind them.

    A row is purged when t + horizon falls outside its block, then dropped when
    it is not usable (by default gap_flag = 1) or the target is missing. usable
    is a boolean array over the rows of frame; label names it in the counts.
    """
    target = frame[f"navan_target_{horizon}h"]
    if usable is None:
        usable = frame["gap_flag"].to_numpy() == 0
    usable = np.asarray(usable, dtype=bool)
    kept, counts = {}, []
    for block, (first, last) in block_bounds(len(frame), config["split_fractions"]).items():
        inside = np.arange(first, last) + horizon < last
        gap = ~usable[first:last]
        missing = target.iloc[first:last].isna().to_numpy()
        keep = inside & ~gap & ~missing
        kept[block] = frame.index[first:last][keep]
        counts.append({"block": block, "horizon_h": horizon, "rows": last - first,
                       "purged": int((~inside).sum()), label: int((inside & gap).sum()),
                       "target_missing": int((inside & ~gap & missing).sum()), "kept": int(keep.sum())})
    return kept, counts


def change_target(part, horizon):
    """What the models predict: the target level minus the level at t."""
    return part[f"navan_target_{horizon}h"] - part[LEVEL]


def block_data(frame, kept, features, horizon):
    """Inputs, target level, level at t and change target for each block's kept rows."""
    data = {}
    for block, index in kept.items():
        part = frame.loc[index]
        data[block] = {"X": part[features], "y": part[f"navan_target_{horizon}h"], "level": part[LEVEL],
                       "change": change_target(part, horizon)}
    return data


def predict_level(estimator, part):
    return part["level"] + pd.Series(estimator.predict(part["X"]), index=part["X"].index)


def baseline_change(name, features, horizon):
    """Predicted change in Navan level over the horizon for the two fixed rules."""
    if name == "persistence":
        return pd.Series(0.0, index=features.index)
    if name == "upstream_rule":
        trim_now = features[LEVEL] + features["trim_minus_navan_m"]
        return trim_now - features[f"trim_level_m_lag{horizon}h"]
    raise ValueError(f"unknown baseline {name}")


def grid_points(grid):
    names = list(grid)
    return [dict(zip(names, values)) for values in itertools.product(*(grid[name] for name in names))]


def make_estimator(name, params, config):
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    seed = config["models"]["random_seed"]
    if name == "ridge":
        return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(**params))])
    if name == "rf":
        return RandomForestRegressor(n_estimators=config["models"]["rf"]["n_estimators"], random_state=seed,
                                     n_jobs=-1, **params)
    if name == "hgb":
        return HistGradientBoostingRegressor(random_state=seed, early_stopping=False, **params)
    raise ValueError(f"unknown model {name}")


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def skill(model_rmse, persistence_rmse):
    return 1.0 - model_rmse / persistence_rmse


def block_metrics(y_true, y_pred, persistence_pred, threshold):
    """Level metrics on one block; skill uses persistence on exactly these rows."""
    y_true, y_pred, persistence_pred = (np.asarray(v, dtype=float) for v in (y_true, y_pred, persistence_pred))
    high = y_true > threshold
    model_rmse, reference = rmse(y_true, y_pred), rmse(y_true, persistence_pred)
    return {
        "rows": int(len(y_true)),
        "rmse": model_rmse,
        "mae": mae(y_true, y_pred),
        "persistence_rmse": reference,
        "skill": skill(model_rmse, reference),
        "high_water_rows": int(high.sum()),
        "high_water_rmse": rmse(y_true[high], y_pred[high]) if high.any() else None,
    }


def peak_errors(issue_times, y_pred, horizon, observed, peaks, window_h):
    """Per observed peak: predicted peak level minus observed, and its time offset in hours.

    Predictions are placed at their target time t + horizon and searched within
    window_h of the observed peak; the earliest of equal maxima is taken.
    """
    predicted = pd.Series(np.asarray(y_pred, dtype=float),
                          index=pd.DatetimeIndex(issue_times) + pd.Timedelta(hours=horizon))
    window = pd.Timedelta(hours=window_h)
    rows = []
    for peak in peaks:
        near = predicted[(predicted.index >= peak - window) & (predicted.index <= peak + window)]
        row = {"peak_utc": peak.strftime(TIME_FORMAT), "observed_m": float(observed[peak]),
               "magnitude_error_m": None, "timing_error_h": None, "predictions": int(len(near))}
        if len(near):
            when = near.idxmax()
            row["magnitude_error_m"] = float(near[when] - observed[peak])
            row["timing_error_h"] = float((when - peak) / pd.Timedelta(hours=1))
        rows.append(row)
    return rows


def choose(name, train, validation, config):
    """Fit every grid point on train, score on validation level RMSE, keep the best.

    Only train and validation rows reach this function.
    """
    grid = config["models"][name]["grid"]
    results, best = [], None
    for params in grid_points(grid):
        estimator = make_estimator(name, params, config)
        estimator.fit(train["X"], train["change"])
        score = rmse(validation["y"], validation["level"] + estimator.predict(validation["X"]))
        results.append({"params": params, "validation_rmse": score})
        if best is None or score < best[0]:
            best = (score, params, estimator)
    return best[1], best[2], results


def permutation_top(estimator, validation, config):
    """Increase in validation RMSE (m) when each feature is shuffled, largest first."""
    from sklearn.inspection import permutation_importance

    result = permutation_importance(estimator, validation["X"], validation["change"],
                                    scoring="neg_root_mean_squared_error",
                                    n_repeats=config["models"]["permutation_repeats"],
                                    random_state=config["models"]["random_seed"])
    order = np.argsort(-result.importances_mean, kind="stable")
    return [{"feature": validation["X"].columns[i], "rmse_increase_m": float(result.importances_mean[i]),
             "std": float(result.importances_std[i])} for i in order]


def run_experiment(frame, config, importance=True):
    """Every model and horizon in memory. Returns (runs, context)."""
    features = feature_list(config)
    found = high_water(frame, config)
    threshold = found["threshold_m"]
    times = block_times(frame.index, config)
    test_first, test_last = times["test"]
    peaks = [p for p in pd.to_datetime(found["events"]).tz_localize("UTC") if test_first <= p <= test_last]
    observed = frame[LEVEL]

    runs, counts = [], []
    for horizon in config["evaluation"]["horizons_h"]:
        kept, horizon_counts = split_rows(frame, horizon, config)
        counts += horizon_counts
        data = block_data(frame, kept, features, horizon)

        for name in MODELS:
            chosen, grid_results, estimator, top = {}, [], None, None
            if name in FITTED:
                chosen, estimator, grid_results = choose(name, data["train"], data["validation"], config)
            # the test block is predicted here, once, after the choice above
            predictions, metrics = {}, {}
            for block in ("validation", "test"):
                part = data[block]
                change = (baseline_change(name, part["X"], horizon) if estimator is None
                          else pd.Series(estimator.predict(part["X"]), index=part["X"].index))
                y_pred = part["level"] + change
                predictions[block] = pd.DataFrame({"y_true": part["y"], "y_pred": y_pred})
                metrics[block] = block_metrics(part["y"], y_pred, part["level"], threshold)
            metrics["test"]["events"] = peak_errors(data["test"]["X"].index, predictions["test"]["y_pred"],
                                                    horizon, observed, peaks, config["models"]["peak_window_h"])
            if importance and name in ("rf", "hgb"):
                top = permutation_top(estimator, data["validation"], config)
                metrics["permutation_importance_validation"] = top
            runs.append({"model": name, "horizon_h": horizon, "chosen": chosen, "grid_results": grid_results,
                         "metrics": metrics, "predictions": predictions})

    context = {
        "threshold_m": threshold,
        "test_events": [p.strftime(TIME_FORMAT) for p in peaks],
        "blocks": {block: [first.strftime(TIME_FORMAT), last.strftime(TIME_FORMAT)]
                   for block, (first, last) in times.items()},
        "rows": counts,
        "features": features,
    }
    return runs, context


def run_config(run, context, config):
    """config_json of one model_runs row."""
    name = run["model"]
    payload = {
        "chosen_params": run["chosen"],
        "grid": config["models"][name]["grid"] if name in FITTED else None,
        "grid_results": run["grid_results"],
        "random_seed": config["models"]["random_seed"],
        "feature_set": config["models"]["feature_set"],
        "features": context["features"],
        "target": f"navan_target_{run['horizon_h']}h - {LEVEL}",
        "blocks": context["blocks"],
        "split_fractions": config["split_fractions"],
        "rows": [row for row in context["rows"] if row["horizon_h"] == run["horizon_h"]],
        "high_water_threshold_m": context["threshold_m"],
        "test_events": context["test_events"],
    }
    if name == "rf":
        payload["n_estimators"] = config["models"]["rf"]["n_estimators"]
    return payload


def git_commit(root=PROJECT_ROOT):
    """HEAD commit, with -dirty when a tracked file outside reports/ and data/ differs from HEAD.

    Generated outputs do not count, so a full rebuild at a clean commit records a clean hash throughout.
    """
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
        changed = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", ".", ":(exclude)reports", ":(exclude)data"],
                                 cwd=root, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    if changed.returncode not in (0, 1):
        return None
    return head + ("-dirty" if changed.returncode else "")


def write_runs(runs, context, config, root=PROJECT_ROOT, commit=None):
    """Replace every scenario E1 row of model_runs and forecasts in one transaction."""
    records = [{"model": run["model"], "horizon_h": run["horizon_h"], "feature_set": config["models"]["feature_set"],
                "config": run_config(run, context, config), "metrics": run["metrics"],
                "predictions": run["predictions"]} for run in runs]
    store_runs(SCENARIO, records, config, root, commit)


def store_runs(scenario, records, config, root=PROJECT_ROOT, commit=None):
    """Replace every row of one scenario in model_runs and forecasts in one transaction.

    Each record holds model, horizon_h, feature_set, config, metrics and
    predictions (frames of y_true and y_pred indexed by issue time). An
    optional key replaces the model name in the run_id.
    """
    created_at = datetime.now(timezone.utc).strftime(TIME_FORMAT)
    commit = git_commit(root) if commit is None else commit
    conn = sqlite3.connect(root / config["paths"]["database"], isolation_level=None)
    try:
        conn.executescript((root / config["paths"]["schema"]).read_text(encoding="utf-8"))
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN")
        conn.execute("DELETE FROM forecasts WHERE run_id IN (SELECT run_id FROM model_runs WHERE scenario = ?)",
                     (scenario,))
        conn.execute("DELETE FROM model_runs WHERE scenario = ?", (scenario,))
        for run in records:
            run_id = f"{scenario}_{run.get('key', run['model'])}_{run['horizon_h']}h"
            conn.execute(
                "INSERT INTO model_runs (run_id, created_at, git_commit, model, horizon_h, feature_set, scenario, "
                "config_json, metrics_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, created_at, commit, run["model"], run["horizon_h"], run["feature_set"],
                 scenario, json.dumps(run["config"]), json.dumps(run["metrics"])))
            for part in run["predictions"].values():
                conn.executemany(
                    "INSERT INTO forecasts (run_id, timestamp_utc, horizon_h, y_true, y_pred, lower, upper) "
                    "VALUES (?, ?, ?, ?, ?, NULL, NULL)",
                    zip(itertools.repeat(run_id), part.index.strftime(TIME_FORMAT), itertools.repeat(run["horizon_h"]),
                        part["y_true"].astype(float).tolist(), part["y_pred"].astype(float).tolist()))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def main():
    argparse.ArgumentParser(description="Run experiment E1 and write reports/results_e1.md.").parse_args()
    from floodguard import results_report

    config = load_config()
    started = time.perf_counter()
    frame = read_features(config)
    runs, context = run_experiment(frame, config)
    write_runs(runs, context, config)
    report = results_report.write(config)
    elapsed = time.perf_counter() - started
    print(f"scenario {SCENARIO}: {len(runs)} runs, high-water threshold {context['threshold_m']:.3f} m")
    print(f"{'model':<15}{'h':>3}{'val RMSE':>10}{'test RMSE':>11}{'test skill':>12}")
    for run in runs:
        val, test = run["metrics"]["validation"], run["metrics"]["test"]
        print(f"{run['model']:<15}{run['horizon_h']:>3}{val['rmse']:>10.4f}{test['rmse']:>11.4f}{test['skill']:>12.3f}")
    print(f"wrote {report.relative_to(PROJECT_ROOT)}, {elapsed:.1f} s")


if __name__ == "__main__":
    main()
