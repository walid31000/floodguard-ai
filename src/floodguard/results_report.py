"""reports/results_e1.md and its event figure, built only from the database.

The E1 table is recomputed from the forecasts rows; parameters, grid scores,
event errors and permutation importance come from model_runs.
"""

import json
import sqlite3

import numpy as np
import pandas as pd

from floodguard.config import PROJECT_ROOT
from floodguard.train_eval import LEVEL, MODELS, SCENARIO, block_metrics

TABLE_COLUMNS = ["model", "horizon_h", "val_rmse", "test_rmse", "test_mae", "test_skill", "test_high_water_rmse"]
COLOURS = {"persistence": "0.5", "upstream_rule": "tab:orange", "ridge": "tab:green", "rf": "tab:purple",
           "hgb": "tab:red"}


def load_runs(conn, scenario=SCENARIO, order=MODELS):
    runs = pd.read_sql("SELECT * FROM model_runs WHERE scenario = ?", conn, params=(scenario,))
    if runs.empty:
        raise RuntimeError(f"no {scenario} rows in model_runs; run its command first")
    runs["config"] = runs.pop("config_json").map(json.loads)
    runs["metrics"] = runs.pop("metrics_json").map(json.loads)
    runs["order"] = runs["model"].map(order.index)
    return runs.sort_values(["horizon_h", "order"]).reset_index(drop=True)


def load_forecasts(conn, scenario=SCENARIO):
    frame = pd.read_sql("SELECT f.run_id, f.timestamp_utc, f.horizon_h, f.y_true, f.y_pred FROM forecasts f "
                        "JOIN model_runs m ON m.run_id = f.run_id WHERE m.scenario = ?", conn, params=(scenario,))
    frame["timestamp"] = pd.to_datetime(frame.pop("timestamp_utc"), utc=True)
    return frame


def block_of(times, blocks):
    labels = pd.Series(None, index=range(len(times)), dtype=object)
    for block, (first, last) in blocks.items():
        inside = (times >= pd.Timestamp(first)) & (times <= pd.Timestamp(last))
        labels[np.asarray(inside)] = block
    return labels.to_numpy()


def results_table(conn, scenario=SCENARIO):
    """E1 table recomputed from the stored forecasts, one row per model and horizon."""
    runs = load_runs(conn, scenario)
    forecasts = load_forecasts(conn, scenario)
    rows = []
    for _, run in runs.iterrows():
        blocks = run["config"]["blocks"]
        threshold = run["config"]["high_water_threshold_m"]
        persistence_id = runs.loc[(runs["model"] == "persistence") & (runs["horizon_h"] == run["horizon_h"]),
                                  "run_id"].item()
        metrics = {}
        for block in ("validation", "test"):
            def part(run_id):
                rows_ = forecasts[forecasts["run_id"] == run_id]
                rows_ = rows_[block_of(rows_["timestamp"], blocks) == block]
                return rows_.set_index("timestamp").sort_index()
            own, reference = part(run["run_id"]), part(persistence_id)
            if not own.index.equals(reference.index):
                raise RuntimeError(f"{run['run_id']} and persistence differ in {block} rows")
            metrics[block] = block_metrics(own["y_true"], own["y_pred"], reference["y_pred"], threshold)
        rows.append({"model": run["model"], "horizon_h": int(run["horizon_h"]),
                     "val_rmse": metrics["validation"]["rmse"], "test_rmse": metrics["test"]["rmse"],
                     "test_mae": metrics["test"]["mae"], "test_skill": metrics["test"]["skill"],
                     "test_high_water_rmse": metrics["test"]["high_water_rmse"]})
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def memory_table(runs):
    """The same table from in-memory runs of floodguard.train_eval.run_experiment."""
    rows = [{"model": run["model"], "horizon_h": run["horizon_h"],
             "val_rmse": run["metrics"]["validation"]["rmse"], "test_rmse": run["metrics"]["test"]["rmse"],
             "test_mae": run["metrics"]["test"]["mae"], "test_skill": run["metrics"]["test"]["skill"],
             "test_high_water_rmse": run["metrics"]["test"]["high_water_rmse"]} for run in runs]
    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    table["order"] = table["model"].map(MODELS.index)
    return table.sort_values(["horizon_h", "order"]).drop(columns="order").reset_index(drop=True)


def fmt(value, digits=4):
    return "-" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def table_lines(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def params_text(params):
    return ", ".join(f"{key}={value}" for key, value in params.items()) or "none (no fitting)"


def event_figure(conn, runs, config, root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    events = runs["config"].iloc[0]["test_events"]
    if not events:
        return None, None
    observed = pd.read_sql(f"SELECT timestamp_utc, {LEVEL} FROM hourly_features ORDER BY timestamp_utc", conn)
    observed = observed.set_index(pd.to_datetime(observed.pop("timestamp_utc"), utc=True))[LEVEL]
    peaks = pd.to_datetime(events, utc=True)
    peak = observed.reindex(peaks).idxmax()
    span = pd.Timedelta(hours=config["models"]["figure_window_h"])
    forecasts = load_forecasts(conn)

    horizons = sorted(runs["horizon_h"].unique())
    fig, axes = plt.subplots(len(horizons), 1, figsize=(13, 4 * len(horizons)), sharex=True, layout="constrained")
    for ax, horizon in zip(np.atleast_1d(axes), horizons):
        window = observed[peak - span:peak + span]
        ax.plot(window.index, window.to_numpy(), color="black", linewidth=2, label="observed Navan level")
        for _, run in runs[runs["horizon_h"] == horizon].iterrows():
            rows = forecasts[forecasts["run_id"] == run["run_id"]].set_index("timestamp").sort_index()
            rows.index = rows.index + pd.Timedelta(hours=int(horizon))   # plotted at target time
            rows = rows[peak - span:peak + span]
            ax.plot(rows.index, rows["y_pred"].to_numpy(), color=COLOURS[run["model"]], linewidth=1,
                    label=run["model"])
        ax.axvline(peak, color="tab:red", linestyle="--", linewidth=0.8)
        ax.set_ylabel("Navan level (m OD)")
        ax.set_title(f"{horizon} h ahead, predictions plotted at the time they forecast", fontsize=10)
        ax.legend(loc="upper left", fontsize=8, ncols=3)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[-1].set_xlabel("UTC")
    fig.suptitle(f"Largest test block event, Navan peak {peak:%Y-%m-%d %H:%M} UTC, "
                 f"{config['models']['figure_window_h']} h either side")
    target = root / config["paths"]["reports_dir"] / "figures" / "e1_event.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target, (peak, float(observed[peak]))


def write(config, root=PROJECT_ROOT):
    """Write reports/results_e1.md and reports/figures/e1_event.png from the database."""
    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        runs = load_runs(conn)
        table = results_table(conn)
        figure, peak = event_figure(conn, runs, config, root)
    finally:
        conn.close()

    first = runs.iloc[0]
    settings = first["config"]
    lines = [
        "# Experiment E1",
        "",
        "Generated by `python -m floodguard.train_eval` from the model_runs and forecasts tables "
        f"(scenario {SCENARIO}). Runs created {first['created_at']} at commit {first['git_commit']}.",
        "",
        f"Features: the {settings['feature_set']} set, {len(settings['features'])} columns of hourly_features. "
        f"Models predict navan_target_h minus {LEVEL}; predictions are converted back to level before any metric, "
        "and every metric is in metres of level. Skill is 1 - RMSE / RMSE of persistence on the same rows.",
        "",
        "Blocks: " + "; ".join(f"{block} {start[:16].replace('T', ' ')} to {end[:16].replace('T', ' ')}"
                                 for block, (start, end) in settings["blocks"].items()) + " UTC. "
        "A row at issue time t is kept in a block only when t + h is in the same block, gap_flag = 0 and the "
        "target exists.",
        "",
        "All fitting uses the train block. Parameters were chosen on validation RMSE. The test block was "
        "predicted once, with the chosen parameters, after the choice was made; no test result fed back into "
        "any choice.",
        "",
        "## Rows per block and horizon",
        "",
    ]
    counts = [row for _, run in runs[runs["model"] == "persistence"].iterrows() for row in run["config"]["rows"]]
    lines += table_lines(["block", "horizon (h)", "rows", "purged (t + h in next block)", "gap_flag = 1",
                          "target missing", "kept"],
                         [(r["block"], r["horizon_h"], r["rows"], r["purged"], r["gap_flag"], r["target_missing"],
                           r["kept"]) for r in counts])

    lines += ["", "## Results", "",
              f"High-water rows: observed target above {settings['high_water_threshold_m']:.3f} m OD, the 95th "
              "percentile of the train block from the availability report's event function.", ""]
    lines += table_lines(["model", "horizon (h)", "val RMSE (m)", "test RMSE (m)", "test MAE (m)", "test skill",
                          "test high-water RMSE (m)"],
                         [(r.model, r.horizon_h, fmt(r.val_rmse), fmt(r.test_rmse), fmt(r.test_mae),
                           fmt(r.test_skill, 3), fmt(r.test_high_water_rmse)) for r in table.itertuples()])

    lines += ["", "## Test block events", "",
              f"For each test block event, the highest prediction within {config['models']['peak_window_h']} h of "
              "the observed peak, placed at the time it forecasts. Magnitude error is predicted minus observed "
              "peak; timing error is predicted minus observed peak time (negative is early).", ""]
    event_rows = []
    for _, run in runs.iterrows():
        for event in run["metrics"]["test"]["events"]:
            event_rows.append((event["peak_utc"][:16].replace("T", " "), fmt(event["observed_m"], 3), run["model"],
                               run["horizon_h"], fmt(event["magnitude_error_m"], 3),
                               fmt(event["timing_error_h"], 0)))
    lines += table_lines(["observed peak (UTC)", "peak (m OD)", "model", "horizon (h)", "magnitude error (m)",
                          "timing error (h)"], event_rows) if event_rows else ["No test block events."]

    lines += ["", "## Chosen parameters", ""]
    lines += table_lines(["model", "horizon (h)", "chosen", "val RMSE (m)"],
                         [(run["model"], run["horizon_h"], params_text(run["config"]["chosen_params"]),
                           fmt(run["metrics"]["validation"]["rmse"])) for _, run in runs.iterrows()])
    lines += ["", f"Random seed {settings['random_seed']}; rf uses n_estimators "
              f"{config['models']['rf']['n_estimators']}; hgb runs without early stopping.", ""]
    for name in ("ridge", "rf", "hgb"):
        lines += [f"### {name} grid, validation RMSE (m)", ""]
        parts = runs[runs["model"] == name]
        horizons = parts["horizon_h"].tolist()
        results = [run["config"]["grid_results"] for _, run in parts.iterrows()]
        keys = list(results[0][0]["params"])
        grid_rows = []
        for i, point in enumerate(results[0]):
            grid_rows.append([point["params"][key] for key in keys] + [fmt(result[i]["validation_rmse"])
                                                                         for result in results])
        lines += table_lines(keys + [f"{h} h" for h in horizons], grid_rows) + [""]

    lines += ["## Permutation importance (validation)", "",
              "Increase in validation RMSE (m) when one feature is shuffled, mean of "
              f"{config['models']['permutation_repeats']} repeats, for the chosen rf and hgb. Top 10 each.", ""]
    for horizon in sorted(runs["horizon_h"].unique()):
        tops = {name: runs[(runs["model"] == name) & (runs["horizon_h"] == horizon)]["metrics"].item()
                ["permutation_importance_validation"][:10] for name in ("hgb", "rf")}
        lines += [f"### {horizon} h", ""]
        lines += table_lines(["rank", "hgb feature", "hgb increase (m)", "rf feature", "rf increase (m)"],
                             [(i + 1, tops["hgb"][i]["feature"], fmt(tops["hgb"][i]["rmse_increase_m"]),
                               tops["rf"][i]["feature"], fmt(tops["rf"][i]["rmse_increase_m"]))
                              for i in range(min(10, len(tops["hgb"]), len(tops["rf"])))]) + [""]

    lines += ["## Largest test block event", ""]
    if figure is None:
        lines += ["No test block event."]
    else:
        lines += ["![E1 event](figures/e1_event.png)", "",
                  f"Navan peak {peak[1]:.3f} m OD at {peak[0]:%Y-%m-%d %H:%M} UTC, observed level and the five "
                  "models' test predictions at each horizon."]
    target = root / config["paths"]["reports_dir"] / "results_e1.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
