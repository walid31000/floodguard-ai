"""reports/results_e4.md and its figures, built only from the database.

The comparison uses the test-block issue times that all seven models (five
from E1, two from E4) predicted at a horizon, and recomputes every metric from
the forecasts rows. Persistence on those rows is the E1 persistence run.
"""

import sqlite3

import numpy as np
import pandas as pd

from floodguard.config import PROJECT_ROOT
from floodguard.results_report import COLOURS, block_of, fmt, load_forecasts, load_runs, table_lines
from floodguard.train_eval import LEVEL, MODELS as E1_MODELS, SCENARIO as E1, block_metrics

E4 = "E4"
DEEP_MODELS = ("mlp", "lstm")
ALL_MODELS = E1_MODELS + DEEP_MODELS
DEEP_COLOURS = {"mlp": "tab:blue", "lstm": "tab:brown"}
COMPARISON_COLUMNS = ["model", "horizon_h", "rows", "test_rmse", "test_mae", "test_skill", "high_water_rows",
                      "test_high_water_rmse"]


def load_all(conn):
    runs = pd.concat([load_runs(conn, E1), load_runs(conn, E4, order=DEEP_MODELS)], ignore_index=True)
    forecasts = pd.concat([load_forecasts(conn, E1), load_forecasts(conn, E4)], ignore_index=True)
    return runs, forecasts


def block_rows(runs, forecasts, run_id, block):
    blocks = runs.loc[runs["run_id"] == run_id, "config"].item()["blocks"]
    rows = forecasts[forecasts["run_id"] == run_id]
    return rows[block_of(rows["timestamp"], blocks) == block].set_index("timestamp").sort_index()


def run_id_of(runs, model, horizon):
    return runs.loc[(runs["model"] == model) & (runs["horizon_h"] == horizon), "run_id"].item()


def common_rows(conn):
    """Per horizon, the test issue times all seven models predicted: y_true and one column per model.

    Returns (frames by horizon, high-water threshold).
    """
    runs, forecasts = load_all(conn)
    threshold = runs.loc[runs["model"] == "persistence", "config"].iloc[0]["high_water_threshold_m"]
    shared = {}
    for horizon in sorted(runs["horizon_h"].unique()):
        parts = {model: block_rows(runs, forecasts, run_id_of(runs, model, horizon), "test") for model in ALL_MODELS}
        common = parts["persistence"].index
        for part in parts.values():
            common = common.intersection(part.index)
        frame = pd.DataFrame({"y_true": parts["persistence"].loc[common, "y_true"]})
        for model in ALL_MODELS:
            part = parts[model].loc[common]
            if not np.allclose(part["y_true"].to_numpy(), frame["y_true"].to_numpy()):
                raise RuntimeError(f"{model} {horizon} h has different observed targets on the common rows")
            frame[model] = part["y_pred"]
        shared[int(horizon)] = frame
    return shared, threshold


def common_comparison(conn):
    """Test metrics of all seven models on the issue times they share, per horizon.

    Returns (table, common row counts per horizon).
    """
    rows, common_counts = [], {}
    shared, threshold = common_rows(conn)
    for horizon, frame in shared.items():
        common_counts[horizon] = len(frame)
        for model in ALL_MODELS:
            m = block_metrics(frame["y_true"], frame[model], frame["persistence"], threshold)
            rows.append({"model": model, "horizon_h": int(horizon), "rows": m["rows"], "test_rmse": m["rmse"],
                         "test_mae": m["mae"], "test_skill": m["skill"], "high_water_rows": m["high_water_rows"],
                         "test_high_water_rmse": m["high_water_rmse"]})
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS), common_counts


def own_rows(conn):
    """Each E4 model on its full validation and test rows; persistence is the level at t from hourly_features."""
    runs, forecasts = load_all(conn)
    level = pd.read_sql(f"SELECT timestamp_utc, {LEVEL} FROM hourly_features", conn)
    level = level.set_index(pd.to_datetime(level.pop("timestamp_utc"), utc=True))[LEVEL]
    threshold = runs.loc[runs["model"] == "persistence", "config"].iloc[0]["high_water_threshold_m"]
    rows = []
    for _, run in runs[runs["scenario"] == E4].iterrows():
        for block in ("validation", "test"):
            part = block_rows(runs, forecasts, run["run_id"], block)
            m = block_metrics(part["y_true"], part["y_pred"], level.reindex(part.index), threshold)
            rows.append({"model": run["model"], "horizon_h": int(run["horizon_h"]), "block": block, **m})
    return pd.DataFrame(rows)


def row_counts(conn):
    runs, forecasts = load_all(conn)
    rows = []
    for _, run in runs.iterrows():
        counts = {block: len(block_rows(runs, forecasts, run["run_id"], block)) for block in ("validation", "test")}
        rows.append((run["scenario"], run["model"], int(run["horizon_h"]), counts["validation"], counts["test"]))
    return rows


def training_figure(runs, config, root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    deep = runs[runs["scenario"] == E4]
    horizons = sorted(deep["horizon_h"].unique())
    fig, axes = plt.subplots(len(DEEP_MODELS), len(horizons), figsize=(12, 7), layout="constrained", squeeze=False)
    for i, model in enumerate(DEEP_MODELS):
        for j, horizon in enumerate(horizons):
            ax = axes[i][j]
            metrics = deep[(deep["model"] == model) & (deep["horizon_h"] == horizon)]["metrics"].item()
            history = pd.DataFrame(metrics["history"])
            ax.plot(history["epoch"], history["train_loss"], color="tab:blue", label="train")
            ax.plot(history["epoch"], history["val_loss"], color="tab:orange", label="validation")
            ax.axvline(metrics["best_epoch"], color="tab:red", linestyle="--", linewidth=1,
                       label=f"best epoch {metrics['best_epoch']}")
            ax.set_yscale("log")
            hidden = deep[(deep["model"] == model) & (deep["horizon_h"] == horizon)]["config"].item()["chosen_params"]
            ax.set_title(f"{model}, {horizon} h, hidden size {hidden['hidden_size']}", fontsize=10)
            ax.set_xlabel("epoch")
            ax.set_ylabel("MSE of scaled change")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
    fig.suptitle("E4 training curves of the chosen networks (loss on the train-scaled target)")
    return save(fig, root / config["paths"]["reports_dir"] / "figures" / "e4_training_curves.png")


def event_figure(conn, runs, forecasts, config, root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = config["deep"]["figures"]
    peak = pd.Timestamp(settings["event_peak_utc"])
    span = pd.Timedelta(hours=settings["event_window_h"])
    observed = pd.read_sql(f"SELECT timestamp_utc, {LEVEL} FROM hourly_features", conn)
    observed = observed.set_index(pd.to_datetime(observed.pop("timestamp_utc"), utc=True))[LEVEL].sort_index()
    horizons = sorted(runs["horizon_h"].unique())
    fig, axes = plt.subplots(len(horizons), 1, figsize=(13, 4 * len(horizons)), sharex=True, layout="constrained")
    for ax, horizon in zip(np.atleast_1d(axes), horizons):
        window = observed[peak - span:peak + span]
        ax.plot(window.index, window.to_numpy(), color="black", linewidth=2, label="observed Navan level")
        for model in settings["event_models"]:
            rows = forecasts[forecasts["run_id"] == run_id_of(runs, model, horizon)].set_index("timestamp").sort_index()
            rows.index = rows.index + pd.Timedelta(hours=int(horizon))   # plotted at target time
            rows = rows[peak - span:peak + span]
            ax.plot(rows.index, rows["y_pred"].to_numpy(), linewidth=1, label=model,
                    color={**COLOURS, **DEEP_COLOURS}[model])
        ax.axvline(peak, color="tab:red", linestyle="--", linewidth=0.8)
        ax.set_ylabel("Navan level (m OD)")
        ax.set_title(f"{horizon} h ahead, predictions plotted at the time they forecast", fontsize=10)
        ax.legend(loc="upper left", fontsize=8, ncols=3)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[-1].set_xlabel("UTC")
    fig.suptitle(f"Test block event, Navan peak {peak:%Y-%m-%d %H:%M} UTC ({float(observed[peak]):.3f} m OD), "
                 f"{settings['event_window_h']} h either side")
    return save(fig, root / config["paths"]["reports_dir"] / "figures" / "e4_event.png")


def save(fig, target):
    import matplotlib.pyplot as plt

    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target


def write(config, root=PROJECT_ROOT):
    """Write reports/results_e4.md and its two figures from the database."""
    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        runs, forecasts = load_all(conn)
        comparison, common = common_comparison(conn)
        own = own_rows(conn)
        counts = row_counts(conn)
        training_figure(runs, config, root)
        event_figure(conn, runs, forecasts, config, root)
    finally:
        conn.close()

    deep = runs[runs["scenario"] == E4]
    first = deep.iloc[0]
    e1_first = runs[runs["scenario"] == E1].iloc[0]
    settings = config["deep"]
    lines = [
        "# Experiment E4",
        "",
        "Generated by `python -m floodguard.deep` from the model_runs and forecasts tables. E4 runs created "
        f"{first['created_at']} at commit {first['git_commit']}; the E1 runs compared here were created "
        f"{e1_first['created_at']} at commit {e1_first['git_commit']}.",
        "",
        "Two networks predict the change navan_target_h minus navan_level_m_lag0h, with the E1 split, purging and "
        "target. Inputs and the target are scaled with mean and std from the train block only. Each network is "
        "fitted on the train block, stopped early on validation RMSE with the best epoch restored, and its hidden "
        "size is chosen on validation RMSE. The test block was predicted once, after every choice was made. "
        f"Seed {settings['seed']} for torch, numpy and random, deterministic algorithms, {settings['threads']} "
        "threads, CPU only.",
        "",
        f"- mlp: the {settings['mlp']['feature_set']} features of hourly_features, {settings['mlp']['hidden_layers']} "
        f"hidden layers with ReLU and dropout {settings['mlp']['dropout']}, Adam at {settings['mlp']['learning_rate']}, "
        f"batch {settings['mlp']['batch_size']}, up to {settings['mlp']['max_epochs']} epochs, patience "
        f"{settings['mlp']['patience']}.",
        f"- lstm: the last {settings['lstm']['window_h']} hours ending at t from hourly_inputs, "
        f"{len(settings['lstm']['channels'])} channels ({', '.join(settings['lstm']['channels'])}); soil z-scores use "
        "the same train statistics as hourly_features. One LSTM layer and a linear head on the last hidden state, "
        f"Adam at {settings['lstm']['learning_rate']}, batch {settings['lstm']['batch_size']}, up to "
        f"{settings['lstm']['max_epochs']} epochs, patience {settings['lstm']['patience']}. A row is used only when "
        "all 48 hours are complete in every channel and the target exists.",
        "",
        "## Comparison on common rows",
        "",
        "Test block issue times predicted by all seven models at that horizon; every metric is recomputed from the "
        "forecasts table on these rows, and skill is against E1 persistence on the same rows. High-water rows have "
        "an observed target above "
        f"{e1_first['config']['high_water_threshold_m']:.3f} m OD.",
        "",
    ]
    lines += table_lines(["model", "horizon (h)", "rows", "test RMSE (m)", "test MAE (m)", "test skill",
                          "high-water rows", "test high-water RMSE (m)"],
                         [(r.model, r.horizon_h, r.rows, fmt(r.test_rmse), fmt(r.test_mae), fmt(r.test_skill, 3),
                           r.high_water_rows, fmt(r.test_high_water_rmse)) for r in comparison.itertuples()])

    lines += ["", "## Rows per model and block", "",
              "Validation and test rows stored in forecasts for each run, and the common test rows per horizon.", ""]
    lines += table_lines(["scenario", "model", "horizon (h)", "validation rows", "test rows"], counts)
    lines += ["", "Common test rows: " + ", ".join(f"{h} h {n}" for h, n in common.items()) + "."]
    lines += ["", "Rows behind each E4 model, per block (incomplete_window: some hour of the 48 is missing; "
              "gap_flag: some feature is NULL).", ""]
    count_rows = []
    for _, run in deep.iterrows():
        for row in run["config"]["rows"]:
            dropped = row.get("gap_flag", row.get("incomplete_window"))
            reason = "gap_flag" if "gap_flag" in row else "incomplete_window"
            count_rows.append((run["model"], row["horizon_h"], row["block"], row["rows"], row["purged"],
                               f"{dropped} ({reason})", row["target_missing"], row["kept"]))
    lines += table_lines(["model", "horizon (h)", "block", "rows", "purged", "unusable", "target missing", "kept"],
                         count_rows)

    lines += ["", "## E4 models on their own rows", ""]
    lines += table_lines(["model", "horizon (h)", "block", "rows", "RMSE (m)", "MAE (m)", "skill", "high-water RMSE (m)"],
                         [(r.model, r.horizon_h, r.block, r.rows, fmt(r.rmse), fmt(r.mae), fmt(r.skill, 3),
                           fmt(r.high_water_rmse)) for r in own.itertuples()])

    lines += ["", "## Chosen settings and training", ""]
    lines += table_lines(["model", "horizon (h)", "hidden size", "best epoch", "epochs trained", "training time (s)",
                          "val RMSE (m)"],
                         [(run["model"], run["horizon_h"], run["config"]["chosen_params"]["hidden_size"],
                           run["metrics"]["best_epoch"], run["metrics"]["epochs_trained"],
                           f"{run['metrics']['train_seconds']:.0f}", fmt(run["metrics"]["validation"]["rmse"]))
                          for _, run in deep.iterrows()])
    lines += ["", "Every hidden size tried, with its best validation RMSE:", ""]
    lines += table_lines(["model", "horizon (h)", "hidden size", "val RMSE (m)", "best epoch", "epochs trained",
                          "training time (s)"],
                         [(run["model"], run["horizon_h"], g["params"]["hidden_size"], fmt(g["validation_rmse"]),
                           g["best_epoch"], g["epochs_trained"], f"{g['train_seconds']:.0f}")
                          for _, run in deep.iterrows() for g in run["config"]["grid_results"]])
    lines += ["", "![E4 training curves](figures/e4_training_curves.png)", "",
              "## Test block event", "",
              "![E4 event](figures/e4_event.png)", "",
              f"Observed level and the {', '.join(settings['figures']['event_models'])} test predictions around the "
              f"{settings['figures']['event_peak_utc'][:16].replace('T', ' ')} UTC peak."]
    target = root / config["paths"]["reports_dir"] / "results_e4.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
