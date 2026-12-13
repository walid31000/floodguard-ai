"""Experiment E2: feature-set ablation for ridge and hgb.

Run `python -m floodguard.ablation`. Each feature set from config.yaml is tuned
on validation with the E1 grids, using the E1 rows (gap_flag = 0, purged), so
every set is scored on the same test rows. Runs are stored as scenario E2 and
reports/results_e2.md is generated from the database.
"""

import argparse
import sqlite3
import time

import numpy as np
import pandas as pd

from floodguard.config import PROJECT_ROOT, load_config
from floodguard.results_report import block_of, fmt, load_forecasts, load_runs, table_lines
from floodguard.train_eval import (TIME_FORMAT, block_data, block_metrics, block_times, choose, high_water,
                                   predict_level, read_features, split_rows, store_runs)

SCENARIO = "E2"
LABELS = {"navan_only": "Navan only", "plus_trim": "+ Trim", "plus_dunsany": "+ Dunsany rain",
          "plus_era5": "+ ERA5 rain and soil"}


def run_experiment(frame, config):
    """Every set, model and horizon in memory. Returns (runs, context)."""
    threshold = high_water(frame, config)["threshold_m"]
    sets = config["features"]["sets"]
    runs = []
    for horizon in config["evaluation"]["horizons_h"]:
        kept, counts = split_rows(frame, horizon, config)
        for name in config["ablation"]["sets"]:
            data = block_data(frame, kept, list(sets[name]), horizon)
            for model in config["ablation"]["models"]:
                chosen, estimator, grid = choose(model, data["train"], data["validation"], config)
                # test is predicted once, after the choice
                predictions, metrics = {}, {}
                for block in ("validation", "test"):
                    part = data[block]
                    y_pred = predict_level(estimator, part)
                    predictions[block] = pd.DataFrame({"y_true": part["y"], "y_pred": y_pred})
                    metrics[block] = block_metrics(part["y"], y_pred, part["level"], threshold)
                runs.append({"model": model, "horizon_h": horizon, "set": name, "chosen": chosen,
                             "grid_results": grid, "metrics": metrics, "predictions": predictions, "rows": counts})
    context = {"threshold_m": threshold,
               "blocks": {block: [first.strftime(TIME_FORMAT), last.strftime(TIME_FORMAT)]
                          for block, (first, last) in block_times(frame.index, config).items()}}
    return runs, context


def records(runs, context, config):
    sets = config["features"]["sets"]
    return [{"model": run["model"], "key": f"{run['model']}_{run['set']}", "horizon_h": run["horizon_h"],
             "feature_set": run["set"],
             "config": {"feature_set": run["set"], "features": list(sets[run["set"]]),
                        "chosen_params": run["chosen"], "grid": config["models"][run["model"]]["grid"],
                        "grid_results": run["grid_results"], "random_seed": config["models"]["random_seed"],
                        "blocks": context["blocks"], "rows": run["rows"],
                        "high_water_threshold_m": context["threshold_m"]},
             "metrics": run["metrics"], "predictions": run["predictions"]} for run in runs]


# ---------------------------------------------------------------------------
# Report, from the database


def test_rows(conn):
    """Per E2 run, its test rows with the E1 persistence forecast on the same rows.

    Returns (runs, {run_id: frame of y_true, y_pred, persistence}).
    """
    runs = load_runs(conn, SCENARIO, order=("ridge", "hgb"))
    e1 = load_runs(conn, "E1")
    forecasts = pd.concat([load_forecasts(conn, SCENARIO), load_forecasts(conn, "E1")], ignore_index=True)
    blocks = runs["config"].iloc[0]["blocks"]
    test = forecasts[block_of(forecasts["timestamp"], blocks) == "test"]
    out = {}
    for _, run in runs.iterrows():
        own = test[test["run_id"] == run["run_id"]].set_index("timestamp").sort_index()
        reference_id = e1.loc[(e1["model"] == "persistence") & (e1["horizon_h"] == run["horizon_h"]), "run_id"].item()
        reference = test[test["run_id"] == reference_id].set_index("timestamp").sort_index()
        if not own.index.equals(reference.index):
            raise RuntimeError(f"{run['run_id']} is not scored on the E1 test rows")
        out[run["run_id"]] = pd.DataFrame({"y_true": own["y_true"], "y_pred": own["y_pred"],
                                           "persistence": reference["y_pred"]})
    return runs, out


def results_table(conn, config):
    runs, rows = test_rows(conn)
    threshold = runs["config"].iloc[0]["high_water_threshold_m"]
    order = config["ablation"]["sets"]
    table = []
    for _, run in runs.iterrows():
        part = rows[run["run_id"]]
        m = block_metrics(part["y_true"], part["y_pred"], part["persistence"], threshold)
        table.append({"model": run["model"], "horizon_h": int(run["horizon_h"]), "set": run["feature_set"],
                      "features": len(run["config"]["features"]), "rows": m["rows"], "test_rmse": m["rmse"],
                      "test_mae": m["mae"], "test_skill": m["skill"], "test_high_water_rmse": m["high_water_rmse"],
                      "val_rmse": run["metrics"]["validation"]["rmse"], "chosen": run["config"]["chosen_params"]})
    table = pd.DataFrame(table)
    table["order"] = table["set"].map(order.index)
    table["model_order"] = table["model"].map(config["ablation"]["models"].index)
    table = table.sort_values(["horizon_h", "model_order", "order"]).drop(columns=["order", "model_order"])
    table["skill_gain"] = table.groupby(["horizon_h", "model"])["test_skill"].diff()
    return table.reset_index(drop=True)


def figure(table, config, root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets, models = config["ablation"]["sets"], config["ablation"]["models"]
    horizons = sorted(table["horizon_h"].unique())
    colours = ["#c6d4e8", "#8fb0d9", "#4f7fbf", "#1f4e8c"]
    fig, axes = plt.subplots(1, len(horizons), figsize=(12, 4.5), sharey=True, layout="constrained")
    width = 0.8 / len(sets)
    for ax, horizon in zip(np.atleast_1d(axes), horizons):
        for i, name in enumerate(sets):
            part = table[(table["horizon_h"] == horizon) & (table["set"] == name)].set_index("model").loc[models]
            bars = ax.bar(np.arange(len(models)) + (i - (len(sets) - 1) / 2) * width, part["test_skill"], width,
                          color=colours[i % len(colours)], label=f"{LABELS[name]} ({part['features'].iloc[0]})")
            ax.bar_label(bars, fmt="%.2f", fontsize=7)
        ax.set_xticks(np.arange(len(models)), models)
        ax.set_title(f"{horizon} h ahead", fontsize=10)
        ax.set_ylabel("test skill against persistence")
        ax.grid(axis="y", alpha=0.3)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, ncols=len(sets), loc="outside lower center")
    fig.suptitle("E2: test skill by feature set (each set tuned on validation)")
    target = root / config["paths"]["reports_dir"] / "figures" / "e2_ablation.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target


def write(config, root=PROJECT_ROOT):
    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        runs = load_runs(conn, SCENARIO, order=tuple(config["ablation"]["models"]))
        table = results_table(conn, config)
    finally:
        conn.close()
    figure(table, config, root)
    first = runs.iloc[0]
    lines = [
        "# Experiment E2: feature-set ablation",
        "",
        f"Generated by `python -m floodguard.ablation` from model_runs and forecasts (scenario {SCENARIO}). "
        f"Runs created {first['created_at']} at commit {first['git_commit']}.",
        "",
        "Each set was tuned on validation with the E1 grids and predicted the test block once. Every set is "
        f"scored on the E1 test rows ({table['rows'].iloc[0]} at 3 h, {table['rows'].iloc[-1]} at 6 h); skill is "
        "against E1 persistence on the same rows. Gain is the skill change over the set before it.",
        "",
    ]
    lines += table_lines(["model", "horizon (h)", "set", "features", "val RMSE (m)", "test RMSE (m)", "test MAE (m)",
                          "test skill", "gain", "test high-water RMSE (m)"],
                         [(r.model, r.horizon_h, LABELS[r.set], r.features, fmt(r.val_rmse), fmt(r.test_rmse),
                           fmt(r.test_mae), fmt(r.test_skill, 3), fmt(r.skill_gain, 3), fmt(r.test_high_water_rmse))
                          for r in table.itertuples()])
    lines += ["", "Chosen parameters:", ""]
    lines += table_lines(["model", "horizon (h)", "set", "chosen"],
                         [(r.model, r.horizon_h, LABELS[r.set], ", ".join(f"{k}={v}" for k, v in r.chosen.items()))
                          for r in table.itertuples()])
    lines += ["", "![E2 ablation](figures/e2_ablation.png)", ""]

    full = table[table["set"] == config["ablation"]["sets"][-1]]
    base = table[table["set"] == config["ablation"]["sets"][0]]
    gains = table.dropna(subset=["skill_gain"])
    top = gains.loc[gains["skill_gain"].idxmax()]
    low = gains.loc[gains["skill_gain"].idxmin()]
    lines += [
        "Test skill with Navan only ranges from " + f"{base['test_skill'].min():.3f} to {base['test_skill'].max():.3f}"
        + ", and with all 29 features from " + f"{full['test_skill'].min():.3f} to {full['test_skill'].max():.3f}"
        + " across the two models and horizons. "
        f"The largest gain is {top['skill_gain']:+.3f} ({top['model']}, {top['horizon_h']} h, {LABELS[top['set']]}); "
        f"the smallest is {low['skill_gain']:+.3f} ({low['model']}, {low['horizon_h']} h, {LABELS[low['set']]}). "
        "Bootstrap intervals for these gains are in reports/uncertainty.md.",
    ]
    target = root / config["paths"]["reports_dir"] / "results_e2.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def main():
    argparse.ArgumentParser(description="Run experiment E2 and write reports/results_e2.md.").parse_args()
    config = load_config()
    started = time.perf_counter()
    frame = read_features(config)
    runs, context = run_experiment(frame, config)
    store_runs(SCENARIO, records(runs, context, config), config)
    report = write(config)
    print(f"scenario {SCENARIO}: {len(runs)} runs")
    print(f"{'model':<7}{'h':>3}  {'set':<14}{'val RMSE':>10}{'test RMSE':>11}{'test skill':>12}")
    for run in runs:
        print(f"{run['model']:<7}{run['horizon_h']:>3}  {run['set']:<14}{run['metrics']['validation']['rmse']:>10.4f}"
              f"{run['metrics']['test']['rmse']:>11.4f}{run['metrics']['test']['skill']:>12.3f}")
    print(f"wrote {report.relative_to(PROJECT_ROOT)}, {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
