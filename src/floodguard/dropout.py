"""Experiment E3: sensor dropout at forecast time.

Run `python -m floodguard.dropout` after `python -m floodguard.train_eval`. At
500 test issue times drawn once with a fixed seed, one source (Trim level, or
all rain inputs) loses its readings in the hours t-g+1 .. t. The features for
that row are rebuilt from hourly_inputs with those hours missing, using
features.build_features on the hours up to t only. The chosen E1 ridge and hgb
are refitted with their E1 settings and kept fixed. Three fallbacks are compared:

- last_value: the gap is filled with the last reading before it;
- reduced_model: a model tuned without that source's features;
- abstain: no forecast.

Runs are stored as scenario E3 and reports/results_e3.md is generated from the
database.
"""

import argparse
import sqlite3
import time

import numpy as np
import pandas as pd

from floodguard.config import PROJECT_ROOT, load_config
from floodguard.features import build_features, feature_definitions, read_hourly_inputs, soil_train_stats
from floodguard.results_report import fmt, load_forecasts, load_runs, table_lines
from floodguard.train_eval import (LEVEL, TIME_FORMAT, block_data, choose, make_estimator, predict_level, read_features,
                                   rmse, mae, split_rows, store_runs)

SCENARIO = "E3"
HOUR = pd.Timedelta(hours=1)


def source_columns(config, source):
    return list(config["dropout"]["sources"][source])


def source_features(config, source):
    """Features computed from any column of the source."""
    columns = set(source_columns(config, source))
    return [d["name"] for d in feature_definitions(config)
            if columns & {part.strip() for part in d["source"].split(",")}]


def lookback(config):
    """Hours before t that any feature reads."""
    f = config["features"]
    return max(max(f["navan_lags_h"]), max(f["navan_changes_h"]), max(f["trim_lags_h"]), max(f["rain_sums_h"]) - 1)


def window(inputs, t, config):
    """hourly_inputs from t - lookback to t; nothing after t."""
    return inputs.loc[t - lookback(config) * HOUR:t].copy()


def drop(frame, t, gap, columns):
    """The source has no readings in the hours t-gap+1 .. t."""
    out = frame.copy()
    out.loc[t - (gap - 1) * HOUR:t, columns] = np.nan
    return out


def last_before(valid, start):
    """Last valid reading strictly before start, from a series of valid readings."""
    i = valid.index.searchsorted(start, side="left") - 1
    return valid.iloc[i] if i >= 0 else np.nan


def fill_last(frame, t, gap, columns, valid):
    """drop(), then fill the gap with the last reading before it, column by column."""
    out = drop(frame, t, gap, columns)
    start = t - (gap - 1) * HOUR
    for column in columns:
        out.loc[start:t, column] = last_before(valid[column], start)
    return out


def row_features(frame, t, config, soil_stats):
    table, _ = build_features(frame, config, soil_stats=soil_stats)
    return table.loc[t]


def coverage(issued, total):
    return issued / total if total else 0.0


def pick_times(frame, config):
    """Test issue times usable at every horizon, sampled once with the dropout seed."""
    common = None
    for horizon in config["evaluation"]["horizons_h"]:
        kept, _ = split_rows(frame, horizon, config)
        common = kept["test"] if common is None else common.intersection(kept["test"])
    rng = np.random.default_rng(config["dropout"]["seed"])
    return common[np.sort(rng.choice(len(common), config["dropout"]["times"], replace=False))]


def e1_settings(conn):
    runs = load_runs(conn, "E1")
    return {(run["model"], int(run["horizon_h"])): run["config"] for _, run in runs.iterrows()}


def rebuild(inputs, times, config, soil_stats, change=None):
    """Feature rows at times rebuilt from hourly_inputs; change(window, t) alters each window first."""
    rows = []
    for t in times:
        part = window(inputs, t, config)
        rows.append(row_features(part if change is None else change(part, t), t, config, soil_stats))
    return pd.DataFrame(rows, index=times)


def fit_reduced(frame, kept, features, source, model, horizon, config):
    """The model tuned on train and validation without the source's features. Returns (params, features, model)."""
    reduced = [name for name in features if name not in source_features(config, source)]
    small = block_data(frame, kept, reduced, horizon)
    chosen, estimator, _ = choose(model, small["train"], small["validation"], config)
    return chosen, reduced, estimator


def run_experiment(frame, inputs, config, settings):
    """Every source, gap, fallback, model and horizon. settings: E1 config_json by (model, horizon)."""
    times = pick_times(frame, config)
    soil_stats = soil_train_stats(inputs, config)
    valid = {column: inputs[column].dropna() for source in config["dropout"]["sources"]
             for column in source_columns(config, source)}
    plain = rebuild(inputs, times, config, soil_stats)
    features = settings[(config["dropout"]["models"][0], config["evaluation"]["horizons_h"][0])]["features"]
    stored = frame.loc[times, features]
    differ = ~np.isclose(plain[features].to_numpy(), stored.to_numpy(), equal_nan=True)
    if differ.any():
        names = sorted({features[j] for j in np.nonzero(differ)[1]})
        raise RuntimeError(f"features rebuilt from the window differ from hourly_features: {names}")

    cases = {}
    for source in config["dropout"]["sources"]:
        columns = source_columns(config, source)
        for gap in config["dropout"]["gaps_h"]:
            cases[(source, gap)] = {
                "masked": rebuild(inputs, times, config, soil_stats, lambda w, t: drop(w, t, gap, columns)),
                "filled": rebuild(inputs, times, config, soil_stats,
                                  lambda w, t: fill_last(w, t, gap, columns, valid)),
            }

    runs = []
    for horizon in config["evaluation"]["horizons_h"]:
        kept, _ = split_rows(frame, horizon, config)
        y_true = frame.loc[times, f"navan_target_{horizon}h"]
        level = frame.loc[times, LEVEL]
        for model in config["dropout"]["models"]:
            chosen = settings[(model, horizon)]["chosen_params"]
            data = block_data(frame, kept, features, horizon)
            full = make_estimator(model, chosen, config).fit(data["train"]["X"], data["train"]["change"])

            def issue(estimator, rows, columns):
                ok = rows[columns].notna().all(axis=1)
                pred = level[ok] + estimator.predict(rows.loc[ok, columns])
                return pd.DataFrame({"y_true": y_true[ok], "y_pred": pred})

            none = pd.DataFrame({"y_true": [], "y_pred": []}, index=times[:0])
            runs.append(case_run(model, horizon, None, 0, "none", chosen, features, issue(full, stored, features),
                                 len(times)))
            for source in config["dropout"]["sources"]:
                reduced_chosen, reduced, reduced_model = fit_reduced(frame, kept, features, source, model, horizon,
                                                                     config)
                for gap in config["dropout"]["gaps_h"]:
                    case = cases[(source, gap)]
                    out = {"last_value": (chosen, features, issue(full, case["filled"], features)),
                           "reduced_model": (reduced_chosen, reduced, issue(reduced_model, case["masked"], reduced)),
                           "abstain": (chosen, features, none)}
                    for fallback in config["dropout"]["fallbacks"]:
                        params, used, predictions = out[fallback]
                        runs.append(case_run(model, horizon, source, gap, fallback, params, used, predictions,
                                             len(times)))
    return runs, times


def case_run(model, horizon, source, gap, fallback, params, features, predictions, total):
    return {"model": model, "horizon_h": horizon, "source": source, "gap_h": gap, "fallback": fallback,
            "chosen": params, "features": features, "predictions": predictions,
            "metrics": {"issued": int(len(predictions)), "times": total,
                        "coverage": coverage(len(predictions), total),
                        "rmse": rmse(predictions["y_true"], predictions["y_pred"]) if len(predictions) else None,
                        "mae": mae(predictions["y_true"], predictions["y_pred"]) if len(predictions) else None}}


def records(runs, times, config):
    out = []
    for run in runs:
        reference = run["source"] is None
        key = (f"{run['model']}_reference" if reference
               else f"{run['model']}_{run['source']}_g{run['gap_h']}_{run['fallback']}")
        payload = {"source": run["source"], "gap_h": run["gap_h"], "fallback": run["fallback"],
                   "chosen_params": run["chosen"], "features": run["features"], "times": len(times),
                   "seed": config["dropout"]["seed"]}
        if reference:
            payload["issue_times"] = [t.strftime(TIME_FORMAT) for t in times]
        feature_set = ("plus_era5" if run["fallback"] != "reduced_model"
                       else f"plus_era5_without_{run['source']}")
        out.append({"model": run["model"], "key": key, "horizon_h": run["horizon_h"], "feature_set": feature_set,
                    "config": payload, "metrics": run["metrics"], "predictions": {"test": run["predictions"]}})
    return out


# ---------------------------------------------------------------------------
# Report, from the database


def results_table(conn, config):
    runs = load_runs(conn, SCENARIO, order=tuple(config["dropout"]["models"]))
    forecasts = load_forecasts(conn, SCENARIO)
    by_run = {run_id: part.set_index("timestamp").sort_index() for run_id, part in forecasts.groupby("run_id")}
    empty = pd.DataFrame(columns=["y_true", "y_pred"])
    rows = []
    for _, run in runs.iterrows():
        settings = run["config"]
        if settings["source"] is None:
            continue
        own = by_run.get(run["run_id"], empty)
        reference_id = runs.loc[(runs["model"] == run["model"]) & (runs["horizon_h"] == run["horizon_h"])
                                & runs["config"].map(lambda c: c["source"] is None), "run_id"].item()
        reference = by_run[reference_id].loc[own.index] if len(own) else None
        rows.append({"source": settings["source"], "gap_h": settings["gap_h"], "fallback": settings["fallback"],
                     "model": run["model"], "horizon_h": int(run["horizon_h"]), "issued": len(own),
                     "coverage": coverage(len(own), settings["times"]),
                     "rmse": rmse(own["y_true"], own["y_pred"]) if len(own) else None,
                     "mae": mae(own["y_true"], own["y_pred"]) if len(own) else None,
                     "reference_rmse": rmse(reference["y_true"], reference["y_pred"]) if len(own) else None})
    table = pd.DataFrame(rows)
    references = []
    for _, run in runs[runs["config"].map(lambda c: c["source"] is None)].iterrows():
        part = by_run[run["run_id"]]
        references.append({"model": run["model"], "horizon_h": int(run["horizon_h"]), "issued": len(part),
                           "rmse": rmse(part["y_true"], part["y_pred"]), "mae": mae(part["y_true"], part["y_pred"])})
    order = {"source": list(config["dropout"]["sources"]), "fallback": config["dropout"]["fallbacks"],
             "model": config["dropout"]["models"]}
    for column, values in order.items():
        table[f"{column}_order"] = table[column].map(values.index)
    table = table.sort_values(["model_order", "horizon_h", "source_order", "gap_h", "fallback_order"])
    return table.drop(columns=[f"{c}_order" for c in order]).reset_index(drop=True), pd.DataFrame(references)


def figure(table, references, config, root, model="hgb"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sources, horizons = list(config["dropout"]["sources"]), config["evaluation"]["horizons_h"]
    colours = {"last_value": "tab:orange", "reduced_model": "tab:green"}
    fig, axes = plt.subplots(len(sources), len(horizons), figsize=(11, 7), layout="constrained", squeeze=False)
    for i, source in enumerate(sources):
        for j, horizon in enumerate(horizons):
            ax = axes[i][j]
            part = table[(table["model"] == model) & (table["source"] == source) & (table["horizon_h"] == horizon)]
            for fallback in config["dropout"]["fallbacks"]:
                line = part[part["fallback"] == fallback].dropna(subset=["rmse"])
                if len(line):
                    ax.plot(line["gap_h"], line["rmse"], marker="o", color=colours[fallback], label=fallback)
            base = references[(references["model"] == model) & (references["horizon_h"] == horizon)]["rmse"].item()
            ax.axhline(base, color="0.4", linestyle="--", linewidth=1, label="no gap")
            ax.set_xticks(config["dropout"]["gaps_h"])
            ax.set_xlabel("gap length (h)")
            ax.set_ylabel("test RMSE (m)")
            ax.set_title(f"{source} missing, {horizon} h ahead", fontsize=10)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.suptitle(f"E3: {model} test RMSE at {config['dropout']['times']} issue times by gap length "
                 "(abstain issues no forecasts)")
    target = root / config["paths"]["reports_dir"] / "figures" / "e3_gap_length.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target


def write(config, root=PROJECT_ROOT):
    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        runs = load_runs(conn, SCENARIO, order=tuple(config["dropout"]["models"]))
        table, references = results_table(conn, config)
    finally:
        conn.close()
    figure(table, references, config, root)
    first = runs.iloc[0]
    n = config["dropout"]["times"]
    features = {source: ", ".join(source_features(config, source)) for source in config["dropout"]["sources"]}
    lines = [
        "# Experiment E3: sensor dropout",
        "",
        f"Generated by `python -m floodguard.dropout` from model_runs and forecasts (scenario {SCENARIO}). "
        f"Runs created {first['created_at']} at commit {first['git_commit']}.",
        "",
        f"{n} test issue times usable at both horizons, drawn once with seed {config['dropout']['seed']}. A gap of g "
        "hours removes the source's readings in hours t-g+1 .. t, and the row's features are rebuilt from "
        "hourly_inputs up to t. Models are the chosen E1 ridge and hgb, refitted with their E1 settings and not "
        "retrained. Coverage is the share of the "
        f"{n} times with a forecast; no-gap RMSE is the same model with no gap on the times that case forecast.",
        "",
        "Features rebuilt without the source:",
        "",
    ]
    lines += [f"- {source}: {names}" for source, names in features.items()]
    lines += ["", "## No gap", ""]
    lines += table_lines(["model", "horizon (h)", "forecasts", "RMSE (m)", "MAE (m)"],
                         [(r.model, r.horizon_h, r.issued, fmt(r.rmse), fmt(r.mae)) for r in references.itertuples()])
    lines += ["", "## By source, gap and fallback", ""]
    lines += table_lines(["model", "horizon (h)", "source", "gap (h)", "fallback", "forecasts", "coverage",
                          "RMSE (m)", "MAE (m)", "no-gap RMSE (m)"],
                         [(r.model, r.horizon_h, r.source, r.gap_h, r.fallback, r.issued, f"{r.coverage:.2f}",
                           fmt(r.rmse), fmt(r.mae), fmt(r.reference_rmse)) for r in table.itertuples()])
    lines += ["", "![E3 gap length](figures/e3_gap_length.png)", ""]

    hgb = table[table["model"] == "hgb"]
    longest = max(config["dropout"]["gaps_h"])
    sentences = []
    for horizon in config["evaluation"]["horizons_h"]:
        parts = []
        for source in config["dropout"]["sources"]:
            row = hgb[(hgb["horizon_h"] == horizon) & (hgb["source"] == source) & (hgb["gap_h"] == longest)]
            lv = row[row["fallback"] == "last_value"].iloc[0]
            rm = row[row["fallback"] == "reduced_model"].iloc[0]
            parts.append(f"{source} {lv['rmse']:.4f} with last_value and {rm['rmse']:.4f} with reduced_model")
        base = references[(references["model"] == "hgb") & (references["horizon_h"] == horizon)]["rmse"].item()
        sentences.append(f"For hgb at {horizon} h with a {longest} h gap, RMSE is " + "; ".join(parts)
                         + f", against {base:.4f} with no gap.")
    shares = table.groupby("fallback")["coverage"].agg(["min", "max"])
    sentences.append("Coverage is " + "; ".join(
        f"{name} {low:.2f}" if low == high else f"{name} {low:.2f} to {high:.2f}"
        for name, (low, high) in shares.loc[config["dropout"]["fallbacks"]].iterrows()) + ".")
    lines += [" ".join(sentences)]
    target = root / config["paths"]["reports_dir"] / "results_e3.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def main():
    argparse.ArgumentParser(description="Run experiment E3 and write reports/results_e3.md.").parse_args()
    config = load_config()
    started = time.perf_counter()
    frame = read_features(config)
    inputs = read_hourly_inputs(config)
    conn = sqlite3.connect(PROJECT_ROOT / config["paths"]["database"])
    try:
        settings = e1_settings(conn)
        e1 = load_forecasts(conn, "E1")
    finally:
        conn.close()
    runs, times = run_experiment(frame, inputs, config, settings)
    # the refitted E1 models must reproduce the stored E1 forecasts
    for run in runs:
        if run["source"] is None:
            stored = e1[e1["run_id"] == f"E1_{run['model']}_{run['horizon_h']}h"].set_index("timestamp")
            if not np.allclose(stored.loc[times, "y_pred"], run["predictions"]["y_pred"], atol=1e-9):
                raise RuntimeError(f"refitted E1 {run['model']} {run['horizon_h']} h differs from model_runs")
    store_runs(SCENARIO, records(runs, times, config), config)
    report = write(config)
    print(f"scenario {SCENARIO}: {len(runs)} runs at {len(times)} issue times")
    print(f"wrote {report.relative_to(PROJECT_ROOT)}, {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
