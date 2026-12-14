"""Error analysis of the E1 and E4 models on the test block.

Run `python -m floodguard.error_analysis` after `python -m floodguard.uncertainty`.
Each model is scored on its own test rows (the E1 rows for the six non-LSTM
models, fewer for the LSTM) from the stored forecasts and intervals; nothing is
refitted. Writes
reports/error_analysis.md with two figures.
"""

import argparse
import sqlite3
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from floodguard.config import PROJECT_ROOT, load_config
from floodguard.deep_report import ALL_MODELS, DEEP_MODELS, block_rows, run_id_of
from floodguard.features import read_hourly_inputs
from floodguard.results_report import block_of, fmt, load_forecasts, load_runs, table_lines
from floodguard.train_eval import LEVEL, TIME_FORMAT, git_commit, high_water, peak_errors, read_features, rmse

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
GROUPS = {"season": ["DJF", "MAM", "JJA", "SON"], "limb": ["rising", "steady", "falling"],
          "water": ["high", "normal"], "recent_gap": ["gap", "none"]}


def season(times):
    return np.array([SEASONS[month] for month in pd.DatetimeIndex(times).month])


def limb(change, edge_m):
    change = np.asarray(change, dtype=float)
    return np.where(change > edge_m, "rising", np.where(change < -edge_m, "falling", "steady"))


def recent_gap(inputs, times, columns, hours):
    """True when any of columns is missing in hourly_inputs in the hours t-hours .. t-1."""
    missing = inputs[columns].isna().any(axis=1).astype(float)
    before = missing.rolling(hours, min_periods=1).max().shift(1)
    return before.reindex(pd.DatetimeIndex(times)).fillna(1.0).to_numpy() == 1.0


def gap_columns(config):
    return [column for columns in config["dropout"]["sources"].values() for column in columns]


def label(frame, level, inputs, horizon, threshold, config):
    """Season, limb, water and recent-gap labels for the rows of frame (y_true indexed by issue time)."""
    settings = config["error_analysis"]
    change = frame["y_true"] - level.reindex(frame.index)
    return pd.DataFrame({
        "change": change,
        "season": season(frame.index),
        "limb": limb(change, settings["limb_m"]),
        "water": np.where(frame["y_true"] > threshold, "high", "normal"),
        "recent_gap": np.where(recent_gap(inputs, frame.index, gap_columns(config), settings["gap_lookback_h"]),
                               "gap", "none"),
    }, index=frame.index)


def row_sets(parts):
    """Models grouped by identical test rows, largest set first: [(models, rows), ...]."""
    sets = []
    for model in ALL_MODELS:
        index = parts[model].index
        for found in sets:
            if parts[found[0][0]].index.equals(index):
                found[0].append(model)
                break
        else:
            sets.append(([model], len(index)))
    return sorted(sets, key=lambda s: -s[1])


def signed(value, digits=4):
    return "-" if pd.isna(value) else f"{value:+.{digits}f}"


def near_events(times, peaks, hours):
    times = pd.DatetimeIndex(times)
    inside = np.zeros(len(times), dtype=bool)
    for peak in peaks:
        inside |= np.asarray(abs(times - peak) <= pd.Timedelta(hours=hours))
    return inside


def load(config, root=PROJECT_ROOT):
    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        runs = pd.concat([load_runs(conn, "E1"), load_runs(conn, "E4", order=DEEP_MODELS)], ignore_index=True)
        forecasts = pd.concat([load_forecasts(conn, "E1"), load_forecasts(conn, "E4")], ignore_index=True)
        bounds = pd.read_sql("SELECT run_id, timestamp_utc, lower, upper FROM forecasts WHERE run_id IN "
                             f"({', '.join('?' for _ in runs['run_id'])})", conn, params=list(runs["run_id"]))
    finally:
        conn.close()
    bounds["timestamp"] = pd.to_datetime(bounds.pop("timestamp_utc"), utc=True)
    forecasts = forecasts.merge(bounds, on=["run_id", "timestamp"])
    frame = read_features(config, root)
    inputs = read_hourly_inputs(config, root)
    e1 = runs[runs["scenario"] == "E1"].iloc[0]["config"]
    parts = {int(h): {m: block_rows(runs, forecasts, run_id_of(runs, m, h), "test") for m in ALL_MODELS}
             for h in sorted(runs["horizon_h"].unique())}
    return {"parts": parts, "threshold": e1["high_water_threshold_m"], "runs": runs, "forecasts": forecasts,
            "level": frame[LEVEL],
            "frame": frame, "inputs": inputs, "blocks": e1["blocks"],
            "peaks": list(pd.to_datetime(e1["test_events"], utc=True))}


def worst_table(data, config):
    settings = config["error_analysis"]
    out = {}
    for horizon, parts in data["parts"].items():
        frame = parts[settings["reference"]]
        labels = label(frame, data["level"], data["inputs"], horizon, data["threshold"], config)
        error = frame["y_pred"] - frame["y_true"]
        top = error.abs().sort_values(ascending=False, kind="stable").index[:settings["worst"]]
        table = pd.DataFrame({"observed_m": frame.loc[top, "y_true"], "change_m": labels.loc[top, "change"]})
        for model in settings["models"]:
            own = parts[model].reindex(top)
            table[f"{model}_error_m"] = own["y_pred"] - own["y_true"]
        for column in ("season", "limb", "water", "recent_gap"):
            table[column] = labels.loc[top, column]
        table["near_event"] = near_events(top, data["peaks"], settings["event_window_h"])
        out[horizon] = table
    return out


def group_table(data, config):
    """RMSE per group, each model on its own test rows, with that model's row count and share."""
    rows = []
    for horizon, parts in data["parts"].items():
        for model in ALL_MODELS:
            frame = parts[model]
            labels = label(frame, data["level"], data["inputs"], horizon, data["threshold"], config)
            for kind, values in GROUPS.items():
                for value in values:
                    mask = (labels[kind] == value).to_numpy()
                    rows.append({"horizon_h": horizon, "group": kind, "value": value, "model": model,
                                 "rows": int(mask.sum()), "share": 100 * mask.mean(),
                                 "rmse": rmse(frame.loc[mask, "y_true"], frame.loc[mask, "y_pred"]) if mask.any()
                                 else None})
    return pd.DataFrame(rows)


def peak_table(data, config):
    rows = []
    observed = data["level"]
    for horizon, parts in data["parts"].items():
        for model in ALL_MODELS:
            frame = parts[model]
            for event in peak_errors(frame.index, frame["y_pred"], horizon, observed, data["peaks"],
                                     config["error_analysis"]["peak_window_h"]):
                rows.append({"peak": event["peak_utc"], "observed_m": event["observed_m"], "model": model,
                             "horizon_h": horizon,
                             "magnitude_cm": None if event["magnitude_error_m"] is None
                             else 100 * event["magnitude_error_m"],
                             "timing_h": event["timing_error_h"]})
    return pd.DataFrame(rows)


def conformal_table(data, config):
    """q against the test 90% absolute error quantile, and coverage by limb and water, on each model's rows."""
    target = config["uncertainty"]["coverage"]
    rows = []
    for _, run in data["runs"].iterrows():
        horizon = int(run["horizon_h"])
        own = frame = data["parts"][horizon][run["model"]]
        q = float((own["upper"] - own["y_pred"]).median())
        labels = label(frame, data["level"], data["inputs"], horizon, data["threshold"], config)
        inside = (own["y_true"] >= own["lower"]) & (own["y_true"] <= own["upper"])
        row = {"model": run["model"], "horizon_h": horizon, "q": q,
               "test_quantile": float(np.quantile(np.abs(own["y_pred"] - own["y_true"]), target)),
               "rows": len(own), "coverage": float(inside.mean())}
        for kind in ("limb", "water"):
            for value in GROUPS[kind]:
                mask = (labels[kind] == value).to_numpy()
                row[f"coverage_{value}"] = float(inside[mask].mean()) if mask.any() else None
        rows.append(row)
    table = pd.DataFrame(rows)
    table["order"] = table["model"].map(ALL_MODELS.index)
    return table.sort_values(["horizon_h", "order"]).drop(columns="order").reset_index(drop=True)


def block_counts(data, config):
    """High-water rows (E1 persistence forecasts) and events per block."""
    runs, forecasts = data["runs"], data["forecasts"]
    found = high_water(data["frame"], config)
    events = {row["block"]: row["events"] for row in found["blocks"]}
    rows = []
    for horizon in sorted(data["parts"]):
        run_id = runs.loc[(runs["model"] == "persistence") & (runs["horizon_h"] == horizon), "run_id"].item()
        own = forecasts[forecasts["run_id"] == run_id]
        blocks = block_of(own["timestamp"], data["blocks"])
        for block in ("validation", "test"):
            part = own[blocks == block]
            rows.append({"horizon_h": horizon, "block": block, "rows": len(part),
                         "high_water_rows": int((part["y_true"] > data["threshold"]).sum()), "events": events[block]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def group_figure(groups, config, root):
    plt = _plt()
    models = config["error_analysis"]["models"]
    horizons = sorted(groups["horizon_h"].unique())
    labels = [(kind, value) for kind, values in GROUPS.items() for value in values]
    fig, axes = plt.subplots(len(horizons), 1, figsize=(13, 4.2 * len(horizons)), layout="constrained")
    width = 0.8 / len(models)
    for ax, horizon in zip(np.atleast_1d(axes), horizons):
        part = groups[groups["horizon_h"] == horizon]
        for i, model in enumerate(models):
            values = [part[(part["group"] == kind) & (part["value"] == value) & (part["model"] == model)]["rmse"].item()
                      for kind, value in labels]
            values = [np.nan if v is None else v for v in values]
            ax.bar(np.arange(len(labels)) + (i - (len(models) - 1) / 2) * width, values, width, label=model)
        counts = [part[(part["group"] == kind) & (part["value"] == value) & (part["model"] == models[0])]["rows"].item()
                  for kind, value in labels]
        ax.set_xticks(np.arange(len(labels)), [f"{value}\n{count} rows" for (_, value), count in zip(labels, counts)],
                      fontsize=8)
        for edge in np.cumsum([len(v) for v in GROUPS.values()])[:-1]:
            ax.axvline(edge - 0.5, color="0.6", linewidth=0.8)
        ax.set_ylabel("test RMSE (m)")
        ax.set_title(f"{horizon} h ahead: season | limb | water level | recent gap", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Test RMSE by group, each model on its own test rows (row counts are {models[0]}'s)")
    return save(fig, root / config["paths"]["reports_dir"] / "figures" / "error_groups.png")


def timeline_figure(data, config, root):
    plt = _plt()
    settings = config["error_analysis"]
    horizon = settings["timeline_horizon_h"]
    frame = data["parts"][horizon][settings["reference"]]
    error = frame["y_pred"] - frame["y_true"]
    high = frame["y_true"] > data["threshold"]
    fig, ax = plt.subplots(figsize=(14, 4.5), layout="constrained")
    ax.plot(frame.index, error.to_numpy(), ".", markersize=2, color="tab:blue", label=f"{settings['reference']} error")
    ax.plot(frame.index[high], error[high].to_numpy(), ".", markersize=4, color="tab:red",
            label=f"target above {data['threshold']:.3f} m OD")
    for i, peak in enumerate(data["peaks"]):
        ax.axvline(peak, color="black", linestyle="--", linewidth=0.8, label="event peak" if i == 0 else None)
    ax.axhline(0, color="0.5", linewidth=0.6)
    ax.set_ylabel("forecast minus observed (m)")
    ax.set_xlabel("issue time (UTC)")
    ax.set_title(f"{settings['reference']} test errors at {horizon} h")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    return save(fig, root / config["paths"]["reports_dir"] / "figures" / "error_timeline.png")


def save(fig, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120)
    _plt().close(fig)
    return target


# ---------------------------------------------------------------------------
# Report


def write(config, root=PROJECT_ROOT):
    settings = config["error_analysis"]
    data = load(config, root)
    worst = worst_table(data, config)
    groups = group_table(data, config)
    peaks = peak_table(data, config)
    conformal = conformal_table(data, config)
    counts = block_counts(data, config)
    group_figure(groups, config, root)
    timeline_figure(data, config, root)

    reference = settings["reference"]
    created = datetime.now(timezone.utc).strftime(TIME_FORMAT)
    lines = [
        "# Error analysis",
        "",
        f"Generated by `python -m floodguard.error_analysis` from model_runs, forecasts, hourly_features and "
        f"hourly_inputs. Created {created} at commit {git_commit(root)}.",
        "",
        "Test block only. Each model is scored on its own test rows: "
        + "; ".join(f"at {h} h " + " and ".join(f"{n} rows for {', '.join(models)}" for models, n in row_sets(parts))
                    for h, parts in data["parts"].items())
        + ". The LSTM has fewer because it needs every hour of its 48 h input window. Errors are forecast minus "
        f"observed. Limb is from the observed change over the horizon (beyond +/-{settings['limb_m']} m); high water "
        f"is a target above {data['threshold']:.3f} m OD; recent gap is a missing Trim or rain hour in "
        f"hourly_inputs in the {settings['gap_lookback_h']} h before the issue time. Test events peak at "
        + ", ".join(f"{p:%Y-%m-%d %H:%M}" for p in data["peaks"]) + " UTC.",
        "",
        "# Measured",
        "",
        f"## Largest {settings['worst']} {reference} errors",
        "",
    ]
    for horizon, table in worst.items():
        lines += [f"### {horizon} h", ""]
        lines += table_lines(["issue time (UTC)", "observed (m OD)", "observed change (m)"]
                             + [f"{m} error (m)" for m in settings["models"]]
                             + ["season", "limb", "high water", "recent gap", f"within {settings['event_window_h']} h of a peak"],
                             [(t.strftime("%Y-%m-%d %H:%M"), f"{r.observed_m:.3f}", f"{r.change_m:+.3f}",
                               *(signed(getattr(r, f"{m}_error_m")) for m in settings["models"]),
                               r.season, r.limb, "yes" if r.water == "high" else "no",
                               "yes" if r.recent_gap == "gap" else "no", "yes" if r.near_event else "no")
                              for t, r in zip(table.index, table.itertuples())])
        lines += ["", f"{int(table['near_event'].sum())} of {len(table)} lie within {settings['event_window_h']} h of "
                  "a test event peak. Limb: " + ", ".join(f"{k} {v}" for k, v in table["limb"].value_counts().items())
                  + ". Season: " + ", ".join(f"{k} {v}" for k, v in table["season"].value_counts().items()) + ".", ""]

    lines += ["## RMSE by group", "",
              "Each model on its own test rows. Rows and share are given for the models that share the same rows, and "
              "separately for any model whose rows differ; RMSE in m."]
    for horizon in sorted(groups["horizon_h"].unique()):
        part = groups[groups["horizon_h"] == horizon]
        (main, _), *others = row_sets(data["parts"][horizon])
        lines += ["", f"### {horizon} h", ""]
        body = []
        for kind, values in GROUPS.items():
            for value in values:
                cells = part[(part["group"] == kind) & (part["value"] == value)].set_index("model")
                row = [kind, value, int(cells.loc[main[0], "rows"]), f"{cells.loc[main[0], 'share']:.1f}",
                       *(fmt(cells.loc[m, "rmse"]) for m in main)]
                for models, _ in others:
                    row += [int(cells.loc[models[0], "rows"]), f"{cells.loc[models[0], 'share']:.1f}",
                            *(fmt(cells.loc[m, "rmse"]) for m in models)]
                body.append(tuple(row))
        header = ["group", "value", "rows", "share (%)", *main]
        for models, _ in others:
            header += [f"{', '.join(models)} rows", f"{', '.join(models)} share (%)", *models]
        lines += table_lines(header, body)
    gap = groups[(groups["group"] == "recent_gap") & (groups["value"] == "gap")]
    empty = [m for m in ALL_MODELS if gap.loc[gap["model"] == m, "rows"].max() == 0]
    if empty and len(empty) < len(ALL_MODELS):
        lines += ["", f"{', '.join(empty)} has no recent-gap rows: it keeps only rows whose 48 h input window is "
                  "complete in every channel."]
    elif empty:
        lines += ["", "No test row of any model has a recent gap: every such row also has gap_flag = 1, because a "
                  "missing hour in the 24 h before t leaves one of the features empty, and those rows are not "
                  "forecast."]
    lines += ["", "![Error by group](figures/error_groups.png)", ""]

    lines += ["## Peaks", "",
              f"Highest forecast within {settings['peak_window_h']} h of each observed peak, placed at the time it "
              "forecasts. Magnitude error is forecast minus observed peak; timing is forecast minus observed peak time "
              "(negative is early).", ""]
    lines += table_lines(["observed peak (UTC)", "peak (m OD)", "model", "horizon (h)", "magnitude error (cm)",
                          "timing error (h)"],
                         [(r.peak[:16].replace("T", " "), f"{r.observed_m:.3f}", r.model, r.horizon_h,
                           fmt(r.magnitude_cm, 1), fmt(r.timing_h, 0)) for r in peaks.itertuples()])

    target_cov = config["uncertainty"]["coverage"]
    lines += ["", "## Conformal intervals", "",
              f"q is the stored half-width from validation; the test quantile is the {target_cov:.0%} quantile of "
              f"absolute test errors on the model's own rows. Coverage target {target_cov:.2f}.", ""]
    lines += table_lines(["model", "horizon (h)", "rows", "q (m)", f"test {target_cov:.0%} quantile (m)", "coverage",
                          "rising", "steady", "falling", "high water", "normal"],
                         [(r.model, r.horizon_h, r.rows, fmt(r.q), fmt(r.test_quantile), f"{r.coverage:.3f}",
                           fmt(r.coverage_rising, 3), fmt(r.coverage_steady, 3), fmt(r.coverage_falling, 3),
                           fmt(r.coverage_high, 3), fmt(r.coverage_normal, 3)) for r in conformal.itertuples()])
    lines += ["", "High-water rows (E1 persistence rows, target above the threshold) and events per block:", ""]
    lines += table_lines(["horizon (h)", "block", "rows", "high-water rows", "events"],
                         [(r.horizon_h, r.block, r.rows, r.high_water_rows, r.events) for r in counts.itertuples()])
    lines += ["", "![Error timeline](figures/error_timeline.png)", ""]

    lines += ["# Possible explanations", ""]
    lines += explanations(worst, groups, conformal, counts, config)
    target = root / config["paths"]["reports_dir"] / "error_analysis.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target, {"worst": worst, "groups": groups, "peaks": peaks, "conformal": conformal, "counts": counts}


def explanations(worst, groups, conformal, counts, config):
    reference = config["error_analysis"]["reference"]
    horizon = max(worst)
    table = worst[horizon]
    g = groups[(groups["horizon_h"] == horizon) & (groups["model"] == reference)].set_index("value")
    c = conformal[(conformal["model"] == reference) & (conformal["horizon_h"] == horizon)].iloc[0]
    v = counts[(counts["horizon_h"] == horizon)].set_index("block")
    near = int(table["near_event"].sum())
    top_season, season_count = table["season"].value_counts().index[0], table["season"].value_counts().iloc[0]
    top_limb, limb_count = table["limb"].value_counts().index[0], table["limb"].value_counts().iloc[0]
    if near > len(table) / 2:
        first = (f"- {near} of the {len(table)} largest {reference} errors at {horizon} h lie within "
                 f"{config['error_analysis']['event_window_h']} h of a test event peak, so the largest errors may "
                 "come mostly from the flood events themselves.")
    else:
        first = (f"- Only {near} of the {len(table)} largest {reference} errors at {horizon} h lie within "
                 f"{config['error_analysis']['event_window_h']} h of a test event peak, while {season_count} are in "
                 f"{top_season} and {limb_count} on a {top_limb} limb; the largest errors may come from short "
                 f"{top_season} rises below flood level rather than from the flood events.")
    out = [
        first,
        f"- {reference} RMSE at {horizon} h is {g.loc['rising', 'rmse']:.4f} m on rising rows against "
        f"{g.loc['steady', 'rmse']:.4f} m on steady rows; a rise that starts after t may be hard to anticipate from "
        "inputs known at t.",
        f"- The validation block held {v.loc['validation', 'high_water_rows']} high-water rows and "
        f"{v.loc['validation', 'events']} event, against {v.loc['test', 'high_water_rows']} rows and "
        f"{v.loc['test', 'events']} events in the test block, so q may have been fitted on calmer conditions than the "
        "test block saw.",
        f"- For {reference} at {horizon} h, q is {c['q']:.4f} m while the test {config['uncertainty']['coverage']:.0%} "
        f"error quantile is {c['test_quantile']:.4f} m, which would account for coverage of {c['coverage']:.3f} "
        f"rather than {config['uncertainty']['coverage']:.2f}, and for {c['coverage_high']:.3f} on high-water rows.",
    ]
    return out


def main():
    argparse.ArgumentParser(description="Write reports/error_analysis.md and its figures.").parse_args()
    config = load_config()
    started = time.perf_counter()
    report, _ = write(config)
    print(f"wrote {report.relative_to(PROJECT_ROOT)}, {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
