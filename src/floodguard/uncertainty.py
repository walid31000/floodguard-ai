"""Split conformal intervals and block bootstrap confidence intervals.

Run `python -m floodguard.uncertainty` after the E1, E4 and E2 commands. For
every E1 and E4 run, q is taken from the absolute validation residuals of the
change prediction (equal to the level residual, since both add the same level
at t), and forecasts.lower and forecasts.upper are set to y_pred -/+ q. Point
predictions are not changed. Bootstrap intervals use a moving-block bootstrap
over the common test rows of the seven models, and over the E2 test rows for
the skill gains. reports/uncertainty.md is generated from the database.
"""

import argparse
import math
import sqlite3
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from floodguard.ablation import LABELS, SCENARIO as E2, test_rows as e2_rows
from floodguard.config import PROJECT_ROOT, load_config
from floodguard.deep_report import ALL_MODELS, DEEP_MODELS, common_rows
from floodguard.results_report import block_of, fmt, load_forecasts, load_runs, table_lines
from floodguard.train_eval import TIME_FORMAT, git_commit


def conformal_q(residuals, coverage):
    """The ceil((n+1) * coverage)-th smallest absolute residual; infinite when that exceeds n."""
    r = np.sort(np.abs(np.asarray(residuals, dtype=float)))
    k = math.ceil((len(r) + 1) * coverage)
    return math.inf if k > len(r) else float(r[k - 1])


def run_q(rows, blocks, coverage):
    """q and n from the validation rows of one run's forecasts (timestamp, y_true, y_pred)."""
    val = rows[block_of(rows["timestamp"], blocks) == "validation"]
    return conformal_q(val["y_true"] - val["y_pred"], coverage), len(val)


def interval_runs(conn):
    return pd.concat([load_runs(conn, "E1"), load_runs(conn, "E4", order=DEEP_MODELS)], ignore_index=True)


def apply_intervals(config, root=PROJECT_ROOT):
    """Write lower and upper for every E1 and E4 forecast in one transaction. Returns q per run_id."""
    coverage = config["uncertainty"]["coverage"]
    conn = sqlite3.connect(root / config["paths"]["database"], isolation_level=None)
    try:
        runs = interval_runs(conn)
        forecasts = pd.concat([load_forecasts(conn, "E1"), load_forecasts(conn, "E4")], ignore_index=True)
        found = {}
        for _, run in runs.iterrows():
            found[run["run_id"]] = run_q(forecasts[forecasts["run_id"] == run["run_id"]], run["config"]["blocks"],
                                         coverage)
        conn.execute("BEGIN")
        for run_id, (q, _) in found.items():
            conn.execute("UPDATE forecasts SET lower = y_pred - ?, upper = y_pred + ? WHERE run_id = ?",
                         (q, q, run_id))
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
    return found


def interval_table(conn, config):
    """Test coverage overall and on high-water rows, and mean width, from the stored intervals."""
    runs = interval_runs(conn)
    threshold = runs.loc[runs["model"] == "persistence", "config"].iloc[0]["high_water_threshold_m"]
    rows = pd.read_sql("SELECT f.run_id, f.timestamp_utc, f.y_true, f.y_pred, f.lower, f.upper FROM forecasts f "
                       "JOIN model_runs m ON m.run_id = f.run_id WHERE m.scenario IN ('E1', 'E4')", conn)
    rows["timestamp"] = pd.to_datetime(rows.pop("timestamp_utc"), utc=True)
    out = []
    for _, run in runs.iterrows():
        own = rows[rows["run_id"] == run["run_id"]]
        q, n = run_q(own, run["config"]["blocks"], config["uncertainty"]["coverage"])
        test = own[block_of(own["timestamp"], run["config"]["blocks"]) == "test"]
        inside = (test["y_true"] >= test["lower"]) & (test["y_true"] <= test["upper"])
        high = test["y_true"] > threshold
        out.append({"model": run["model"], "horizon_h": int(run["horizon_h"]), "validation_rows": n, "q": q,
                    "test_rows": len(test), "coverage": float(inside.mean()), "high_water_rows": int(high.sum()),
                    "high_water_coverage": float(inside[high].mean()) if high.any() else None,
                    "width": float((test["upper"] - test["lower"]).mean())})
    table = pd.DataFrame(out)
    table["order"] = table["model"].map(ALL_MODELS.index)
    return table.sort_values(["horizon_h", "order"]).drop(columns="order").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Moving-block bootstrap


def block_indices(n, block, rng):
    """One resample of row positions: blocks of `block` consecutive rows from random starts, cut to n."""
    block = min(block, n)
    starts = rng.integers(0, n - block + 1, size=math.ceil(n / block))
    return (starts[:, None] + np.arange(block)).ravel()[:n]


def resamples(n, settings):
    rng = np.random.default_rng(settings["seed"])
    return np.stack([block_indices(n, settings["block_h"], rng) for _ in range(settings["resamples"])])


def interval(values, level):
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def boot_rmse(errors, idx):
    squared = np.asarray(errors, dtype=float) ** 2
    return np.sqrt(squared[idx].mean(axis=1))


def rmse_of(errors):
    return float(np.sqrt(np.mean(np.asarray(errors, dtype=float) ** 2)))


def bootstrap_table(shared, settings):
    """RMSE, skill and RMSE differences against persistence and ridge, with intervals, per model and horizon."""
    level = settings["level"]
    out = []
    for horizon, frame in shared.items():
        idx = resamples(len(frame), settings)
        rmse = {model: rmse_of(frame[model] - frame["y_true"]) for model in ALL_MODELS}
        boot = {model: boot_rmse(frame[model] - frame["y_true"], idx) for model in ALL_MODELS}
        for model in ALL_MODELS:
            skill = 1 - boot[model] / boot["persistence"]
            row = {"model": model, "horizon_h": horizon, "rows": len(frame),
                   "rmse": rmse[model], "rmse_ci": interval(boot[model], level),
                   "skill": 1 - rmse[model] / rmse["persistence"], "skill_ci": interval(skill, level)}
            for name in ("persistence", "ridge"):
                row[f"vs_{name}"] = rmse[model] - rmse[name]
                row[f"vs_{name}_ci"] = interval(boot[model] - boot[name], level) if model != name else (0.0, 0.0)
            out.append(row)
    return pd.DataFrame(out)


def gain_table(conn, config):
    """E2 skill gain of each set over the set before it, with bootstrap intervals on the shared test rows."""
    settings = config["uncertainty"]["bootstrap"]
    runs, rows = e2_rows(conn)
    sets = config["ablation"]["sets"]
    out = []
    for horizon in sorted(runs["horizon_h"].unique()):
        part = runs[runs["horizon_h"] == horizon]
        first = rows[part["run_id"].iloc[0]]
        idx = resamples(len(first), settings)
        base = boot_rmse(first["persistence"] - first["y_true"], idx)
        base_rmse = rmse_of(first["persistence"] - first["y_true"])
        for model in config["ablation"]["models"]:
            skill, boot = {}, {}
            for name in sets:
                run_id = part.loc[(part["model"] == model) & (part["feature_set"] == name), "run_id"].item()
                frame = rows[run_id]
                if not frame.index.equals(first.index):
                    raise RuntimeError("E2 sets are not on the same test rows")
                skill[name] = 1 - rmse_of(frame["y_pred"] - frame["y_true"]) / base_rmse
                boot[name] = 1 - boot_rmse(frame["y_pred"] - frame["y_true"], idx) / base
            for before, name in zip(sets, sets[1:]):
                low, high = interval(boot[name] - boot[before], settings["level"])
                out.append({"model": model, "horizon_h": int(horizon), "set": name,
                            "gain": skill[name] - skill[before], "ci": (low, high)})
    return pd.DataFrame(out)


def excludes_zero(ci):
    return ci[0] > 0 or ci[1] < 0


def ci_text(ci, digits=4):
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def write(config, root=PROJECT_ROOT):
    target_coverage = config["uncertainty"]["coverage"]
    settings = config["uncertainty"]["bootstrap"]
    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        intervals = interval_table(conn, config)
        shared, _ = common_rows(conn)
        boot = bootstrap_table(shared, settings)
        has_e2 = conn.execute("SELECT COUNT(*) FROM model_runs WHERE scenario = ?", (E2,)).fetchone()[0] > 0
        gains = gain_table(conn, config) if has_e2 else None
    finally:
        conn.close()
    created = datetime.now(timezone.utc).strftime(TIME_FORMAT)
    lines = [
        "# Uncertainty: conformal intervals and bootstrap confidence intervals",
        "",
        f"Generated by `python -m floodguard.uncertainty` from model_runs and forecasts. Created {created} at commit "
        f"{git_commit(root)}.",
        "",
        "## Split conformal intervals",
        "",
        f"For each E1 and E4 run, q is the ceil((n+1) x {target_coverage:.2f})-th smallest absolute validation "
        "residual of the change prediction (n validation rows), and the interval is the point forecast +/- q in "
        "level. The intervals are stored in forecasts.lower and forecasts.upper; q was not adjusted after looking "
        f"at the test block. Target coverage {target_coverage:.0%}.",
        "",
    ]
    lines += table_lines(["model", "horizon (h)", "validation n", "q (m)", "test rows", "coverage", "target",
                          "high-water rows", "high-water coverage", "target", "mean width (m)"],
                         [(r.model, r.horizon_h, r.validation_rows, fmt(r.q), r.test_rows, f"{r.coverage:.3f}",
                           f"{target_coverage:.2f}", r.high_water_rows, fmt(r.high_water_coverage, 3),
                           f"{target_coverage:.2f}", fmt(r.width)) for r in intervals.itertuples()])
    lines += ["", f"Overall test coverage ranges from {intervals['coverage'].min():.3f} to "
              f"{intervals['coverage'].max():.3f}; high-water coverage from "
              f"{intervals['high_water_coverage'].min():.3f} to {intervals['high_water_coverage'].max():.3f}. "
              f"{int((intervals['high_water_coverage'] < target_coverage).sum())} of {len(intervals)} runs fall short "
              f"of {target_coverage:.0%} on high-water rows, as found.", ""]

    lines += ["## Bootstrap confidence intervals", "",
              f"Moving-block bootstrap over the common test rows of the seven models ({', '.join(f'{h} h {len(f)}' for h, f in shared.items())} "
              f"rows, as in results_e4.md), blocks of {settings['block_h']} consecutive rows, {settings['resamples']} "
              f"resamples, seed {settings['seed']}, {settings['level']:.0%} percentile intervals. All models are "
              "resampled on the same rows. A difference is RMSE of the model minus RMSE of the other; * marks an "
              "interval that excludes 0.", ""]
    lines += table_lines(["model", "horizon (h)", "test RMSE (m)", "95% CI", "skill", "95% CI",
                          "vs persistence (m)", "95% CI", "vs ridge (m)", "95% CI"],
                         [(r.model, r.horizon_h, fmt(r.rmse), ci_text(r.rmse_ci), fmt(r.skill, 3),
                           ci_text(r.skill_ci, 3), "-" if r.model == "persistence" else f"{r.vs_persistence:+.4f}",
                           "-" if r.model == "persistence" else ci_text(r.vs_persistence_ci)
                           + (" *" if excludes_zero(r.vs_persistence_ci) else ""),
                           "-" if r.model == "ridge" else f"{r.vs_ridge:+.4f}",
                           "-" if r.model == "ridge" else ci_text(r.vs_ridge_ci)
                           + (" *" if excludes_zero(r.vs_ridge_ci) else ""))
                          for r in boot.itertuples()])
    others = boot[boot["model"] != "persistence"]
    not_ridge = boot[boot["model"] != "ridge"]
    better = not_ridge[not_ridge["vs_ridge_ci"].map(lambda ci: ci[1] < 0)]
    worse = not_ridge[not_ridge["vs_ridge_ci"].map(lambda ci: ci[0] > 0)]
    lines += ["", f"{int(others['vs_persistence_ci'].map(excludes_zero).sum())} of {len(others)} differences against "
              f"persistence exclude 0. Against ridge, {len(better)} of {len(not_ridge)} intervals lie wholly below 0 "
              f"({', '.join(f'{r.model} {r.horizon_h} h' for r in better.itertuples()) or 'none'}) and {len(worse)} "
              f"wholly above 0 ({', '.join(f'{r.model} {r.horizon_h} h' for r in worse.itertuples()) or 'none'}).", ""]

    if gains is not None:
        lines += ["## E2 skill gains", "",
                  "Skill gain of each feature set over the set before it, on the E2 test rows (the E1 rows), with the "
                  "same bootstrap; * marks an interval that excludes 0.", ""]
        lines += table_lines(["model", "horizon (h)", "set added", "skill gain", "95% CI"],
                             [(r.model, r.horizon_h, LABELS[r.set], f"{r.gain:+.3f}",
                               ci_text(r.ci, 3) + (" *" if excludes_zero(r.ci) else "")) for r in gains.itertuples()])
        lines += ["", f"{int(gains['ci'].map(excludes_zero).sum())} of {len(gains)} gains have an interval that "
                  "excludes 0."]
    target = root / config["paths"]["reports_dir"] / "uncertainty.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target, intervals, boot, gains


def main():
    argparse.ArgumentParser(description="Add conformal intervals and write reports/uncertainty.md.").parse_args()
    config = load_config()
    started = time.perf_counter()
    found = apply_intervals(config)
    middle = time.perf_counter()
    report, *_ = write(config)
    print(f"conformal intervals for {len(found)} runs, {middle - started:.0f} s")
    print(f"wrote {report.relative_to(PROJECT_ROOT)}, {time.perf_counter() - started:.0f} s in all")


if __name__ == "__main__":
    main()
