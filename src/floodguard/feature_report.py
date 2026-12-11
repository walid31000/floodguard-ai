"""Figures and reports/features.md for `python -m floodguard.features`.

Everything here reads hourly_inputs and the feature table. Thresholds, lags and
the event shown are taken from the train block only.
"""

import numpy as np
import pandas as pd

from floodguard.availability import navan_events
from floodguard.config import PROJECT_ROOT
from floodguard.features import block_bounds, era5_cells, feature_definitions, gap_by_block

BLOCK_COLOURS = {"train": "#e8eef7", "validation": "#f7f0e1", "test": "#f3e6ec"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def block_times(index, config):
    return {block: (index[first], index[last - 1])
            for block, (first, last) in block_bounds(len(index), config["split_fractions"]).items()}


def catchment_rain(inputs, config):
    return inputs[era5_cells(config, "precip_mm")].mean(axis=1, skipna=False)


def train_part(frame, config):
    first, last = block_bounds(len(frame), config["split_fractions"])["train"]
    return frame.iloc[first:last]


def lag_curve(driver, response, max_lag):
    """Pearson r of driver at t with response at t + lag, for lag 0 .. max_lag (pairs with both values)."""
    return pd.Series({lag: driver.corr(response.shift(-lag)) for lag in range(max_lag + 1)})


def lag_curves(inputs, config):
    """Train block only: Trim change vs Navan change, ERA5 catchment rain vs Navan change."""
    settings = config["features"]["figures"]
    train = train_part(inputs, config)
    navan_change = train["navan_level_m"].diff()
    return {
        "trim": lag_curve(train["trim_level_m"].diff(), navan_change, settings["trim_lag_max_h"]),
        "rain": lag_curve(catchment_rain(train, config), navan_change, settings["rain_lag_max_h"]),
    }


def events(inputs, config):
    return navan_events(inputs["navan_level_m"], inputs.index, config["events"], config["split_fractions"])


def overview_figure(inputs, config, found, root):
    plt = _plt()
    navan = inputs["navan_level_m"]
    fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
    for block, (first, last) in block_times(inputs.index, config).items():
        ax.axvspan(first, last, color=BLOCK_COLOURS[block], zorder=0, label=f"{block} block")
    ax.plot(navan.index, navan.to_numpy(), color="tab:blue", linewidth=0.6, label="Navan Weir hourly level")
    ax.axhline(found["threshold_m"], color="tab:red", linewidth=1, linestyle="--",
               label=f"95th percentile of train block, {found['threshold_m']:.3f} m")
    peaks = pd.to_datetime(found["events"]).tz_localize("UTC")
    ax.plot(peaks, navan.reindex(peaks).to_numpy(), "v", color="tab:red", markersize=6,
            label=f"events ({len(peaks)}, at least {config['events']['min_separation_h']} h apart)")
    ax.set_ylabel("Navan level (m OD)")
    ax.set_xlabel("UTC")
    ax.set_title("Navan Weir hourly level from hourly_inputs, 2020 to 2025")
    ax.legend(loc="upper right", fontsize=8, ncols=2)
    return save(fig, root / config["paths"]["reports_dir"] / "figures" / "navan_level_overview.png")


def lag_figure(curves, config, root):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    titles = {
        "trim": ("Trim change at t vs Navan change at t + lag", "Trim 1 h change"),
        "rain": ("ERA5 catchment rain at t vs Navan change at t + lag", "mean ERA5 precipitation of four cells"),
    }
    for ax, key in zip(axes, ("trim", "rain")):
        curve = curves[key]
        best = curve.idxmax()
        ax.plot(curve.index, curve.to_numpy(), marker="o", markersize=3, color="tab:blue")
        ax.axvline(best, color="tab:red", linestyle="--", linewidth=1)
        ax.annotate(f"best lag {best} h, r = {curve[best]:.3f}", xy=(best, curve[best]),
                    xytext=(8, -14), textcoords="offset points", color="tab:red", fontsize=9)
        ax.set_title(titles[key][0], fontsize=10)
        ax.set_xlabel("lag (h)")
        ax.set_ylabel("Pearson r")
        ax.grid(alpha=0.3)
    fig.suptitle("Train block only; changes are 1 h differences of hourly levels", fontsize=10)
    return save(fig, root / config["paths"]["reports_dir"] / "figures" / "lag_correlation.png")


def largest_train_event(inputs, config, found):
    train_end = block_times(inputs.index, config)["train"][1]
    peaks = pd.to_datetime(found["events"]).tz_localize("UTC")
    peaks = peaks[peaks <= train_end]
    levels = inputs["navan_level_m"].reindex(peaks)
    return levels.idxmax(), float(levels.max())


def event_figure(inputs, config, peak, root):
    plt = _plt()
    from matplotlib.lines import Line2D

    span = pd.Timedelta(hours=config["features"]["figures"]["event_window_h"])
    window = inputs.loc[peak - span:peak + span]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, height_ratios=[2, 1],
                                      layout="constrained")
    top.plot(window.index, window["navan_level_m"].to_numpy(), color="tab:blue", label="Navan Weir 07009")
    top.set_ylabel("Navan level (m OD)", color="tab:blue")
    right = top.twinx()
    right.plot(window.index, window["trim_level_m"].to_numpy(), color="tab:orange", label="Trim 07005")
    right.set_ylabel("Trim level (m OD)", color="tab:orange")
    top.axvline(peak, color="tab:red", linestyle="--", linewidth=1)
    handles = top.get_lines()[:1] + right.get_lines() + [Line2D([], [], color="tab:red", linestyle="--", label="Navan peak")]
    top.legend(handles=handles, loc="upper left", fontsize=8)
    top.set_title(f"Largest train block event, Navan peak {peak:%Y-%m-%d %H:%M} UTC, 72 h either side")

    hour = pd.Timedelta(hours=1)
    # hour-ending totals: each bar covers the hour before its label, the two sources side by side
    bottom.bar(window.index - hour * 0.75, window["dunsany_rain_mm"].to_numpy(), width=hour / 2,
               align="center", color="tab:green", label="Dunsany rain")
    bottom.bar(window.index - hour * 0.25, catchment_rain(window, config).to_numpy(), width=hour / 2,
               align="center", color="0.3", label="ERA5 catchment mean")
    bottom.set_ylabel("mm per hour")
    bottom.set_xlabel("UTC")
    bottom.legend(loc="upper left", fontsize=8)
    return save(fig, root / config["paths"]["reports_dir"] / "figures" / "event_response.png")


def save(fig, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120)
    _plt().close(fig)
    return target


def table_lines(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def first_set(name, sets):
    return next((set_name for set_name, members in sets.items() if name in members), "-")


def write(inputs, table, soil_stats, config, root=PROJECT_ROOT):
    """Write the three figures and reports/features.md. Returns the report path."""
    found = events(inputs, config)
    curves = lag_curves(inputs, config)
    peak, peak_level = largest_train_event(inputs, config, found)
    overview_figure(inputs, config, found, root)
    lag_figure(curves, config, root)
    event_figure(inputs, config, peak, root)

    times = block_times(inputs.index, config)
    sets = config["features"]["sets"]
    lines = [
        "# Features",
        "",
        "Generated by `python -m floodguard.features`. The table hourly_features is built from hourly_inputs "
        "only (written by `python -m floodguard.clean`) and stored in the database; each run drops and rebuilds "
        "it. Every feature at hour t uses inputs at t or earlier. Rain at hour t is the total for the hour "
        "ending at t, so a sum over h hours covers (t-h, t]. Nothing is filled or interpolated: a feature whose "
        "window holds a missing hour is NULL, and gap_flag = 1 on any row with a NULL feature.",
        "",
        "Blocks: " + "; ".join(f"{block} {first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M}"
                                 for block, (first, last) in times.items()) + " UTC.",
        "",
        "## Feature list",
        "",
        "The first set column names the smallest ablation set (features.sets in config.yaml) that holds the "
        "feature; each set includes the one before it.",
        "",
    ]
    lines += table_lines(["name", "source", "window", "meaning", "first set"],
                         [(row["name"], row["source"], row["window"], row["meaning"], first_set(row["name"], sets))
                          for row in feature_definitions(config)])
    lines += ["", "Targets: navan_target_3h and navan_target_6h, the Navan level at t + 3 h and t + 6 h. "
              "They are not features and do not set gap_flag.", "",
              "Feature sets: " + ", ".join(f"{name} ({len(members)})" for name, members in sets.items()) + "."]

    lines += ["", "## Rows with gap_flag", ""]
    lines += table_lines(["block", "rows", "gap_flag = 1", "%"],
                         [(row["block"], row["rows"], row["gap_flag"], f"{row['pct']:.2f}")
                          for row in gap_by_block(table, config)])
    leading = int(table["gap_flag"].cumprod().sum())
    longest = max(config["features"]["rain_sums_h"])
    lines += ["", f"The first {leading} hours of the grid are flagged because the {longest} h rain sums reach back "
              "before hourly_inputs starts."]

    lines += ["", "## Soil moisture train statistics", "",
              "Mean and standard deviation (ddof 1) of each ERA5 cell over the train block, used for the "
              "z-scores in every block. Values in m3/m3.", ""]
    lines += table_lines(["column", "train mean", "train std"],
                         [(column, f"{value['mean']:.4f}", f"{value['std']:.4f}") for column, value in soil_stats.items()])
    lines += ["", "The mean and std are fitted once on the train block and applied unchanged to all blocks, as with "
              "any scaler fitted on training data. Validation and test features use only statistics from a period "
              "that ends before they start, so evaluation sees no future data. Inside the train block a z-score uses "
              "statistics that include later train hours; this affects training inputs only, not any evaluated "
              "number. The future-perturbation test holds these statistics fixed for a train-block t0 for this "
              "reason."]

    trim, rain = curves["trim"], curves["rain"]
    lines += ["", "## Lags (train block)", "",
              "![Lag correlation](figures/lag_correlation.png)", "",
              "Pearson r on the train block, pairs where both values exist.", ""]
    lines += table_lines(["relation", "lags tried (h)", "best lag (h)", "r at best lag", "r at lag 0"], [
        ("Trim 1 h change at t, Navan 1 h change at t + lag", f"0 to {trim.index[-1]}", trim.idxmax(),
         f"{trim.max():.3f}", f"{trim.iloc[0]:.3f}"),
        ("ERA5 catchment rain at t, Navan 1 h change at t + lag", f"0 to {rain.index[-1]}", rain.idxmax(),
         f"{rain.max():.3f}", f"{rain.iloc[0]:.3f}"),
    ])

    lines += ["", "## Navan level and events", "",
              "![Navan level overview](figures/navan_level_overview.png)", "",
              f"Threshold {found['threshold_m']:.3f} m OD (95th percentile of the train block), "
              f"{found['n_events']} events: " + ", ".join(f"{b['block']} {b['events']}" for b in found["blocks"]) + ".",
              "", "## Largest train block event", "",
              "![Event response](figures/event_response.png)", "",
              f"Navan peak {peak_level:.3f} m OD at {peak:%Y-%m-%d %H:%M} UTC, with Dunsany and ERA5 catchment "
              f"rain as hourly bars and Trim and Navan levels, {config['features']['figures']['event_window_h']} h "
              "either side.",
              "", "## Choices made on the train block", "",
              "The soil moisture statistics, the event threshold, the lag curves and the event shown above all use "
              "the train block only. The validation and test blocks were not looked at to choose any feature, "
              "window or lag."]
    target = root / config["paths"]["reports_dir"] / "features.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
