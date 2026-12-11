"""Navan level episodes: figure and table for reports/data_quality.md.

Used by `python -m floodguard.clean`. Levels are the readings as stored in
raw_levels (empty values as missing), so periods that the cleaning sets to NULL
still show; suspect periods are shaded. Rain comes from the clean tables.
"""

import sqlite3

import numpy as np
import pandas as pd

from floodguard.config import PROJECT_ROOT

QUARTER = pd.Timedelta("15min")


def load_series(conn, config):
    """15 min levels for both gauges, Dunsany hourly rain and ERA5 precipitation of one point."""
    stations = {station["role"]: station["station_no"] for station in config["opw"]["stations"].values()}
    start, end = pd.Timestamp(config["clean"]["start"]), pd.Timestamp(config["clean"]["end"])
    levels = {}
    for role, station_no in stations.items():
        # ISO text with a Z suffix sorts in time order, so the window can be selected as text
        frame = pd.read_sql("SELECT timestamp_text, value_text, quality_code_text FROM raw_levels "
                            "WHERE station_id = ? AND timestamp_text >= ? AND timestamp_text < ?",
                            conn, params=(station_no, f"{start:%Y-%m-%d}", f"{end + pd.Timedelta(days=1):%Y-%m-%d}"))
        index = pd.to_datetime(frame["timestamp_text"], format="ISO8601", utc=True)
        levels[role] = pd.DataFrame({
            "level_m": pd.to_numeric(frame["value_text"].replace("", np.nan)).to_numpy(),
            "quality_code": pd.to_numeric(frame["quality_code_text"]).to_numpy(),
        }, index=index).sort_index()
    rain = pd.read_sql("SELECT timestamp_utc, rain_mm FROM clean_weather WHERE station_id = ?", conn,
                       params=(config["met"]["station_id"],))
    era5 = pd.read_sql("SELECT timestamp_utc, precip_mm FROM clean_reanalysis WHERE station_id = ?", conn,
                       params=(config["clean"]["episodes"]["point"],))
    return {
        "navan": levels["target"],
        "trim": levels["upstream"],
        "rain": pd.Series(rain["rain_mm"].to_numpy(), index=pd.to_datetime(rain["timestamp_utc"], utc=True)),
        "era5": pd.Series(era5["precip_mm"].to_numpy(), index=pd.to_datetime(era5["timestamp_utc"], utc=True)),
    }


def level_at(levels, time):
    return levels["level_m"].get(time, np.nan)


def gap_after(levels, end):
    """Missing time after the reading at end, until the next valid reading (zero if the next one is valid)."""
    later = levels["level_m"].loc[end + QUARTER:].dropna()
    if later.empty:
        return None
    return later.index[0] - end - QUARTER


def episode_rows(series, config):
    settings = config["clean"]["episodes"]
    trim_after = pd.Timedelta(hours=settings["trim_after_h"])
    rows = []
    for episode in settings["list"]:
        start, end = pd.Timestamp(episode["start"]), pd.Timestamp(episode["end"])
        before = start - QUARTER
        hour = start.floor("1h")
        rain_window = slice(hour - pd.Timedelta(hours=23), hour)
        rows.append({
            "start": start,
            "end": end,
            "navan_change": level_at(series["navan"], end) - level_at(series["navan"], before),
            "navan_range": series["navan"]["level_m"].loc[before:end].agg(lambda x: x.max() - x.min()),
            "trim_change": level_at(series["trim"], end) - level_at(series["trim"], before),
            "trim_change_after": level_at(series["trim"], end + trim_after) - level_at(series["trim"], end),
            "rain_24h": series["rain"].loc[rain_window].sum(min_count=1),
            "era5_24h": series["era5"].loc[rain_window].sum(min_count=1),
            "gap_after": gap_after(series["navan"], end),
        })
    return rows


def describe_gap(gap):
    if gap is None:
        return "no later reading"
    if gap == pd.Timedelta(0):
        return "no"
    hours = gap / pd.Timedelta(hours=1)
    return f"yes, {int(gap / QUARTER)} readings ({hours / 24:.1f} days)" if hours >= 48 else \
        f"yes, {int(gap / QUARTER)} readings ({hours:.2f} h)"


def episode_figure(series, config, root=PROJECT_ROOT):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    settings = config["clean"]["episodes"]
    context = pd.Timedelta(hours=settings["context_h"])
    episodes = settings["list"]
    fig = plt.figure(figsize=(13, 5.2 * len(episodes)), layout="constrained")
    panels = fig.subfigures(len(episodes), 1, hspace=0.04)
    for panel, episode in zip(panels, episodes):
        start, end = pd.Timestamp(episode["start"]), pd.Timestamp(episode["end"])
        window = slice(start - context, end + context)
        top, bottom = panel.subplots(2, 1, sharex=True, height_ratios=[3, 1])

        navan = series["navan"]["level_m"].loc[window]
        trim = series["trim"]["level_m"].loc[window]
        top.plot(navan.index, navan.to_numpy(), color="tab:blue", linewidth=1.2, label="Navan Weir 07009")
        top.set_ylabel("Navan level (m OD)", color="tab:blue")
        right = top.twinx()
        right.plot(trim.index, trim.to_numpy(), color="tab:orange", linewidth=1.2, label="Trim 07005")
        right.set_ylabel("Trim level (m OD)", color="tab:orange")
        top.axvspan(start - QUARTER, end, color="0.85", zorder=0)
        for period in config["clean"].get("suspect_periods", []):
            first, last = pd.Timestamp(period["start"]), pd.Timestamp(period["end"])
            if first <= end + context and last >= start - context:
                top.axvspan(first, last - QUARTER, facecolor="none", edgecolor="tab:red", hatch="//",
                            linewidth=0, zorder=0)
        title = f"{start:%Y-%m-%d %H:%M}" + ("" if end == start else f" to {end:%Y-%m-%d %H:%M}") + " UTC"
        panel.suptitle(title, x=0.01, ha="left", fontsize=11)
        handles = top.get_lines() + right.get_lines() + [
            Patch(color="0.85", label="episode"),
            Patch(facecolor="none", edgecolor="tab:red", hatch="//", label="suspect period (set to NULL)")]
        top.legend(handles=handles, loc="upper left", fontsize=8)
        top.tick_params(labelbottom=False)

        rain = series["rain"].loc[window]
        era5 = series["era5"].loc[window]
        # hourly totals for the hour ending at the label, so each bar spans the hour before it
        bottom.bar(rain.index, rain.to_numpy(), width=-1 / 24, align="edge", color="tab:green", alpha=0.6,
                   label="Dunsany rain (hour ending)")
        bottom.step(era5.index, era5.to_numpy(), where="pre", color="black", linewidth=1,
                    label=f"ERA5 {settings['point']} precipitation (hour ending)")
        bottom.set_ylabel("mm per hour")
        bottom.legend(loc="upper left", fontsize=8)
        bottom.set_xlim(start - context, end + context)
        bottom.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 6)))
        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        bottom.set_xlabel("UTC")
    target = root / settings["figure"]
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return target


def report_lines(series, config, markdown_table):
    settings = config["clean"]["episodes"]
    figure = settings["figure"].removeprefix(config["paths"]["reports_dir"] + "/")
    lines = [
        "## Navan episodes",
        "",
        "The largest Navan changes before suspect periods were set, shown with Trim and rain, as read from "
        "the raw files. The grey band runs from the reading before the first change to the last reading of "
        "the episode; hatched red marks the suspect periods in clean.suspect_periods.",
        "",
        f"![Navan episodes]({figure})",
        "",
        "Changes are taken from the reading 15 min before the start to the reading at the end, and the "
        "Navan range is the highest minus the lowest reading over the same readings; the Trim "
        f"change after is from the end to {settings['trim_after_h']} h later. Rain is the total of the 24 "
        "hourly values ending at the hour that contains the start (a missing hour counts as zero). "
        "'Next readings missing' says whether the Navan reading 15 min after the end is missing, and if so "
        "how many readings are missing before the next valid one.",
        "",
    ]
    rows = []
    for row in episode_rows(series, config):
        span = f"{row['start']:%Y-%m-%d %H:%M}" + ("" if row["end"] == row["start"] else f" to {row['end']:%Y-%m-%d %H:%M}")
        rows.append((span, f"{row['navan_change']:+.3f}", f"{row['navan_range']:.3f}", f"{row['trim_change']:+.3f}",
                     f"{row['trim_change_after']:+.3f}", f"{row['rain_24h']:.1f}", f"{row['era5_24h']:.1f}",
                     describe_gap(row["gap_after"])))
    lines += markdown_table(["episode (UTC)", "Navan change (m)", "Navan range in episode (m)", "Trim change, same window (m)",
                             f"Trim change, {settings['trim_after_h']} h after (m)", "Dunsany rain 24 h before (mm)",
                             f"ERA5 {settings['point']} 24 h before (mm)", "next Navan readings missing"], rows)

    return lines


def build(config, root=PROJECT_ROOT):
    """Read the clean tables, write the episode figure and return the report section lines."""
    from floodguard.clean import markdown_table

    conn = sqlite3.connect(root / config["paths"]["database"])
    try:
        series = load_series(conn, config)
    finally:
        conn.close()
    episode_figure(series, config, root)
    return report_lines(series, config, markdown_table)
