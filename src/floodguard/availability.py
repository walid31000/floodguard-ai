"""Data availability report for the raw sources over the study period.

Run with `python -m floodguard.availability`. Writes reports/data_availability.md
and reports/data_availability.json.
"""

import json

import numpy as np
import pandas as pd

from floodguard import sources
from floodguard.config import load_config, project_path, raw_path, study_grid, study_period
from floodguard.download import MTIME_NOTE
from floodguard.evaluation import persistence_reference
from floodguard.features import block_bounds, build_hourly_table, dedupe


def fmt_time(timestamp):
    if timestamp is None or pd.isna(timestamp):
        return None
    return pd.Timestamp(timestamp).strftime("%Y-%m-%d %H:%M")


def in_window(frame, start, end):
    return frame[(frame.index >= start) & (frame.index < end)]


def longest_run(flags):
    """Length and start position of the longest run of True values."""
    best_length, best_start = 0, None
    run_length, run_start = 0, None
    for position, flag in enumerate(flags):
        if flag:
            if run_length == 0:
                run_start = position
            run_length += 1
            if run_length > best_length:
                best_length, best_start = run_length, run_start
        else:
            run_length = 0
    return best_length, best_start


def coverage(series, interval, grid):
    """Coverage of one series on the study grid, with timestamp regularity checks."""
    interval_td = pd.Timedelta(interval)
    start, end = grid[0], grid[-1] + interval_td
    index = series.index
    missing = dedupe(series).reindex(grid).isna().to_numpy()
    run_length, run_start = longest_run(missing)
    gaps = pd.Series(index.sort_values()).diff().dropna()
    return {
        "first": fmt_time(index.min()),
        "last": fmt_time(index.max()),
        "rows_in_file": int(len(series)),
        "rows_in_period": int(((index >= start) & (index < end)).sum()),
        "expected_rows": int(len(grid)),
        "pct_missing": round(100 * missing.mean(), 4),
        "longest_gap_h": round(run_length * interval_td / pd.Timedelta(hours=1), 2),
        "longest_gap_start": fmt_time(grid[run_start]) if run_start is not None else None,
        "pct_nominal_interval": round(100 * (gaps == interval_td).mean(), 2),
        "duplicate_timestamps": int(index.duplicated().sum()),
    }


def quality_codes(levels, start, end):
    window = in_window(levels, start, end)
    codes = window["quality_code"]
    rows = codes.value_counts().sort_index()
    value_missing = window["level_m"].isna().groupby(codes).sum()
    total = len(window)
    return {
        "distinct_codes_in_file": sorted(int(code) for code in levels["quality_code"].unique()),
        "codes": [
            {
                "code": int(code),
                "rows": int(rows[code]),
                "share_pct": round(100 * rows[code] / total, 3),
                "value_missing": int(value_missing[code]),
            }
            for code in rows.index
        ],
    }


def common_window(series_by_name, start, end):
    first_valid, last_valid = {}, {}
    for name, series in series_by_name.items():
        valid = in_window(dedupe(series).dropna(), start, end)
        first_valid[name] = valid.index.min()
        last_valid[name] = valid.index.max()
    latest_start = max(first_valid, key=first_valid.get)
    earliest_end = min(last_valid, key=last_valid.get)
    return {
        "start": fmt_time(first_valid[latest_start]),
        "end": fmt_time(last_valid[earliest_end]),
        "latest_start_series": latest_start,
        "earliest_end_series": earliest_end,
        "first_valid": {name: fmt_time(value) for name, value in first_valid.items()},
        "last_valid": {name: fmt_time(value) for name, value in last_valid.items()},
    }


def navan_events(navan_hourly, hourly_grid, events_config, split_fractions):
    """Secondary metric: peaks above a train-block quantile, at least min_separation_h apart."""
    quantile = events_config["quantile"]
    threshold = float(navan_hourly.iloc[:block_bounds(len(hourly_grid), split_fractions)["train"][1]].quantile(quantile))

    separation = pd.Timedelta(hours=events_config["min_separation_h"])
    window = 2 * events_config["min_separation_h"] + 1
    rolling_max = navan_hourly.rolling(window, center=True, min_periods=1).max()
    # stable sort: among equal peak values the earliest hour comes first
    peaks = navan_hourly[(navan_hourly == rolling_max) & (navan_hourly > threshold)].sort_values(
        ascending=False, kind="stable")

    accepted = []
    for time in peaks.index:
        if all(abs(time - other) >= separation for other in accepted):
            accepted.append(time)
    accepted.sort()

    blocks = []
    for name, (first, last) in block_bounds(len(hourly_grid), split_fractions).items():
        count = sum(1 for time in accepted if hourly_grid[first] <= time <= hourly_grid[last - 1])
        blocks.append({
            "block": name,
            "start": fmt_time(hourly_grid[first]),
            "end": fmt_time(hourly_grid[last - 1]),
            "events": count,
        })
    return {
        "threshold_m": round(threshold, 3),
        "quantile": quantile,
        "min_separation_h": events_config["min_separation_h"],
        "n_events": len(accepted),
        "blocks": blocks,
        "test_block_flag": blocks[-1]["events"] < 2,
        "events": [fmt_time(time) for time in accepted],
    }


def lag_curve(trim, navan, max_lag):
    by_lag = {lag: float(trim.corr(navan.shift(-lag))) for lag in range(max_lag + 1)}
    valid = {lag: value for lag, value in by_lag.items() if not np.isnan(value)}
    best = max(valid, key=valid.get)
    return {"best_lag_h": best, "best_r": round(valid[best], 4), "by_lag": {k: round(v, 4) for k, v in by_lag.items()}}


def lag_correlations(trim_hourly, navan_hourly, max_lag):
    """Correlation of Trim at t with Navan at t + lag, on levels and on first differences."""
    return {
        "levels": lag_curve(trim_hourly, navan_hourly, max_lag),
        "differences": lag_curve(trim_hourly.diff(), navan_hourly.diff(), max_lag),
    }


def recent_format_note(recent, complete_level, station_no):
    staff = recent["staff_m"]
    change_recent = staff.diff()
    change_complete = dedupe(complete_level).diff()
    offsets = {}
    for hours in (-1, 0, 1):
        shifted = change_recent.copy()
        shifted.index = shifted.index + pd.Timedelta(hours=hours)
        offsets[hours] = round(float(shifted.corr(change_complete)), 4)
    best_offset = max(offsets, key=offsets.get)
    return {
        "station_no": station_no,
        "rows": int(len(staff)),
        "first": fmt_time(staff.index.min()),
        "last": fmt_time(staff.index.max()),
        "median_interval_min": float(staff.index.to_series().diff().dt.total_seconds().median() / 60),
        "staff_min_m": float(staff.min()),
        "staff_max_m": float(staff.max()),
        "pct_missing": round(100 * staff.isna().mean(), 2),
        "change_corr_by_offset_h": offsets,
        "best_offset_h": best_offset,
    }


def gap_summary(table, navan_row, split_fractions, lookback_h):
    flagged = table["gap_flag"] == 1
    per_block = {
        name: int(flagged.iloc[first:last].sum())
        for name, (first, last) in block_bounds(len(table), split_fractions).items()
    }
    start = table.index[0]
    opening_end = start + pd.Timedelta(hours=lookback_h)
    opening = flagged[table.index <= opening_end]
    return {
        "navan_longest_gap_h": navan_row["longest_gap_h"],
        "navan_longest_gap_start": navan_row["longest_gap_start"],
        "flagged_hours": int(flagged.sum()),
        "hours_in_period": int(len(table)),
        "flagged_by_block": per_block,
        "lookback_h": lookback_h,
        "opening_start": fmt_time(start),
        "opening_end": fmt_time(opening_end),
        "opening_flagged": int(opening.sum()),
        "opening_last_flagged": fmt_time(opening[opening].index.max()) if opening.any() else None,
    }


def high_runs(mask):
    """Contiguous hourly runs where mask is True: (count, longest length, longest start)."""
    times = mask.index[mask.to_numpy()]
    if len(times) == 0:
        return 0, 0, None
    breaks = pd.Series(times).diff() != pd.Timedelta(hours=1)
    run_id = breaks.cumsum()
    lengths = run_id.value_counts()
    longest = int(lengths.idxmax())
    return int(lengths.size), int(lengths.max()), times[(run_id == longest).to_numpy()][0]


def soil_range_check(era5, start, end, check_config):
    """Highest hourly soil moisture at one point, compared with the other points at the same hours."""
    point = check_config["point"]
    threshold = check_config["threshold_m3m3"]
    columns = ["soil_moisture_0_7cm", "soil_moisture_7_28cm"]
    soil = pd.concat(
        {(name, column): in_window(frame, start, end)[column] for name, frame in era5.items() for column in columns},
        axis=1,
    )

    top_times = {}
    for column in columns:
        for time in soil[(point, column)].nlargest(check_config["top_n"]).index:
            top_times.setdefault(time, []).append(column)
    top_rows = []
    for time in sorted(top_times):
        top_rows.append({
            "time": fmt_time(time),
            "top_for": [column.removeprefix("soil_moisture_").replace("_", "-") for column in top_times[time]],
            "values": {f"{name} {column.removeprefix('soil_moisture_').replace('_', '-')}": round(float(soil.at[time, (name, column)]), 3)
                       for column in columns for name in era5},
        })

    hours_above = {
        name: {column: int((soil[(name, column)] > threshold).sum()) for column in columns}
        for name in era5
    }

    pattern = {}
    for column in columns:
        mask = soil[(point, column)] > threshold
        runs, longest, longest_start = high_runs(mask)
        above = mask[mask]
        pattern[column] = {
            "hours": int(mask.sum()),
            "share_pct": round(100 * float(mask.mean()), 1),
            "runs": runs,
            "longest_run_h": longest,
            "longest_run_start": fmt_time(longest_start),
            "first": fmt_time(above.index.min()) if runs else None,
            "last": fmt_time(above.index.max()) if runs else None,
            "hours_by_year": {int(year): int(count) for year, count in above.groupby(above.index.year).size().items()},
            "months_with_hours": int(above.index.strftime("%Y-%m").nunique()) if runs else 0,
        }
    return {
        "point": point,
        "threshold_m3m3": threshold,
        "top_n": check_config["top_n"],
        "top_rows": top_rows,
        "hours_above": hours_above,
        "pattern": pattern,
        "ceiling": {
            name: {column: round(float(soil[(name, column)].max()), 3) for column in columns}
            for name in era5
        },
    }


def build_results(config):
    opw = config["opw"]
    met = config["met"]
    om = config["openmeteo"]
    start, end = study_period(config)
    quarter_grid = study_grid(config, opw["interval"])
    hourly_grid = study_grid(config, met["interval"])
    split = config["split_fractions"]

    table = build_hourly_table(config)

    levels, level_meta = {}, {}
    for name, station in opw["stations"].items():
        file = opw["files"]["tsvalues"].format(station_no=station["station_no"])
        levels[name], level_meta[name] = sources.read_opw_levels(raw_path(config, file))

    met_frame, met_meta = sources.read_met_hourly(raw_path(config, met["file"]))
    era5, era5_meta = {}, {}
    for point in om["points"]:
        era5[point], era5_meta[point] = sources.read_era5(raw_path(config, om["file"].format(point=point)))

    recent = {}
    for name, station in opw["stations"].items():
        file = opw["files"]["recent"].format(station_no=station["station_no"])
        recent[name] = sources.read_opw_recent(raw_path(config, file))

    coverage_rows = []
    for name, station in opw["stations"].items():
        coverage_rows.append({
            "source": "OPW",
            "series": f"{name} level_m",
            "station": station["station_no"],
            "interval": opw["interval"],
            **coverage(levels[name]["level_m"], opw["interval"], quarter_grid),
        })
    coverage_rows.append({
        "source": "Met Eireann",
        "series": "Dunsany rain_mm",
        "station": met["station_id"],
        "interval": met["interval"],
        **coverage(met_frame["rain_mm"], met["interval"], hourly_grid),
    })
    for point in om["points"]:
        coverage_rows.append({
            "source": "Open-Meteo ERA5",
            "series": f"{point} precip_mm",
            "station": point,
            "interval": om["interval"],
            **coverage(era5[point]["precip_mm"], om["interval"], hourly_grid),
        })

    met_window = in_window(met_frame, start, end)
    irain_counts = {
        ("blank" if pd.isna(code) else str(int(code))): int(count)
        for code, count in met_window["irain"].value_counts(dropna=False).items()
    }
    met_block = {
        "pct_missing_rain": round(100 * met_window["rain_mm"].isna().mean(), 4),
        "irain_counts": irain_counts,
        "irain_distinct_in_file": sorted(
            ("blank" if pd.isna(code) else str(int(code)))
            for code in met_frame["irain"].unique()
        ),
    }

    era5_rows = []
    for point, coords in om["points"].items():
        window = in_window(era5[point], start, end)
        era5_rows.append({
            "point": point,
            "requested_latitude": coords["latitude"],
            "requested_longitude": coords["longitude"],
            "expected_cell": [coords["cell_latitude"], coords["cell_longitude"]],
            "returned_latitude": era5_meta[point]["latitude"],
            "returned_longitude": era5_meta[point]["longitude"],
            "precip_range_mm": [float(window["precip_mm"].min()), float(window["precip_mm"].max())],
            "soil_0_7_range": [float(window["soil_moisture_0_7cm"].min()), float(window["soil_moisture_0_7cm"].max())],
            "soil_7_28_range": [float(window["soil_moisture_7_28cm"].min()), float(window["soil_moisture_7_28cm"].max())],
            "pct_missing_soil_0_7": round(100 * window["soil_moisture_0_7cm"].isna().mean(), 4),
            "pct_missing_soil_7_28": round(100 * window["soil_moisture_7_28cm"].isna().mean(), 4),
        })
    returned_cells = {(row["returned_latitude"], row["returned_longitude"]) for row in era5_rows}

    navan_name = next(name for name, station in opw["stations"].items() if station["role"] == "target")
    upstream_name = next(name for name, station in opw["stations"].items() if station["role"] == "upstream")
    navan = levels[navan_name]["level_m"]
    trim = levels[upstream_name]["level_m"]

    overlap_series = {
        f"{navan_name} level_m": navan,
        f"{upstream_name} level_m": trim,
        "Dunsany rain_mm": met_frame["rain_mm"],
    }
    for point in om["points"]:
        overlap_series[f"{point} precip_mm"] = era5[point]["precip_mm"]

    navan_row = next(row for row in coverage_rows if row["series"] == f"{navan_name} level_m")
    persistence = persistence_reference(table, config)

    return {
        "study_period": {
            "start": fmt_time(start),
            "end_inclusive": fmt_time(quarter_grid[-1]),
            "hourly_last": fmt_time(hourly_grid[-1]),
        },
        "split_fractions": split,
        "coverage": coverage_rows,
        "gap": gap_summary(table, navan_row, split, config["features"]["input_lookback_h"]),
        "soil_check": soil_range_check(era5, start, end, config["soil_check"]),
        "opw_quality": {name: quality_codes(levels[name], start, end) for name in levels},
        "opw_metadata": level_meta,
        "met_metadata": met_meta,
        "met": met_block,
        "era5": {
            "points": era5_rows,
            "returned_cells_distinct": len(returned_cells) == len(era5_rows),
            "metadata": era5_meta,
            "grid_resolution_deg": om["grid_resolution_deg"],
            "model": om["model"],
        },
        "overlap": common_window(overlap_series, start, end),
        "events": navan_events(table["navan_level_m"], hourly_grid, config["events"], split),
        "persistence": persistence,
        "lag": lag_correlations(table["trim_level_m"], table["navan_level_m"], config["lag"]["max_h"]),
        "recent": [
            recent_format_note(recent[name], levels[name]["level_m"], opw["stations"][name]["station_no"])
            for name in recent
        ],
        "recent_note": "Staff gauge readings, not OD. Not part of the dataset.",
        "manifest_note": MTIME_NOTE,
    }


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def render_markdown(results, config):
    period = results["study_period"]
    gap = results["gap"]
    events = results["events"]
    sections = []
    sections.append(
        "# Data availability\n\n"
        f"Study period: {period['start']} to {period['end_inclusive']} UTC (15 min grid for OPW, "
        f"hourly grid for Met Eireann and ERA5, last hourly slot {period['hourly_last']}).\n\n"
        "All times are UTC. Missing means no valid value on the expected grid; timestamps absent from the file count as missing. "
        "Generated by `python -m floodguard.availability`.\n\n"
        "Coverage, quality codes, Met Eireann, ERA5, soil moisture and the common window describe the raw files. "
        "The gap flags, persistence reference, high-water events and cross-correlation use the hourly feature table, "
        "built from hourly_inputs written by `python -m floodguard.clean`: empty values, suspect periods and spikes "
        "are missing there (see reports/data_quality.md)."
    )

    coverage_rows = []
    for row in results["coverage"]:
        coverage_rows.append([
            row["source"], row["series"], row["first"], row["last"], row["rows_in_file"],
            row["rows_in_period"], row["expected_rows"], f"{row['pct_missing']:.3f}",
            f"{row['longest_gap_h']:.1f}", row["longest_gap_start"] or "-",
            f"{row['pct_nominal_interval']:.2f}", row["duplicate_timestamps"],
        ])
    sections.append(
        "## Coverage\n\n"
        + md_table(
            ["Source", "Series", "First", "Last", "Rows in file", "Rows in period", "Expected",
             "Missing %", "Longest gap (h)", "Gap starts", "Nominal interval %", "Duplicates"],
            coverage_rows,
        )
    )

    blocks = gap["flagged_by_block"]
    sections.append(
        "## Navan Weir gap from 2020-04-21\n\n"
        f"The longest Navan Weir gap is {gap['navan_longest_gap_h']:.1f} h, starting {gap['navan_longest_gap_start']}. "
        "It is not filled or interpolated. Each hour whose input window (t-6 h to t, all inputs: Navan and Trim levels, "
        "Dunsany rain, ERA5 precipitation and soil moisture at four points) contains a missing value gets `gap_flag` = 1. "
        "Flagged hours are dropped from training and evaluation. They are counted on the cleaned hourly inputs, "
        "so hours in a suspect period count as missing.\n\n"
        f"Flagged hours in the study period: {gap['flagged_hours']} of {gap['hours_in_period']}. "
        f"By block: train {blocks['train']}, validation {blocks['validation']}, test {blocks['test']}.\n\n"
        f"From {gap['opening_start']} to {gap['opening_end']}, {gap['opening_flagged']} hours are flagged "
        f"(the last at {gap['opening_last_flagged']}). Their {gap['lookback_h']} h input window reaches back before "
        f"the first period hour, where the ERA5 files have no values because they start at {gap['opening_start']}."
    )

    quality_parts = ["## OPW quality codes\n\nCodes are counted as found; their meaning is not interpreted. "
                     "To confirm with OPW quality code table."]
    for name, info in results["opw_quality"].items():
        station = results["opw_metadata"][name]["station_no"]
        rows = [[c["code"], c["rows"], f"{c['share_pct']:.3f}", c["value_missing"]] for c in info["codes"]]
        quality_parts.append(
            f"**{name} ({station})**, distinct codes in file: {', '.join(str(c) for c in info['distinct_codes_in_file'])}\n\n"
            + md_table(["Code", "Rows in period", "Share %", "Value missing"], rows)
        )
    sections.append("\n\n".join(quality_parts))

    met = results["met"]
    meta = results["met_metadata"]
    irain_rows = [[code, count] for code, count in met["irain_counts"].items()]
    sections.append(
        "## Met Eireann (Dunsany, station 1375)\n\n"
        f"Station: {meta['station_name']}, {meta['latitude']} N, {meta['longitude']} E, "
        f"height {meta['station_height_m']:.0f} m (from file header).\n\n"
        f"Missing rain_mm in period: {met['pct_missing_rain']:.3f}%. "
        f"irain values distinct in file: {', '.join(met['irain_distinct_in_file'])}.\n\n"
        + md_table(["irain", "Rows in period"], irain_rows)
    )

    era5 = results["era5"]
    cell_rows = []
    value_rows = []
    for row in era5["points"]:
        returned = (row["returned_latitude"], row["returned_longitude"])
        matches = all(abs(a - b) < 1e-3 for a, b in zip(returned, row["expected_cell"]))
        cell_rows.append([
            row["point"],
            f"{row['requested_latitude']:.2f}, {row['requested_longitude']:.2f}",
            f"{row['expected_cell'][0]:.2f}, {row['expected_cell'][1]:.2f}",
            f"{returned[0]:.2f}, {returned[1]:.2f}",
            "yes" if matches else "NO",
        ])
        value_rows.append([
            row["point"],
            f"{row['precip_range_mm'][0]:.2f} to {row['precip_range_mm'][1]:.2f}",
            f"{row['soil_0_7_range'][0]:.3f} to {row['soil_0_7_range'][1]:.3f}",
            f"{row['soil_7_28_range'][0]:.3f} to {row['soil_7_28_range'][1]:.3f}",
            f"{row['pct_missing_soil_0_7']:.2f}",
        ])
    sections.append(
        "## ERA5 grid cells\n\n"
        f"Open-Meteo historical API with `models={era5['model']}`. "
        f"Grid resolution: {era5['grid_resolution_deg']} degree. "
        f"Returned cells distinct: {'yes' if era5['returned_cells_distinct'] else 'NO'} "
        f"({len(era5['points'])} points).\n\n"
        + md_table(["Point", "Requested lat, lon", "Expected cell", "Returned cell", "Matches"], cell_rows)
        + "\n\n"
        + md_table(
            ["Point", "Precip range (mm/h)", "Soil 0-7cm range (m3/m3)", "Soil 7-28cm range (m3/m3)",
             "Soil 0-7cm missing %"],
            value_rows,
        )
        + "\n\nThe earlier Open-Meteo files were replaced because they came from the default best match model, "
        "not ERA5. They are archived in data/raw/openmeteo_best_match/."
    )

    soil = results["soil_check"]
    point = soil["point"]
    threshold = soil["threshold_m3m3"]
    soil_sentences = []
    for column, info in soil["pattern"].items():
        depth = column.removeprefix("soil_moisture_").replace("_", "-")
        if info["hours"] == 0:
            soil_sentences.append(f"{point} {depth}: no hours above {threshold:.2f} m3/m3.")
            continue
        years = ", ".join(f"{year} {count}" for year, count in info["hours_by_year"].items())
        spread = (
            "They form one continuous period."
            if info["runs"] == 1
            else f"They are not one continuous period: they recur in all {len(info['hours_by_year'])} years."
        )
        soil_sentences.append(
            f"{point} {depth}: {info['hours']} hours above {threshold:.2f} m3/m3 "
            f"({info['share_pct']:.1f}% of hours in the period), in {info['runs']} separate runs "
            f"across {info['months_with_hours']} months, from {info['first']} to {info['last']}. "
            f"The longest run is {info['longest_run_h']} h from {info['longest_run_start']}. "
            f"Hours by year: {years}. {spread}"
        )
    count_parts = [
        f"{name} {counts['soil_moisture_0_7cm']} (0-7cm) and {counts['soil_moisture_7_28cm']} (7-28cm)"
        for name, counts in soil["hours_above"].items()
    ]
    value_keys = list(soil["top_rows"][0]["values"]) if soil["top_rows"] else []
    soil_rows = [
        [row["time"], ", ".join(row["top_for"])] + [f"{row['values'][key]:.3f}" for key in value_keys]
        for row in soil["top_rows"]
    ]
    sections.append(
        "## Soil moisture range check\n\n"
        f"The data is not changed. Hours above {threshold:.2f} m3/m3: {'; '.join(count_parts)}.\n\n"
        + "\n\n".join(soil_sentences)
        + f"\n\nThe table lists the hours in the top {soil['top_n']} of {point} for either depth, "
        "with all four points at the same hours.\n\n"
        + md_table(["Time", f"Top {soil['top_n']} for"] + value_keys, soil_rows)
        + "\n\nThe maximum values sit at a fixed ceiling per cell (0-7cm / 7-28cm): "
        + "; ".join(
            f"{name} {ceiling['soil_moisture_0_7cm']:.3f} / {ceiling['soil_moisture_7_28cm']:.3f}"
            for name, ceiling in soil["ceiling"].items()
        )
        + " m3/m3. A likely reason is that the ERA5 land surface model gives each cell a soil texture class "
        "with its own saturation value, so the levels differ between cells and are not errors. "
        "The values are kept unchanged. Soil moisture features will be standardised per column "
        "using train block statistics only."
    )

    overlap = results["overlap"]
    sections.append(
        "## Common window\n\n"
        f"All series have valid data from {overlap['start']} to {overlap['end']} UTC. "
        f"Latest first valid: {overlap['latest_start_series']}. Earliest last valid: {overlap['earliest_end_series']}."
    )

    persistence = results["persistence"]
    persistence_rows = [
        [p["block"], p["horizon_h"], p["origins"], p["gap_flagged"], p["target_missing"], p["kept"],
         f"{p['persistence_rmse_m']:.4f}", f"{p['skill_vs_persistence']:.2f}"]
        for p in persistence
    ]
    sections.append(
        "## Persistence reference (primary metrics)\n\n"
        "Navan level at t+h forecast by the last observed Navan level at t. RMSE in metres. "
        "Skill against persistence is zero for persistence by definition; later models are scored against these RMSE values. "
        "No model is fitted yet.\n\n"
        + md_table(
            ["Block", "Horizon (h)", "Origins", "Gap flagged", "Target missing", "Kept", "Persistence RMSE (m)", "Skill vs persistence"],
            persistence_rows,
        )
    )

    block_rows = [[b["block"], b["start"], b["end"], b["events"]] for b in events["blocks"]]
    flag = (
        f"FLAG: test block has fewer than 2 events ({events['blocks'][-1]['events']}). The run does not fail on this."
        if events["test_block_flag"] else "Test block has at least 2 events."
    )
    sections.append(
        "## Navan Weir high-water events (secondary)\n\n"
        f"High-water threshold: {events['threshold_m']:.3f} m OD, the {round(100 * events['quantile'])}th percentile of "
        f"the hourly Navan level (last valid reading in (t-1 h, t]) over the train block (first {round(100 * results['split_fractions'][0])}% of the period). "
        f"Events are peaks above the threshold, at least {events['min_separation_h']} h apart; among equal hourly "
        "values the earliest hour is the peak. "
        f"Total events: {events['n_events']}. Event metrics are secondary to the RMSE metrics above.\n\n"
        + md_table(["Block", "Start", "End", "Events"], block_rows)
        + f"\n\n{flag}"
    )

    lag = results["lag"]
    lag_rows = [
        [lag_h, f"{lag['levels']['by_lag'][lag_h]:.4f}", f"{lag['differences']['by_lag'][lag_h]:.4f}"]
        for lag_h in lag["levels"]["by_lag"]
    ]
    sections.append(
        "## Trim to Navan Weir cross-correlation\n\n"
        "Pearson r between Trim at t and Navan at t + lag, on hourly levels and on hourly first differences.\n\n"
        f"Best lag on levels: {lag['levels']['best_lag_h']} h (r = {lag['levels']['best_r']:.4f}). "
        f"Best lag on first differences: {lag['differences']['best_lag_h']} h (r = {lag['differences']['best_r']:.4f}).\n\n"
        + md_table(["Lag (h)", "r, levels", "r, first differences"], lag_rows)
        + f"\n\nFeature config uses Trim lags of {', '.join(str(lag_h) for lag_h in config['features']['trim_lags_h'])} h."
    )

    recent_rows = [
        [row["station_no"], row["rows"], row["first"], row["last"], f"{row['median_interval_min']:.0f}",
         f"{row['staff_min_m']:.3f} to {row['staff_max_m']:.3f}", row["best_offset_h"]]
        for row in results["recent"]
    ]
    sections.append(
        "## OPW recent files (format note)\n\n"
        f"{results['recent_note']} Timestamps have no timezone; best offset is the shift that gives the highest "
        "correlation of level changes with the complete record (0 means UTC).\n\n"
        + md_table(["Station", "Rows", "First", "Last", "Interval (min)", "Staff range (m)", "Best offset (h)"], recent_rows)
    )

    sections.append(
        "## Manifest timestamps\n\n"
        f"For files that were on disk before the manifest existed, `retrieved_at` is the file modification time (UTC), "
        "not the download time. The `notes` column of `data/manifest.csv` records this for those rows."
    )

    return "\n\n".join(sections) + "\n"


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return str(value)


def main():
    config = load_config()
    results = build_results(config)
    reports_dir = project_path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "data_availability.md").write_text(render_markdown(results, config), encoding="utf-8")
    with (reports_dir / "data_availability.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, default=json_default)
    print(f"wrote {reports_dir / 'data_availability.md'}")
    print(f"wrote {reports_dir / 'data_availability.json'}")


if __name__ == "__main__":
    main()
