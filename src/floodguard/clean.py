"""Clean the raw tables into typed tables, log data problems and align them hourly.

Run with `python -m floodguard.clean`. The raw tables are only read. Each run
rebuilds clean_levels, clean_weather, clean_reanalysis, hourly_inputs and the
dq_log rows of stage 'clean' and 'align' in one transaction, then writes
reports/data_quality.md and the monthly missingness figure.

Hourly alignment on the study grid, for hour t:
- levels: last valid reading in (t-1h, t];
- rain (Met and ERA5) and ERA5 soil moisture: the row labelled t. Rain at t is
  the total for the hour ending at t in both sources.
"""

import argparse
import math
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from floodguard import episodes, sources
from floodguard.config import PROJECT_ROOT, load_config, study_grid
from floodguard.features import hourly_last_valid, input_columns
from floodguard.ingest import apply_schema, connect, file_targets

TIME_FORMATS = {"levels": "ISO8601", "weather": "%d-%b-%Y %H:%M", "reanalysis": "%Y-%m-%dT%H:%M"}
INTERVALS = {"levels": pd.Timedelta("15min"), "weather": pd.Timedelta("1h"), "reanalysis": pd.Timedelta("1h")}

RAW_QUERIES = {
    "levels": "SELECT line_no AS position, timestamp_text AS time_text, value_text, quality_code_text "
              "FROM raw_levels WHERE file_id = ? ORDER BY line_no",
    "weather": "SELECT line_no AS position, date_text AS time_text, irain, rain "
               "FROM raw_weather WHERE file_id = ? ORDER BY line_no",
    "reanalysis": "SELECT idx AS position, time_text, precipitation_text, soil_moisture_0_7cm_text, "
                  "soil_moisture_7_28cm_text FROM raw_reanalysis WHERE file_id = ? ORDER BY idx",
}

# rule -> action written to dq_log, per kind of file; the order is the report order
RULES = {
    "common": {
        "out_of_window": "not copied",
        "unparseable_timestamp": "dropped",
        "duplicate_timestamp": "later rows dropped",
        "irregular_step": "kept",
        "dst_hour": "kept",
    },
    "levels": {
        "empty_value": "set_null",
        "unparseable_value": "set_null",
        "excluded_quality_code": "set_null",
        "suspect_period": "set_null",
        "spike": "set_null, spike_flag = 1",
        "level_step": "step_flag = 1, value kept",
    },
    "weather": {
        "empty_value": "set_null",
        "unparseable_value": "set_null",
        "irain_not_valid": "set_null",
    },
    "reanalysis": {
        "null_value": "kept as NULL",
        "unparseable_value": "set_null",
    },
}


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso(times):
    return pd.DatetimeIndex(times).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class FileLog:
    """dq_log rows and per-rule counts for one raw file."""

    source_id: str
    station_id: str
    path: str
    kind: str
    logged_at: str
    rows: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    periods: list = field(default_factory=list)

    def __post_init__(self):
        self.counts = {rule: 0 for rule in [*RULES["common"], *RULES[self.kind]]}

    def add(self, rule, timestamp_text, detail, stage="clean"):
        action = RULES["common"].get(rule) or RULES[self.kind][rule]
        self.rows.append((stage, self.source_id, self.station_id, timestamp_text, rule, action, detail, self.logged_at))
        self.counts[rule] += 1

    def add_rows(self, rule, frame, detail):
        """Log one row per frame row; detail is called with each row."""
        for row in frame.itertuples(index=False):
            self.add(rule, row.time_text, detail(row))


def window_bounds(config):
    return pd.Timestamp(config["clean"]["start"]), pd.Timestamp(config["clean"]["end"])


def check_times(raw, kind, window, log):
    """Parse timestamps and drop unparseable, out-of-window and repeated rows, logging each.

    Returns the remaining rows sorted by time with a tz-aware 'timestamp' column,
    plus the in-window timestamps before duplicates were dropped (for the DST check).
    """
    frame = raw.copy()
    frame["timestamp"] = pd.to_datetime(frame["time_text"], format=TIME_FORMATS[kind], utc=True, errors="coerce")
    bad = frame["timestamp"].isna()
    log.add_rows("unparseable_timestamp", frame[bad], lambda row: f"{log.path}:{row.position}")
    frame = frame[~bad]

    start, end = window
    inside = frame["timestamp"].between(start, end)
    outside = int((~inside).sum())
    if outside:
        # one summary row per file, not one per line
        log.add("out_of_window", None, f"{outside} rows outside {start.isoformat()} .. {end.isoformat()} in {log.path}")
        log.counts["out_of_window"] = outside
    frame = frame[inside]
    in_window_times = frame["timestamp"]

    repeated = frame["timestamp"].duplicated(keep="first")
    log.add_rows("duplicate_timestamp", frame[repeated], lambda row: f"{log.path}:{row.position}")
    frame = frame[~repeated].sort_values("timestamp").reset_index(drop=True)

    steps = frame["timestamp"].diff()
    irregular = steps.notna() & (steps != INTERVALS[kind])
    for position, step in zip(frame.index[irregular], steps[irregular]):
        log.add("irregular_step", frame.at[position, "time_text"],
                f"{log.path}:{frame.at[position, 'position']} step {step} after {frame.at[position - 1, 'time_text']}")
    return frame, in_window_times


def dst_check(times, kind, window, log):
    """Count readings per UTC hour on the last Sundays of March and October.

    A clock change written into the data would show as a repeated or missing hour.
    Returns (days checked, hours with an unexpected count).
    """
    expected = pd.Timedelta("1h") // INTERVALS[kind]
    start, end = window
    days = []
    for year in range(start.year, end.year + 1):
        for month in (3, 10):
            last = pd.Timestamp(year=year, month=month, day=31, tz="UTC")
            sunday = last - pd.Timedelta(days=(last.day_of_week + 1) % 7)
            if start <= sunday and sunday + pd.Timedelta(days=1) <= end:
                days.append(sunday)
    problems = 0
    for day in days:
        hours = pd.date_range(day - pd.Timedelta(hours=3), day + pd.Timedelta(hours=27), freq="1h", inclusive="left")
        counts = times.dt.floor("1h").value_counts().reindex(hours, fill_value=0)
        for hour, count in counts[counts != expected].items():
            log.add("dst_hour", hour.strftime("%Y-%m-%dT%H:%M:%SZ"), f"{count} readings in the hour, expected {expected}")
            problems += 1
    return len(days), problems


def to_number(frame, column, log, rule_empty):
    """Text to float. Empty text -> NULL (rule_empty), other non-numbers -> NULL (unparseable_value)."""
    text = frame[column]
    empty = text.isna() if rule_empty == "null_value" else text.fillna("").str.strip().eq("")
    values = pd.to_numeric(text.where(~empty), errors="coerce")
    unparseable = values.isna() & ~empty
    log.add_rows(rule_empty, frame[empty], lambda row: f"{log.path}:{row.position} {column}")
    log.add_rows("unparseable_value", frame[unparseable],
                 lambda row: f"{log.path}:{row.position} {column}={getattr(row, column)!r}")
    return values


def level_changes(frame, kind="levels"):
    """Change from the previous reading where it is exactly one interval earlier."""
    regular = frame["timestamp"].diff() == INTERVALS[kind]
    return frame["level_m"].diff().where(regular)


def clean_levels(raw, window, config, log):
    frame, times = check_times(raw, "levels", window, log)
    frame["level_m"] = to_number(frame, "value_text", log, "empty_value")
    frame["quality_code"] = pd.to_numeric(frame["quality_code_text"], errors="coerce").astype("Int64")

    excluded = frame["quality_code"].isin(config["opw"]["exclude_quality_codes"]) & frame["level_m"].notna()
    log.add_rows("excluded_quality_code", frame[excluded], lambda row: f"{log.path}:{row.position} code {row.quality_code}")
    frame.loc[excluded, "level_m"] = np.nan

    for period in config["clean"].get("suspect_periods", []):
        if period["station"] != log.station_id:
            continue
        start, end = pd.Timestamp(period["start"]), pd.Timestamp(period["end"])
        if frame.empty or not frame["timestamp"].iloc[0] <= start <= frame["timestamp"].iloc[-1]:
            continue
        computed = period_end(frame, start, period["end_rule"])
        if computed != end:
            raise ValueError(f"suspect period {period['station']} {period['start']}: end in config is "
                             f"{end}, but {period['end_rule']} gives {computed}")
        inside = frame["timestamp"].ge(start) & frame["timestamp"].lt(end) & frame["level_m"].notna()
        log.add_rows("suspect_period", frame[inside], lambda row: period["reason"])
        log.periods.append({**period, "computed_end": computed, "rows": int(inside.sum()),
                            "readings": int((frame["timestamp"].ge(start) & frame["timestamp"].lt(end)).sum())})
        frame.loc[inside, "level_m"] = np.nan

    frame["level_read"] = frame["level_m"]  # what the spike rule sees, for the report
    changes = level_changes(frame)
    spikes = changes.abs() > config["opw"]["max_step_m"]
    for position in frame.index[spikes]:
        log.add("spike", frame.at[position, "time_text"],
                f"{log.path}:{frame.at[position, 'position']} change {changes[position]:+.3f} m "
                f"from {frame.at[position - 1, 'level_m']:.3f} to {frame.at[position, 'level_m']:.3f}")

    jump = config["clean"]["jump_then_flat"]
    steps = level_steps(changes, jump["min_jump_m"], jump["flat_m"], jump["flat_changes"])
    for position in frame.index[steps]:
        log.add("level_step", frame.at[position, "time_text"],
                f"{log.path}:{frame.at[position, 'position']} change {changes[position]:+.3f} m, next "
                f"{jump['flat_changes']} changes under {jump['flat_m']} m")

    frame["spike_flag"] = spikes.astype(int)
    frame["step_flag"] = steps.astype(int)
    frame.loc[spikes, "level_m"] = np.nan
    return frame, times, changes


def period_end(frame, start, rule):
    """First reading after a suspect period that starts at start, found by rule.

    next_gap: the first missing reading at or after start.
    {return_within_m: d}: the first reading, after the level has moved more than d
    from its value at start, that is back within d of it.
    """
    later = frame[frame["timestamp"].ge(start)].set_index("timestamp")["level_m"]
    if rule == "next_gap":
        missing = later[later.isna()]
        return missing.index[0] if len(missing) else None
    tolerance = rule["return_within_m"]
    offset = (later - later.iloc[0]).abs()
    away = offset[offset > tolerance]
    if away.empty:
        return None
    back = offset.loc[away.index[0]:]
    back = back[back <= tolerance]
    return back.index[0] if len(back) else None


def level_steps(changes, min_jump, flat, count):
    """True where a change exceeds min_jump and the next count changes all exist and are below flat."""
    absolute = changes.abs().to_numpy()
    flags = np.zeros(len(absolute), dtype=bool)
    for position in np.flatnonzero(absolute > min_jump):
        following = absolute[position + 1:position + 1 + count]
        flags[position] = len(following) == count and not np.isnan(following).any() and (following < flat).all()
    return pd.Series(flags, index=changes.index)


def clean_weather(raw, window, config, log):
    frame, times = check_times(raw, "weather", window, log)
    frame["rain_mm"] = to_number(frame, "rain", log, "empty_value")
    frame["irain"] = pd.to_numeric(frame["irain"], errors="coerce").astype("Int64")
    invalid = frame["irain"].isin(config["met"]["irain_not_valid"]) & frame["rain_mm"].notna()
    log.add_rows("irain_not_valid", frame[invalid], lambda row: f"{log.path}:{row.position} irain {row.irain}")
    frame.loc[invalid, "rain_mm"] = np.nan
    return frame, times


def clean_reanalysis(raw, window, log):
    frame, times = check_times(raw, "reanalysis", window, log)
    for source, column in (("precipitation_text", "precip_mm"), ("soil_moisture_0_7cm_text", "soil_0_7cm"),
                           ("soil_moisture_7_28cm_text", "soil_7_28cm")):
        frame[column] = to_number(frame, source, log, "null_value")
    return frame, times


def left_join(table, series, name, joins):
    """Left join series (indexed by timestamp) onto table; the row count must not change."""
    before = len(table)
    right = series.to_frame(name) if isinstance(series, pd.Series) else series
    right = right.rename_axis("timestamp").reset_index()
    merged = table.merge(right, on="timestamp", how="left", validate="one_to_one")
    joins.append({"series": name, "series_rows": len(right), "before": before, "after": len(merged),
                  "matched": int(merged[list(right.columns.drop("timestamp"))].notna().any(axis=1).sum())})
    if len(merged) != before:
        raise RuntimeError(f"join of {name} changed the grid from {before} to {len(merged)} rows")
    return merged


def align(config, levels, weather, reanalysis):
    """Build hourly_inputs on the study grid. Returns (table, join counts)."""
    grid = study_grid(config, "1h")
    table = pd.DataFrame({"timestamp": grid})
    joins = []
    columns = {"target": "navan_level_m", "upstream": "trim_level_m"}
    for station in config["opw"]["stations"].values():
        frame = levels[station["station_no"]]
        readings = pd.Series(frame["level_m"].to_numpy(dtype=float), index=pd.DatetimeIndex(frame["timestamp"]))
        series = hourly_last_valid(readings, grid).dropna()
        table = left_join(table, series, columns[station["role"]], joins)
    met = weather[config["met"]["station_id"]].set_index("timestamp")["rain_mm"]
    table = left_join(table, met, "dunsany_rain_mm", joins)
    for point in config["openmeteo"]["points"]:
        frame = reanalysis[point].set_index("timestamp")[["precip_mm", "soil_0_7cm", "soil_7_28cm"]]
        frame.columns = [f"{point}_precip_mm", f"{point}_soil_0_7cm", f"{point}_soil_7_28cm"]
        table = left_join(table, frame, f"era5 {point}", joins)
    if len(table) != len(grid):
        raise RuntimeError("hourly_inputs does not have one row per grid hour")
    return table[["timestamp", *input_columns(config)]], joins


DERIVED_TABLES = ("clean_levels", "clean_weather", "clean_reanalysis", "hourly_inputs")


def drop_outdated_tables(conn, config):
    """Drop derived tables whose columns differ from sql/schema.sql, so the schema recreates them.

    These tables are rebuilt on every run, so nothing is lost.
    """
    expected = sqlite3.connect(":memory:")
    expected.executescript((PROJECT_ROOT / config["paths"]["schema"]).read_text(encoding="utf-8"))
    for table in DERIVED_TABLES:
        wanted = [row[1] for row in expected.execute(f"PRAGMA table_info({table})")]
        present = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        if present and present != wanted:
            conn.execute(f"DROP TABLE {table}")
    expected.close()
    conn.commit()


def read_files(conn, config):
    """(file row, kind, station_id, source_id) for every loaded file the database holds."""
    targets = file_targets(config)
    rows = conn.execute("SELECT file_id, path, row_count FROM raw_files ORDER BY path").fetchall()
    files = []
    for file_id, path, row_count in rows:
        if path in targets:
            source_id, station_id, kind = targets[path]
            files.append((file_id, path, row_count, source_id, station_id, kind))
    return files


def run_clean(config, root=PROJECT_ROOT):
    """Rebuild the clean tables, hourly_inputs and their dq_log rows. Returns what the report needs."""
    window = window_bounds(config)
    logged_at = utc_now()
    conn = connect(root / config["paths"]["database"])
    try:
        drop_outdated_tables(conn, config)
        apply_schema(conn, config)
        files = read_files(conn, config)
        levels, weather, reanalysis = {}, {}, {}
        changes, logs, stats = {}, [], []
        for file_id, path, row_count, source_id, station_id, kind in files:
            raw = pd.read_sql(RAW_QUERIES[kind], conn, params=(file_id,))
            log = FileLog(source_id, station_id, path, kind, logged_at)
            if kind == "levels":
                frame, times, changes[station_id] = clean_levels(raw, window, config, log)
                levels[station_id] = frame
            elif kind == "weather":
                frame, times = clean_weather(raw, window, config, log)
                weather[station_id] = frame
            else:
                frame, times = clean_reanalysis(raw, window, log)
                reanalysis[station_id] = frame
            dst_days, _ = dst_check(times, kind, window, log)
            logs.append(log)
            stats.append({"path": path, "kind": kind, "source_id": source_id, "station_id": station_id,
                          "rows_in_file": len(raw), "rows_in_window": len(times), "rows_clean": len(frame),
                          "dst_days": dst_days, "first": frame["timestamp"].min(), "last": frame["timestamp"].max()})

        table, joins = align(config, levels, weather, reanalysis)
        align_rows = [
            ("align", None, None, None, "join_row_count", "checked",
             f"{join['series']}: series rows {join['series_rows']}, grid rows before {join['before']}, "
             f"after {join['after']}, hours with a value {join['matched']}", logged_at)
            for join in joins
        ]

        with conn:
            for table_name in ("clean_levels", "clean_weather", "clean_reanalysis", "hourly_inputs"):
                conn.execute(f"DELETE FROM {table_name}")
            conn.execute("DELETE FROM dq_log WHERE stage IN ('clean', 'align')")
            for station_id, frame in levels.items():
                conn.executemany(
                    "INSERT INTO clean_levels (station_id, timestamp_utc, level_m, quality_code, spike_flag, "
                    "step_flag) VALUES (?, ?, ?, ?, ?, ?)",
                    zip([station_id] * len(frame), iso(frame["timestamp"]), nullable(frame["level_m"]),
                        nullable(frame["quality_code"]), frame["spike_flag"].tolist(), frame["step_flag"].tolist()),
                )
            for station_id, frame in weather.items():
                conn.executemany(
                    "INSERT INTO clean_weather (station_id, timestamp_utc, rain_mm, irain) VALUES (?, ?, ?, ?)",
                    zip([station_id] * len(frame), iso(frame["timestamp"]), nullable(frame["rain_mm"]),
                        nullable(frame["irain"])),
                )
            for station_id, frame in reanalysis.items():
                conn.executemany(
                    "INSERT INTO clean_reanalysis (station_id, timestamp_utc, precip_mm, soil_0_7cm, soil_7_28cm) "
                    "VALUES (?, ?, ?, ?, ?)",
                    zip([station_id] * len(frame), iso(frame["timestamp"]), nullable(frame["precip_mm"]),
                        nullable(frame["soil_0_7cm"]), nullable(frame["soil_7_28cm"])),
                )
            names = input_columns(config)
            conn.executemany(
                f"INSERT INTO hourly_inputs (timestamp_utc, {', '.join(names)}) "
                f"VALUES ({', '.join('?' for _ in range(len(names) + 1))})",
                zip(iso(table["timestamp"]), *(nullable(table[name]) for name in names)),
            )
            conn.executemany(
                "INSERT INTO dq_log (stage, source_id, station_id, timestamp_text, rule, action, detail, logged_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [row for log in logs for row in log.rows] + align_rows,
            )
        return {"window": window, "stats": stats, "logs": logs, "joins": joins, "levels": levels,
                "weather": weather, "changes": changes, "table": table}
    finally:
        conn.close()


def nullable(series):
    """Column values for sqlite3: NaN and pd.NA become None, numpy scalars become Python numbers."""
    return [None if pd.isna(value) else value.item() if hasattr(value, "item") else value
            for value in series.astype(object)]


# ---------------------------------------------------------------------------
# Report


def met_code_table(path):
    """irain code -> meaning, read from the 'Code  irainfall ...' table in the Met file preamble."""
    preamble, _, _ = sources._met_preamble(path)
    header = next((line for line in preamble if line.startswith("Code") and "irainfall" in line), None)
    if header is None:
        return {}
    begin, end = header.index("irainfall"), header.index("ittt")
    codes = {}
    for line in preamble[preamble.index(header) + 2:]:
        if not line.strip():
            break
        code = line[:begin].strip()
        if code:
            codes[code] = line[begin:end].strip()
    return codes


def met_preamble_lines(path, prefixes):
    preamble, _, _ = sources._met_preamble(path)
    return [line.strip() for line in preamble if line.startswith(prefixes)]


def percent(part, whole):
    return f"{100 * part / whole:.3f}" if whole else "-"


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def summary_rows(result):
    rows = []
    for stat, log in zip(result["stats"], result["logs"]):
        for rule, count in log.counts.items():
            if rule == "dst_hour":
                continue
            action = RULES["common"].get(rule) or RULES[log.kind][rule]
            share = "-" if rule == "out_of_window" else percent(count, stat["rows_in_window"])
            rows.append((rule, log.source_id, log.station_id, count, share, action))
    return rows


def spike_lines(result, config):
    top_n = config["clean"]["top_changes"]
    threshold = config["opw"]["max_step_m"]
    names = {station["station_no"]: station["name"] for station in config["opw"]["stations"].values()}
    lines = [
        "## Level spikes",
        "",
        "A change is the difference between a reading and the reading 15 min before it, where both "
        "exist; readings after a gap are not compared. Empty values, excluded quality codes and suspect "
        "periods are removed first. The distribution is taken inside the cleaning window, before any "
        "reading is flagged as a spike.",
        "",
    ]
    rows = []
    for station_no, changes in result["changes"].items():
        absolute = changes.abs().dropna()
        quantiles = absolute.quantile([0.99, 0.999, 0.9999])
        rows.append((f"{names.get(station_no, station_no)} ({station_no})", len(absolute),
                     *(f"{value:.3f}" for value in quantiles), f"{absolute.max():.3f}"))
    lines += markdown_table(["gauge", "changes", "p99 (m)", "p99.9 (m)", "p99.99 (m)", "max (m)"], rows)

    for station_no, changes in result["changes"].items():
        frame = result["levels"][station_no]
        level = frame["level_read"]
        lines += ["", f"### {top_n} largest changes, {names.get(station_no, station_no)} ({station_no})", "",
                  "Values are levels in m at t-30 min, t-15 min, t, t+15 min and t+30 min, "
                  "with the quality code of the reading at t. A dash is a missing reading.", ""]
        table = []
        for position in changes.abs().dropna().sort_values(ascending=False).index[:top_n]:
            around = []
            for offset in (-2, -1, 0, 1, 2):
                index = position + offset
                value = level.get(index, np.nan)
                around.append("-" if pd.isna(value) else f"{value:.3f}")
            table.append((frame.at[position, "timestamp"].strftime("%Y-%m-%d %H:%M"), f"{changes[position]:+.3f}",
                          *around, frame.at[position, "quality_code"]))
        lines += markdown_table(["t (UTC)", "change (m)", "t-30", "t-15", "t", "t+15", "t+30", "code"], table)

    flagged = {log.station_id: log.counts["spike"] for log in result["logs"] if log.kind == "levels"}
    lines += ["", f"Threshold: opw.max_step_m = {threshold} m. A reading whose change from the previous reading "
              "is larger than this is set to NULL, gets spike_flag = 1 and is logged in dq_log (rule spike). "
              "When a single bad reading jumps away and back, both the bad reading and the one after it "
              "exceed the threshold and both are flagged.", ""]
    lines += markdown_table(["gauge", "readings flagged"],
                            [(f"{names.get(station, station)} ({station})", count) for station, count in flagged.items()])
    flagged_rows = [(f"{names.get(log.station_id, log.station_id)} ({log.station_id})", row[3], row[6])
                    for log in result["logs"] if log.kind == "levels" for row in log.rows if row[4] == "spike"]
    if flagged_rows:
        lines += [""] + markdown_table(["gauge", "timestamp as read", "detail"], flagged_rows)
    return lines


DECISIONS = {
    "empty_value": "An empty value in the file becomes NULL.",
    "suspect_period": "Readings inside a period listed in clean.suspect_periods (sensor faults) become NULL.",
    "level_step": "A 15 min jump that is followed by a flat level gets step_flag = 1; the value is kept.",
    "spike": "A 15 min change larger than opw.max_step_m, after suspect periods, sets the later reading "
             "to NULL and spike_flag = 1.",
}


def decision_lines(result):
    rows = []
    for rule, text in DECISIONS.items():
        for stat, log in zip(result["stats"], result["logs"]):
            if rule in log.counts:
                rows.append((rule, text, log.station_id, log.counts[rule],
                             percent(log.counts[rule], stat["rows_in_window"])))
    return ["## Decisions", "", "Rules that change or flag values, with rows affected and their share of the "
            "file's rows inside the window. Every affected row has a row in dq_log under the rule's name.", ""] \
        + markdown_table(["rule", "what it does", "station", "rows affected", "% of rows in window"], rows)


def suspect_lines(result, config):
    names = {station["station_no"]: station["name"] for station in config["opw"]["stations"].values()}
    rows = []
    for log in result["logs"]:
        for period in log.periods:
            rule = period["end_rule"]
            rule_text = "start of the next gap" if rule == "next_gap" else \
                f"first reading back within {rule['return_within_m']} m of the level at the start"
            rows.append((f"{names.get(log.station_id, log.station_id)} ({log.station_id})",
                         f"{pd.Timestamp(period['start']):%Y-%m-%d %H:%M}", f"{pd.Timestamp(period['end']):%Y-%m-%d %H:%M}",
                         rule_text, f"{period['computed_end']:%Y-%m-%d %H:%M}", period["readings"], period["rows"],
                         period["reason"]))
    return ["## Suspect periods", "",
            "Readings from the start (inclusive) to the end (exclusive) are set to NULL. The end in "
            "config.yaml is checked against the end rule on every run; a mismatch stops the run. Readings "
            "in the period counts every 15 min slot; set to NULL counts those that had a value. Evidence: "
            "reports/figures/navan_episodes.png.", ""] \
        + markdown_table(["gauge", "start (UTC)", "end (UTC)", "end rule", "end computed", "readings in period",
                          "set to NULL", "reason"], rows)


def step_lines(result, config):
    jump = config["clean"]["jump_then_flat"]
    names = {station["station_no"]: station["name"] for station in config["opw"]["stations"].values()}
    lines = ["## Level steps", "",
             f"A 15 min change larger than {jump['min_jump_m']} m (either direction) where the next "
             f"{jump['flat_changes']} changes all exist and are all smaller than {jump['flat_m']} m. The reading "
             "gets step_flag = 1 and keeps its value. Changes are taken after suspect periods.", ""]
    lines += markdown_table(["gauge", "readings flagged"],
                            [(f"{names.get(s, s)} ({s})", int(frame["step_flag"].sum()))
                             for s, frame in result["levels"].items()])
    rows = []
    for station_no, frame in result["levels"].items():
        changes = result["changes"][station_no]
        level = frame["level_read"]
        count = jump["flat_changes"]
        for position in frame.index[frame["step_flag"] == 1]:
            rows.append((f"{names.get(station_no, station_no)} ({station_no})",
                         f"{frame.at[position, 'timestamp']:%Y-%m-%d %H:%M}", f"{changes[position]:+.3f}",
                         f"{level[position - 1]:.3f}", f"{level[position]:.3f}", f"{level[position + count]:.3f}",
                         frame.at[position, "quality_code"]))
    if rows:
        lines += [""] + markdown_table(["gauge", "t (UTC)", "change (m)", "before", "at t",
                                        f"{jump['flat_changes']} readings later", "code"], rows)
    return lines


def quality_lines(result, config):
    lookup = config["opw"]["quality_code_lookup"]
    names = {station["station_no"]: station["name"] for station in config["opw"]["stations"].values()}
    lines = ["## OPW quality codes", "",
             f"Pages checked on {lookup['checked_on']}: " + ", ".join(lookup["urls"]) + ".", "",
             lookup["result"].strip(), "",
             "No meanings are assumed. Every code is kept on its row in clean_levels, and "
             f"opw.exclude_quality_codes is {config['opw']['exclude_quality_codes']}, so no value is "
             "excluded by its code. Rows in the window by code:", ""]
    counts = {}
    for station_no, frame in result["levels"].items():
        codes = frame["quality_code"].value_counts(dropna=False)
        empty = frame.groupby("quality_code", dropna=False)["value_text"].apply(lambda text: (text == "").sum())
        for code, count in codes.items():
            counts.setdefault(code, {})[station_no] = (count, int(empty.get(code, 0)))
    stations = list(result["levels"])
    header = ["code", *(f"{names.get(s, s)} rows" for s in stations), *(f"{names.get(s, s)} empty values" for s in stations)]
    rows = []
    for code in sorted(counts, key=lambda c: (pd.isna(c), c)):
        rows.append((code, *(counts[code].get(s, (0, 0))[0] for s in stations),
                     *(counts[code].get(s, (0, 0))[1] for s in stations)))
    return lines + markdown_table(header, rows)


def nearest_point(config):
    met, points = config["met"], config["openmeteo"]["points"]
    return min(points, key=lambda p: math.hypot(points[p]["cell_latitude"] - met["latitude"],
                                                (points[p]["cell_longitude"] - met["longitude"])
                                                * math.cos(math.radians(met["latitude"]))))


def write_report(result, config, root=PROJECT_ROOT, episode_lines=None):
    window = result["window"]
    table = result["table"]
    met_path = root / config["paths"]["raw_dir"] / config["met"]["file"]
    lines = [
        "# Data quality",
        "",
        f"Generated by `python -m floodguard.clean`. Cleaning window {window[0]:%Y-%m-%d %H:%M:%S} to "
        f"{window[1]:%Y-%m-%d %H:%M:%S} UTC, inclusive; the day before the study grid is kept so the "
        "first grid hour has a preceding hour of level readings. The raw tables are not changed: clean_levels, "
        "clean_weather and clean_reanalysis are typed copies of the rows inside the window, and every "
        "row that was dropped or set to NULL has a row in dq_log (stage clean).",
        "",
        "Only rain is used from the Met Eireann file; clean_weather holds rain_mm and its indicator irain, "
        "and the other Met variables are not copied.",
        "",
        "## Summary",
        "",
        "Rows affected and their share of the file's rows inside the window. out_of_window counts the "
        "rows outside the window and is logged as one row per file.",
        "",
    ]
    lines += markdown_table(["problem", "source", "station", "rows affected", "% of rows in window", "action"],
                            summary_rows(result))
    lines += [""] + decision_lines(result)

    lines += ["", "## Timestamps", "",
              "OPW timestamps carry a Z suffix, the Met file states 'Date and Time (utc)', and the ERA5 files "
              "were requested with timezone GMT and report utc_offset_seconds 0. All are read as UTC.", ""]
    rows = []
    for stat, log in zip(result["stats"], result["logs"]):
        rows.append((stat["path"], stat["rows_in_file"], stat["rows_in_window"],
                     log.counts["unparseable_timestamp"], log.counts["duplicate_timestamp"],
                     log.counts["irregular_step"], f"{stat['first']:%Y-%m-%d %H:%M}", f"{stat['last']:%Y-%m-%d %H:%M}"))
    lines += markdown_table(["file", "rows in file", "rows in window", "unparseable", "duplicates",
                             "irregular steps", "first", "last"], rows)
    dst_rows = [(stat["path"], stat["dst_days"], log.counts["dst_hour"]) for stat, log in zip(result["stats"], result["logs"])]
    lines += ["", "Clock changes: for each last Sunday of March and October inside the window, the readings "
              "in every UTC hour from 21:00 the day before to 03:00 the day after were counted. A repeated "
              "or missing hour would show as a count other than 4 (OPW) or 1 (Met, ERA5).", ""]
    lines += markdown_table(["file", "days checked", "hours with an unexpected count"], dst_rows)
    if all(log.counts["dst_hour"] == 0 for log in result["logs"]):
        lines += ["", "No hour was repeated or missing on those days, so no clock change is written into the data."]

    lines += [""] + quality_lines(result, config)
    lines += [""] + suspect_lines(result, config)
    lines += [""] + spike_lines(result, config)
    lines += [""] + step_lines(result, config)
    if episode_lines:
        lines += [""] + episode_lines

    codes = met_code_table(met_path)
    weather = next(iter(result["weather"].values()))
    irain_counts = weather["irain"].value_counts(dropna=False).sort_index()
    lines += ["", "## Met Eireann rain indicator", "",
              "The file preamble defines the irain codes as follows:", ""]
    lines += markdown_table(["code", "meaning (from the preamble)"], codes.items())
    lines += ["", "Rows inside the window by irain:", ""]
    lines += markdown_table(["irain", "rows", "rain empty", "meaning"],
                            [(code, count, int((weather.loc[weather["irain"] == code, "rain"].str.strip() == "").sum()),
                              codes.get(str(code), "not listed in the preamble")) for code in irain_counts.index
                             for count in [irain_counts[code]]])
    lines += ["", f"Only codes the preamble describes as not available ({config['met']['irain_not_valid']}) set rain "
              "to NULL. No other code removes a value. Code -1 is not in the preamble table; in this file every "
              "row with -1 has an empty rain value, which is set to NULL as empty_value."]

    era5_logs = [log for log in result["logs"] if log.kind == "reanalysis"]
    lines += ["", "## ERA5", "",
              "Each point file was checked for one row per hour (no duplicate and no irregular step) and for "
              "null values. ERA5 files start at the study grid, so they have no rows on the day before it.", ""]
    lines += markdown_table(["point", "rows in window", "duplicates", "irregular steps", "null values"],
                            [(log.station_id, stat["rows_in_window"], log.counts["duplicate_timestamp"],
                              log.counts["irregular_step"], log.counts["null_value"])
                             for stat, log in zip(result["stats"], result["logs"]) if log.kind == "reanalysis"])

    point = nearest_point(config)
    correlation = [(lag, table["dunsany_rain_mm"].corr(table[f"{point}_precip_mm"].shift(-lag))) for lag in range(-2, 3)]
    met_lines = met_preamble_lines(met_path, ("date:", "rain:"))
    lines += ["", "## Hourly alignment", "",
              f"Study grid: hourly, {table['timestamp'].iloc[0]:%Y-%m-%d %H:%M} to "
              f"{table['timestamp'].iloc[-1]:%Y-%m-%d %H:%M} UTC, {len(table)} hours.", "",
              "- Levels: the last valid reading in (t-1h, t]. A reading at exactly t belongs to hour t.",
              "- Met rain: the value labelled t, not averaged or summed. The Met preamble describes the columns as "
              + "; ".join(f"'{line}'" for line in met_lines) + ". It does not state the accumulation period, so "
              "the hour-ending label is not confirmed by the file itself; it is checked against ERA5 below.",
              "- ERA5 precipitation: the value labelled t. The Open-Meteo historical weather API documentation "
              "(https://open-meteo.com/en/docs/historical-weather-api, read 2026-12-08) lists precipitation "
              "with valid time 'Preceding hour sum', so the value at t is the total for the hour ending at t.",
              "- ERA5 soil moisture: the value labelled t. The same page lists soil moisture as 'Instant'.",
              "",
              f"Correlation of Dunsany rain at t with ERA5 precipitation of the cell nearest to Dunsany ({point}) "
              "at t + lag:", ""]
    lines += markdown_table(["lag (h)", "correlation"], [(lag, f"{value:.3f}") for lag, value in correlation])
    best = max(correlation, key=lambda item: item[1])[0]
    lines += ["", f"The highest correlation is at lag {best} h"
              + (", consistent with both sources labelling rain by the end of the hour." if best == 0 else
                 ". This does not match an hour-ending label in both sources and needs checking.")]
    lines += ["", "Every series is left joined onto the grid. A join that changes the grid row count stops the "
              "run. The same counts are in dq_log (stage align).", ""]
    lines += markdown_table(["series", "series rows", "grid rows before", "grid rows after", "hours with a value"],
                            [(j["series"], j["series_rows"], j["before"], j["after"], j["matched"]) for j in result["joins"]])


    figure = config["clean"]["figure"]
    lines += ["", "## Missing values by month", "",
              f"![Missing values by month]({figure.removeprefix(config['paths']['reports_dir'] + '/')})", "",
              "Share of hours in each month with no value in hourly_inputs, per series."]
    target = root / config["paths"]["reports_dir"] / "data_quality.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def missingness_figure(table, config, root=PROJECT_ROOT):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = input_columns(config)
    months = table["timestamp"].dt.strftime("%Y-%m")
    share = table[columns].isna().groupby(months).mean().T * 100
    fig, ax = plt.subplots(figsize=(16, 6.5))
    values = share.to_numpy()
    top = max(5.0, values.max())
    image = ax.imshow(values, aspect="auto", cmap="OrRd", vmin=0, vmax=top, interpolation="nearest")
    # small shares are hard to see by colour alone, so every non-zero cell is labelled
    for row, column in zip(*np.nonzero(values)):
        value = values[row, column]
        ax.text(column, row, "<0.1" if value < 0.1 else f"{value:.1f}", ha="center", va="center", rotation=90,
                fontsize=6, color="white" if value > top / 2 else "black")
    ax.set_yticks(range(len(columns)), labels=columns, fontsize=9)
    ticks = [i for i, month in enumerate(share.columns) if month.endswith(("-01", "-07"))]
    ax.set_xticks(ticks, labels=[share.columns[i] for i in ticks], rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("month (UTC)")
    ax.set_title("Hours with no value in hourly_inputs, % of the month")
    bar = fig.colorbar(image, ax=ax, pad=0.01)
    bar.set_label("% of hours missing")
    fig.tight_layout()
    target = root / config["clean"]["figure"]
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target


def print_summary(result, seconds):
    width = max(len(stat["path"]) for stat in result["stats"])
    header = ["in window", "out", "empty", "dupl", "irreg", "suspect", "spikes", "steps"]
    print(f"{'file':<{width}}  " + "  ".join(f"{h:>9}" for h in header))
    for stat, log in zip(result["stats"], result["logs"]):
        counts = log.counts
        values = [stat["rows_in_window"], counts["out_of_window"],
                  counts.get("empty_value", counts.get("null_value", 0)), counts["duplicate_timestamp"],
                  counts["irregular_step"], counts.get("suspect_period", "-"), counts.get("spike", "-"),
                  counts.get("level_step", "-")]
        print(f"{stat['path']:<{width}}  " + "  ".join(f"{v:>9}" for v in values))
    table = result["table"]
    print(f"hourly_inputs: {len(table)} rows, joins checked: {len(result['joins'])}, "
          f"dq_log rows: {sum(len(log.rows) for log in result['logs']) + len(result['joins'])}, {seconds:.1f} s")


def main():
    argparse.ArgumentParser(description="Clean the raw tables and build hourly_inputs.").parse_args()
    config = load_config()
    started = time.perf_counter()
    result = run_clean(config)
    missingness_figure(result["table"], config)
    report = write_report(result, config, episode_lines=episodes.build(config))
    print_summary(result, time.perf_counter() - started)
    print(f"wrote {report.relative_to(PROJECT_ROOT)}, {config['clean']['figure']} "
          f"and {config['clean']['episodes']['figure']}")


if __name__ == "__main__":
    main()
