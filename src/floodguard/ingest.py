"""Load the raw source files into SQLite exactly as received, with provenance.

Run with `python -m floodguard.ingest`. With --er it writes reports/er_diagram.md
from sql/schema.sql instead.

Files come from data/manifest.csv. A file whose (path, sha256) is already loaded
is skipped; a known path with a new sha256 replaces the old rows.
"""

import argparse
import csv
import sqlite3
import time
from datetime import datetime, timezone
from itertools import islice

from floodguard import sources
from floodguard.config import PROJECT_ROOT, load_config
from floodguard.download import sha256_of

BATCH_ROWS = 50_000
MET_COLUMNS = ["irain", "rain", "itemp", "temp", "iwetb", "wetb", "dewpt", "vappr",
               "rhum", "msl", "iwdsp", "wdsp", "iwddir", "wddir"]

RAW_TABLES = {
    "levels": (
        "raw_levels",
        ["file_id", "station_id", "line_no", "timestamp_text", "value_text", "quality_code_text"],
    ),
    "weather": (
        "raw_weather",
        ["file_id", "station_id", "line_no", "date_text", *MET_COLUMNS],
    ),
    "reanalysis": (
        "raw_reanalysis",
        ["file_id", "station_id", "idx", "time_text", "precipitation_text",
         "soil_moisture_0_7cm_text", "soil_moisture_7_28cm_text"],
    ),
}


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(db_path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def apply_schema(conn, config):
    conn.executescript((PROJECT_ROOT / config["paths"]["schema"]).read_text(encoding="utf-8"))


def fill_reference_tables(conn, config):
    """Insert or update sources and stations from config.yaml."""
    opw, met, om = config["opw"], config["met"], config["openmeteo"]
    source_rows = [
        (block["source_id"], block["name"], block["provider"], block["licence"], block["homepage"])
        for block in (opw, met, om)
    ]
    station_rows = [
        (station["station_no"], opw["source_id"], station["name"], "level_gauge",
         station["latitude"], station["longitude"], None, None)
        for station in opw["stations"].values()
    ]
    station_rows.append(
        (met["station_id"], met["source_id"], met["station_name"], "met_station",
         met["latitude"], met["longitude"], None, None)
    )
    station_rows += [
        (point, om["source_id"], point, "era5_cell", coords["cell_latitude"], coords["cell_longitude"],
         coords["latitude"], coords["longitude"])
        for point, coords in om["points"].items()
    ]
    with conn:
        conn.executemany(
            "INSERT INTO sources (source_id, name, provider, licence, homepage) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (source_id) DO UPDATE SET name = excluded.name, provider = excluded.provider, "
            "licence = excluded.licence, homepage = excluded.homepage",
            source_rows,
        )
        conn.executemany(
            "INSERT INTO stations (station_id, source_id, name, kind, latitude, longitude, "
            "requested_latitude, requested_longitude) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (station_id) DO UPDATE SET source_id = excluded.source_id, name = excluded.name, "
            "kind = excluded.kind, latitude = excluded.latitude, longitude = excluded.longitude, "
            "requested_latitude = excluded.requested_latitude, requested_longitude = excluded.requested_longitude",
            station_rows,
        )


def file_targets(config):
    """Manifest path -> (source_id, station_id, kind) for every file the database holds."""
    raw_dir = config["paths"]["raw_dir"]
    opw, met, om = config["opw"], config["met"], config["openmeteo"]
    targets = {}
    for station in opw["stations"].values():
        path = f"{raw_dir}/{opw['files']['tsvalues'].format(station_no=station['station_no'])}"
        targets[path] = (opw["source_id"], station["station_no"], "levels")
    targets[f"{raw_dir}/{met['file']}"] = (met["source_id"], met["station_id"], "weather")
    for point in om["points"]:
        targets[f"{raw_dir}/{om['file'].format(point=point)}"] = (om["source_id"], point, "reanalysis")
    return targets


def read_raw(kind, path):
    if kind == "levels":
        frame, _ = sources.read_opw_levels(path, raw=True)
    elif kind == "weather":
        frame, _ = sources.read_met_hourly(path, raw=True)
        if list(frame.columns) != ["line_no", "date", *MET_COLUMNS]:
            raise ValueError(f"{path}: unexpected Met columns {list(frame.columns)}")
    else:
        frame, _ = sources.read_era5(path, raw=True)
    return frame


def load_file(conn, root, key, manifest_row, source_id, station_id, kind):
    """Load one file in one transaction. Returns (rows_in_file, rows_loaded, status)."""
    path = root / key
    if not path.exists():
        raise FileNotFoundError(f"{key} is in the manifest but not on disk")
    digest = sha256_of(path)
    table, columns = RAW_TABLES[kind]

    loaded = conn.execute(
        "SELECT row_count FROM raw_files WHERE path = ? AND sha256 = ?", (key, digest)
    ).fetchone()
    if loaded:
        return loaded[0], loaded[0], "skipped"

    old_ids = [row[0] for row in conn.execute("SELECT file_id FROM raw_files WHERE path = ?", (key,))]
    frame = read_raw(kind, path)
    placeholders = ", ".join("?" for _ in columns)
    insert = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"

    with conn:
        for file_id in old_ids:
            conn.execute(f"DELETE FROM {table} WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM raw_files WHERE file_id = ?", (file_id,))
        cursor = conn.execute(
            "INSERT INTO raw_files (source_id, path, url, retrieved_at, sha256, size_bytes) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (source_id, key, manifest_row.get("url"), manifest_row.get("retrieved_at"),
             digest, path.stat().st_size),
        )
        file_id = cursor.lastrowid
        rows = ((file_id, station_id, *values) for values in frame.itertuples(index=False, name=None))
        while batch := list(islice(rows, BATCH_ROWS)):
            conn.executemany(insert, batch)
        rows_loaded = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE file_id = ?", (file_id,)).fetchone()[0]
        if rows_loaded != len(frame):
            raise RuntimeError(f"{key}: read {len(frame)} rows but loaded {rows_loaded}")
        conn.execute(
            "UPDATE raw_files SET row_count = ?, loaded_at = ? WHERE file_id = ?",
            (rows_loaded, utc_now(), file_id),
        )
    return len(frame), rows_loaded, "replaced" if old_ids else "loaded"


def read_manifest_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_ingest(config, root=PROJECT_ROOT):
    """Apply the schema, fill reference tables and load every manifest file the database holds.

    Data paths (database, manifest, raw files) are taken relative to root.
    """
    conn = connect(root / config["paths"]["database"])
    try:
        apply_schema(conn, config)
        fill_reference_tables(conn, config)
        targets = file_targets(config)
        summary = []
        for row in read_manifest_rows(root / config["paths"]["manifest"]):
            key = row["file_path"]
            if key not in targets:
                continue
            source_id, station_id, kind = targets[key]
            rows_in_file, rows_loaded, status = load_file(conn, root, key, row, source_id, station_id, kind)
            summary.append({"file": key, "rows_in_file": rows_in_file, "rows_loaded": rows_loaded, "status": status})
        return summary
    finally:
        conn.close()


def print_summary(summary):
    width = max(len(row["file"]) for row in summary)
    print(f"{'file':<{width}}  {'rows in file':>12}  {'rows loaded':>12}  status")
    for row in summary:
        print(f"{row['file']:<{width}}  {row['rows_in_file']:>12}  {row['rows_loaded']:>12}  {row['status']}")


def er_diagram(schema_sql):
    """Mermaid erDiagram of every table in schema_sql, read back from SQLite itself."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema_sql)
    tables = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
    )]
    entities, relations = [], []
    for table in tables:
        foreign_keys = conn.execute(f"PRAGMA foreign_key_list({table})").fetchall()
        fk_columns = {fk[3] for fk in foreign_keys}
        unique_columns = set()
        for index in conn.execute(f"PRAGMA index_list({table})").fetchall():
            if index[2] and index[3] == "u":
                unique_columns |= {info[2] for info in conn.execute(f"PRAGMA index_info({index[1]})")}
        entities.append(f"    {table} {{")
        for _, name, column_type, _, _, pk in conn.execute(f"PRAGMA table_info({table})"):
            keys = [key for key, present in (("PK", pk), ("FK", name in fk_columns), ("UK", name in unique_columns)) if present]
            entities.append(f"        {column_type or 'TEXT'} {name}{' ' + ', '.join(keys) if keys else ''}")
        entities.append("    }")
        for fk in foreign_keys:
            relations.append(f'    {fk[2]} ||--o{{ {table} : "{fk[3]}"')
    conn.close()
    return "\n".join(["erDiagram", *entities, *relations])


def write_er_diagram(config):
    schema_sql = (PROJECT_ROOT / config["paths"]["schema"]).read_text(encoding="utf-8")
    target = PROJECT_ROOT / config["paths"]["reports_dir"] / "er_diagram.md"
    target.write_text(
        "# Database schema\n\n"
        f"Generated from `{config['paths']['schema']}` by `python -m floodguard.ingest --er`. "
        "PK primary key, FK foreign key, UK part of a unique constraint.\n\n"
        f"```mermaid\n{er_diagram(schema_sql)}\n```\n",
        encoding="utf-8",
    )
    return target


def main():
    parser = argparse.ArgumentParser(description="Load raw files into the SQLite database.")
    parser.add_argument("--er", action="store_true", help="write reports/er_diagram.md from the schema and stop")
    args = parser.parse_args()
    config = load_config()
    if args.er:
        print(f"wrote {write_er_diagram(config)}")
        return
    started = time.perf_counter()
    summary = run_ingest(config)
    print_summary(summary)
    print(f"database: {config['paths']['database']}, {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
