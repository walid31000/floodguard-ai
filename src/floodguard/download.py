"""Download the raw source files and record them in data/manifest.csv.

Run with `python -m floodguard.download`. Files that already exist are kept
unless --force is given. The OPW recent (staff gauge) export is not downloaded.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone

import requests

from floodguard.config import PROJECT_ROOT, load_config, project_path, raw_path

MANIFEST_COLUMNS = ["source", "file_path", "url", "licence", "retrieved_at", "sha256", "size_bytes", "notes"]
TSVALUES_MEMBER = "tsvalues.csv"
MTIME_NOTE = "retrieved_at is the file modification time (UTC), not the download time"
DOWNLOAD_NOTE = "retrieved_at is the download time (UTC)"


class DownloadError(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel_path(path):
    return path.relative_to(PROJECT_ROOT).as_posix()


def http_get(url, settings):
    attempts = settings["retries"] + 1
    last_error = None
    for attempt in range(attempts):
        try:
            response = requests.get(url, timeout=settings["timeout_s"])
            response.raise_for_status()
            return response.content
        except requests.RequestException as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(settings["retry_wait_s"])
    raise DownloadError(f"request failed after {attempts} attempts: {url}\n{last_error}")


def write_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(content)
    os.replace(part, path)


def read_zip_member(zip_path, member):
    with zipfile.ZipFile(zip_path) as archive:
        return archive.read(member)


def read_manifest(path):
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["file_path"]: row for row in csv.DictReader(handle)}


def file_retrieval_time(path, manifest, fetched):
    key = rel_path(path)
    if key in fetched:
        return fetched[key]
    if key in manifest:
        return manifest[key]["retrieved_at"]
    modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    return modified.strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_of(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def openmeteo_url(config, coords):
    study = config["study_period"]
    om = config["openmeteo"]
    params = {
        "latitude": coords["latitude"],
        "longitude": coords["longitude"],
        "start_date": study["start"],
        "end_date": study["end"],
        "hourly": ",".join(om["hourly"]),
        "models": om["model"],
        "timezone": om["timezone"],
    }
    return requests.Request("GET", om["base_url"], params=params).prepare().url


def check_era5_cell(point, payload, expected, tolerance=1e-3):
    """Return the grid cell Open-Meteo returned, or raise if it is not the expected ERA5 cell."""
    returned = (payload["latitude"], payload["longitude"])
    if any(abs(got - want) > tolerance for got, want in zip(returned, expected)):
        raise DownloadError(f"{point}: returned cell {returned}, expected ERA5 cell {tuple(expected)}")
    return returned


def check_distinct_cells(cells):
    """Raise if two points were given the same grid cell."""
    by_cell = {}
    for point, cell in cells.items():
        by_cell.setdefault(cell, []).append(point)
    shared = {cell: points for cell, points in by_cell.items() if len(points) > 1}
    if shared:
        raise DownloadError(f"points share an ERA5 cell: {shared}")


def fetch_all(config, force=False):
    settings = config["download"]
    opw = config["opw"]
    met = config["met"]
    om = config["openmeteo"]
    manifest_path = project_path(config["paths"]["manifest"])
    manifest = read_manifest(manifest_path)
    fetched = {}
    entries = []

    for station in opw["stations"].values():
        station_no = station["station_no"]
        url = opw["complete_url"].format(station_no=station_no)
        zip_path = raw_path(config, opw["files"]["complete_zip"].format(station_no=station_no))
        tsv_path = raw_path(config, opw["files"]["tsvalues"].format(station_no=station_no))

        if force or not zip_path.exists():
            write_bytes(zip_path, http_get(url, settings))
            fetched[rel_path(zip_path)] = utc_now()
            time.sleep(settings["opw_pause_s"])
        if force or not tsv_path.exists():
            write_bytes(tsv_path, read_zip_member(zip_path, TSVALUES_MEMBER))
            fetched[rel_path(tsv_path)] = file_retrieval_time(zip_path, manifest, fetched)

        entries.append(("opw_waterlevel_complete", zip_path, url, opw["licence"]))
        entries.append(("opw_waterlevel_complete", tsv_path, url, opw["licence"]))

    met_path = raw_path(config, met["file"])
    if force or not met_path.exists():
        write_bytes(met_path, http_get(met["url"], settings))
        fetched[rel_path(met_path)] = utc_now()
    entries.append(("met_eireann_hourly", met_path, met["url"], met["licence"]))

    notes = {}
    cells = {}
    for point, coords in om["points"].items():
        url = openmeteo_url(config, coords)
        path = raw_path(config, om["file"].format(point=point))
        expected = (coords["cell_latitude"], coords["cell_longitude"])
        if force or not path.exists():
            content = http_get(url, settings)
            # Check the cell before writing, so a wrong response never lands in data/raw.
            cells[point] = check_era5_cell(point, json.loads(content), expected)
            write_bytes(path, content)
            fetched[rel_path(path)] = utc_now()
            notes[rel_path(path)] = om["manifest_note"]
        else:
            with path.open(encoding="utf-8") as handle:
                cells[point] = check_era5_cell(point, json.load(handle), expected)
        print(f"{point}: ERA5 cell {cells[point]}")
        entries.append(("open_meteo_era5", path, url, om["licence"]))
    check_distinct_cells(cells)

    for source, path, url, licence in entries:
        key = rel_path(path)
        status = "downloaded" if key in fetched else "kept"
        print(f"{status}: {key}")
        if key in notes:
            note = notes[key]
        elif key in fetched:
            note = DOWNLOAD_NOTE
        elif manifest.get(key, {}).get("notes"):
            note = manifest[key]["notes"]
        else:
            note = MTIME_NOTE
        manifest[key] = {
            "source": source,
            "file_path": key,
            "url": url,
            "licence": licence,
            "retrieved_at": file_retrieval_time(path, manifest, fetched),
            "sha256": sha256_of(path),
            "size_bytes": path.stat().st_size,
            "notes": note,
        }

    write_manifest(manifest_path, manifest)
    print(f"manifest: {rel_path(manifest_path)} ({len(manifest)} rows)")


def write_manifest(path, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for key in sorted(manifest):
            writer.writerow(manifest[key])


def main():
    parser = argparse.ArgumentParser(description="Download raw source files and update the manifest.")
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = parser.parse_args()
    try:
        fetch_all(load_config(), force=args.force)
    except DownloadError as error:
        sys.exit(f"download failed: {error}")


if __name__ == "__main__":
    main()