"""Project configuration and paths."""

from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    config_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def project_path(relative):
    return PROJECT_ROOT / relative


def raw_path(config, relative):
    return project_path(config["paths"]["raw_dir"]) / relative


def study_period(config):
    """Return (start, end_exclusive) as UTC timestamps."""
    start = pd.Timestamp(config["study_period"]["start"], tz="UTC")
    end = pd.Timestamp(config["study_period"]["end"], tz="UTC") + pd.Timedelta(days=1)
    return start, end


def study_grid(config, interval):
    start, end = study_period(config)
    return pd.date_range(start, end, freq=interval, inclusive="left")