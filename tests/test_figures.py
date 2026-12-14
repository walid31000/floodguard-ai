import pytest

from floodguard import pipeline_figure, schema_figure
from floodguard.config import PROJECT_ROOT, load_config


def schema_sql():
    return (PROJECT_ROOT / load_config()["paths"]["schema"]).read_text(encoding="utf-8")


def test_schema_figure_reads_keys_from_the_schema():
    found = schema_figure.tables(schema_sql())
    assert set(found) == set(schema_figure.PLACE)
    _, pk, fks = found["forecasts"]
    assert pk == ["run_id", "timestamp_utc", "horizon_h"]
    assert fks == {"run_id": "model_runs"}


def test_schema_figure_refuses_a_table_it_has_no_place_for(tmp_path):
    with pytest.raises(ValueError, match="extra"):
        schema_figure.draw(schema_sql() + "\nCREATE TABLE extra (id INTEGER PRIMARY KEY);", tmp_path / "s.png")


def test_both_figures_are_written(tmp_path):
    assert schema_figure.draw(schema_sql(), tmp_path / "schema.png").stat().st_size > 0
    assert pipeline_figure.draw(tmp_path / "pipeline.png").stat().st_size > 0
