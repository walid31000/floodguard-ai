import pytest

from floodguard.download import DownloadError, check_distinct_cells, check_era5_cell


def test_era5_cell_accepts_expected_cell():
    payload = {"latitude": 53.25, "longitude": -7.0}

    assert check_era5_cell("upper_boyne", payload, (53.25, -7.00)) == (53.25, -7.0)


def test_era5_cell_rejects_other_cell():
    payload = {"latitude": 53.391914, "longitude": -7.0285645}

    with pytest.raises(DownloadError):
        check_era5_cell("upper_boyne", payload, (53.25, -7.00))


def test_distinct_cells_rejects_shared_cell():
    cells = {"deel": (53.5, -7.25), "mid_boyne": (53.5, -7.0), "lower_boyne": (53.5, -7.0)}

    with pytest.raises(DownloadError):
        check_distinct_cells(cells)


def test_distinct_cells_accepts_four_cells():
    cells = {
        "upper_boyne": (53.25, -7.0),
        "deel": (53.5, -7.25),
        "mid_boyne": (53.5, -7.0),
        "lower_boyne": (53.5, -6.75),
    }

    check_distinct_cells(cells)
