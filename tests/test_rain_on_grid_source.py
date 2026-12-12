"""AC-C2-1 (DR-7): the rain-on-grid runoff source writes a zone raster and a per-zone rate file.

A synthetic 6x6 DEM, a SWMM model of two subcatchments on two gauges, and cells inside neither: no solver and
no SWMM run, only the files ``RainOnGridRunoff`` hands the solver.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hhemt import runoff
from hhemt.exceptions import ProcessingError

DEM_HEADER = "ncols 6\nnrows 6\nxllcorner 0\nyllcorner 0\ncellsize 10\nNODATA_value -9999\n"
OUTSIDE_RATE = 1.5

#: SUB1 covers columns 0-2 (all rows); SUB2 covers columns 3-5 of rows 0-2 (the top half); columns 3-5 of rows
#: 3-5 lie inside neither. No cell centre lies on a polygon edge (centres are 5, 15, ... 55).
SWMM_MODEL = """[SUBCATCHMENTS]
;;Name  Raingage  Outlet  Area  PctImp  Width  Slope
SUB1    G1        J1      1     50      10     1
SUB2    g2        J1      1     50      10     1

[POLYGONS]
SUB1    0   0
SUB1    30  0
SUB1    30  60
SUB1    0   60
SUB2    30  30
SUB2    60  30
SUB2    60  60
SUB2    30  60
"""

EXPECTED_ZONES = np.array(
    [
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 2, 2, 2],
        [0, 0, 0, 2, 2, 2],
        [0, 0, 0, 2, 2, 2],
    ]
)


def _scenario(tmp_path: Path, *, units: str = "mm/hr", step_minutes: int = 60, gauges=("G1", "G2")):
    dem = tmp_path / "dem.asc"
    dem.write_text(DEM_HEADER + "\n".join(" ".join(["1.0"] * 6) for _ in range(6)) + "\n")
    swmm = tmp_path / "model.inp"
    swmm.write_text(SWMM_MODEL)
    mapping = tmp_path / "mapping.csv"
    pd.DataFrame({"subcatchment": ["SUB1", "SUB2"], "raingage_id": list(gauges)}).to_csv(mapping, index=False)
    times = pd.date_range("2020-01-01", periods=3, freq=f"{step_minutes}min")
    ds = xr.Dataset(
        {
            gauges[0]: ("time", np.array([1.0, 2.0, 3.0])),
            gauges[1]: ("time", np.array([4.0, 5.0, 6.0])),
        },
        coords={"time": times},
    )
    return SimpleNamespace(
        sim_id_str="0",
        scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim", weather_timeseries=tmp_path / "sim_weather.nc"),
        ds_event_ts=ds,
        _system=SimpleNamespace(
            sys_paths=SimpleNamespace(dem_processed=dem),
            cfg_system=SimpleNamespace(
                SWMM_model=swmm,
                subcatchment_raingage_mapping=mapping,
                subcatchment_raingage_mapping_gage_id_colname="raingage_id",
                rain_on_grid_outside_rate_mm_per_hr=OUTSIDE_RATE,
            ),
        ),
        _analysis=SimpleNamespace(
            cfg_analysis=SimpleNamespace(
                weather_time_series_timestep_dimension_name="time", rainfall_units=units, runoff_source="rain_on_grid"
            )
        ),
    )


def _read_zone_raster(path: Path):
    return np.loadtxt(path, dtype=str)


def test_the_zone_raster_labels_each_gauge_zone_and_the_cells_outside_both_with_one_extra_id(tmp_path) -> None:
    scenario = _scenario(tmp_path)
    runoff.RainOnGridRunoff(scenario).write_model()
    zone_file = runoff.rain_on_grid_paths(scenario).zone_raster
    assert not zone_file.read_text().startswith("ncols"), "TRITON reads the zone map as a bare grid, with no header"
    cells = _read_zone_raster(zone_file)
    assert all(token.lstrip("-").isdigit() for token in cells.ravel())  # integers, never "1.0"
    zones = cells.astype(int)
    assert zones.shape == (6, 6)
    assert np.array_equal(zones, EXPECTED_ZONES)
    assert sorted(set(zones.ravel())) == [0, 1, 2]
    assert runoff.outside_zone_id(scenario._system.cfg_system) == 2


def test_the_rate_file_has_one_mm_per_hour_column_per_zone_and_the_outside_column_is_the_configured_rate(
    tmp_path,
) -> None:
    scenario = _scenario(tmp_path)
    runoff.RainOnGridRunoff(scenario).write_hydrographs()
    lines = runoff.rain_on_grid_paths(scenario).rate_file.read_text().splitlines()
    assert all(line.startswith("%") for line in lines[:2])
    table = np.loadtxt(lines[2:], delimiter=",")
    assert table.shape == (3, 4)  # time + zone 0, zone 1, outside zone
    assert table[:, 0].tolist() == [0.0, 1.0, 2.0]
    assert table[:, 1].tolist() == [1.0, 2.0, 3.0]
    assert table[:, 2].tolist() == [4.0, 5.0, 6.0]
    assert table[:, 3].tolist() == [OUTSIDE_RATE] * 3


def test_a_depth_per_step_series_becomes_a_rate_by_dividing_by_the_step(tmp_path) -> None:
    scenario = _scenario(tmp_path, units="mm", step_minutes=30)
    runoff.RainOnGridRunoff(scenario).write_hydrographs()
    table = np.loadtxt(runoff.rain_on_grid_paths(scenario).rate_file.read_text().splitlines()[2:], delimiter=",")
    assert table[:, 0].tolist() == [0.0, 0.5, 1.0]
    assert table[:, 1].tolist() == [2.0, 4.0, 6.0]  # 1, 2, 3 mm in half an hour
    assert table[:, 3].tolist() == [OUTSIDE_RATE] * 3  # the configured outside rate is already mm/hr


def test_gauge_names_match_as_swmm_matches_them_so_g2_and_g2_lower_are_one_gauge(tmp_path) -> None:
    """SUB2 names gauge ``g2`` and the mapping lists ``G2``: SWMM folds case, so SUB2 is zone 1, not an error."""
    scenario = _scenario(tmp_path)
    runoff.RainOnGridRunoff(scenario).write_model()
    zones = _read_zone_raster(runoff.rain_on_grid_paths(scenario).zone_raster).astype(int)
    assert zones[0, 5] == 1


def test_a_subcatchment_whose_gauge_the_mapping_lacks_is_refused_naming_it(tmp_path) -> None:
    scenario = _scenario(tmp_path, gauges=("G1", "G3"))
    with pytest.raises(ProcessingError, match="g2"):
        runoff.RainOnGridRunoff(scenario).write_model()


def test_a_missing_rain_value_is_refused_rather_than_written(tmp_path) -> None:
    scenario = _scenario(tmp_path)
    scenario.ds_event_ts["G1"][1] = np.nan
    with pytest.raises(ProcessingError, match="G1"):
        runoff.RainOnGridRunoff(scenario).write_hydrographs()
