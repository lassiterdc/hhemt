"""The standalone SWMM's own thread count, and the effective count the writer records (change 1205-0042, item 2b).

``swmm_threads`` is the COUPLED SWMM's count only (role ``hydraulics``). The standalone SWMM (role ``full``) takes
``swmm_standalone_threads`` when it is set and the run mode's OpenMP count (``omp_thread_count``) when it is ``None``.
SWMM clamps ``NumThreads`` to 1 when the model has fewer than ``4 * threads`` links, so the writer writes, and logs, the
EFFECTIVE value: what SWMM reports. SOLVER-FREE: the written role text and the report text are read as files.

POPULATION, DERIVED: (role in hydraulics, full) x (every ``run_mode`` literal) x (``n_omp_threads`` in 1, 4) x (the
request field in ``None`` and each value 1..4 that V24 admits for that cell) x (the other role's field, unset or 2 where
V24 admits it) x (a model with 3 links and one with 40). A value V24 refuses is outside the population and is asserted
refused separately.
"""

from __future__ import annotations

import itertools
import re
import typing
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from hhemt.analysis_validation import swmm_thread_issues
from hhemt.config.analysis import analysis_config
from hhemt.consolidate_workflow import validate_resource_usage
from hhemt.log import TRITONSWMM_scenario_log, read_swmm_threads_written
from hhemt.run_simulation import omp_thread_count, swmm_thread_request
from hhemt.sensitivity_classes import FIELD_PRODUCTS
from hhemt.swmm_runnable import link_count
from hhemt.swmm_utils import write_swmm_role_model
from hhemt.validation import ValidationResult, _validate_swmm_threads
from tests.fixtures.swmm_runnable_inputs import runnable_source_text
from tests.test_swmm_runnable_prepare import _stub

RUN_MODES = typing.get_args(analysis_config.model_fields["run_mode"].annotation)
OMP_MODES = ("openmp", "hybrid", "gpu")
_THREADS_ROW = re.compile(r"^THREADS\s+(\d+)\s*$", re.MULTILINE)


def _omp(mode: str, n_omp: int) -> int:
    """The OpenMP count of a run mode, written out here independently of ``omp_thread_count``."""
    return n_omp if mode in OMP_MODES else 1


def _model_text(n_links: int) -> str:
    """The synthetic runnable model with exactly ``n_links`` conduits (rows of ``[CONDUITS]`` and ``[XSECTIONS]``)."""
    out, section = [], None
    for line in runnable_source_text().splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped.upper()
            out.append(line)
            if section == "[CONDUITS]":
                out += [f"K{i}  J1  J2  30.0  0.013  0  0  0  0\n" for i in range(n_links)]
            elif section == "[XSECTIONS]":
                out += [f"K{i}  CIRCULAR  1.0  0  0  0  1\n" for i in range(n_links)]
            continue
        if section in ("[CONDUITS]", "[XSECTIONS]") and stripped and not stripped.startswith(";"):
            continue
        out.append(line)
    return "".join(out)


@pytest.fixture(scope="module")
def models(tmp_path_factory) -> dict[int, Path]:
    root = tmp_path_factory.mktemp("models")
    paths = {}
    for n in (3, 40):
        paths[n] = root / f"links_{n}.inp"
        paths[n].write_text(_model_text(n))
    return paths


def _population():
    for role, mode, n_omp, links in itertools.product(("hydraulics", "full"), RUN_MODES, (1, 4), (3, 40)):
        omp = _omp(mode, n_omp)
        own_values = [None, 1, 2, 3, 4] if role == "full" else [1, 2, 3, 4]
        for own in own_values:
            if own is not None and own > omp:
                continue
            for other in (None, 2):
                if other is not None and other > omp:
                    continue
                yield role, mode, n_omp, links, own, other


def _write(tmp_path: Path, model: Path, role: str, mode: str, n_omp: int, own, other):
    """Write one role through ``write_swmm_role_model``; return (written text, the recorded ``swmm_threads_written``)."""
    scenario = _stub(tmp_path, model)
    cfg = scenario._analysis.cfg_analysis
    cfg.run_mode, cfg.n_omp_threads = mode, n_omp
    if role == "hydraulics":
        cfg.swmm_threads, cfg.swmm_standalone_threads = own, other
    else:
        cfg.swmm_threads, cfg.swmm_standalone_threads = (other or 1), own
    recorded: dict = {}
    scenario.log.swmm_threads_written = SimpleNamespace(set=lambda written: recorded.update(written))
    dest = tmp_path / "out" / f"{role}.inp"
    write_swmm_role_model(scenario, role, dest)
    return dest.read_text(), recorded


def _expected(role: str, mode: str, n_omp: int, own, links_in_text: int) -> int:
    request = own if own is not None else _omp(mode, n_omp)  # only the standalone role can be unset
    return request if links_in_text >= 4 * request else 1


def test_the_population_is_not_hand_picked() -> None:
    cells = list(_population())
    assert {c[0] for c in cells} == {"hydraulics", "full"}
    assert {c[1] for c in cells} == set(RUN_MODES)
    # A V24-refused request is outside the population; every member is V24-valid by construction.
    assert all(c[4] is None or c[4] <= _omp(c[1], c[2]) for c in cells)
    assert any(c[4] is None for c in cells) and any(c[4] == 4 for c in cells)


def test_the_written_threads_row_and_the_logged_value_are_the_effective_count_for_every_member(
    tmp_path: Path, models: dict[int, Path]
) -> None:
    """Defect predicate over EVERY member: the parsed ``THREADS`` differs from the table, or the log differs from it."""
    defects = []
    for idx, (role, mode, n_omp, links, own, other) in enumerate(_population()):
        text, recorded = _write(tmp_path / str(idx), models[links], role, mode, n_omp, own, other)
        rows = _THREADS_ROW.findall(text)
        n_links = link_count(text)
        expected = _expected(role, mode, n_omp, own, n_links)
        if rows != [str(expected)] or recorded != {role: expected}:
            defects.append((role, mode, n_omp, links, own, other, rows, recorded, expected))
    assert not defects, defects[:5]


def test_control_the_pre_change_rule_flags_the_standalone_cells_that_inherit_or_differ(
    tmp_path: Path, models: dict[int, Path]
) -> None:
    """Control that must be flagged: ``swmm_threads or 1`` for both roles, over the same population."""
    flagged, expected_flagged = set(), set()
    for idx, (role, mode, n_omp, links, own, other) in enumerate(_population()):
        text, _ = _write(tmp_path / str(idx), models[links], role, mode, n_omp, own, other)
        table = _expected(role, mode, n_omp, own, link_count(text))
        swmm_threads = own if role == "hydraulics" else (other or 1)
        old = swmm_threads or 1
        if old != table:
            flagged.add((role, mode, n_omp, links, own, other))
        if role == "full" and links == 40 and _omp(mode, n_omp) > 1 and (own is None or own != swmm_threads):
            expected_flagged.add((role, mode, n_omp, links, own, other))
    # The old rule differs from the table on the standalone cells that inherit or differ, and on the coupled cells whose
    # request the old rule wrote unclamped on the 3-link model (a request V25 refuses on that model as a base model).
    assert expected_flagged <= flagged
    assert all(cell[0] == "full" or (cell[3] == 3 and cell[4] > 1) for cell in flagged)
    assert any(cell[0] == "full" for cell in flagged)


def test_control_a_consumer_comparing_the_report_with_the_unclamped_request_is_flagged_on_small_models(
    tmp_path: Path, models: dict[int, Path]
) -> None:
    """Control: the F1 false mismatch. On a 3-link model every request above 1 is clamped to 1 by SWMM."""
    small_cells = [c for c in _population() if c[3] == 3 and (_omp(c[1], c[2]) if c[4] is None else c[4]) > 1]
    assert small_cells
    for idx, (role, mode, n_omp, links, own, other) in enumerate(small_cells):
        text, recorded = _write(tmp_path / str(idx), models[links], role, mode, n_omp, own, other)
        unclamped = own if own is not None else _omp(mode, n_omp)
        reported = int(_THREADS_ROW.findall(text)[0])
        assert reported == 1 and recorded == {role: 1}
        assert unclamped != reported  # a consumer expecting the unclamped request would flag this member


# --- the field, the request helper ------------------------------------------------------------------------------


def test_the_field_is_optional_and_at_least_one() -> None:
    field = analysis_config.model_fields["swmm_standalone_threads"]
    assert field.default is None
    assert any(getattr(m, "ge", None) == 1 for m in field.metadata)
    assert analysis_config.model_fields["swmm_threads"].default == 1


@pytest.mark.parametrize("mode", RUN_MODES)
@pytest.mark.parametrize("n_omp", [1, 4])
def test_the_request_helper_gives_each_role_its_own_count(mode: str, n_omp: int) -> None:
    cfg = SimpleNamespace(run_mode=mode, n_omp_threads=n_omp, swmm_threads=2, swmm_standalone_threads=None)
    assert omp_thread_count(cfg) == _omp(mode, n_omp)
    assert swmm_thread_request(cfg, "hydraulics") == 2
    assert swmm_thread_request(cfg, "full") == _omp(mode, n_omp)
    cfg.swmm_standalone_threads = 1
    assert swmm_thread_request(cfg, "full") == 1
    assert swmm_thread_request(cfg, "hydraulics") == 2


def test_the_new_field_is_a_role_text_product_field() -> None:
    assert FIELD_PRODUCTS["analysis.swmm_standalone_threads"] == "role-text"
    assert FIELD_PRODUCTS["analysis.swmm_threads"] == "role-text"


# --- V24 and V25 -------------------------------------------------------------------------------------------------


def _cfg(mode: str, n_omp: int, swmm_threads: int = 1, standalone: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        run_mode=mode, n_omp_threads=n_omp, swmm_threads=swmm_threads, swmm_standalone_threads=standalone
    )


def _validate(cfg, model: Path | None = None) -> ValidationResult:
    result = ValidationResult(context="t")
    _validate_swmm_threads(SimpleNamespace(SWMM_model=model), cfg, result)
    return result


def test_v24_refuses_an_explicit_standalone_count_above_the_openmp_count_and_names_the_field() -> None:
    (issue,) = _validate(_cfg("openmp", 2, standalone=3)).errors
    assert issue.field == "analysis.swmm_standalone_threads"
    assert "swmm_standalone_threads=3" in issue.message
    assert issue.config_line == "swmm_standalone_threads: 2"
    (issue,) = _validate(_cfg("serial", 4, standalone=2)).errors
    assert issue.field == "analysis.swmm_standalone_threads"
    # Control: the coupled field is still refused above the count, under its own name.
    (issue,) = _validate(_cfg("openmp", 2, swmm_threads=3)).errors
    assert issue.field == "analysis.swmm_threads"


def test_an_unset_standalone_count_needs_no_check_and_an_equal_one_passes(tmp_path: Path) -> None:
    for mode, n_omp in itertools.product(RUN_MODES, (1, 4)):
        assert not _validate(_cfg(mode, n_omp)).errors
    model = tmp_path / "m.inp"
    model.write_text(_model_text(40))
    assert not _validate(_cfg("openmp", 4, standalone=4), model).errors


def test_v25_checks_an_explicit_standalone_count_against_the_base_model(tmp_path: Path) -> None:
    model = tmp_path / "m.inp"
    model.write_text(_model_text(7))
    (issue,) = _validate(_cfg("openmp", 2, standalone=2), model).errors
    assert issue.field == "analysis.swmm_standalone_threads"
    assert "has 7" in issue.message
    assert not _validate(_cfg("openmp", 2), model).errors  # unset: the writer applies the clamp, nothing to refuse


# --- the consumers read the logged effective count ---------------------------------------------------------------


def _scenario_dir(tmp_path: Path, written: dict[str, int] | None) -> Path:
    scen = tmp_path / "scen"
    (scen / "out_tritonswmm" / "swmm").mkdir(parents=True)
    if written is not None:
        log = TRITONSWMM_scenario_log(logfile=scen / "scenario_prep_log.json")
        log.swmm_threads_written.set(written)
    return scen


def test_the_log_accessor_reads_what_the_writer_recorded_and_none_when_absent(tmp_path: Path) -> None:
    assert read_swmm_threads_written(_scenario_dir(tmp_path / "a", {"full": 3, "hydraulics": 1})) == {
        "full": 3,
        "hydraulics": 1,
    }
    assert read_swmm_threads_written(_scenario_dir(tmp_path / "b", None)) is None


def _status_frame(scen: Path, *, actual: int, model_type: str = "swmm", n_omp: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "run_completed": True,
                "scenario_directory": str(scen),
                "model_type": model_type,
                "actual_nTasks": 1,
                "actual_omp_threads": actual,
                "actual_gpu_backend": "none",
                "run_mode": "openmp",
                "n_mpi_procs": 1,
                "n_omp_threads": n_omp,
                "n_gpus": 0,
            }
        ]
    )


def _omp_rows(scen: Path, *, actual: int):
    analysis = SimpleNamespace(cfg_analysis=_cfg("openmp", 4))
    passed, issues = validate_resource_usage(analysis, df_status=_status_frame(scen, actual=actual))
    return passed, [(i["resource"], i["expected"], i["actual"], i.get("severity")) for i in issues]


def test_a_standalone_row_expects_the_logged_effective_count_so_a_clamped_small_model_is_not_a_mismatch(
    tmp_path: Path,
) -> None:
    # The request was 4 on a 3-link model: the writer wrote and logged 1, SWMM reports 1. No mismatch (F1).
    scen = _scenario_dir(tmp_path / "clamped", {"full": 1})
    assert _omp_rows(scen, actual=1) == (True, [])
    # Control that must be flagged: a report that differs from the logged count.
    assert _omp_rows(scen, actual=4) == (False, [("OMP threads", 1, 4, None)])
    scen = _scenario_dir(tmp_path / "wide", {"full": 4})
    assert _omp_rows(scen, actual=4) == (True, [])
    assert _omp_rows(scen, actual=1) == (False, [("OMP threads", 4, 1, None)])


def test_a_standalone_row_with_no_log_is_an_info_row_never_a_pass(tmp_path: Path) -> None:
    passed, rows = _omp_rows(_scenario_dir(tmp_path, None), actual=1)
    assert passed is True
    (row,) = [r for r in rows if r[0] == "SWMM threads"]
    assert row[3] == "info" and row[2].startswith("not measured")
    assert not [r for r in rows if r[0] == "OMP threads"]


def test_triton_rows_still_expect_the_openmp_count(tmp_path: Path) -> None:
    scen = _scenario_dir(tmp_path, {"full": 1})
    analysis = SimpleNamespace(cfg_analysis=_cfg("openmp", 4))
    passed, issues = validate_resource_usage(analysis, df_status=_status_frame(scen, actual=1, model_type="triton"))
    assert (passed, [(i["expected"], i["actual"]) for i in issues if i["resource"] == "OMP threads"]) == (
        False,
        [(4, 1)],
    )


def _coupled(tmp_path: Path, written: dict[str, int] | None, reported: int | None):
    scen = _scenario_dir(tmp_path, written)
    text = "  Report\n" + (f"  Number of Threads ........ {reported}\n" if reported is not None else "")
    (scen / "out_tritonswmm" / "swmm" / "hydraulics.rpt").write_text(text)
    return SimpleNamespace(cfg_analysis=_cfg("openmp", 4)), pd.DataFrame({"scenario_directory": [str(scen)]})


def test_the_coupled_report_arm_expects_the_logged_hydraulics_count(tmp_path: Path) -> None:
    # A sweep member whose variant model is clamped to 1 while the config says 2: the log is the expectation.
    analysis, frame = _coupled(tmp_path / "a", {"hydraulics": 1}, 1)
    assert swmm_thread_issues(analysis, df_status=frame) == []
    analysis, frame = _coupled(tmp_path / "b", {"hydraulics": 2}, 4)
    assert [(r["expected"], r["actual"]) for r in swmm_thread_issues(analysis, df_status=frame)] == [(2, 4)]
    analysis, frame = _coupled(tmp_path / "c", None, 2)
    (row,) = swmm_thread_issues(analysis, df_status=frame)
    assert row["severity"] == "info" and row["actual"].startswith("not measured")
