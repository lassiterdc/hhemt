"""Resource validation skips a status table that measured nothing, and still checks one that did.

``validate_resource_usage`` and ``count_examined_gpu_rows`` read ``df_status["actual_nTasks"]``. The
status table carries the ``actual_*`` columns only when a per-scenario ``log.out`` was read. An
experiment-level consolidation runs after every member has consolidated, and a member's
consolidation deletes its per-scenario directories after the verified read-back, so the table is
built with no ``log.out`` left and the columns are absent. The three-event Norfolk resolution smoke
measured it: the experiment consolidation failed three times in 23 to 43 seconds with
``KeyError: 'actual_nTasks'`` after all six members had consolidated.
"""

from __future__ import annotations

import pandas as pd

from hhemt.consolidate_workflow import count_examined_gpu_rows, validate_resource_usage


def _status(*, with_actuals: bool, actual_ntasks: int | None = 1) -> pd.DataFrame:
    """A one-row status table of a completed serial triton scenario; ``with_actuals`` adds the measured columns."""
    row = {
        "model_type": "triton",
        "run_completed": True,
        "scenario_directory": "/scratch/example/sims/event_0",
        "run_mode": "serial",
        "n_mpi_procs": 1,
        "n_omp_threads": 1,
        "n_gpus": 0,
    }
    if with_actuals:
        row.update(
            actual_nTasks=actual_ntasks,
            actual_omp_threads=1,
            actual_gpus=0,
            actual_gpu_backend="none",
        )
    return pd.DataFrame([row])


def test_a_status_table_with_no_actual_columns_skips_validation_instead_of_raising() -> None:
    """A table that measured nothing (no ``actual_*`` columns) skips resource validation.

    Property: ``validate_resource_usage`` returns ``(True, [])`` and ``count_examined_gpu_rows``
    returns ``None`` (the count is unknown) for a table without the ``actual_nTasks`` column.
    Class: the absent column, the only shape the experiment-level consolidation builds after its
    members consolidated; the all-empty column is the same condition and is covered by the control
    below only through its measured twin.
    Why it is required: the experiment consolidation is the last rule of a sweep, so a raise there
    fails the whole run after every simulation and every member store is done.
    What kills it: indexing ``df_status["actual_nTasks"]`` unguarded, as both callers did.
    A second correct implementation under which it still passes: building the columns as empty in
    the status table, which this test would also accept.
    """
    df = _status(with_actuals=False)

    assert validate_resource_usage(None, None, df_status=df) == (True, [])
    assert count_examined_gpu_rows(None, df_status=df) is None


def test_a_table_with_measured_actuals_is_still_checked() -> None:
    """A table that measured a task count different from the expected one still fails validation.

    Property: two measured MPI tasks against one expected is reported as a mismatch, so the skip
    above is not a skip of everything.
    Class: the control for the test above, one completed row with the measured columns present.
    Why it is required: a fix that skips validation whenever the column is missing must not skip it
    when the column is there; otherwise a real resource mismatch passes silently.
    What kills it: treating every table as unmeasured.
    A second correct implementation under which it still passes: none that skips a measured table.
    """
    passed, issues = validate_resource_usage(None, None, df_status=_status(with_actuals=True, actual_ntasks=2))

    assert not passed
    assert [i["resource"] for i in issues] == ["MPI tasks"]
