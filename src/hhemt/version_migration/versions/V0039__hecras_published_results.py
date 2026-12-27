"""V0039: a finished HEC-RAS result takes the published name ``proj.p01.solved.hdf``.

From layout 39 a native HEC-RAS solve is complete exactly when its event folder holds ``proj.p01.solved.hdf``. Before,
the solver wrote its results into ``proj.p01.tmp.hdf``. In each event folder's ``out_hecras2d``, ``out_hecras2dloose``
and ``out_hecras2dpipe`` that holds no ``launch_inputs.sha256``, this migration renames that file when
``Results/Unsteady/Summary`` states ``Solution = "Unsteady Finished Successfully"``. A readable file with any other
content stays in place, and the migration prints the reason. An unreadable file or an unsearchable folder refuses the
migration, dry run included, before any rename is queued. A record of layout 39 over such a path lets a later launch
solve over a finished result. A folder that holds a record was prepared by a toolkit that publishes the name itself,
and is left alone.

What this does not protect: a changed input stamp. A finished folder of any of the three whose recorded stamp differs
from the stamp of its current inputs is prepared again, which removes the event folder with its result and resets the
completion records. Of 165 finished pipe solves measured, 86 carry a recorded stamp that the changed pipe translator no
longer matches: they are refused until the shared build for the new translator exists, and removed once it does. The
other 79 carry no stamp and are never compared. The plain and loose folders were not measured. Reading, consolidating
and reprocessing a migrated result do not prepare the scenario.

The names below are this migration's own: it imports no adapter module, so a later rename there cannot change what it
does to a layout-38 tree. A second run plans nothing.
"""

from __future__ import annotations

import os
from pathlib import Path

from hhemt.version_migration.context import MigrationContext

version_from: int = 38
version_to: int = 39
description: str = "Rename each finished HEC-RAS plan HDF to the published result name"

_OUTPUT_DIRS: tuple[str, ...] = ("out_hecras2d", "out_hecras2dloose", "out_hecras2dpipe")
_RECORD_NAME = "launch_inputs.sha256"
_PLAN_NAME = "proj.p01.tmp.hdf"
_PUBLISHED_NAME = "proj.p01.solved.hdf"
_SUMMARY_GROUP = "Results/Unsteady/Summary"
_SOLUTION_ATTR = "Solution"
_FINISHED = "Unsteady Finished Successfully"


def _reason_to_leave(plan: Path) -> str | None:
    """Why the readable ``plan`` is not the result of a finished solve, or ``None`` for a finished result.

    An unreadable file makes h5py raise ``OSError``, ``RuntimeError`` or ``KeyError``.
    """
    import h5py

    with h5py.File(plan, "r") as hdf:
        summary = hdf.get(_SUMMARY_GROUP)
        value = None if summary is None else summary.attrs.get(_SOLUTION_ATTR)
    if value is None:
        return f"it holds no {_SUMMARY_GROUP} {_SOLUTION_ATTR} attribute"
    text = value.decode(errors="replace") if isinstance(value, bytes) else str(value)
    if text != _FINISHED:
        return f"its {_SUMMARY_GROUP} {_SOLUTION_ATTR} is {text!r}"
    return None


def upgrade(ctx: MigrationContext) -> None:
    """Plan one rename per finished result; print one line for each plan HDF left in place.

    Raises ``ValueError`` before queuing any rename. The message names every unreadable plan HDF and every
    unsearchable folder of the tree.
    """
    finished: list[Path] = []
    unreadable: dict[Path, str] = {}
    for sims in ctx.collect_sims_dirs():
        for event in sorted(p for p in sims.iterdir() if p.is_dir()):
            for output_dir in _OUTPUT_DIRS:
                folder = event / output_dir
                plan = folder / _PLAN_NAME
                try:
                    if (folder / _RECORD_NAME).is_file() or not plan.is_file():
                        continue
                except OSError as exc:
                    blocked = folder if os.access(event, os.X_OK) else event
                    unreadable[blocked] = f"  {blocked}: {type(exc).__name__}: {exc}"
                    continue
                try:
                    reason = _reason_to_leave(plan)
                except (OSError, RuntimeError, KeyError) as exc:
                    unreadable[plan] = f"  {plan}: {type(exc).__name__}: {exc}"
                    continue
                if reason is None:
                    finished.append(plan)
                else:
                    print(f"[V{version_to:04d}] left {plan}: {reason}", flush=True)
    if unreadable:
        raise ValueError(
            f"{len(unreadable)} plan HDF(s) or folder(s) could not be read, so whether a finished result is there is "
            "unknown; nothing was renamed:\n"
            + "\n".join(unreadable.values())
            + "\nMake each path readable and migrate again. If a file is damaged, move it aside and migrate again; "
            "that scenario is then solved again."
        )
    for plan in finished:
        ctx.rename_file(plan, plan.with_name(_PUBLISHED_NAME))
