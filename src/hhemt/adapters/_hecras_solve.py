"""The native HEC-RAS solve: its attempt directory, its publication gate, and what its own text says of it.

``RasUnsteady`` writes into its plan HDF, refuses one that already holds results, and exits 0 when it goes unstable.
Each attempt therefore runs on copies in its own directory, and only an attempt that exited 0 and printed the finish
line publishes its plan HDF as ``proj.p01.solved.hdf`` in the event folder. That file, and nothing else, says the
solve is COMPLETE.
"""

from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from pathlib import Path

from hhemt.adapters import _hecras_names as names
from hhemt.adapters.base import IncompleteReason

SOLVE_FINISHED_MARKER = "Finished Unsteady Flow Simulation"

#: The text of RasUnsteady's instability lines (measured: "Pipe Flow Solution went unstable in system: Norfolk").
SOLVE_UNSTABLE_TEXT = "went unstable"


def is_published(folder: Path) -> bool:
    """Whether a finished solve published its result in ``folder``."""
    return names.solved_hdf(folder).is_file()


def remove_published(run, folder: Path) -> None:
    """Remove the published result of an earlier launch from ``folder``, accounting it against the scenario."""
    from hhemt.du_sentinels import delete_and_account

    delete_and_account(
        [names.solved_hdf(folder)], scope_dir=Path(run._scenario.scen_paths.sim_folder), scope="scenario"
    )


def next_solve_attempt_dir(folder: Path) -> Path:
    """The working directory the next solve attempt creates: one number past every attempt kept in ``folder``."""
    root = Path(folder) / names.SOLVE_ATTEMPTS_DIR
    taken = [int(path.name[7:]) for path in root.glob("attempt*") if path.name[7:].isdigit()]
    return root / f"attempt{max(taken, default=0) + 1}"


def solve_stage_script(
    folder: Path, solver_dir: str, threads: int, *, require_launch_manifest: bool = False, attempt_dir=None
) -> str:
    """The ``bash -c`` body of the solve stage: the native ``RasUnsteady`` run, outside Wine.

    The solver writes into its plan HDF and refuses one that already holds results, so it never runs on the event
    folder's files. It runs in ``attempt_dir`` (default: :func:`next_solve_attempt_dir`), which holds a copy of every
    file of the event folder under the same name and a link to every subdirectory. Only a run that exited 0 and
    printed the finish line renames its plan HDF to the published name in the event folder and drops the copies; any
    other attempt keeps its working directory as it left it until the next attempt starts. Starting an attempt reduces
    every earlier attempt directory to ``solve.log``, which keeps the solver's output.

    When ``require_launch_manifest`` is true, the script first runs ``sha256sum -c launch_manifest.sha256`` in the
    event folder and exits non-zero with a refusal line when the manifest is absent or any listed file differs,
    before any earlier attempt is reduced and before the working directory is made.
    """
    libs = ":".join(f"{solver_dir}/{sub}" for sub in ("libs", "libs/mkl", "libs/rhel_8"))
    manifest_check = (
        "if ! sha256sum -c launch_manifest.sha256; then "
        'echo "REFUSED: launch_manifest.sha256 is absent or does not match the prepared launch inputs; '
        'refusing to start RasUnsteady" >&2; exit 1; fi; '
    )
    attempt = next_solve_attempt_dir(folder) if attempt_dir is None else Path(attempt_dir)
    plan = shlex.quote(names.tmp_hdf(folder).name)
    attempts, log = names.SOLVE_ATTEMPTS_DIR, names.SOLVE_LOG_NAME
    # Run inside an attempt directory: removes its copies, and each link without touching the link's target.
    drop_copies = f'for item in *; do [ "$item" = {log} ] || rm -rf -- "$item"; done'
    return (
        "set -euo pipefail; "
        f"cd {shlex.quote(str(folder))}; "
        + (manifest_check if require_launch_manifest else "")
        + f'for old in {attempts}/attempt*; do [ -d "$old" ] || continue; (cd "$old"; {drop_copies}); done; '
        + f"attempt={shlex.quote(str(attempt))}; "
        f'mkdir -p {attempts}; mkdir "$attempt"; '
        f'for item in *; do if [ "$item" = {attempts} ]; then continue; fi; '
        'if [ -d "$item" ]; then ln -s "$PWD/$item" "$attempt/$item"; else cp "$item" "$attempt/"; fi; done; '
        'cd "$attempt"; status=0; '
        f'LD_LIBRARY_PATH="{libs}:${{LD_LIBRARY_PATH:-}}" OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} '
        f"{shlex.quote(solver_dir + '/RasUnsteady')} {plan} x{names.PLAN_NUMBER} 2>&1 "
        f"| tee {log} || status=$?; "
        f'if [ "$status" -eq 0 ] && grep -qF {shlex.quote(SOLVE_FINISHED_MARKER)} {log}; then '
        f"mv -f {plan} {shlex.quote(str(names.solved_hdf(folder)))}; "
        f"{drop_copies}; fi; "
        'exit "$status"'
    )


@dataclass(frozen=True)
class SolveAttempt:
    """The solve attempt last composed on a run: its working directory, and where the model log then ended."""

    directory: Path
    log_end: tuple[int, int] | None  #: (inode, size) of the model log, ``None`` when it did not exist


def log_end(log: Path) -> tuple[int, int] | None:
    """Where ``log`` ends now: its inode and size, ``None`` when it does not exist."""
    try:
        stat = log.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_size


def _log_text_since(log: Path, end: tuple[int, int] | None) -> str:
    """The text written to ``log`` after ``end``; all of it when ``log`` is another file than the one ``end`` saw."""
    try:
        with log.open("rb") as handle:
            if end is not None and os.fstat(handle.fileno()).st_ino == end[0]:
                handle.seek(end[1])
            return handle.read().decode(errors="replace")
    except FileNotFoundError:
        return ""


def attempt_text(run, key: str, folder: Path) -> str:
    """The solver output of the attempt composed on ``run``, never that of an earlier one.

    It is the attempt directory's ``solve.log``. An attempt that made no directory (a refused manifest, or a solve
    stage that is not the native solver's) has the model log's text from after the attempt was composed.
    """
    attempt = getattr(run, "_hecras_solve_attempt", None)
    if attempt is not None and attempt.directory.parent.parent != folder:
        attempt = None
    if attempt is not None and attempt.directory.is_dir():
        return _log_text_since(attempt.directory / names.SOLVE_LOG_NAME, None)
    return _log_text_since(run._analysis_level_model_logfile(key), None if attempt is None else attempt.log_end)


def incomplete_reason(run, key: str, folder: Path) -> IncompleteReason:
    """Why the solve published nothing, in the words of the attempt's own text.

    RasUnsteady exits 0 when it goes unstable, so the instability line, the solver clock it reached and its
    "Terminated" line are quoted when present. The finish line is either missing, or printed by a solver that exited
    non-zero and so published nothing. A solve that went unstable goes unstable again on the same inputs, so the
    instability line also marks the reason as one a retry would repeat.
    """
    lines = [line.strip() for line in attempt_text(run, key, folder).splitlines()]

    def last(matches) -> str | None:
        return next((line for line in reversed(lines) if matches(line)), None)

    if last(lambda line: SOLVE_FINISHED_MARKER in line) is None:
        parts = [f"the solver output holds no {SOLVE_FINISHED_MARKER!r} line"]
    else:
        parts = [f"the solver printed {SOLVE_FINISHED_MARKER!r} and exited non-zero"]
    unstable = last(lambda line: SOLVE_UNSTABLE_TEXT in line)
    if unstable is not None:
        parts.append(f"the solver reported {unstable!r}")
    clock = [last(lambda line, tag=tag: line.startswith(tag)) for tag in ("ABSDATE=", "ABSTIME=")]
    if any(clock):
        parts.append(f"the solver clock reached {' '.join(value for value in clock if value)}")
    terminated = last(lambda line: "Terminated" in line)
    if terminated is not None:
        parts.append(f"the solver reported {terminated!r}")
    return IncompleteReason(text="; ".join(parts), retry_repeats=unstable is not None)
