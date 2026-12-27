"""The names the files of a HEC-RAS run carry. A names-only leaf: every module of the HEC-RAS side imports from here."""

from __future__ import annotations

from pathlib import Path

#: The names the project's files carry in every run directory.
PROJECT_STEM = "proj"
GEOMETRY_NUMBER = "01"
PLAN_NUMBER = "01"

#: Under the event folder: one working directory per solve attempt, ``attempt1``, ``attempt2``, ...
SOLVE_ATTEMPTS_DIR = "solve_attempts"
#: In an attempt's working directory: the output RasUnsteady printed during that attempt.
SOLVE_LOG_NAME = "solve.log"


def project_file(folder: Path, suffix: str) -> Path:
    return Path(folder) / f"{PROJECT_STEM}.{suffix}"


def tmp_hdf(folder: Path) -> Path:
    """The plan HDF the preparation writes and the native solver fills (measurement: the fixture is the tmp.hdf)."""
    return project_file(folder, f"p{PLAN_NUMBER}.tmp.hdf")


def solved_hdf(folder: Path) -> Path:
    """The published result of a finished native solve: the solved plan HDF, under a name no preparation writes."""
    return project_file(folder, f"p{PLAN_NUMBER}.solved.hdf")
