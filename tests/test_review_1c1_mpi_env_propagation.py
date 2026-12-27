"""The solver launch environment inherits the job-level environment.

A job-level variable (for example Open MPI's `OMPI_MCA_pml` and `OMPI_MCA_btl` pins) reaches the `mpirun` the
toolkit starts only when each launch path merges `os.environ` into the child's environment. The two tests below bind
that property to the two solver-launch modules and pin the scan with dropping and inheriting shapes, so a scan that
matches nothing cannot read as green. No solver is compiled or run.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract("solver-launch-env-inheritance")

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_SRC = REPO_ROOT / "src" / "hhemt" / "run_simulation_runner.py"
LAUNCH_SRC = REPO_ROOT / "src" / "hhemt" / "run_simulation.py"


def _popen_env_defects(source: str) -> list[str]:
    """Describe every Popen call in `source` whose env= argument is a fresh dict not merged over os.environ.

    A call with no env= argument inherits the parent environment and is clean. A call whose env= is
    `os.environ.copy()`, `dict(os.environ, ...)`, or a dict display unpacking `**os.environ` is clean.
    Anything else (a bare name, a dict display with no os.environ unpack) is reported with its line.
    """
    defects = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name != "Popen":
            continue
        env_kw = next((kw.value for kw in node.keywords if kw.arg == "env"), None)
        if env_kw is None:
            continue
        text = ast.unparse(env_kw)
        if "os.environ" not in text:
            defects.append(f"line {node.lineno}: Popen env={text}")
    return defects


_SOURCES = {"run_simulation_runner.py": RUNNER_SRC, "run_simulation.py": LAUNCH_SRC}


@pytest.mark.parametrize("module", sorted(_SOURCES))
def test_no_solver_launch_popen_builds_its_env_without_os_environ(module):
    """Property: no Popen in a solver-launch module hands its child an env that omits os.environ.

    Class: every `subprocess.Popen` call in `run_simulation_runner.py` and `run_simulation.py`, the two
    modules that start `bash -lc ... mpirun` (the runner) and the runner itself (the in-process launcher).

    Reachability: both modules are on the solver launch path (snakemake rule -> runner ->
    `bash -lc` -> mpirun); a Popen added with `env=env` there is reachable by any later edit.

    Both-states anchor: the scan turns on whether `os.environ` appears in the env argument, not on any
    comment or name.

    Why required: a job-level variable reaches the child only through a merged environment; a launch that
    rebuilt its environment without `os.environ` would drop it silently.

    What kills it: `env=env`, `env=dict(env)`, or `env={"PATH": ...}` in a Popen call here.

    A second correct implementation: a call with no env argument at all, which inherits the parent.
    """
    source = _SOURCES[module].read_text()
    assert "Popen(" in source, f"{module} has no Popen call; the scan would read zero for the wrong reason"
    assert _popen_env_defects(source) == []


@pytest.mark.parametrize(
    "planted, expected_defects",
    [
        ("proc = subprocess.Popen(cmd, env=env)", 1),
        ("proc = subprocess.Popen(cmd, env={'PATH': '/x'})", 1),
        ("proc = subprocess.Popen(cmd, env={**os.environ, **env})", 0),
        ("proc = subprocess.Popen(cmd, env=os.environ.copy())", 0),
        ("proc = subprocess.Popen(cmd, env=dict(os.environ, A='1'))", 0),
        ("proc = subprocess.Popen(cmd)", 0),
    ],
)
def test_popen_env_scan_flags_the_dropping_shapes_and_clears_the_inheriting_ones(planted, expected_defects):
    """Property: the scan fires on each env shape that drops the parent environment and on no inheriting shape.

    Class: six Popen shapes, two violating and four satisfying in three different correct states
    (dict-merge, `.copy()`, `dict(os.environ, ...)`, and no env argument at all).

    Why required: the scan above passes on the real source, so without a violating arm its green cannot
    be told from a scan that matches nothing.

    What kills it: matching only the `{**os.environ, ...}` spelling, which would flag the `.copy()` form.

    A second correct implementation: a regex over the call text, provided it clears all four inheriting shapes.
    """
    assert len(_popen_env_defects(planted)) == expected_defects
