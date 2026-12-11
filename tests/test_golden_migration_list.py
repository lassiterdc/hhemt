"""The simulation list holds no post-run test that still builds its tree by running the solver (DR-11, AC-D2-1).

A post-run test (processing, consolidation, reprocess, status export, reporting) takes its finished tree from a
golden of ``tests/fixtures/golden_trees.py``, never from a ``synthetic_*_completed*`` fixture, which compiles and runs
the solver to build the tree. ``tests/simulation_list.txt`` names the tests that reach a declared sink and so are
simulation-bearing; a test that builds its tree through a ``*_completed*`` fixture and is also listed is a post-run
test that has not moved. The fixture closure is read from pytest's own collection, so a fixture reached through
another fixture or a ``usefixtures`` mark counts as requested.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from _pytest.fixtures import FixtureFunctionDefinition

from tests.fixtures import golden_trees

ROOT = Path(__file__).resolve().parents[1]
SIMULATION_LIST = ROOT / "tests" / "simulation_list.txt"

# Run in a child interpreter: collecting the listed modules inside this session would re-enter the root conftest.
_CLOSURE_PROBE = r"""
import json, sys
import pytest

class Probe:
    def pytest_collection_modifyitems(self, items):
        listed = set(json.loads(sys.argv[1]))
        found = {it.nodeid: sorted(it.fixturenames) for it in items if it.nodeid in listed}
        sys.stdout.write("\n@@CLOSURE@@" + json.dumps(found) + "@@END@@\n")

modules = sorted({n.split("::")[0] for n in json.loads(sys.argv[1])})
sys.exit(pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", *modules], plugins=[Probe()]))
"""


def _listed_nodes() -> list[str]:
    return [line.strip() for line in SIMULATION_LIST.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fixture_closures(nodes: list[str], cwd: Path) -> dict[str, list[str]]:
    """``{node id: fixture names}`` for ``nodes``, read from a real collection run in ``cwd``."""
    done = subprocess.run(
        [sys.executable, "-c", _CLOSURE_PROBE, json.dumps(nodes)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert "@@CLOSURE@@" in done.stdout, (
        f"collection of {len(nodes)} node(s) failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}"
    )
    return json.loads(done.stdout.split("@@CLOSURE@@", 1)[1].split("@@END@@", 1)[0])


@pytest.fixture(scope="module")
def listed_fixture_closures() -> dict[str, list[str]]:
    return _fixture_closures(_listed_nodes(), ROOT)


def test_every_listed_node_is_collected(listed_fixture_closures):
    missing = sorted(set(_listed_nodes()) - set(listed_fixture_closures))
    assert not missing, f"{len(missing)} simulation-list entries name no collected test, first: {missing[:5]}"


def test_no_listed_post_run_test_requests_a_solver_built_tree(listed_fixture_closures):
    """AC-D2-1: no listed test holds a ``synthetic_*_completed*`` fixture; each request names its golden."""
    replacements = golden_trees.COMPLETED_FIXTURE_REPLACEMENTS
    offenders = {
        node: sorted(set(names) & set(replacements))
        for node, names in listed_fixture_closures.items()
        if set(names) & set(replacements)
    }
    assert not offenders, (
        "post-run tests on the simulation list that still build their tree by running the solver:\n"
        + "\n".join(
            f"  {node}: {fixtures} -> {[replacements[f] for f in fixtures]}"
            for node, fixtures in sorted(offenders.items())
        )
    )


def test_the_probe_reports_a_completed_fixture_when_a_test_holds_one(tmp_path):
    """Mutation arm: the probe reports a ``*_completed*`` request, so the check above cannot pass by seeing nothing."""
    (tmp_path / "test_probe_target.py").write_text(
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def synthetic_multisim_completed():\n"
        "    return 1\n\n"
        "@pytest.fixture\n"
        "def synthetic_multisim_completed_isolated(synthetic_multisim_completed):\n"
        "    return synthetic_multisim_completed\n\n"
        "def test_holds_one(synthetic_multisim_completed_isolated):\n"
        "    pass\n\n"
        "def test_holds_none():\n"
        "    pass\n",
        encoding="utf-8",
    )
    nodes = ["test_probe_target.py::test_holds_one", "test_probe_target.py::test_holds_none"]
    found = _fixture_closures(nodes, tmp_path)
    requested = set(golden_trees.COMPLETED_FIXTURE_REPLACEMENTS)
    assert set(found["test_probe_target.py::test_holds_one"]) & requested == {
        "synthetic_multisim_completed",
        "synthetic_multisim_completed_isolated",
    }
    assert not set(found["test_probe_target.py::test_holds_none"]) & requested


def test_every_replacement_is_a_golden_fixture_and_every_completed_fixture_is_covered():
    """A swapped test finds its replacement: each target is an exported pytest fixture of ``golden_trees``."""
    for completed, golden in golden_trees.COMPLETED_FIXTURE_REPLACEMENTS.items():
        assert golden in golden_trees.__all__, f"{completed} maps to {golden}, which golden_trees does not export"
        assert isinstance(getattr(golden_trees, golden), FixtureFunctionDefinition), f"{golden} is not a fixture"
    conftest_text = (ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    for completed in golden_trees.COMPLETED_FIXTURE_REPLACEMENTS:
        assert f"def {completed}(" in conftest_text, (
            f"{completed} is no longer a conftest fixture: drop its replacement"
        )
