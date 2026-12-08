"""Check that the cluster-only membership verdict refuses what would make the list silently incomplete.

The problem: a test that needs a scheduler, a GPU, more than one node or module-provided MPI skips on a machine
without it, so a cluster test missing from the reviewed list (``tests/cluster_only_nodes.toml``) is invisible. The
verdict in ``tests/_cluster_membership.py`` accounts the population the census child collects, every gate site and every
path the walk cannot follow, and it must REFUSE, naming the cause, each way the population or the classification can be
wrong, and ACCEPT the near-miss that is right. One control per refusal is not enough on its own: each refusal below has
an accepted neighbour, so a verdict that refused everything would fail here.

How: each control plants a small tree in a pytester directory initialized as a git repository whose files are committed,
collects it in process with the census module's own recorder (the same plugin the child process attaches), and reads the
verdict computed from the report it wrote. Collection only; no planted test runs, nothing compiles, nothing starts a
solver or a scheduler job. External plugins are disabled, so only the planted tree's own hooks shape the collection.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests import _cluster_membership as cm
from tests.test_build_request_census import _collect_in_child, _Recorder

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.contract("cluster-only-membership")

_PYTEST_INI = "[pytest]\n"


class _Tree:
    """One planted tree: write files, commit them, collect with the census recorder, compute the verdict."""

    def __init__(self, pytester, report_dir: Path):
        """Remember the pytester directory and where the child report goes (outside the repository)."""
        self.pytester = pytester
        self.root = Path(pytester.path)
        self.report_dir = report_dir

    def write(self, files: dict[str, str]) -> _Tree:
        """Write ``files`` (repository-relative path to text), after dedenting each."""
        for rel, text in files.items():
            target = self.root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
        return self

    def commit(self) -> _Tree:
        """Initialize the directory as a git repository (once) and commit every file."""
        if not (self.root / ".git").exists():
            self._git("init", "-q")
        (self.root / "pytest.ini").write_text(_PYTEST_INI, encoding="utf-8")
        self._git("add", "-A")
        self._git(
            "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "plant"
        )
        return self

    def _git(self, *args: str) -> str:
        """Run one git command in the planted repository and return its stdout."""
        return subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True, check=True).stdout

    def collect(self) -> tuple[dict, int]:
        """Collect ``tests/`` in process with the census recorder; return its report and pytest's exit code."""
        out = self.report_dir / "census.json"
        out.unlink(missing_ok=True)
        recorder = _Recorder(str(out), str(self.root / "tests"), str(self.root))
        result = self.pytester.inline_run(
            "--collect-only", "-q", "-p", "no:cacheprovider", str(self.root / "tests"), plugins=[recorder]
        )
        return json.loads(out.read_text(encoding="utf-8")), int(result.ret)

    def verdict(self, evidence: str = "", catalogue: str = "node = []\n", identity: dict | None = None) -> dict:
        """The membership verdict of the committed tree under the given tables."""
        report, code = self.collect()
        return cm.compute_verdict(
            report, cm.read_evidence(evidence), cm.read_catalogue(catalogue), self.root, code, identity=identity
        )

    def discovery(self) -> dict:
        """DR-14 step 1 on the committed tree: the discovery report."""
        report, code = self.collect()
        return cm.discovery_report(report, self.root, code)


@pytest.fixture
def tree(pytester, tmp_path, monkeypatch) -> _Tree:
    """A planted-tree harness whose collection loads no external plugin."""
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    return _Tree(pytester, tmp_path)


def _entries(verdict: dict) -> list[dict]:
    """Every refusal of a verdict: its violations and its blocking unproven entries."""
    return [*verdict["violations"], *verdict["unproven_blocking"]]


def _refused(verdict: dict, kind: str, needle: str = "") -> bool:
    """True when the verdict refuses with ``kind`` for an entry whose id contains ``needle``."""
    return any(e["kind"] == kind and needle in e["id"] for e in _entries(verdict))


def _kinds(verdict: dict) -> set[str]:
    """The distinct kinds a verdict refuses with."""
    return {e["kind"] for e in _entries(verdict)}


def _population_kinds(verdict: dict) -> set[str]:
    """The refusals that belong to the population accounting."""
    return _kinds(verdict) & cm.POPULATION_KINDS


def _site_row(file: str, qualname: str, callee: str, ordinal: int, label: str, quote: str, **extra) -> dict:
    """One ``[[site]]`` row."""
    return {
        "file": file,
        "qualname": qualname,
        "callee": callee,
        "ordinal": ordinal,
        "class": label,
        "quote": quote,
        **extra,
    }


def _evidence(sites=(), holes=(), exemptions=(), externals=()) -> str:
    """Evidence-table text from row dictionaries."""
    return cm.render_evidence(
        {"site": list(sites), "hole": list(holes), "exemption": list(exemptions), "external": list(externals)}
    )


def _external(*modules: str) -> list[dict]:
    """``[[external]]`` rows with the standard-library witness."""
    return [{"module": m, "witness": "stdlib"} for m in modules]


def _c_row(node_id: str, capability: str, evidence: str) -> str:
    """C text holding one row."""
    return cm.render_catalogue([{"id": node_id, "capability": capability, "evidence": evidence}])


_PLAIN = {"tests/test_plain.py": "def test_plain():\n    assert 1 + 1 == 2\n"}
_PAIR_MARKS = """
    import pytest

    @pytest.mark.parametrize("arm", ["cpu", "gpu"])
    def test_pair(arm):
        assert arm
"""


# ---- population: refused ----------------------------------------------------------------------------------------


def test_population_refuses_a_skipped_module(tree):
    tree.write(
        {
            **_PLAIN,
            "tests/test_skipped.py": (
                'import pytest\n\npytest.importorskip("no_such_package_xyz")\n\n\ndef test_hidden():\n    pass\n'
            ),
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "skipped collector", "test_skipped.py")
    assert not verdict["certified"]
    assert "tests/test_plain.py::test_plain" in verdict["population"]["ids"]


def test_population_refuses_a_failed_import(tree):
    tree.write({**_PLAIN, "tests/test_broken.py": "import no_such_module_xyz\n\n\ndef test_hidden():\n    pass\n"})
    verdict = tree.commit().verdict()
    assert _refused(verdict, "failed collector", "test_broken.py")
    assert not verdict["certified"]


def test_population_refuses_a_deselection(tree):
    tree.write(
        {
            "tests/test_two.py": "def test_a():\n    pass\n\n\ndef test_b():\n    pass\n",
            "tests/conftest.py": """
                def pytest_collection_modifyitems(config, items):
                    gone = [item for item in items if item.name == "test_b"]
                    config.hook.pytest_deselected(items=gone)
                    items[:] = [item for item in items if item.name != "test_b"]
            """,
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "deselected", "test_b")
    assert not _refused(verdict, "silent removal")


def test_population_refuses_a_committed_file_that_collect_ignore_drops(tree):
    tree.write(
        {
            **_PLAIN,
            "tests/test_dropped.py": "def test_never_collected():\n    pass\n",
            "tests/conftest.py": 'collect_ignore = ["test_dropped.py"]\n',
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "dropped tracked test file", "tests/test_dropped.py")


def test_population_refuses_a_hook_that_silently_removes_one_of_two_sibling_definitions_items(tree):
    tree.write(
        {
            "tests/test_siblings.py": "def test_cpu():\n    pass\n\n\ndef test_gpu():\n    pass\n",
            "tests/conftest.py": """
                def pytest_collection_modifyitems(items):
                    items[:] = [item for item in items if item.name != "test_gpu"]
            """,
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "silent removal", "test_gpu")
    assert _refused(verdict, "dropped test definition", "test_gpu")
    assert not _refused(verdict, "silent removal", "test_cpu")


def test_population_refuses_a_test_class_whose_init_drops_its_methods(tree):
    tree.write(
        {
            **_PLAIN,
            "tests/test_class.py": """
                def test_sibling():
                    pass


                class TestHolder:
                    def __init__(self):
                        self.value = 1

                    def test_method(self):
                        assert self.value
            """,
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "dropped test definition", "TestHolder::test_method")


def test_population_refuses_a_tryfirst_generate_tests_that_rewrites_cpu_and_gpu_to_cpu_before_item_birth(tree):
    tree.write(
        {
            "tests/test_pair.py": _PAIR_MARKS,
            "tests/conftest.py": """
                import pytest

                @pytest.hookimpl(tryfirst=True)
                def pytest_generate_tests(metafunc):
                    marks = metafunc.definition.own_markers
                    for index, mark in enumerate(marks):
                        if mark.name == "parametrize":
                            marks[index] = pytest.mark.parametrize("arm", ["cpu"]).mark
            """,
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "missing joint case", "test_pair")
    assert verdict["population"]["ids"] == ["tests/test_pair.py::test_pair[cpu]"]


def test_population_refuses_a_hook_that_keeps_only_the_diagonal_cases_of_two_independent_marks(tree):
    tree.write(
        {
            "tests/test_grid.py": """
                import pytest

                @pytest.mark.parametrize("a", [0, 1])
                @pytest.mark.parametrize("b", [0, 1])
                def test_grid(a, b):
                    pass
            """,
            "tests/conftest.py": """
                def pytest_collection_modifyitems(items):
                    items[:] = [item for item in items if item.callspec.params["a"] == item.callspec.params["b"]]
            """,
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "missing joint case", "test_grid(0, 1)")
    assert _refused(verdict, "missing joint case", "test_grid(1, 0)")
    assert not _refused(verdict, "missing joint case", "test_grid(0, 0)")
    assert _refused(verdict, "silent removal")


def test_population_refuses_a_generate_tests_implementation_that_adds_an_argument_with_no_declared_group(tree):
    tree.write(
        {
            "tests/test_extra.py": "def test_extra(extra):\n    assert extra\n",
            "tests/conftest.py": """
                def pytest_generate_tests(metafunc):
                    if "extra" in metafunc.fixturenames:
                        metafunc.parametrize("extra", [1, 2])
            """,
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "undeclared generated argument", "test_extra:extra")


def test_population_refuses_a_duplicated_id(tree):
    tree.write(
        {
            **_PLAIN,
            "tests/conftest.py": """
                def pytest_collection_modifyitems(items):
                    items.append(items[0])
            """,
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "duplicate id", "tests/test_plain.py::test_plain")


def test_population_refuses_a_foreign_tryfirst_wrapper_on_the_generation_hooks(tree):
    tree.write(
        {
            **_PLAIN,
            "tests/conftest.py": """
                import pytest

                @pytest.hookimpl(wrapper=True, tryfirst=True)
                def pytest_pycollect_makeitem(collector, name, obj):
                    return (yield)
            """,
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "foreign tryfirst generation wrapper", "pytest_pycollect_makeitem")


def test_population_refuses_a_declared_count_that_differs_from_the_source(tree):
    tree.write(
        {
            "tests/test_pair.py": textwrap.dedent(_PAIR_MARKS)
            + '\ntest_pair.pytestmark = [pytest.mark.parametrize("arm", ["cpu"]).mark]\n',
        }
    )
    verdict = tree.commit().verdict()
    assert _refused(verdict, "declared count differs from source", "test_pair:arm")


# ---- population: accepted ---------------------------------------------------------------------------------------


def test_population_accepts_a_hook_that_only_adds_a_mark_to_every_item(tree):
    tree.write(
        {
            "tests/test_pair.py": _PAIR_MARKS,
            "tests/conftest.py": """
                import pytest

                def pytest_collection_modifyitems(items):
                    for item in items:
                        item.add_marker(pytest.mark.extra)
            """,
        }
    )
    verdict = tree.commit().verdict()
    assert _population_kinds(verdict) == set()
    assert verdict["population"]["count"] == 2


def test_population_accepts_two_independent_marks_with_all_four_cases(tree):
    tree.write(
        {
            "tests/test_grid.py": """
                import pytest

                @pytest.mark.parametrize("a", [0, 1])
                @pytest.mark.parametrize("b", [0, 1])
                def test_grid(a, b):
                    pass
            """
        }
    )
    verdict = tree.commit().verdict()
    assert _population_kinds(verdict) == set()
    assert verdict["population"]["count"] == 4


def test_population_accepts_one_mark_over_two_names_whose_two_rows_are_00_and_11(tree):
    tree.write(
        {
            "tests/test_grouped.py": """
                import pytest

                @pytest.mark.parametrize("a, b", [(0, 0), (1, 1)])
                def test_grouped(a, b):
                    pass
            """
        }
    )
    verdict = tree.commit().verdict()
    assert _population_kinds(verdict) == set()
    assert verdict["population"]["count"] == 2


def test_population_clean_tree_reports_its_exact_ids_and_digest(tree):
    tree.write({**_PLAIN, "tests/test_pair.py": _PAIR_MARKS})
    verdict = tree.commit().verdict()
    ids = [
        "tests/test_pair.py::test_pair[cpu]",
        "tests/test_pair.py::test_pair[gpu]",
        "tests/test_plain.py::test_plain",
    ]
    assert verdict["population"]["ids"] == ids
    assert verdict["population"]["count"] == len(ids)
    assert verdict["population"]["digest"] == hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    assert verdict["population"]["digest"] == cm.ids_digest(ids)
    assert verdict["population"]["unit"] == "nodes"
    assert _population_kinds(verdict) == set()


# ---- sites ------------------------------------------------------------------------------------------------------

_GPU_ALIASED = """
    from pathlib import Path

    from pytest import skip as skip_test


    def test_gpu():
        if not Path("/dev/nvidia0").exists():
            skip_test("no gpu")
"""
_GPU_KEY = "tests/test_gpu.py::test_gpu::pytest.skip#1"
_GPU_QUOTE = 'skip_test("no gpu")'


def _gpu_rows(label: str = "gpu") -> list[dict]:
    """The row that classifies the aliased GPU skip."""
    return [_site_row("tests/test_gpu.py", "test_gpu", "pytest.skip", 1, label, _GPU_QUOTE)]


def test_sites_refuse_the_aliased_gpu_skip_with_no_row_and_then_with_no_c_row(tree):
    tree.write({"tests/test_gpu.py": _GPU_ALIASED}).commit()
    first = tree.verdict(_evidence(externals=_external("pathlib")))
    assert _refused(first, "unclassified site", _GPU_KEY), "the alias is found by the object it names"
    second = tree.verdict(_evidence(sites=_gpu_rows(), externals=_external("pathlib")))
    assert _refused(second, "missing member", "tests/test_gpu.py::test_gpu")
    assert not _refused(second, "unclassified site")


def test_sites_refuse_the_a100_style_skip_labelled_optional_import(tree):
    tree.write(
        {
            "tests/test_a100.py": """
                import shutil

                import pytest


                @pytest.fixture
                def a100_build():
                    if not shutil.which("nvidia-smi"):
                        pytest.skip("needs an A100")


                def test_a100(a100_build):
                    pass
            """
        }
    ).commit()
    rows = [
        _site_row(
            "tests/test_a100.py", "a100_build", "pytest.skip", 1, "optional-import", 'pytest.skip("needs an A100")'
        )
    ]
    verdict = tree.verdict(_evidence(sites=rows, externals=_external("shutil")))
    assert _refused(verdict, "unproven site reached by a non-member", "a100_build")
    assert "capability token" in next(
        e["detail"] for e in _entries(verdict) if e["id"].endswith("a100_build::pytest.skip#1")
    )


_ENV_GATED = """
    import os

    import pytest


    def test_lab():
        if not os.getenv("LAB_DEVICE_READY"):
            pytest.skip("lab environment unavailable")
"""
_ENV_ROW = _site_row(
    "tests/test_lab.py", "test_lab", "pytest.skip", 1, "env-flag", 'pytest.skip("lab environment unavailable")'
)
_WORKFLOW_LITERAL = """
    name: ci
    on: push
    jobs:
      tests:
        runs-on: ubuntu-latest
        env:
          LAB_DEVICE_READY: "1"
        steps:
          - run: pytest
"""


def _env_verdict(tree, files: dict[str, str]) -> dict:
    """The verdict of the env-flag tree with the given setter files committed."""
    tree.write({"tests/test_lab.py": _ENV_GATED, **files}).commit()
    return tree.verdict(_evidence(sites=[_ENV_ROW], externals=_external("os")))


def test_sites_env_flag_whose_only_setter_is_untracked_is_unproven_and_blocking(tree):
    verdict = _env_verdict(tree, {})
    assert _refused(verdict, "unproven site reached by a non-member", "test_lab")
    assert "no tracked assignment" in verdict["unproven_blocking"][0]["detail"]


def test_sites_env_flag_whose_tracked_setter_derives_its_value_from_nvidia_smi_is_unproven(tree):
    verdict = _env_verdict(tree, {"scripts/run_tests.sh": "export LAB_DEVICE_READY=$(nvidia-smi -L | wc -l)\npytest\n"})
    assert _refused(verdict, "unproven site reached by a non-member", "test_lab")
    assert "derived or conditional" in verdict["unproven_blocking"][0]["detail"]


def test_sites_a_literal_in_an_unrelated_job_beside_a_derived_assignment_in_the_test_recipe_is_unproven(tree):
    docs = """
        name: docs
        on: push
        jobs:
          docs:
            runs-on: ubuntu-latest
            env:
              LAB_DEVICE_READY: "1"
            steps:
              - run: mkdocs build
    """
    verdict = _env_verdict(
        tree, {".github/workflows/docs.yml": docs, "justfile": "test:\n    LAB_DEVICE_READY=$(./check_device) pytest\n"}
    )
    assert _refused(verdict, "unproven site reached by a non-member", "test_lab")
    assert "derived or conditional" in verdict["unproven_blocking"][0]["detail"]


def test_sites_accept_the_env_flag_whose_only_tracked_assignment_is_a_literal_in_the_job_that_runs_tests(tree):
    verdict = _env_verdict(tree, {".github/workflows/ci.yml": _WORKFLOW_LITERAL})
    assert _kinds(verdict) - cm.POPULATION_KINDS == set()
    assert verdict["certified"]


_FACTORY = """
    from pathlib import Path

    import pytest


    def gate():
        if not Path("/dev/nvidia0").exists():
            pytest.skip("no gpu")


    def factory():
        return gate


    def test_value():
        factory()()
"""


def test_sites_refuse_a_value_call_through_a_factory_result_in_a_closure_that_references_a_gate_bearing_function(tree):
    tree.write({"tests/test_value.py": _FACTORY}).commit()
    rows = [_site_row("tests/test_value.py", "gate", "pytest.skip", 1, "gpu", 'pytest.skip("no gpu")')]
    verdict = tree.verdict(_evidence(sites=rows, externals=_external("pathlib")))
    assert _refused(verdict, "unproven hole reached by a non-member", "test_value::value-call#1")
    assert not _refused(verdict, "missing member"), "the gate is reached only through the value call"


def test_sites_refuse_a_computed_getfixturevalue_name_with_no_literal_domain(tree):
    tree.write(
        {
            "tests/test_computed.py": """
                import os


                def test_computed(request):
                    name = os.environ.get("WHICH")
                    request.getfixturevalue(name)
            """
        }
    ).commit()
    verdict = tree.verdict(_evidence(externals=_external("os")))
    assert _refused(verdict, "unproven hole reached by a non-member", "test_computed::getfixturevalue#1")


_LITERAL_DOMAIN = """
    import pytest


    @pytest.fixture
    def fx_a():
        return 1


    def test_literal(request):
        for name in ("fx_a",):
            request.getfixturevalue(name)
"""
_LITERAL_HOLE = {
    "file": "tests/test_literal.py",
    "qualname": "test_literal",
    "kind": "getfixturevalue",
    "ordinal": 1,
    "witness": "literal-domain",
    "quote": "request.getfixturevalue(name)",
}


def test_sites_a_computed_fixture_name_bound_from_a_literal_tuple_is_resolved_by_its_row_and_its_members_are_walked(
    tree,
):
    tree.write({"tests/test_literal.py": _LITERAL_DOMAIN}).commit()
    assert _refused(tree.verdict(), "unproven hole reached by a non-member", "test_literal::getfixturevalue#1"), (
        "the literal domain alone resolves nothing: the row does"
    )
    assert tree.verdict(_evidence(holes=[_LITERAL_HOLE]))["certified"]


def test_sites_the_members_of_a_literal_domain_are_walked(tree):
    files = {
        "tests/test_literal.py": _LITERAL_DOMAIN.replace(
            "def fx_a():\n        return 1", 'def fx_a():\n        pytest.skip("no gpu")'
        )
    }
    tree.write(files).commit()
    rows = [_site_row("tests/test_literal.py", "fx_a", "pytest.skip", 1, "gpu", 'pytest.skip("no gpu")')]
    verdict = tree.verdict(_evidence(sites=rows, holes=[_LITERAL_HOLE]))
    assert _refused(verdict, "missing member", "tests/test_literal.py::test_literal")


_PAIR_ARM = """
    import pytest


    @pytest.mark.parametrize("arm", ["cpu", "gpu"])
    def test_pair(arm):
        if arm == "gpu":
            pytest.skip("needs a gpu")
"""
_ARM_KEY = "tests/test_pair.py::test_pair::pytest.skip#1"


def _arm_verdict(tree, exemption: dict, catalogue: str = "node = []\n") -> dict:
    """The verdict of the param-arm tree with one exemption row."""
    tree.write({"tests/test_pair.py": _PAIR_ARM}).commit()
    rows = [_site_row("tests/test_pair.py", "test_pair", "pytest.skip", 1, "gpu", 'pytest.skip("needs a gpu")')]
    return tree.verdict(_evidence(sites=rows, exemptions=[exemption]), catalogue)


def _arm_exemption(node: str, value: str, quote: str = 'arm == "gpu"') -> dict:
    """A param-arm exemption row for one node."""
    return {
        "id": f"tests/test_pair.py::test_pair[{node}]",
        "site": _ARM_KEY,
        "category": "param-arm",
        "quote": quote,
        "param": "arm",
        "value": value,
    }


def test_sites_refuse_a_param_arm_exemption_for_the_gpu_node_under_the_guard_arm_equals_gpu(tree):
    verdict = _arm_verdict(tree, _arm_exemption("gpu", "gpu"))
    assert _refused(verdict, "unproven exemption", "test_pair[gpu]")
    assert _refused(verdict, "missing member", "test_pair[gpu]")


def test_sites_refuse_a_param_arm_exemption_whose_value_differs_from_the_nodes_callspec(tree):
    verdict = _arm_verdict(tree, _arm_exemption("cpu", "gpu"))
    assert _refused(verdict, "unproven exemption", "test_pair[cpu]")
    assert _refused(verdict, "missing member", "test_pair[cpu]")


def test_sites_accept_the_param_arm_exemption_for_the_cpu_node_under_the_same_guard(tree):
    c = _c_row("tests/test_pair.py::test_pair[gpu]", "gpu", _ARM_KEY)
    verdict = _arm_verdict(tree, _arm_exemption("cpu", "cpu"), c)
    assert _kinds(verdict) == set(), verdict["violations"]
    assert verdict["certified"]
    assert verdict["members"] == ["tests/test_pair.py::test_pair[gpu]"]
    assert verdict["exempt"] == ["tests/test_pair.py::test_pair[cpu]"]


def test_sites_refuse_an_exemption_whose_quote_occurs_in_the_file_but_not_at_its_bound_site(tree):
    tree.write({"tests/test_pair.py": "# the arm decides\n" + textwrap.dedent(_PAIR_ARM)}).commit()
    rows = [_site_row("tests/test_pair.py", "test_pair", "pytest.skip", 1, "gpu", 'pytest.skip("needs a gpu")')]
    exemption = _arm_exemption("cpu", "cpu", quote="the arm decides")
    verdict = tree.verdict(
        _evidence(sites=rows, exemptions=[exemption]), _c_row("tests/test_pair.py::test_pair[gpu]", "gpu", _ARM_KEY)
    )
    assert _refused(verdict, "stale exemption", "test_pair[cpu]")


def test_sites_refuse_two_mark_constructions_that_share_a_reason_but_carry_different_classes(tree):
    tree.write(
        {
            "tests/test_marks.py": """
                import pytest


                @pytest.mark.skip(reason="needs hardware")
                def test_one():
                    pass


                @pytest.mark.skip(reason="needs hardware")
                def test_two():
                    pass
            """
        }
    ).commit()
    rows = [
        _site_row("tests/test_marks.py", "test_one", "pytest.mark.skip", 1, "gpu", 'reason="needs hardware"'),
        _site_row("tests/test_marks.py", "test_two", "pytest.mark.skip", 1, "unconditional", 'reason="needs hardware"'),
    ]
    verdict = tree.verdict(_evidence(sites=rows))
    assert _refused(verdict, "ambiguous mark reason", "needs hardware")


def test_sites_accept_the_clean_tree_whose_one_gpu_gate_is_classified_and_listed(tree):
    tree.write({"tests/test_gpu.py": _GPU_ALIASED}).commit()
    verdict = tree.verdict(
        _evidence(sites=_gpu_rows(), externals=_external("pathlib")),
        _c_row("tests/test_gpu.py::test_gpu", "gpu", _GPU_KEY),
    )
    assert _kinds(verdict) == set()
    assert verdict["certified"]
    assert verdict["members"] == ["tests/test_gpu.py::test_gpu"]
    assert verdict["population"]["ids"] == ["tests/test_gpu.py::test_gpu"]


def test_sites_a_module_level_skip_is_reached_by_every_node_of_its_file(tree):
    tree.write(
        {
            "tests/test_module_gate.py": """
                import sys

                import pytest

                if sys.platform == "plan9":
                    pytest.skip("not here", allow_module_level=True)


                def test_one():
                    pass


                def test_two():
                    pass
            """
        }
    ).commit()
    row = _site_row("tests/test_module_gate.py", "<module>", "pytest.skip", 1, "gpu", 'pytest.skip("not here"')
    verdict = tree.verdict(_evidence(sites=[row]))
    assert {e["id"] for e in _entries(verdict) if e["kind"] == "missing member"} == {
        "tests/test_module_gate.py::test_one",
        "tests/test_module_gate.py::test_two",
    }


def test_sites_a_stubbed_exemption_needs_an_unconditional_patch_of_the_sites_callee(tree):
    files = {
        "tests/test_stub.py": """
            import pytest


            def test_stubbed(monkeypatch):
                monkeypatch.setattr(pytest, "skip", lambda *a, **k: None)
                pytest.skip("needs a gpu")
        """
    }
    tree.write(files).commit()
    row = _site_row("tests/test_stub.py", "test_stubbed", "pytest.skip", 1, "gpu", 'pytest.skip("needs a gpu")')
    exemption = {
        "id": "tests/test_stub.py::test_stubbed",
        "site": "tests/test_stub.py::test_stubbed::pytest.skip#1",
        "category": "stubbed",
        "quote": 'monkeypatch.setattr(pytest, "skip"',
    }
    verdict = tree.verdict(_evidence(sites=[row], exemptions=[exemption]))
    assert _kinds(verdict) == set(), verdict["violations"]
    off = dict(exemption, quote='monkeypatch.setattr(pytest, "other"')
    assert _refused(tree.verdict(_evidence(sites=[row], exemptions=[off])), "stale exemption", "test_stubbed")


# ---- the catalogue ----------------------------------------------------------------------------------------------


def test_catalogue_refuses_a_prefix_id_because_it_is_not_an_exact_collected_id(tree):
    tree.write({"tests/test_pair.py": _PAIR_MARKS}).commit()
    verdict = tree.verdict(
        catalogue=_c_row("tests/test_pair.py::test_pair", "gpu", "tests/test_pair.py::test_pair::pytest.skip#1")
    )
    assert _refused(verdict, "stale C row", "tests/test_pair.py::test_pair")
    assert "exact collected" in next(e["detail"] for e in _entries(verdict) if e["kind"] == "stale C row")


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ('[[node]]\nid = "a::b"\ncapability = "fpga"\nevidence = ""\n', "capability"),
        ('[[node]]\nid = "a::b"\ncapability = "gpu"\nevidence = ""\n', "evidence"),
        ("", "blank"),
        ("   \n", "blank"),
        ("other = 1\n", "unknown top-level"),
        (
            ('[[node]]\nid = "a::b"\ncapability = "gpu"\nevidence = "e"\n') * 2,
            "twice",
        ),
        ('[[node]]\nid = "a::b"\ncapability = "gpu"\nevidence = "e"\nretention_quote = "q"\n', "come together"),
        (
            '[[node]]\nid = "a::b"\ncapability = "gpu"\nevidence = "e"\nretention = "forever"\nretention_quote = "q"\n',
            "provisional",
        ),
        ('[[node]]\nid = "a::b"\ncapability = "gpu"\nevidence = "e"\nextra = 1\n', "unknown field"),
    ],
    ids=[
        "unknown-capability",
        "empty-evidence",
        "blank",
        "whitespace",
        "no-node-key",
        "duplicate",
        "orphan-quote",
        "bad-retention",
        "unknown-field",
    ],
)
def test_catalogue_reader_refuses(text, needle):
    with pytest.raises(cm.CatalogueError, match=needle):
        cm.read_catalogue(text)


def test_catalogue_refuses_a_retention_quote_absent_from_the_nodes_file_and_accepts_one_present(tree):
    tree.write(
        {"tests/test_old.py": "# The two A100 nodes stay while the owner decides.\n\n\ndef test_old():\n    pass\n"}
    ).commit()
    row = (
        '[[node]]\nid = "tests/test_old.py::test_old"\ncapability = "gpu"\nevidence = "e"\n'
        'retention = "provisional"\nretention_quote = "{quote}"\n'
    )
    with pytest.raises(cm.CatalogueError, match="does not occur"):
        cm.read_catalogue(row.format(quote="a sentence the file does not hold"), tree.root)
    rows = cm.read_catalogue(row.format(quote="stay while the owner decides"), tree.root)
    assert [r["retention"] for r in rows] == ["provisional"]


def test_catalogue_accepts_node_equals_empty_list_as_an_explicit_empty_catalogue():
    assert cm.read_catalogue("node = []\n") == []
    assert cm.render_catalogue([]) == "node = []\n"


def test_catalogue_refuses_a_stale_site_row(tree):
    tree.write(_PLAIN).commit()
    row = _site_row("tests/test_gone.py", "test_gone", "pytest.skip", 1, "gpu", 'pytest.skip("no gpu")')
    verdict = tree.verdict(_evidence(sites=[row]))
    assert _refused(verdict, "stale row", "tests/test_gone.py::test_gone::pytest.skip#1")


def test_catalogue_refuses_a_site_row_whose_quote_no_longer_occurs_at_the_site(tree):
    tree.write({"tests/test_gpu.py": _GPU_ALIASED}).commit()
    row = _site_row("tests/test_gpu.py", "test_gpu", "pytest.skip", 1, "gpu", "a line the site never held")
    verdict = tree.verdict(_evidence(sites=[row], externals=_external("pathlib")))
    assert _refused(verdict, "stale row", _GPU_KEY)


def test_catalogue_refuses_a_missing_member_and_a_class_mismatch(tree):
    tree.write({"tests/test_gpu.py": _GPU_ALIASED}).commit()
    evidence = _evidence(sites=_gpu_rows(), externals=_external("pathlib"))
    assert _refused(tree.verdict(evidence), "missing member", "tests/test_gpu.py::test_gpu")
    mismatch = tree.verdict(evidence, _c_row("tests/test_gpu.py::test_gpu", "scheduler", _GPU_KEY))
    assert _refused(mismatch, "class mismatch", "tests/test_gpu.py::test_gpu")


def test_catalogue_refuses_a_c_row_whose_node_no_longer_reaches_its_evidence(tree):
    tree.write({**_PLAIN, "tests/test_gpu.py": _GPU_ALIASED}).commit()
    evidence = _evidence(sites=_gpu_rows(), externals=_external("pathlib"))
    verdict = tree.verdict(evidence, _c_row("tests/test_plain.py::test_plain", "gpu", _GPU_KEY))
    assert _refused(verdict, "C row evidence not reached", "tests/test_plain.py::test_plain")


def test_catalogue_refuses_an_exemption_for_a_member(tree):
    c = _c_row("tests/test_pair.py::test_pair[cpu]", "gpu", _ARM_KEY)
    verdict = _arm_verdict(tree, _arm_exemption("cpu", "cpu"), c)
    assert _refused(verdict, "exemption for a member", "test_pair[cpu]")


def test_catalogue_refuses_a_stale_c_row_for_a_non_collected_id_and_nothing_else(tree):
    tree.write(_PLAIN).commit()
    verdict = tree.verdict(catalogue=_c_row("tests/test_absent.py::test_absent", "gpu", "absent"))
    assert [(e["kind"], e["id"]) for e in verdict["violations"]] == [
        ("stale C row", "tests/test_absent.py::test_absent")
    ]
    assert verdict["unproven_blocking"] == []
    assert not verdict["certified"]


def test_catalogue_a_dirty_tree_certifies_nothing(tree):
    tree.write(_PLAIN).commit()
    assert tree.verdict(identity={"clean": True, "commit": "c"})["certified"]
    dirty = tree.verdict(identity={"clean": False, "commit": "c"})
    assert _refused(dirty, "dirty or foreign tree") and not dirty["certified"]


# ---- the bootstrap: DR-14 steps 1 to 3 on synthetic trees --------------------------------------------------------


def _certify(tree, discovery: dict) -> dict:
    """Step 2 and step 3: draft the tables from the report, commit them, and compute the verdict on the clean commit."""
    evidence, catalogue = cm.draft_tables(discovery)
    tree.write(
        {"tests/cluster_membership_evidence.toml": evidence, "tests/cluster_only_nodes.toml": catalogue}
    ).commit()
    identity = {"clean": tree._git("status", "--porcelain") == "", "commit": tree._git("rev-parse", "HEAD").strip()}
    return tree.verdict(evidence, catalogue, identity=identity)


def test_bootstrap_a_tree_with_no_cluster_gate_certifies_with_c_written_as_an_explicit_empty_list(tree):
    discovery = tree.write(_PLAIN).commit().discovery()
    assert discovery["member_candidates"] == [] and discovery["unresolved"] == []
    assert cm.draft_tables(discovery)[1] == "node = []\n"
    verdict = _certify(tree, discovery)
    assert verdict["certified"], _entries(verdict)
    assert verdict["members"] == []


def test_bootstrap_an_unresolved_env_flag_guard_is_named_by_the_report_and_never_certifies(tree):
    discovery = tree.write({"tests/test_lab.py": _ENV_GATED}).commit().discovery()
    assert discovery["member_candidates"] == []
    assert [u["id"] for u in discovery["unresolved"]] == ["tests/test_lab.py::test_lab::pytest.skip#1"]
    verdict = _certify(tree, discovery)
    assert not verdict["certified"]
    assert _refused(verdict, "unclassified site", "tests/test_lab.py::test_lab::pytest.skip#1")


def test_bootstrap_a_tree_with_one_gpu_gate_yields_one_member_candidate_and_certifies_with_that_row(tree):
    discovery = tree.write({"tests/test_gpu.py": _GPU_ALIASED}).commit().discovery()
    assert discovery["unresolved"] == []
    assert discovery["member_candidates"] == [
        {"id": "tests/test_gpu.py::test_gpu", "capability": "gpu", "evidence": _GPU_KEY}
    ]
    verdict = _certify(tree, discovery)
    assert verdict["certified"], _entries(verdict)
    assert verdict["members"] == ["tests/test_gpu.py::test_gpu"]


# ---- the verdict summary, the artifact and the projection entry point -------------------------------------------


def test_summary_is_written_in_its_one_canonical_form_and_names_no_path_or_time(tree, tmp_path):
    tree.write(_PLAIN).commit()
    verdict = tree.verdict()
    artifact = cm.verdict_artifact(verdict, b"node = []\n", b"")
    summary = cm.verdict_summary(artifact, "a" * 40, "b" * 40)
    target = tmp_path / "out" / "summary.json"
    digest = cm.write_summary(summary, target)
    written = target.read_bytes()
    assert written == (json.dumps(summary, sort_keys=True, indent=1) + "\n").encode("utf-8")
    assert digest == hashlib.sha256(written).hexdigest()
    assert cm.canonical_summary_bytes(json.loads(written)) == written, "rewriting what was read reproduces the bytes"
    assert summary["certified"] is True
    assert summary["population"] == {
        "unit": "nodes",
        "count": 1,
        "digest": cm.ids_digest(["tests/test_plain.py::test_plain"]),
    }
    assert "ids" not in summary["population"]
    assert summary["c_sha256"] == hashlib.sha256(b"node = []\n").hexdigest()
    assert str(tree.root) not in written.decode("utf-8")


def test_summary_of_a_refused_verdict_is_not_certified_and_lists_what_refused(tree):
    tree.write({"tests/test_gpu.py": _GPU_ALIASED}).commit()
    artifact = cm.verdict_artifact(tree.verdict(_evidence(sites=_gpu_rows(), externals=_external("pathlib"))))
    summary = cm.verdict_summary(artifact, "a" * 40, "b" * 40)
    assert summary["certified"] is False
    assert [v["kind"] for v in summary["violations"]] == ["missing member"]


def test_verdict_artifact_writes_sorted_keys_and_sorted_ids(tree, tmp_path):
    tree.write({**_PLAIN, "tests/test_pair.py": _PAIR_MARKS}).commit()
    path = tmp_path / "verdict.json"
    cm.write_verdict(cm.verdict_artifact(tree.verdict()), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["population"]["ids"] == sorted(data["population"]["ids"])
    assert path.read_text(encoding="utf-8") == json.dumps(data, sort_keys=True, indent=1) + "\n"


def test_environment_identity_records_the_commit_the_tree_and_whether_the_worktree_was_clean(tree):
    tree.write(_PLAIN).commit()
    identity = cm.environment_identity(tree.root, ["pytest", "--collect-only"], ["PYTEST_ADDOPTS"])
    assert identity["commit"] == tree._git("rev-parse", "HEAD").strip()
    assert identity["tree"] == tree._git("rev-parse", "HEAD^{tree}").strip()
    assert identity["clean"] is True
    assert identity["argv"] == ["pytest", "--collect-only"] and identity["removed_environment"] == ["PYTEST_ADDOPTS"]
    (tree.root / "untracked.txt").write_text("x", encoding="utf-8")
    assert cm.environment_identity(tree.root, [], [])["clean"] is False


def _projection(*flags: str) -> subprocess.CompletedProcess:
    """Run the module's projection entry point in a child, as the isolated-environment command does."""
    script = Path(__file__).resolve().parent / "_cluster_membership.py"
    return subprocess.run(
        [sys.executable, str(script), "--projection-check", *flags], capture_output=True, text=True, check=False
    )


def test_projection_entry_point_agrees_on_a_nonempty_parametrized_c_and_the_explicit_empty_c():
    done = _projection("--synthetic")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "nonempty.toml: projection equals the reader's 2 exact id(s)" in done.stdout
    assert "empty.toml: projection equals the reader's 0 exact id(s)" in done.stdout


def test_projection_entry_point_exits_nonzero_on_its_zero_row_control():
    done = _projection("--synthetic", "--zero-row-control")
    assert done.returncode != 0
    assert "zero-row control" in done.stdout


def test_projection_entry_point_exits_nonzero_when_the_real_catalogue_is_absent(tmp_path):
    script = Path(__file__).resolve().parent / "_cluster_membership.py"
    done = subprocess.run(
        [sys.executable, str(script), "--projection-check", "--repo-root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0 and "FAILED" in done.stdout


# ---- the remainder: entries the verifier cannot prove, accounted by [[unproven]] rows (DR-11) ---------------------

_GPU_NODE = "tests/test_gpu.py::test_gpu"
_COMPUTED = """
    import os


    def test_computed(request):
        name = os.environ.get("WHICH")
        request.getfixturevalue(name)
"""
_JSON_CALL = """
    import json


    def test_ext():
        json.dumps({})
"""
_NUMPY_CALL = """
    import numpy


    def test_np():
        numpy.zeros(1)
"""
_MARKS = """
    import pytest


    @pytest.mark.skip(reason="needs hardware")
    def test_one():
        pass


    @pytest.mark.skip(reason="needs hardware")
    def test_two():
        pass
"""
_MARK_ROWS = [
    _site_row("tests/test_marks.py", "test_one", "pytest.mark.skip", 1, "gpu", 'reason="needs hardware"'),
    _site_row("tests/test_marks.py", "test_two", "pytest.mark.skip", 1, "unconditional", 'reason="needs hardware"'),
]

# One planted tree per accountable kind: its files, its evidence, its C, the row kind and key its entry takes, and the
# exact non-members that reach it.
_KINDS = {
    "unclassified site": dict(
        files={"tests/test_gpu.py": _GPU_ALIASED},
        externals=("pathlib",),
        c="node = []\n",
        kind="site",
        key=_GPU_KEY,
        nodes=[_GPU_NODE],
    ),
    "unproven hole": dict(
        files={"tests/test_computed.py": _COMPUTED},
        externals=(),
        c="node = []\n",
        kind="hole",
        key="tests/test_computed.py::test_computed::getfixturevalue#1",
        nodes=["tests/test_computed.py::test_computed"],
    ),
    "external module": dict(
        files={"tests/test_ext.py": _JSON_CALL},
        externals=(),
        c="node = []\n",
        kind="external",
        key="json",
        nodes=["tests/test_ext.py::test_ext"],
    ),
    "mark reason": dict(
        files={"tests/test_marks.py": _MARKS},
        externals=(),
        sites=_MARK_ROWS,
        c="node = []\n",
        kind="mark reason",
        key="needs hardware",
        nodes=["tests/test_marks.py::test_one", "tests/test_marks.py::test_two"],
    ),
}


def _unproven_row(kind: str, key: str, nodes: list[str], reason: str = "the verifier could not prove it") -> dict:
    """One ``[[unproven]]`` row."""
    return {"kind": kind, "key": key, "reason": reason, "nodes": nodes}


def _remainder_text(case: dict, unproven=()) -> str:
    """Evidence text for one planted kind, with the given ``[[unproven]]`` rows."""
    tables = {
        "site": list(case.get("sites", [])),
        "external": _external(*case["externals"]),
        "unproven": list(unproven),
    }
    return cm.render_evidence(tables)


def _plant(tree, case: dict, unproven=()) -> dict:
    """The verdict of one planted kind under the given rows."""
    tree.write(case["files"]).commit()
    return tree.verdict(_remainder_text(case, unproven), case["c"])


@pytest.mark.parametrize("name", sorted(_KINDS))
def test_remainder_refuses_an_entry_reached_by_a_non_member_with_no_unproven_row(tree, name):
    verdict = _plant(tree, _KINDS[name])
    assert not verdict["certified"]
    assert _kinds(verdict) & {
        "unclassified site",
        "unproven hole reached by a non-member",
        "external module with no row",
        "ambiguous mark reason",
    }, _entries(verdict)


@pytest.mark.parametrize("name", sorted(_KINDS))
def test_remainder_accepts_an_entry_named_by_a_row_with_exactly_the_non_members_that_reach_it(tree, name):
    case = _KINDS[name]
    verdict = _plant(tree, case, [_unproven_row(case["kind"], case["key"], case["nodes"])])
    assert verdict["certified"], _entries(verdict)
    assert verdict["remainder"] == case["nodes"]
    assert verdict["counts"]["accounted remainder entry"]["count"] == 1
    assert not verdict["counts"]["clear"]["count"] or set(verdict["remainder"]).isdisjoint(verdict["members"])


@pytest.mark.parametrize("name", sorted(_KINDS))
def test_remainder_refuses_a_row_whose_node_set_lacks_a_non_member_that_reaches_the_entry(tree, name):
    case = _KINDS[name]
    verdict = _plant(tree, case, [_unproven_row(case["kind"], case["key"], [])])
    assert _refused(verdict, "[[unproven]] row whose node set differs", case["key"])
    assert not verdict["certified"]


@pytest.mark.parametrize("name", sorted(_KINDS))
def test_remainder_refuses_a_row_whose_node_set_names_a_node_that_does_not_reach_the_entry(tree, name):
    case = _KINDS[name]
    extra = [*case["nodes"], "tests/test_extra.py::test_extra"]
    verdict = _plant(tree, case, [_unproven_row(case["kind"], case["key"], extra)])
    assert _refused(verdict, "[[unproven]] row whose node set differs", case["key"])


@pytest.mark.parametrize("name", sorted(_KINDS))
def test_remainder_refuses_a_row_naming_an_entry_that_no_non_member_reaches(tree, name):
    case = _KINDS[name]
    rows = [
        _unproven_row(case["kind"], case["key"], case["nodes"]),
        _unproven_row(case["kind"], case["key"] + "-gone", case["nodes"]),
    ]
    verdict = _plant(tree, case, rows)
    assert _refused(verdict, "stale [[unproven]] row", case["key"] + "-gone")
    assert not _refused(verdict, "stale [[unproven]] row", case["key"] + "|")


def test_remainder_refuses_a_row_for_an_entry_the_tables_now_resolve(tree):
    case = _KINDS["unclassified site"]
    tree.write(case["files"]).commit()
    resolved = cm.render_evidence(
        {
            "site": _gpu_rows(),
            "external": _external("pathlib"),
            "unproven": [_unproven_row("site", _GPU_KEY, case["nodes"])],
        }
    )
    verdict = tree.verdict(resolved, _c_row(_GPU_NODE, "gpu", _GPU_KEY))
    assert _refused(verdict, "stale [[unproven]] row", _GPU_KEY)
    assert verdict["remainder"] == []


def test_remainder_refuses_a_row_for_a_population_fault(tree):
    tree.write({**_PLAIN, "tests/test_plain.py": "def test_plain():\n    pass\n"}).commit()
    rows = [_unproven_row("duplicate id", "tests/test_plain.py::test_plain", ["tests/test_plain.py::test_plain"])]
    verdict = tree.verdict(cm.render_evidence({"unproven": rows}))
    assert _refused(verdict, "[[unproven]] row for a population fault", "duplicate id")
    assert not verdict["certified"]


def test_remainder_refuses_a_stdlib_witness_for_a_module_outside_the_standard_library(tree):
    tree.write({"tests/test_np.py": _NUMPY_CALL}).commit()
    wrong = cm.render_evidence({"external": [{"module": "numpy", "witness": "stdlib"}]})
    verdict = tree.verdict(wrong)
    assert _refused(verdict, "external module with no row", "numpy"), "a row whose witness fails resolves nothing"
    assert not verdict["certified"]


def test_remainder_accepts_the_same_module_with_a_valid_locked_or_stdlib_witness_resolved_and_not_remainder(tree):
    tree.write({"tests/test_np.py": _NUMPY_CALL, "uv.lock": '[[package]]\nname = "numpy"\nversion = "1"\n'}).commit()
    locked = tree.verdict(cm.render_evidence({"external": [{"module": "numpy", "witness": "locked"}]}))
    assert locked["certified"], _entries(locked)
    assert locked["remainder"] == []
    tree.write({"tests/test_ext.py": _JSON_CALL}).commit()
    stdlib = tree.verdict(cm.render_evidence({"external": [{"module": "json", "witness": "stdlib"}] + _external("os")}))
    assert not _refused(stdlib, "external module with no row", "json")
    assert stdlib["remainder"] == []


def test_remainder_refuses_the_gated_sibling_omitted_from_c_and_named_by_a_row_as_a_missing_member(tree):
    tree.write({"tests/test_pair.py": _PAIR_ARM}).commit()
    rows = [_site_row("tests/test_pair.py", "test_pair", "pytest.skip", 1, "gpu", 'pytest.skip("needs a gpu")')]
    named = [_unproven_row("site", _ARM_KEY, ["tests/test_pair.py::test_pair[gpu]"])]
    evidence = cm.render_evidence({"site": rows, "unproven": named})
    verdict = tree.verdict(evidence)
    assert _refused(verdict, "missing member", "test_pair[gpu]"), "a known cluster member is never remainder"
    assert verdict["remainder"] == []


def test_remainder_the_cpu_sibling_with_its_exemption_and_no_other_edge_is_neither_missing_nor_remainder(tree):
    verdict = _arm_verdict(
        tree, _arm_exemption("cpu", "cpu"), _c_row("tests/test_pair.py::test_pair[gpu]", "gpu", _ARM_KEY)
    )
    assert verdict["certified"], _entries(verdict)
    assert verdict["remainder"] == []


_PAIR_HOLE = """
    import os

    import pytest


    @pytest.mark.parametrize("arm", ["cpu", "gpu"])
    def test_pair(arm, request):
        request.getfixturevalue(os.environ.get("WHICH"))
        if arm == "gpu":
            pytest.skip("needs a gpu")
"""
_PAIR_HOLE_KEY = "tests/test_pair.py::test_pair::getfixturevalue#1"


def test_remainder_the_cpu_sibling_that_also_reaches_an_unproven_hole_is_remainder_only_through_its_exact_row(tree):
    tree.write({"tests/test_pair.py": _PAIR_HOLE}).commit()
    rows = [_site_row("tests/test_pair.py", "test_pair", "pytest.skip", 1, "gpu", 'pytest.skip("needs a gpu")')]
    c = _c_row("tests/test_pair.py::test_pair[gpu]", "gpu", _ARM_KEY)
    cpu = "tests/test_pair.py::test_pair[cpu]"
    base = {"site": rows, "exemption": [_arm_exemption("cpu", "cpu")], "external": []}
    without = tree.verdict(cm.render_evidence(base), c)
    assert _refused(without, "unproven hole reached by a non-member", _PAIR_HOLE_KEY)
    assert not _refused(without, "missing member")
    named = {**base, "unproven": [_unproven_row("hole", _PAIR_HOLE_KEY, [cpu])]}
    verdict = tree.verdict(cm.render_evidence(named), c)
    assert verdict["certified"], _entries(verdict)
    assert verdict["remainder"] == [cpu]
    assert verdict["exempt"] == [cpu]


def test_remainder_the_remainder_is_the_union_of_the_rows_nodes_over_every_kind_at_once(tree):
    files, sites, externals, rows, union = {}, [], [], [], []
    for case in _KINDS.values():
        files.update(case["files"])
        sites += case.get("sites", [])
        externals += case["externals"]
        rows.append(_unproven_row(case["kind"], case["key"], case["nodes"]))
        union += case["nodes"]
    tree.write(files).commit()
    evidence = cm.render_evidence({"site": sites, "external": _external(*sorted(set(externals))), "unproven": rows})
    verdict = tree.verdict(evidence, "node = []\n")
    assert verdict["certified"], _entries(verdict)
    assert verdict["remainder"] == sorted(union)
    assert verdict["counts"]["remainder"]["count"] == len(union)


def test_remainder_a_one_test_population_with_only_an_unwitnessed_env_flag_gate_drafts_empty_c_and_one_row(tree):
    discovery = tree.write({"tests/test_lab.py": _ENV_GATED}).commit().discovery()
    evidence, catalogue = cm.draft_tables(discovery)
    assert catalogue == "node = []\n"
    bare = tree.verdict(evidence, catalogue)
    assert not bare["certified"], "the same draft without its row is refused"
    drafted = cm.with_unproven_rows(evidence, bare)
    assert cm.read_evidence(drafted)["unproven"] == [
        {
            "kind": "site",
            "key": "tests/test_lab.py::test_lab::pytest.skip#1",
            "reason": cm.read_evidence(drafted)["unproven"][0]["reason"],
            "nodes": ["tests/test_lab.py::test_lab"],
        }
    ]
    verdict = tree.verdict(drafted, catalogue)
    assert verdict["certified"], _entries(verdict)
    assert verdict["remainder"] == ["tests/test_lab.py::test_lab"]


# ---- a listed member that needs no cluster --------------------------------------------------------------------------


def _members_whose_cluster_sites_are_all_exempt(
    report: dict, evidence: dict, catalogue: list[dict], root: Path
) -> list[str]:
    """The listed members that reach at least one cluster-class site and whose every reached cluster-class site
    carries an exemption row the verifier accepts for that node.

    The exemptions are read with C left out of the model: with a node in C the verifier answers "member" for its
    exemption rows, which says nothing about whether the node needs the cluster.
    """
    model = cm._Model(report, root, evidence, [])
    exempt = {(r["id"], r["site"]) for r in evidence["exemption"] if model.exemption_state(r)[0] == "ok"}
    found = []
    for row in catalogue:
        node = model.nodes.get(row["id"])
        if node is None:
            continue
        reached = model.reached_sites(node, model.reach(node))[0]
        cluster = {k for k in reached if model.status(k)[0] == "cluster"}
        if cluster and all((row["id"], k) in exempt for k in cluster):
            found.append(row["id"])
    return sorted(found)


def test_no_listed_member_has_every_reached_cluster_site_exempted(tmp_path):
    """Every node of ``tests/cluster_only_nodes.toml``, read from the real tree: none reaches cluster-class sites that
    all carry a valid exemption, because such a node does not need the cluster and a hosted job would run it for
    nothing."""
    report = _collect_in_child(tmp_path / "census.json")
    catalogue = cm.read_catalogue((cm.ROOT / cm.CATALOGUE_PATH).read_text(encoding="utf-8"), cm.ROOT)
    evidence = cm.read_evidence((cm.ROOT / cm.EVIDENCE_PATH).read_text(encoding="utf-8"))
    assert catalogue, "the list is empty, so the predicate would hold over no node"
    assert _members_whose_cluster_sites_are_all_exempt(report, evidence, catalogue, cm.ROOT) == []


_PROBED_LAUNCH = """
    import shutil
    import subprocess


    def query():
        if shutil.which("sacct"):
            return subprocess.run(["sacct"], capture_output=True, text=True)
        return None


    def test_query():
        query()
"""
_PROBED_NODE = "tests/test_probed.py::test_query"
_PROBED_SITE = "tests/test_probed.py::query::subprocess.run#1"


def _probed_inputs(tree, source: str) -> tuple[dict, dict, list[dict]]:
    """The report, the evidence and C of a planted tree whose one node is listed as a scheduler member and exempted."""
    tree.write({"tests/test_probed.py": source}).commit()
    row = _site_row("tests/test_probed.py", "query", "subprocess.run", 1, "scheduler", 'subprocess.run(["sacct"]')
    exemption = {"id": _PROBED_NODE, "site": _PROBED_SITE, "category": "guarded", "quote": 'subprocess.run(["sacct"]'}
    report, _ = tree.collect()
    evidence = cm.read_evidence(_evidence(sites=[row], exemptions=[exemption]))
    catalogue = cm.read_catalogue(_c_row(_PROBED_NODE, "scheduler", _PROBED_SITE))
    return report, evidence, catalogue


def test_a_listed_member_whose_launch_sits_behind_a_present_probe_and_is_exempted_is_flagged(tree):
    report, evidence, catalogue = _probed_inputs(tree, _PROBED_LAUNCH)
    assert _members_whose_cluster_sites_are_all_exempt(report, evidence, catalogue, tree.root) == [_PROBED_NODE]


def test_a_listed_member_whose_launch_has_no_probe_is_not_flagged(tree):
    unprobed = _PROBED_LAUNCH.replace('if shutil.which("sacct"):', "if True:")
    report, evidence, catalogue = _probed_inputs(tree, unprobed)
    assert _members_whose_cluster_sites_are_all_exempt(report, evidence, catalogue, tree.root) == []


# ---- the census reads a lookup that decides an if as that guard --------------------------------------------------


def _recorded_callees(report: dict, qualname: str) -> list[str]:
    """The callees of every site the census recorded in one planted function."""
    return sorted(
        site["callee"]
        for facts in report["functions"].values()
        if facts["qualname"] == qualname
        for site in facts["sites"]
    )


_LOOKUPS = """
    import shutil
    import subprocess


    def guarded():
        if shutil.which("sacct"):
            return subprocess.run(["sacct"], capture_output=True, text=True)
        return None


    def negated():
        if not shutil.which("sacct"):
            return None
        return subprocess.run(["sacct"], capture_output=True, text=True)


    def bare():
        found = shutil.which("sacct")
        return found


    def test_all():
        guarded()
        negated()
        bare()
"""


def test_a_cluster_binary_lookup_that_decides_an_if_is_a_guard_and_not_a_site(tree):
    report, _ = tree.write({"tests/test_lookups.py": _LOOKUPS}).commit().collect()
    assert _recorded_callees(report, "guarded") == ["subprocess.run"]
    assert _recorded_callees(report, "negated") == ["subprocess.run"]


def test_a_cluster_binary_lookup_outside_an_if_test_stays_a_site(tree):
    report, _ = tree.write({"tests/test_lookups.py": _LOOKUPS}).commit().collect()
    assert _recorded_callees(report, "bare") == ["shutil.which"]
