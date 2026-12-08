"""Reviewer probes of chunk 1b.1: each asserts what DR-4 / DR-6 require; a failure is a finding against the build.

Collection only; nothing compiles or starts a solver. Reuses the coder's planted-tree harness.
"""

from __future__ import annotations

from tests.test_cluster_membership import _entries, _evidence, _external, _kinds, _site_row, tree  # noqa: F401

pytest_plugins = ["pytester"]


def _certified(verdict: dict) -> bool:
    return bool(verdict["certified"])


def test_data_absent_witness_must_bind_the_path_the_guard_probes(tree):  # noqa: F811
    """DR-4: a data-absent row's witness is the PROBED path being tracked; a row naming any tracked path must not do."""
    tree.write(
        {
            "tests/test_d.py": """
                from pathlib import Path

                import pytest


                def test_d():
                    if not Path("/data/gpu_cache").exists():
                        pytest.skip("no cache")
            """
        }
    ).commit()
    row = _site_row(
        "tests/test_d.py", "test_d", "pytest.skip", 1, "data-absent", 'pytest.skip("no cache")', path="tests"
    )
    verdict = tree.verdict(_evidence(sites=[row], externals=_external("pathlib")))
    assert not _certified(verdict), "the row's path 'tests' is tracked but is not the path the guard probes"


def test_optional_import_witness_must_bind_the_module_the_site_imports(tree):  # noqa: F811
    """DR-4: the locked distribution must be the module the guard imports, not a module the row merely names."""
    tree.write(
        {
            "uv.lock": '[[package]]\nname = "numpy"\nversion = "1.0"\n',
            "tests/test_o.py": """
                import pytest


                def test_o():
                    pytest.importorskip("fancygpulib")
            """,
        }
    ).commit()
    row = _site_row(
        "tests/test_o.py",
        "test_o",
        "pytest.importorskip",
        1,
        "optional-import",
        'pytest.importorskip("fancygpulib")',
        module="numpy",
    )
    verdict = tree.verdict(_evidence(sites=[row]))
    assert not _certified(verdict), "fancygpulib is not locked; the row's module numpy is unrelated to the site"


_ENV_TEST = """
    import os

    import pytest


    def test_lab():
        if not os.getenv("LAB_DEVICE_READY"):
            pytest.skip("lab environment unavailable")
"""
_ENV_ROW = _site_row(
    "tests/test_lab.py", "test_lab", "pytest.skip", 1, "env-flag", 'pytest.skip("lab environment unavailable")'
)


def test_env_flag_witness_is_removed_by_a_derived_setter_appended_to_github_env(tree):  # noqa: F811
    """DR-4: a derived assignment anywhere removes the witness, including `echo "NAME=$(cmd)" >> $GITHUB_ENV`."""
    workflow = """
        name: ci
        on: push
        jobs:
          tests:
            runs-on: ubuntu-latest
            env:
              LAB_DEVICE_READY: "1"
            steps:
              - run: echo "LAB_DEVICE_READY=$(nvidia-smi -L | wc -l)" >> "$GITHUB_ENV"
              - run: pytest
    """
    tree.write({"tests/test_lab.py": _ENV_TEST, ".github/workflows/ci.yml": workflow}).commit()
    verdict = tree.verdict(_evidence(sites=[_ENV_ROW], externals=_external("os")))
    assert not _certified(verdict)


def test_a_c_row_evidence_naming_site_ten_does_not_prove_it_reaches_site_one(tree):  # noqa: F811
    """DR-6: a C row must reach the cluster-class site its evidence names; '#1' is not '#10'."""
    body = "\n".join(f'    if flag == {i}:\n        pytest.skip("reason {i}")' for i in range(1, 11))
    tree.write({"tests/test_many.py": "import pytest\n\n\ndef test_many(flag=0):\n" + body + "\n"}).commit()
    rows = [
        _site_row(
            "tests/test_many.py",
            "test_many",
            "pytest.skip",
            i,
            "gpu" if i == 1 else "unconditional",
            f'pytest.skip("reason {i}")',
        )
        for i in range(1, 11)
    ]
    catalogue = (
        '[[node]]\nid = "tests/test_many.py::test_many"\ncapability = "gpu"\n'
        'evidence = "tests/test_many.py::test_many::pytest.skip#10"\n'
    )
    verdict = tree.verdict(_evidence(sites=rows), catalogue)
    assert any(e["kind"] == "C row evidence not reached" for e in _entries(verdict)), _kinds(verdict)


def test_data_absent_witness_does_not_accept_an_absolute_probe_that_only_ends_in_a_tracked_name(tree):  # noqa: F811
    """DR-4: the probed path must itself be tracked; /data/gpu/tests is not the tracked directory tests."""
    tree.write(
        {
            "tests/test_d.py": """
                from pathlib import Path

                import pytest


                def test_d():
                    if not Path("/data/gpu/tests").exists():
                        pytest.skip("no cache")
            """
        }
    ).commit()
    row = _site_row(
        "tests/test_d.py", "test_d", "pytest.skip", 1, "data-absent", 'pytest.skip("no cache")', path="tests"
    )
    verdict = tree.verdict(_evidence(sites=[row], externals=_external("pathlib")))
    assert not _certified(verdict)
