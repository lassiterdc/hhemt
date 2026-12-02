"""A constraints experiment reports every unsatisfied pin, never extra packages as drift."""

import pytest

from scripts.ci.check_constraints_fidelity import main, mismatches

pytestmark = pytest.mark.contract("ci-constraints-fidelity")


def test_equal_and_superset_freezes_satisfy_pins():
    pins = "Some_Package==1.2\nother==3\n"
    assert mismatches(pins, pins) == []
    assert mismatches(pins, "some-package==1.2\nother==3\nextra==9\n") == []


def test_every_differing_or_missing_package_is_named():
    assert mismatches("alpha==1\nbeta==2\n", "alpha==9\n") == [
        "alpha: expected 1, installed 9",
        "beta: expected 2, installed missing",
    ]


def test_cli_reports_drift_and_returns_failure(tmp_path, capsys):
    constraints, freeze = tmp_path / "constraints.txt", tmp_path / "freeze.txt"
    constraints.write_text("alpha==1\n")
    freeze.write_text("alpha==2\n")
    assert main([str(constraints), str(freeze)]) == 1
    assert "alpha" in capsys.readouterr().out
    freeze.write_text("alpha==1\n")
    assert main([str(constraints), str(freeze)]) == 0
