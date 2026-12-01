"""Three code-identical reruns must expose variation, including missing results."""

import pytest

from scripts.ci.compare_verdicts import main, outcomes

pytestmark = pytest.mark.contract("ci-verdict-comparison")


def reports(tmp_path, states):
    args = []
    for i, state in enumerate(states, 1):
        directory = tmp_path / f"run-{i}"
        directory.mkdir()
        (directory / "junit.xml").write_text(
            '<testsuites><testsuite><testcase classname="tests.test_demo" file="tests/test_demo.py" '
            f'name="test_case[param]">{state}</testcase></testsuite></testsuites>'
        )
        args.extend(["--run", f"run-{i}={directory}"])
    return [*args, "--evidence", "https://example.test/run/42"]


def test_three_runs_print_outcomes_and_a_valid_move_entry(tmp_path, capsys):
    assert main(reports(tmp_path, ["", "<failure/>", ""])) == 1
    text = capsys.readouterr().out
    assert "tests/test_demo.py::test_case[param]" in text
    assert "run-1=passed, run-2=failure, run-3=passed" in text
    import tomllib

    entry = tomllib.loads(text[text.index("[[node]]") :])["node"][0]
    assert entry == {
        "id": "tests/test_demo.py::test_case[param]",
        "group": "nonrequired",
        "reason": "varies",
        "evidence": "https://example.test/run/42",
    }


def test_equal_runs_pass(tmp_path, capsys):
    assert main(reports(tmp_path, ["", "", ""])) == 0
    assert "no varying nodes" in capsys.readouterr().out


def test_missing_whole_repetition_is_not_green(tmp_path):
    reports(tmp_path, ["", ""])
    with pytest.raises(SystemExit) as error:
        main(["--artifacts", str(tmp_path), "--expected-runs", "3", "--evidence", "url"])
    assert error.value.code == 2


def test_nested_class_parameter_and_group_identity(tmp_path):
    (tmp_path / "junit.xml").write_text(
        '<testsuite><testcase classname="tests.test_demo.TestOuter.TestInner" name="test_case[x@y]@group"/></testsuite>'
    )
    assert outcomes(tmp_path) == {"tests/test_demo.py::TestOuter::TestInner::test_case[x@y]": "passed"}
