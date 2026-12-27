"""Independent review tests for the synthetic tier's live solver pin, `TRITON_PIN`.

Nothing here compiles or runs a solver. Every test reads tracked text (an AST read, a regex over a file, or one
`git grep`), so each is far under the 0.15 s budget.

Problem under test. Moving `TRITON_PIN` touches places that agree only by hand: the registry constant for the commit,
the commit that SPEC.md section 7.1 cites, the membership of the live pin and of the outgoing pins in the three
`scenario.py` sets, and the files that may still name an outgoing pin in full.
"""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

from tests.fixtures._triton_source_cache import TRITON_PIN

pytestmark = pytest.mark.contract("solver-pin-registration")

_ROOT = Path(__file__).resolve().parent.parent
_FABA = "faba223212408f04b7a3dbf6580adedf4a4e6b13"
_DEEFA = "deefa6e6fcb26184a60eb8242dc82dcc3cab9618"
# Written in two pieces so this file does not carry the full old sha itself: the census below finds every tracked file
# that does, and this one is not allowed to be among them.
_BB13 = "bb13ea28" + "603d50879f8d85cd041c17f440fbdb2b"

#: The only tracked tests/src/docs files that may carry the full sha of `bb13ea28`: the registry and the sets
#: (recorded runs name it) and the re-pin review's `_BB13EA28` member of `_CARRYING`.
_OLD_PIN_ALLOWED = frozenset({"src/hhemt/model_defects.py", "src/hhemt/scenario.py", "tests/test_review_repin_s2.py"})

#: The only tracked tests/src/docs files that may carry the full sha of `faba2232`: the registry and the sets, the
#: re-pin and registration reviews, the set-membership guard, the cross-solver renderer's recorded-solver fixture and
#: this file's own literal.
_FABA_ALLOWED = frozenset(
    {
        "src/hhemt/model_defects.py",
        "src/hhemt/scenario.py",
        "tests/test_review_repin_s2.py",
        "tests/test_triton_pin_faba2232.py",
        "tests/test_scenario_boundary_guards.py",
        "tests/test_cross_solver_renderer.py",
        "tests/test_synth_triton_pin_review.py",
        "tests/test_pin_registration_review.py",
    }
)

#: The only tracked tests/src/docs files that may carry the full sha of `deefa6e6`: the registry and the sets, the
#: commits confirmed for rain on grid, the re-pin and registration reviews and this file's own literal.
_DEEFA_ALLOWED = frozenset(
    {
        "src/hhemt/model_defects.py",
        "src/hhemt/scenario.py",
        "src/hhemt/adapters/_triton_family.py",
        "tests/test_review_repin_s2.py",
        "tests/test_pin_registration_review.py",
        "tests/test_synth_triton_pin_review.py",
    }
)


def _module_string(source: str, name: str) -> str | None:
    """The string literal bound to module-level `name` in `source`, or None. Reads by AST, imports nothing."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return node.value.value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return node.value.value
    return None


def test_the_live_pin_is_the_commit_the_registry_constant_names():
    """Property: `TRITON_PIN` is a full sha, and `model_defects` names the same commit for the live pin.

    Class: the pin move itself. Why: a short, mistyped or old literal still imports. What kills it: moving
    `TRITON_PIN` without the registry constant, or a 39-character edit.
    """
    from hhemt.model_defects import SHA_TRITON_CUSTOM_OPTION_KEYS_PIN

    assert TRITON_PIN == SHA_TRITON_CUSTOM_OPTION_KEYS_PIN
    assert re.fullmatch(r"[0-9a-f]{40}", TRITON_PIN)
    # Control: the extractor reports a planted old literal as the old literal, so a comparison against it can fail.
    assert _module_string(f'TRITON_PIN = "{_DEEFA}"\n', "TRITON_PIN") == _DEEFA != TRITON_PIN


def test_the_golden_spec_cites_the_live_pin_commit():
    """Property: SPEC.md section 7.1 names the TRITON checkout commit the live pin is.

    Class: a coupled literal nothing else guards. Why: the section states the byte layout "of that checkout"; a pin
    move that leaves the old commit there makes the document cite a solver it no longer describes, and no test
    reads the prose. What kills it: moving `TRITON_PIN` and not this sentence. Control: the pattern matches a
    planted sentence naming the old commit and returns that commit, and the real section yields exactly one match.
    """
    pattern = re.compile(r"in the TRITON checkout at commit `([0-9a-f]{40})`")
    text = (_ROOT / "tests" / "goldens" / "SPEC.md").read_text(encoding="utf-8")
    section = text.split("### 7.1 TRITON raw outputs", 1)[1].split("\n### ", 1)[0]
    cited = pattern.findall(section)
    assert cited == [TRITON_PIN], cited
    assert pattern.findall(f"in the TRITON checkout at commit `{_BB13}` of x") == [_BB13]


def test_the_outgoing_pin_stays_registered_where_recorded_runs_name_it():
    """Property: the live pin AND the outgoing pins are members of all three `scenario.py` sets.

    Class: recorded runs. Why: a run made at an outgoing pin is judged against these sets after the move, so dropping
    its sha silently refuses or withholds it. What kills it: replacing a member instead of adding one.
    Control: a sha in no set is in none of the three.
    """
    from hhemt import scenario

    sets = (
        scenario.SWMM_QUALITY_SNAPSHOT_SHAS,
        scenario.SWMM_NODE_RIM_FROM_DEM_CONTAINER_SHAS,
        scenario.SWMM_COUPLING_NODES_CONTAINER_SHAS,
    )
    for s in sets:
        assert {TRITON_PIN, _DEEFA, _FABA, _BB13} <= s
    assert not any(("0123456789abcdef" * 3)[:40] in s for s in sets)


def test_no_tracked_file_outside_the_registry_still_names_the_old_pin_in_full():
    """Property: the full 40-character sha of each outgoing pin is carried only by the files allowed to name it.

    Class: a stale restatement of any shape. Why: the census is `git grep -lF {sha} -- tests src docs`; a literal a
    pin move missed is a file in this census that is not allowed. What kills it: a stale pin literal anywhere in
    tests/src/docs. Control: the same `git grep` over the live pin finds the fixture, so a zero for an old sha is not
    a broken matcher.
    """

    def census(sha: str) -> set[str]:
        r = subprocess.run(
            ["git", "-C", str(_ROOT), "grep", "-lF", sha, "--", "tests", "src", "docs"], capture_output=True, text=True
        )
        if r.returncode not in (0, 1):
            pytest.skip(f"git grep unavailable here (rc {r.returncode})")
        return {ln for ln in r.stdout.splitlines() if ln}

    assert "tests/fixtures/_triton_source_cache.py" in census(TRITON_PIN)
    for sha, allowed in ((_BB13, _OLD_PIN_ALLOWED), (_FABA, _FABA_ALLOWED), (_DEEFA, _DEEFA_ALLOWED)):
        extra = census(sha) - allowed
        assert extra == set(), (sha[:8], extra)
