"""Reviewer measurements for change 1118-0359 (the union-red fixes).
LOCAL-WORKSTATION-SAFE: nothing clones, compiles or runs a solver.

The hook-env exception. `tests/test_hook_env_review.py::_DELIBERATE_TAIL_CHANGES` turns one red test green by an
exception, so the claim "no assertion was loosened" is measured here by perturbation: the exception must be NEEDED
(without it exactly the one entry differs), and it must NOT launder a revert of that entry, another tail edit of
that entry, an edit of another entry's tail, or an edit of another field of that entry.
"""

from __future__ import annotations

import pytest

from tests import test_hook_env_review as hook

_ENTRY = "scripts/hook_env.sh python scripts/check_layout_version.py check-a --range\n"
_ID = "check-layout-version-a-range"


def _grade(text: str, tmp_path, monkeypatch, exceptions=None):
    """Run the graded test against `text` as the pre-commit config; return its failure message,
    or None when it passes."""
    cfg = tmp_path / "pre-commit.yaml"
    cfg.write_text(text, encoding="utf-8")
    monkeypatch.setattr(hook, "_CONFIG", cfg)
    if exceptions is not None:
        monkeypatch.setattr(hook, "_DELIBERATE_TAIL_CHANGES", exceptions)
    try:
        hook.test_the_rewrite_changed_each_entry_only_by_its_prefix_and_nothing_else_about_any_hook()
    except AssertionError as exc:
        return str(exc)
    return None


def _live() -> str:
    return hook._CONFIG.read_text(encoding="utf-8")


def _once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def test_control_the_live_config_passes_and_the_matcher_finds_the_entry_once(tmp_path, monkeypatch):
    """Property: the perturbations below edit a real, unique line, and the unedited config is green."""
    text = _live()
    assert text.count(_ENTRY) == 1
    assert _grade(text, tmp_path, monkeypatch) is None


def test_the_exception_is_needed_for_exactly_one_entry(tmp_path, monkeypatch):
    """Property: with no exception, the one differing entry is the range entry and nothing else."""
    message = _grade(_live(), tmp_path, monkeypatch, exceptions={})
    assert message is not None and _ID in message, message
    others = [h for h in hook._local_hooks(_live()) if h["id"] != _ID and f"'{h['id']}'" in message]
    assert others == [], [h["id"] for h in others]


@pytest.mark.parametrize(
    ("label", "edit"),
    [
        ("revert the entry to the literal HEAD~1", lambda t: _once(t, _ENTRY, _ENTRY.rstrip("\n") + " HEAD~1\n")),
        ("another tail edit of that entry", lambda t: _once(t, _ENTRY, _ENTRY.rstrip("\n") + " HEAD~2\n")),
        (
            "a tail edit of ANOTHER entry",
            lambda t: _once(
                t,
                "scripts/hook_env.sh python scripts/check_layout_version.py check-b --range\n",
                "scripts/hook_env.sh python scripts/check_layout_version.py check-b --range --extra\n",
            ),
        ),
    ],
)
def test_the_exception_does_not_launder_any_other_tail_change(label, edit, tmp_path, monkeypatch):
    """Property: each edit is still reported, so the test still fails on it."""
    diffs = _grade(edit(_live()), tmp_path, monkeypatch)
    assert diffs, label


def test_the_exception_does_not_launder_a_change_of_another_field_of_that_entry(tmp_path, monkeypatch):
    """Property: `stages` of the range entry is still compared, so changing it still fails."""
    text = _live()
    head, sep, tail = text.partition(_ENTRY)
    assert sep
    changed = head + sep + _once(tail[:400], "stages: [pre-push]", "stages: [pre-commit]") + tail[400:]
    assert _grade(changed, tmp_path, monkeypatch), "changing stages of the range entry did not fail the test"
