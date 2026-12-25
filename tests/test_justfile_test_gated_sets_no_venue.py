"""Property: no body line of the justfile's `test-gated` recipe sets HHEMT_COMPILE_VENUE.

Class: REGRESSION -- a recipe that exports the venue token declares every local workstation session that runs it a
permitted build venue, which is the declaration the compile guard exists to withhold.
What kills it: any body line of `test-gated` that carries the token, as an inline assignment or an `export`.
A pure-text test over the justfile; it runs no solver and no compile.
"""

from __future__ import annotations

import re
from pathlib import Path

_JUSTFILE = Path(__file__).resolve().parent.parent / "justfile"
_RECIPE_HEADER = re.compile(r"^([A-Za-z0-9_-]+)\b[^:=]*:(?!=)")
_TOKEN = "HHEMT_COMPILE_VENUE"
_SETS_TOKEN = re.compile(rf"\b{_TOKEN}\s*=")


def _body(text: str, recipe: str) -> list[str]:
    """Indented non-comment body lines of `recipe`; empty when the recipe is absent."""
    body: list[str] = []
    inside = False
    for line in text.splitlines():
        if line[:1] not in (" ", "\t", ""):
            header = _RECIPE_HEADER.match(line)
            inside = bool(header) and header.group(1) == recipe
            continue
        if inside and line.strip() and not line.lstrip().startswith("#"):
            body.append(line.strip())
    return body


def test_no_body_line_of_test_gated_sets_the_compile_venue():
    body = _body(_JUSTFILE.read_text(encoding="utf-8"), "test-gated")
    assert body, "the test-gated recipe was not found or has no body"
    setting = [line for line in body if _SETS_TOKEN.search(line)]
    assert setting == [], setting


def test_the_body_parser_sees_a_token_line_when_one_is_present():
    mutated = "test-gated *ARGS:\n    HHEMT_COMPILE_VENUE=toolchain pytest\n\nother:\n    echo hi\n"
    body = _body(mutated, "test-gated")
    assert [line for line in body if _SETS_TOKEN.search(line)] == ["HHEMT_COMPILE_VENUE=toolchain pytest"]
