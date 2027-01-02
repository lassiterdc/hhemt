"""`.vale/README.md` must account for every style that lints the pages.

The repository maintains the `Hhemt*` styles under `.vale/styles`. The style `HhText` is shared with other packages,
has its one home in a public repository, and is downloaded for each run.

Input class: every directory whose name starts with `Hhemt` under `.vale/styles`, and `HhText`, against the README.
Why required: a style the README does not name is a style a reader cannot tell where to change, and a README that
omits the home of the shared rules sends a reader to edit them here.
Kill: a README that omits one style fails `test_readme_names_every_style`.
Second correct implementation (B5): a README that names the styles in a bulleted list, a prose sentence, or a
differently worded source statement still passes, because the check is on the style name and two phrases.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
_STYLES = _REPO / ".vale" / "styles"
_README = _REPO / ".vale" / "README.md"


def hhemt_style_names(styles: Path) -> list[str]:
    """The names of the `Hhemt*` style directories under `styles`."""
    return sorted(d.name for d in styles.iterdir() if d.is_dir() and d.name.startswith("Hhemt"))


def missing_style_mentions(readme_text: str, names: list[str]) -> list[str]:
    """The style names that `readme_text` does not name as a whole word."""
    return [n for n in names if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(n)}(?![A-Za-z0-9_])", readme_text)]


def states_shared_source(readme_text: str) -> bool:
    """True when the README names the home of the shared rules and says no copy of them is kept here."""
    lowered = readme_text.lower()
    return "github.com/lassiterdc/hh-text-style" in lowered and "keeps no copy" in lowered


def test_population_is_nonempty() -> None:
    """Control: the enumeration reaches the own styles, so an empty pass is not vacuous."""
    assert len(hhemt_style_names(_STYLES)) >= 3


def test_readme_names_every_style() -> None:
    names = [*hhemt_style_names(_STYLES), "HhText"]
    assert missing_style_mentions(_README.read_text(encoding="utf-8"), names) == []


def test_readme_states_where_the_shared_rules_come_from() -> None:
    assert states_shared_source(_README.read_text(encoding="utf-8"))


def test_detector_is_red_on_a_readme_omitting_a_style(tmp_path: Path) -> None:
    """NEW CAPABILITY: the plausible wrong README omits one style; the detector must name it."""
    styles = tmp_path / "styles"
    for n in ("HhemtDocs", "HhemtQuality", "HhemtMarkers", "HhemtContributing", "Other"):
        (styles / n).mkdir(parents=True)
    names = hhemt_style_names(styles)
    assert "Other" not in names
    full = " ".join(names)
    assert missing_style_mentions(full, names) == []
    for omitted in names:
        partial = " ".join(n for n in names if n != omitted)
        assert missing_style_mentions(partial, names) == [omitted]


@pytest.mark.parametrize(
    "text", ["From https://github.com/lassiterdc/hh-text-style.", "This repository keeps no copy."]
)
def test_shared_source_detector_needs_both_phrases(text: str) -> None:
    assert not states_shared_source(text)
