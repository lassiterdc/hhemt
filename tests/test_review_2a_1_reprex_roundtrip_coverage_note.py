"""Review check for chunk 2a.1: the coverage note on the reprex round-trip page matches what the scan does.

Text-only; no solver is compiled or run.
"""

from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "docs" / "how-to" / "reprex-roundtrip.md"
GATE = Path(__file__).resolve().parents[1] / "src" / "hhemt" / "bundle" / "_reprex_gate.py"


def _first_bullet() -> str:
    text = PAGE.read_text()
    note = text.split('??? note "Coverage limits of the producer-information check"', 1)[1]
    first = [ln for ln in note.splitlines() if ln.startswith("    - ")][0]
    return " ".join(first.split())


def test_stale_claims_are_gone():
    """Property: the page no longer says text only or that a producer value in a binary file survives.

    What kills it: restoring the old sentence. A second correct wording still passes.
    """
    text = PAGE.read_text()
    assert "reads text members only" not in text
    assert "A producer value inside a binary file survives" not in text


def test_bullet_states_every_coverage_class_and_the_whole_member_fallback():
    """Property: the bullet names each class the scan decides (DR-6, DR-8).

    What kills it: dropping the whole-member fallback, a left-whole format, or the refusal consequence.
    """
    bullet = _first_bullet()
    for required in (
        "decompressor",
        "numeric datasets",
        "unreadable structure",
        "read whole",
        "NetCDF3",
        ".npy",
        "GeoTIFF",
        "solver output",
        "refuse the emit",
    ):
        assert required in bullet, required


def test_every_format_the_page_leaves_whole_is_read_whole_by_the_code():
    """Property: the page's whole-read list agrees with the scan's own docstring (check against code)."""
    doc = " ".join(GATE.read_text().split())
    for name in ("NetCDF3 classic", ".npy", "GeoTIFF", "solver output"):
        assert name in doc
    assert "_NUMERIC_PAYLOAD_KINDS" in doc
