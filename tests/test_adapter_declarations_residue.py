"""G28: adapter declarations remove the four remaining core files' model-name sites.

The final all-core boundary assertion belongs to AC-1.3. This chunk still walks that
same population, but asserts its own four files, using the run's existing census
unchanged. The planted controls prove that each original residue class remains visible.
"""

from pathlib import Path

import pytest

from tests.test_consolidate_family_registry import SRC, _sites


@pytest.mark.parametrize("name", ("analysis.py", "analysis_validation.py", "cli.py", "workflow.py"))
def test_remaining_core_declaration_sites_are_zero(name):
    census = {
        path.relative_to(SRC).as_posix(): _sites(path)
        for path in SRC.rglob("*.py")
        if path.relative_to(SRC).parts[0] not in {"adapters", "version_migration"}
    }
    assert name in census
    assert sum(census[name].values()) == 0, f"{name} still holds a boundary site: {census[name]}"


@pytest.mark.parametrize(
    "source,kind",
    [
        ('model == "triton"', "cmp"),
        ('{"triton": 1, "swmm": 2}', "dict"),
        ('["tritonswmm", "swmm"]', "coll"),
        ('Literal["triton", "tritonswmm", "swmm"]', "lit"),
    ],
)
def test_boundary_census_must_find_a_planted_site(tmp_path: Path, source, kind):
    planted = tmp_path / "planted.py"
    planted.write_text(source + "\n")
    counts = _sites(planted)
    assert counts[kind] == 1
    assert sum(counts.values()) == 1
