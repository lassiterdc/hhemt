"""The child-report re-render must actually WRITE, not be swallowed.

The two child bundles are copies of the committed multi-sim golden analysis tree (see ``_combined_root``); no solver is
compiled or run, no Snakemake process starts, and no combine runs: the function under test reads only the child
bundles' own files.

Here "child" means a bundle under ``child_crates/{experiment_id}/`` of a combined bundle root, as ``combine_bundle``
lays it out (``_combine.py``: "Copy each input bundle intact under child_crates/{experiment_id}/").

`_combine.py::_rerender_child_report_figures` refreshes each child's already-rendered ("harvested-in-place") figures
with the current renderer code. Its per-(child, renderer) `except Exception: continue` -- and the earlier
`except` around the config load itself ("a raising reader skips the CHILD WHOLESALE", in its own comment) -- leave
the STALE HARVESTED figure in place, so a broken reader (that comment's word for a config load that raises)
ships content from before the refresh with the suite green. This asserts the re-render
HAPPENED by planting a sentinel no renderer can emit and requiring it to be gone
afterwards. A check on what ``_rerender_child_report_figures`` returns or raises cannot tell a re-render that
happened from one that was swallowed, because it returns None either way; the sentinel can, because only
a write erases it.
"""

import shutil
from pathlib import Path

import pytest

from hhemt.bundle import _combine

pytestmark = pytest.mark.contract("combined-child-figures-refresh")

SENTINEL = "STALE-HARVEST-SENTINEL-DO-NOT-EMIT"


def _combined_root(analysis, tmp_path: Path) -> Path:
    """A combined bundle root holding two children: each child is the golden analysis tree with the golden's analysis
    config as its ``cfg_analysis.yaml``, which is all ``_rerender_child_report_figures`` reads from a child."""
    analysis_dir = analysis.analysis_paths.analysis_dir
    config = (analysis_dir.parent / "analysis_config.yaml").read_text(encoding="utf-8")
    root = tmp_path / "combined"
    for eid in ("expA_tritonswmm", "expA_triton"):
        child = root / _combine._CHILD_CRATES_SUBDIR / eid
        shutil.copytree(analysis_dir, child, symlinks=True)
        (child / "cfg_analysis.yaml").write_text(config, encoding="utf-8")
    return root


def _plant(child: Path) -> Path:
    # ``_combine.py::_PURE_DATA_CHILD_RENDERERS`` pairs the errors_and_warnings renderer with this path, the figure the
    # function rewrites in each child.
    target = child / "plots" / "errors_and_warnings" / "validation_report.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(SENTINEL)
    return target


# Property: once ``_rerender_child_report_figures`` has run over a combined bundle, no child's errors_and_warnings
# figure still holds the sentinel planted in it beforehand. Planting is also what makes the figure eligible, because
# the function skips a figure that does not already exist; a child with no ``cfg_analysis.yaml`` is skipped whole, and
# planting does not change that. The function is called directly, so the assertion measures that call alone. It goes
# red when the config load or the renderer raised and the except-continue kept the planted file. Not established: that
# the rewritten figure is correct (any write erases the sentinel), or that the scenario-status appendix figure is
# re-rendered (only the errors_and_warnings figure is planted).
def test_child_rerender_erases_a_planted_sentinel(golden_multisim_analysis, tmp_path):
    root = _combined_root(golden_multisim_analysis, tmp_path)
    crates = root / _combine._CHILD_CRATES_SUBDIR
    planted = [_plant(c) for c in sorted(p for p in crates.iterdir() if p.is_dir())]
    assert planted, "fixture produced no child crates; the assertion would be vacuous"
    _combine._rerender_child_report_figures(root)
    survivors = [p for p in planted if SENTINEL in p.read_text()]
    assert not survivors, (
        f"{len(survivors)} child figure(s) still carry the sentinel: the re-render was "
        f"SWALLOWED by _combine.py's except-continue and the stale harvest shipped."
    )
