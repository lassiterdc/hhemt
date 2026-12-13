"""The combined report's sidebar order, as the render function computes it.

`render_combined_report_via_snakemake` hands the surgery that bakes the sidebar into the rendered page the order
`_combined_category_order` returns. The other combine tests check the child-category helper and a test-side copy of
the expression, and the expression itself was guarded by nothing that runs locally. This module calls the function
itself over a bundle on disk: it reads only ``child_crates/`` and the combined reporting set, so it starts no Snakemake
process and no solver.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hhemt.bundle.combined_snakefile_generator import _combined_category_order, _distinct_child_categories
from hhemt.report_renderers._reporting_sets import get_reporting_set

pytestmark = pytest.mark.contract("combined-sidebar-order")

_FIGURE_HTML = "<html><head></head><body><div>figure</div></body></html>"


def _write_child(bundle_root: Path, eid: str, plot_id: str) -> None:
    """One child_crates/{eid} bundle: an empty analysis config (so the default reporting set
    applies) and one figure with its manifest, which is all the harvest reads."""
    child = bundle_root / "child_crates" / eid
    (child / "plots" / "maps").mkdir(parents=True, exist_ok=True)
    (child / "cfg_analysis.yaml").write_text("{}\n", encoding="utf-8")
    (child / "plots" / "maps" / f"{plot_id}.html").write_text(_FIGURE_HTML, encoding="utf-8")
    (child / "plots" / "maps" / f"{plot_id}.manifest.json").write_text(
        json.dumps({"plot_id": plot_id, "source_paths_relative": [f"data/{eid}.zarr"]}), encoding="utf-8"
    )


def test_combined_sidebar_order_is_fixed_categories_then_child_figure_categories(tmp_path) -> None:
    """Property: the category order the combined render passes to report surgery is the combined
    set's fixed categories, in their declared order, followed by exactly the child figure
    categories the composed pages carry, and nothing else.

    Class: the input class is any combined bundle whose children carry at least one harvested
    figure; this test uses two children of one base experiment.

    Why it is required: the order is what the rendered sidebar is sorted by. A dropped child
    category sorts last alphabetically instead of by its set's order, a reordered list puts the
    experiments' sections above the cross-experiment ones, and an added name writes a category
    no page carries into the page's ordering literal. None of these raises, so without this test
    a wrong order ships with the suite green.

    What kills it: building the order as the fixed categories alone, as the child categories
    before the fixed ones, or with any extra category appended.

    A second correct implementation still passes: one that builds the same sequence another way,
    for example by chaining the two parts or by merging them into a tuple, because only the
    sequence handed to surgery is compared.

    Not established: that the render hands this list to the surgery, and the order surgery then writes into the
    HTML; the surgery's own tests cover how it uses the order it receives. The order is computed once, before the
    per-format loop, so both formats receive the same list.
    """
    bundle_root = tmp_path / "combined"
    _write_child(bundle_root, "expA_tritonswmm", "maps_fig")
    _write_child(bundle_root, "expA_triton", "maps_fig")
    order = _combined_category_order(bundle_root)

    fixed = list(get_reporting_set("combined").category_order)
    child_categories = _distinct_child_categories(bundle_root)
    # State the denominator: with no child categories the tail comparison below could not fail.
    assert child_categories, "the fixture produced no child figure categories"
    assert not set(child_categories) & set(fixed), "child and fixed categories overlap in the fixture"

    assert order[: len(fixed)] == fixed, f"the sidebar order does not open with the fixed categories: {order}"
    assert order[len(fixed) :] == child_categories, (
        f"after the fixed categories the sidebar order is {order[len(fixed) :]}, "
        f"not the child figure categories {child_categories}"
    )
