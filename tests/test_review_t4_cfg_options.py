"""Reviewer's checks of chunk T4: ``swmm_diagnostic_node_volume`` and ``swmm_stock_ponding``.

Pure text and schema: no compile, no solver run. Every name the chunk creates is read inside the test bodies.
"""

from __future__ import annotations

import itertools
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_coupling_diagnostics_config import _real_defaults, _render, _result, _stand_in

NEW = ("swmm_diagnostic_node_volume", "swmm_stock_ponding")

pytestmark = pytest.mark.contract("coupling-diagnostics-cfg-fields")


def _cfg(**over) -> SimpleNamespace:
    return _stand_in(**{**_real_defaults(), **over})


def test_the_fields_are_real_analysis_fields_that_default_off_and_are_bucketed_and_classed() -> None:
    """Property: both fields are declared bool fields defaulting False, bucketed ``experiment``, and members of the
    sensitivity class ``coupling`` alone.

    Class: NEW CAPABILITY. Plausible wrong implementation: a field missing from the bucket table or the class table,
    so a reprex or a sensitivity sweep silently ignores it. Both-states anchor: the sibling field
    ``swmm_substep`` is asserted the same way, so a matcher that never matches fails on the control too.
    """
    from hhemt.config.analysis import analysis_config
    from hhemt.config.reprex_taxonomy import all_field_bucket
    from hhemt.sensitivity_classes import _PRODUCT_FIELDS

    coupling = set(_PRODUCT_FIELDS["coupling"].split())
    for name in (*NEW, "swmm_substep"):
        info = analysis_config.model_fields[name]
        assert info.annotation is bool and info.default is False, name
        assert all_field_bucket(name) == "experiment", name
        assert f"analysis.{name}" in coupling, name
        assert sum(f"analysis.{name}" in v.split() for v in _PRODUCT_FIELDS.values()) == 1, name


def test_a_coupled_cfg_at_the_new_defaults_equals_the_cfg_of_an_analysis_that_lacks_the_fields() -> None:
    """Property: with both fields False the coupled cfg is byte-identical to the cfg from an analysis without them.

    Class: REGRESSION GUARD. Plausible wrong implementation: writing ``swmm_diag_node_volume=0`` or
    ``swmm_stock_ponding=0`` at the default. Both-states anchor: the next test shows each field True does change it.
    """
    without = _render(True, _stand_in(**{k: v for k, v in _real_defaults().items() if k not in NEW}))
    assert _render(True, _cfg()) == without
    assert "node_volume" not in without and "stock_ponding" not in without


@pytest.mark.parametrize(
    ("over", "lines"),
    [
        ({"swmm_diagnostic_node_volume": True}, ["swmm_diag_node_volume=1"]),
        ({"swmm_stock_ponding": True}, ["swmm_stock_ponding=1"]),
        (
            {"swmm_diagnostic_node_volume": True, "swmm_stock_ponding": True},
            ["swmm_diag_node_volume=1", "swmm_stock_ponding=1"],
        ),
    ],
)
def test_each_field_true_appends_exactly_its_own_line_to_the_coupled_cfg_and_nothing_to_the_triton_only_cfg(
    over, lines
) -> None:
    """Property: True appends exactly the field's solver-spelled line to the coupled cfg and leaves the TRITON-only
    cfg unchanged.

    Class: NEW CAPABILITY. Plausible wrong implementations: a misspelt key (the solver ignores it silently), a line in
    the TRITON-only cfg, or the node-volume field also writing the ponding line. Both-states anchor: the default
    renders.
    """
    base = _render(True, _cfg())
    on = _render(True, _cfg(**over))
    assert on.startswith(base.rstrip("\n"))
    added = [ln for ln in on[len(base.rstrip("\n")) :].split("\n") if ln]
    assert sorted(added) == sorted(lines)
    assert _render(False, _cfg(**over)) == _render(False, _cfg())


def test_the_raw_only_captures_are_selected_by_their_own_fields_and_name_their_sidecars() -> None:
    """Property: over every combination of the five fields, ``expected_coupling_raw_captures`` returns exactly the
    captures whose own field is True, in table order; the node-volume capture names its own file, sidecar and
    decoder; the ponding field asks for no file.

    Class: NEW CAPABILITY. Plausible wrong implementation: one field gating the whole tuple. Both-states anchor:
    the (False, True) and (True, False) combinations.
    """
    from hhemt.process_simulation import COUPLING_RAW_ONLY_CAPTURES, expected_coupling_raw_captures

    by_field = {c.field: c for c in COUPLING_RAW_ONLY_CAPTURES}
    fields = (
        "swmm_diagnostic_node_path3_per_step",
        "swmm_diagnostic_node_volume",
        "swmm_diagnostic_exchange_hold",
        "swmm_diagnostic_conduit_attribution",
        "swmm_diagnostic_node_trace",
    )
    assert set(by_field) == set(fields)
    volume = by_field["swmm_diagnostic_node_volume"]
    assert (volume.raw_file, volume.sidecar, volume.reader) == (
        "swmm_node_volume.bin",
        "swmm_node_volume.nodes",
        "read_swmm_node_volume",
    )
    for combo in itertools.product((False, True), repeat=len(fields)):
        on = dict(zip(fields, combo, strict=True))
        node_trace = on["swmm_diagnostic_node_trace"]
        cfg = _cfg(**{**on, "swmm_diagnostic_node_trace": "/abs/trace.txt" if node_trace else None})
        want = tuple(c for c in COUPLING_RAW_ONLY_CAPTURES if on[c.field])
        assert expected_coupling_raw_captures(cfg) == want
    assert expected_coupling_raw_captures(_cfg(swmm_stock_ponding=True)) == ()


def test_the_ponding_field_alone_enters_the_consolidation_fingerprint() -> None:
    """Property: ``swmm_stock_ponding`` True makes the fingerprint differ from the default; the node-volume field
    leaves it identical to the default.

    Class: NEW CAPABILITY. Plausible wrong implementations: ponding omitted (a tree with stock ponding is reused for
    the forced setting), or node volume included (a never-ingested capture invalidates reuse). Both-states anchor:
    the default fingerprint.
    """
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as post_cls

    def fingerprint(**over) -> dict:
        stub = SimpleNamespace(_analysis=SimpleNamespace(cfg_analysis=_cfg(**over)), _coupling_captures=lambda: ())
        return post_cls._coupling_diagnostics_fingerprint(stub)

    assert fingerprint() == {}
    assert fingerprint(swmm_diagnostic_node_volume=True) == fingerprint()
    assert fingerprint(swmm_stock_ponding=True) != fingerprint()


@pytest.mark.parametrize("field", NEW)
@pytest.mark.parametrize(("listed", "refused"), [(False, True), (True, False)])
def test_preflight_refuses_each_field_only_when_the_coupled_adapter_is_not_listed(field, listed, refused) -> None:
    """Property: True with ``tritonswmm`` unlisted yields an error on that field; True with it listed yields none.

    Class: NEW CAPABILITY. Plausible wrong implementation: the field missing from the settings table, so the
    setting is a silent no-op on a TRITON-only system. Both-states anchor: the listed row.
    """
    from hhemt import validation

    result = _result()
    cfg = SimpleNamespace(**{**_real_defaults(), "adapter_keys": ["tritonswmm"] if listed else [], field: True})
    validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
    assert bool([e for e in result.errors if field in str(e)]) is refused


def test_the_ingest_check_refuses_a_missing_node_volume_file_or_name_list_and_names_the_field(tmp_path: Path) -> None:
    """Property: with ``swmm_diagnostic_node_volume`` on, export refuses a run with no ``swmm_node_volume.bin`` and a
    run with the file but no ``swmm_node_volume.nodes``, the first message naming the node-volume field and not the
    path-3 one; with the field off the same empty tree is accepted, and ponding alone asks for no file.

    Class: NEW CAPABILITY. Plausible wrong implementations: the refusal message hard-coding the path-3 field, or no
    presence check for the new file. Both-states anchor: the field-off tree.
    """
    from hhemt.exceptions import ProcessingError
    from tests.test_coupling_diagnostics_ingest import _proc

    def cfg(**over):
        return SimpleNamespace(
            **{
                "toggle_coupling_diagnostics": False,
                "swmm_diagnostic_links": None,
                "swmm_diagnostic_node_path3_per_step": False,
                "swmm_diagnostic_node_volume": False,
                "swmm_stock_ponding": False,
                "swmm_coupling_interval": 1,
                "swmm_coupling_lag": 0,
                "target_processed_output_type": "zarr",
                **over,
            }
        )

    absent = _proc(tmp_path / "absent", cfg(swmm_diagnostic_node_volume=True))
    with pytest.raises(ProcessingError, match=r"swmm_node_volume\.bin") as exc:
        absent._export_coupling_diagnostics()
    assert "swmm_diagnostic_node_volume" in str(exc.value)
    assert "path3" not in str(exc.value)

    nolist = _proc(tmp_path / "nolist", cfg(swmm_diagnostic_node_volume=True))
    raw_dir = tmp_path / "nolist" / "out_tritonswmm" / "x"
    raw_dir.mkdir(parents=True)
    (raw_dir / "swmm_node_volume.bin").write_bytes(struct.pack("<iiii", 0, 1, 8, 1))
    with pytest.raises(ProcessingError, match=r"swmm_node_volume\.nodes"):
        nolist._export_coupling_diagnostics()

    _proc(tmp_path / "off", cfg())._export_coupling_diagnostics()
    _proc(tmp_path / "ponding", cfg(swmm_stock_ponding=True))._export_coupling_diagnostics()
