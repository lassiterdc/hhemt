"""AC-A1-1: the Davis pipe measurement record fixes one solve route that DR-1 derives from its own stored facts.

The record (tests/fixtures/hecras/pipe_measurement_record.json) is the branch point of the chunks after A1. These tests
re-derive the route from the stored facts with DR-1's rule (table T-ROUTE), re-derive the facts that the committed plan
HDF can prove (usability outside ``non_finite_excluded``), and pin the fixture, forms and driver files the record names.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt import validation
from hhemt.adapters import _hecras_project as hp
from hhemt.adapters import registry
from hhemt.validation import ValidationResult

_FIXTURES = Path(__file__).parent / "fixtures" / "hecras"
_RECORD = _FIXTURES / "pipe_measurement_record.json"
_FORMS = _FIXTURES / "pipe_example_forms.json"
_DRIVER = _FIXTURES / "pipe_measure_driver.py"

ROUTES = ("native", "wine", "none")
REFERENCES = ("wine", "shipped", "none")
_BASE = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Pipe Networks/Davis/"


def derive_reference(wine_usable: bool, shipped_usable: bool) -> str:
    """DR-1: the reference is the Wine result when usable, else the shipped result when usable, else none."""
    if wine_usable:
        return "wine"
    if shipped_usable:
        return "shipped"
    return "none"


def derive_route(facts: dict) -> str:
    """DR-1: native when native is usable and equals the reference; else wine when Wine is usable; else none."""
    reference = derive_reference(facts["wine_usable"], facts["shipped_usable"])
    if facts["native_usable"] and reference != "none" and facts["native_equals_reference"]:
        return "native"
    if facts["wine_usable"]:
        return "wine"
    return "none"


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(_RECORD.read_text())


@pytest.fixture(scope="module")
def forms() -> dict:
    return json.loads(_FORMS.read_text())


def _fixture_path(record: dict) -> Path:
    return Path(__file__).parents[1] / record["plan_hdf_fixture"]["path"]


def _validate_route_keys(record: dict) -> None:
    assert record.get("route") in ROUTES, f"route {record.get('route')!r}"
    assert record.get("reference") in REFERENCES, f"reference {record.get('reference')!r}"


def _validate_route_matches_facts(record: dict) -> None:
    facts = record["facts"]
    assert record["route"] == derive_route(facts)
    assert record["reference"] == derive_reference(facts["wine_usable"], facts["shipped_usable"])


def _validate_fixture_presence(record: dict) -> None:
    present = _fixture_path(record).exists() and record["plan_hdf_fixture"]["status"] == "kept"
    assert present == (record["route"] in ("native", "wine")), "plan HDF fixture present iff route native or wine"


def _validate_probe(record: dict, forms: dict) -> None:
    probe = forms["hdf_writer_probe"]
    for key in ("fact_a_groups_kept", "fact_b_rederived_fields", "fact_c_layout", "fact_d_equality"):
        assert probe.get(key), key
    equal = probe["fact_d_equality"]["equal_within_tolerance"]
    assert isinstance(equal, bool)
    probe_ok = probe["fact_a_groups_kept"].startswith("yes") and equal
    assert probe_ok or record["route"] == "none", "a failed probe forces route none"


def test_route_rule_covers_every_row_of_t_route():
    """T-ROUTE: every combination of the four facts yields exactly the route the table names."""
    rows = [
        # native, wine, shipped, equal, expected route
        (True, True, True, True, "native"),
        (True, True, False, True, "native"),
        (True, True, True, False, "wine"),
        (True, True, False, False, "wine"),
        (True, False, True, True, "native"),
        (True, False, True, False, "none"),
        (True, False, False, False, "none"),
        (True, False, False, True, "none"),
        (False, True, True, False, "wine"),
        (False, True, False, False, "wine"),
        (False, False, True, False, "none"),
        (False, False, False, False, "none"),
    ]
    for native, wine, shipped, equal, expected in rows:
        facts = {
            "native_usable": native,
            "wine_usable": wine,
            "shipped_usable": shipped,
            "native_equals_reference": equal,
        }
        assert derive_route(facts) == expected, facts


def test_record_names_archive_tolerance_arrays_facts_and_one_route(record):
    assert record["archive"]["sha256"] == "5f6da1e2b718cb86cca35a18bc7ddd9f77be775ad6f706d4456fdf9db22411d0"
    tol = record["tolerance"]
    assert tol["depth_atol_ft"] > 0 and tol["flow_atol_cfs"] > 0 and tol["rtol"] > 0
    assert tol["written_before_any_solve"] is True
    assert set(record["compared_arrays"]) >= {"node_max_depth", "conduit_max_flow"}
    assert set(record["facts"]) == {"native_usable", "wine_usable", "shipped_usable", "native_equals_reference"}
    assert all(isinstance(v, bool) for v in record["facts"].values())
    _validate_route_keys(record)
    _validate_route_matches_facts(record)


def test_davis_route_is_native_with_wine_reference(record):
    assert record["route"] == "native"
    assert record["reference"] == "wine"
    assert record["facts"] == {
        "native_usable": True,
        "wine_usable": True,
        "shipped_usable": False,
        "native_equals_reference": True,
    }


def test_route_and_reference_keys_reject_anything_but_the_enumerations(record):
    for key, bad in (("route", "Native"), ("route", None), ("route", ""), ("reference", "hec"), ("reference", None)):
        broken = copy.deepcopy(record)
        broken[key] = bad
        with pytest.raises(AssertionError):
            _validate_route_keys(broken)
    for key in ("route", "reference"):
        broken = copy.deepcopy(record)
        del broken[key]
        with pytest.raises(AssertionError):
            _validate_route_keys(broken)


def test_a_route_that_disagrees_with_the_facts_fails(record):
    for route in ("wine", "none"):
        broken = copy.deepcopy(record)
        broken["route"] = route
        with pytest.raises(AssertionError):
            _validate_route_matches_facts(broken)
    broken = copy.deepcopy(record)
    broken["facts"]["native_equals_reference"] = False
    with pytest.raises(AssertionError):
        _validate_route_matches_facts(broken)


def test_plan_hdf_fixture_presence_follows_the_route(record):
    _validate_fixture_presence(record)
    none_with_fixture = copy.deepcopy(record)
    none_with_fixture["route"] = "none"
    with pytest.raises(AssertionError):
        _validate_fixture_presence(none_with_fixture)
    native_without_fixture = copy.deepcopy(record)
    native_without_fixture["plan_hdf_fixture"]["path"] = "tests/fixtures/hecras/absent.hdf"
    with pytest.raises(AssertionError):
        _validate_fixture_presence(native_without_fixture)


def test_plan_hdf_fixture_is_the_committed_file(record):
    fixture = record["plan_hdf_fixture"]
    assert hashlib.sha256(_fixture_path(record).read_bytes()).hexdigest() == fixture["sha256"]


def test_the_measurement_files_are_the_ones_the_record_pins(record):
    """The record's pins name the forms and the driver bytes at the final commit."""
    assert hashlib.sha256(_FORMS.read_bytes()).hexdigest() == record["archive"]["forms_sha256"]
    assert hashlib.sha256(_DRIVER.read_bytes()).hexdigest() == record["tolerance"]["driver_sha256_at_final_commit"]


def test_forms_carry_the_probe_facts_and_pipe_group_layout(record, forms):
    probe = forms["hdf_writer_probe"]
    for key in ("fact_a_groups_kept", "fact_b_rederived_fields", "fact_c_layout", "fact_d_equality"):
        assert probe[key], key
    paths = {entry["path"] for entry in probe["fact_c_layout"]}
    assert {"Geometry/Pipe Nodes/Attributes", "Geometry/Pipe Conduits/Attributes"} <= paths
    for entry in probe["fact_c_layout"]:
        assert entry["dtype"] and entry["shape"], entry["path"]
    _validate_probe(record, forms)


def test_a_failed_probe_with_a_route_other_than_none_fails(record, forms):
    lost = copy.deepcopy(forms)
    lost["hdf_writer_probe"]["fact_a_groups_kept"] = "no: the groups were lost"
    with pytest.raises(AssertionError):
        _validate_probe(record, lost)
    differing = copy.deepcopy(forms)
    differing["hdf_writer_probe"]["fact_d_equality"]["equal_within_tolerance"] = False
    with pytest.raises(AssertionError):
        _validate_probe(record, differing)
    as_none = copy.deepcopy(record)
    as_none["route"] = "none"
    _validate_probe(as_none, lost)


def _read_fixture_arrays(record: dict):
    h5py = pytest.importorskip("h5py")
    np = pytest.importorskip("numpy")
    with h5py.File(_fixture_path(record)) as hdf:
        node_names = [n.decode().strip() for n in hdf["Geometry/Pipe Nodes/Attributes"]["Name"]]
        conduit_names = [n.decode().strip() for n in hdf["Geometry/Pipe Conduits/Attributes"]["Name"]]
        depth = hdf[_BASE + "Nodes/Depth"][:]
        flow = np.maximum(hdf[_BASE + "Pipes/Pipe Flow US"][:], hdf[_BASE + "Pipes/Pipe Flow DS"][:])
    return np, node_names, conduit_names, depth, flow


def test_non_finite_excluded_names_the_elements_the_fixture_cannot_compute(record):
    np, node_names, conduit_names, depth, flow = _read_fixture_arrays(record)
    excluded = record["non_finite_excluded"]
    assert excluded["nodes"] and excluded["conduits"]
    never_finite_nodes = [n for n, ok in zip(node_names, np.isfinite(depth).any(axis=0), strict=True) if not ok]
    never_finite_conduits = [c for c, ok in zip(conduit_names, np.isfinite(flow).any(axis=0), strict=True) if not ok]
    assert sorted(excluded["nodes"]) == sorted(never_finite_nodes)
    assert sorted(excluded["conduits"]) == sorted(never_finite_conduits)


def test_native_usability_fact_equals_dr1_over_the_committed_native_arrays(record):
    """DR-1 usable: both arrays finite, for every element outside non_finite_excluded."""
    np, node_names, conduit_names, depth, flow = _read_fixture_arrays(record)
    excluded = record["non_finite_excluded"]
    counts = record["compared_arrays"]["element_counts"]
    assert (len(node_names), len(conduit_names)) == (counts["nodes"], counts["conduits"])
    keep_nodes = np.array([n not in excluded["nodes"] for n in node_names])
    keep_conduits = np.array([c not in excluded["conduits"] for c in conduit_names])
    usable = bool(np.isfinite(depth[:, keep_nodes]).all() and np.isfinite(flow[:, keep_conduits]).all())
    assert usable == record["facts"]["native_usable"]
    arm = record["arms"]["native"]
    assert float(np.nanmax(depth)) == pytest.approx(arm["max_node_depth_ft"], rel=1e-6)
    assert float(np.nanmax(flow)) == pytest.approx(arm["max_conduit_flow_cfs"], rel=1e-6)


def test_equality_fact_follows_from_the_stored_differences_and_tolerance(record):
    tol = record["tolerance"]
    evidence = record["finite_subset_evidence"]["native_vs_wine_over_elements_finite_in_both"]
    depth, flow = evidence["node_max_depth_ft"], evidence["conduit_max_flow_cfs"]
    within = (
        depth["max_abs_difference"] <= tol["depth_atol_ft"]
        and flow["max_abs_difference"] <= tol["flow_atol_cfs"]
        and depth["non_finite_in_only_one"] == 0
        and flow["non_finite_in_only_one"] == 0
    )
    assert within == record["facts"]["native_equals_reference"]
    counts = record["compared_arrays"]["element_counts"]
    excluded = record["non_finite_excluded"]
    assert depth["elements_compared"] == counts["nodes"] - len(excluded["nodes"])
    assert flow["elements_compared"] == counts["conduits"] - len(excluded["conduits"])


def test_shipped_reference_is_unusable_because_the_archive_ships_no_plan_hdf(record):
    assert record["facts"]["shipped_usable"] is False
    assert record["arms"]["shipped"]["usable"] is False
    assert "p02.hdf" in record["arms"]["shipped"]["evidence"]


# ---------------------------------------------------------------------------------------------------------------------
# AC-A2-1: the round trip section holds both result sets, the tolerance and a pass within it.
# ---------------------------------------------------------------------------------------------------------------------

_ARRAYS = (
    ("node_max_depth_ft", "depth_atol_ft", "nodes", "node_max_depth"),
    ("conduit_max_flow_cfs", "flow_atol_cfs", "conduits", "conduit_max_flow"),
)


def _round_trip_excess(round_trip: dict) -> dict[str, float | None]:
    """Worst ``|translated - control| - (atol + rtol * |control|)`` per array, elements matched by name.

    Elements named in ``excluded`` are skipped; any other element that is missing or non-finite in either set raises,
    so a pass can never rest on an element that was not compared.
    """
    tol = round_trip["tolerance"]
    sets = round_trip["result_sets"]
    worst: dict[str, float | None] = {}
    for array, atol_key, kind, _ in _ARRAYS:
        translated, control = sets["translated"][array], sets["control"][array]
        assert set(translated) == set(control), f"{array}: element names differ between the two result sets"
        skipped = set(round_trip["excluded"][kind])
        worst[array] = None
        for name, reference in control.items():
            if name in skipped:
                continue
            value = translated[name]
            assert value is not None and reference is not None, f"{array}: {name} is non-finite outside the exclusion"
            assert math.isfinite(value) and math.isfinite(reference), f"{array}: {name} is non-finite"
            excess = abs(value - reference) - (tol[atol_key] + tol["rtol"] * abs(reference))
            worst[array] = excess if worst[array] is None else max(worst[array], excess)
    return worst


def _round_trip_passes(round_trip: dict) -> bool:
    return all(excess is not None and excess <= 0 for excess in _round_trip_excess(round_trip).values())


@pytest.fixture(scope="module")
def round_trip(record) -> dict:
    return record["round_trip"]


def test_round_trip_holds_both_result_sets_over_the_same_elements(record, round_trip):
    counts = record["compared_arrays"]["element_counts"]
    for array, _, kind, _ in _ARRAYS:
        translated = round_trip["result_sets"]["translated"][array]
        control = round_trip["result_sets"]["control"][array]
        assert len(translated) == len(control) == counts[kind]
        assert set(translated) == set(control)
    assert round_trip["status"] == "measured"
    assert round_trip["route"] == record["route"]


def test_round_trip_tolerance_is_the_one_written_before_any_solve(record, round_trip):
    applied = round_trip["tolerance"]
    a1 = record["tolerance"]
    for key in ("depth_atol_ft", "flow_atol_cfs", "rtol"):
        assert applied[key] == a1[key], key
    assert applied["written_before_any_solve"] is True
    assert applied["same_as_a1_tolerance"] is True
    assert round_trip["tolerance_applied"] == {k: v for k, v in applied.items() if k in round_trip["tolerance_applied"]}


def test_round_trip_exclusions_are_the_elements_non_finite_in_both_result_sets(record, round_trip):
    excluded = round_trip["excluded"]
    assert excluded == record["non_finite_excluded"]
    for array, _, kind, _ in _ARRAYS:
        for side in ("translated", "control"):
            values = round_trip["result_sets"][side][array]
            non_finite = sorted(name for name, v in values.items() if v is None or not math.isfinite(v))
            assert non_finite == sorted(excluded[kind]), f"{side} {array}"


def test_round_trip_pass_is_recomputed_from_the_stored_result_sets(round_trip):
    """The stored pass flag, per-array summaries and worst excesses all equal a fresh recomputation."""
    assert _round_trip_passes(round_trip) is True
    assert round_trip["pass"] is True
    worst = _round_trip_excess(round_trip)
    counts = {
        kind: len(round_trip["result_sets"]["control"][array]) - len(round_trip["excluded"][kind])
        for array, _, kind, _ in _ARRAYS
    }
    for array, _, kind, _ in _ARRAYS:
        summary = round_trip["comparison"][array]
        translated, control = (
            round_trip["result_sets"]["translated"][array],
            round_trip["result_sets"]["control"][array],
        )
        names = [n for n in control if n not in round_trip["excluded"][kind]]
        assert summary["elements"] == counts[kind] == len(names)
        assert summary["non_finite_outside_exclusion"] == []
        assert summary["max_abs_difference"] == pytest.approx(
            max(abs(translated[n] - control[n]) for n in names), rel=1e-9
        )
        assert summary["worst_excess"] == pytest.approx(worst[array], rel=1e-6, abs=1e-9)
        assert summary["within"] is True
        assert summary["max_translated"] == pytest.approx(max(translated[n] for n in names), rel=1e-12)
        assert summary["max_control"] == pytest.approx(max(control[n] for n in names), rel=1e-12)


def test_a_translated_value_beyond_tolerance_fails_the_round_trip(round_trip):
    """Mutation: one element pushed just past atol + rtol * |control| turns the pass red, in either array."""
    tol = round_trip["tolerance"]
    for array, atol_key, kind, _ in _ARRAYS:
        broken = copy.deepcopy(round_trip)
        control = broken["result_sets"]["control"][array]
        name = next(n for n in control if n not in broken["excluded"][kind])
        allowed = tol[atol_key] + tol["rtol"] * abs(control[name])
        broken["result_sets"]["translated"][array][name] = control[name] + allowed * 1.01
        assert _round_trip_passes(broken) is False, array
        inside = copy.deepcopy(round_trip)
        inside["result_sets"]["translated"][array][name] = control[name] + allowed * 0.99
        assert _round_trip_passes(inside) is True, array


def test_a_non_finite_translated_element_outside_the_exclusion_fails_the_round_trip(round_trip):
    for array, _, kind, _ in _ARRAYS:
        broken = copy.deepcopy(round_trip)
        name = next(n for n in broken["result_sets"]["control"][array] if n not in broken["excluded"][kind])
        broken["result_sets"]["translated"][array][name] = None
        with pytest.raises(AssertionError, match="non-finite"):
            _round_trip_passes(broken)


def test_a_missing_element_fails_the_round_trip(round_trip):
    broken = copy.deepcopy(round_trip)
    array = _ARRAYS[1][0]
    del broken["result_sets"]["translated"][array][next(iter(broken["result_sets"]["translated"][array]))]
    with pytest.raises(AssertionError, match="element names differ"):
        _round_trip_passes(broken)


def test_round_trip_control_is_the_committed_native_solve_of_the_example(record, round_trip):
    """The control is the Davis example as delivered, solved natively: it equals A1's committed native plan HDF."""
    np, node_names, conduit_names, depth, flow = _read_fixture_arrays(record)
    control = round_trip["result_sets"]["control"]
    tol = record["tolerance"]
    fixture_depth = dict(zip(node_names, np.nanmax(depth, axis=0), strict=True))
    fixture_flow = dict(zip(conduit_names, np.nanmax(flow, axis=0), strict=True))
    excluded = record["non_finite_excluded"]
    for name, value in control["node_max_depth_ft"].items():
        if name not in excluded["nodes"]:
            assert value == pytest.approx(fixture_depth[name], abs=tol["depth_atol_ft"], rel=tol["rtol"]), name
    for name, value in control["conduit_max_flow_cfs"].items():
        if name not in excluded["conduits"]:
            assert value == pytest.approx(fixture_flow[name], abs=tol["flow_atol_cfs"], rel=tol["rtol"]), name


def test_round_trip_names_the_driver_and_the_translated_geometry(record, round_trip):
    # The round trip keeps the hash of the driver revision that ran it; the later equation-set mode changed the file.
    assert round_trip["driver_sha256"] == "4dd820f84cc43fc0a23322ca3da03a2a5670f413c07a48b939d58ccd8ea850fb"
    assert len(round_trip["translated_input"]["geometry_hdf_sha256"]) == 64
    assert round_trip["cases"]["translated"] != round_trip["cases"]["control"]


def test_round_trip_discloses_the_unit_step_the_harness_applied(round_trip):
    """The record says who converted SI to US Customary and what is unmeasured."""
    units = round_trip["translated_input"]["units_step"]
    assert "US Customary" in units
    assert "0.3048" in units
    assert "NOT measured" in units


def test_zero_offset_form_is_recorded_with_the_effective_end_elevation(round_trip):
    """OI-3 closure: the value HEC-RAS accepts for a zero offset and the end elevation it produces."""
    oi3 = round_trip["open_items"]["OI-3"]
    assert oi3["closed"] is True
    assert oi3["zero_offset_value"] == 0.0
    assert "invert plus the offset" in oi3["text"]


def test_shape_area_closure_claims_only_the_shapes_that_were_measured(round_trip):
    """OI-4 closes only when every T-SHAPES target was measured; an unmeasured shape keeps it open."""
    oi4 = round_trip["open_items"]["OI-4"]
    measured, unmeasured = oi4["measured_shapes"], oi4["not_measured"]
    assert not set(measured) & set(unmeasured)
    assert oi4["closed"] == (not unmeasured)
    for shape, evidence in measured.items():
        assert evidence["max_relative_full_area_difference"] <= record_area_tolerance(round_trip), shape
        assert evidence["conduits"] > 0


def record_area_tolerance(round_trip: dict) -> float:
    """Full-area agreement is held to the round trip's own relative tolerance."""
    return round_trip["tolerance"]["rtol"]


# ---------------------------------------------------------------------------------------------------------------------
# AC-K1-3: every value of both equation-set keys has its recorded text or refusal, and the toolkit table equals it.
# ---------------------------------------------------------------------------------------------------------------------


def _recorded_texts(record: dict) -> dict[str, dict[str, str]]:
    """The table DR-7 derives from the record: a refused value, or one whose text another value records, has none."""
    table = {}
    for key, values in record["equation_sets"]["values"].items():
        texts = [entry.get("text") for entry in values.values()]
        table[key] = {
            value: entry["text"]
            for value, entry in values.items()
            if "text" in entry and texts.count(entry["text"]) == 1
        }
    return table


def test_the_record_holds_a_text_or_a_refusal_for_every_value_of_both_keys(record):
    values = record["equation_sets"]["values"]
    assert {key: set(entries) for key, entries in values.items()} == {
        key: set(codes) for key, codes in hp.EQUATION_CODES.items()
    }
    for entries in values.values():
        for entry in entries.values():
            assert len(entry) == 1 and (entry.get("text") or entry.get("refusal")), entry
    assert record["equation_sets"]["driver_sha256"] == record["tolerance"]["driver_sha256_at_final_commit"]
    assert record["equation_sets"]["terms"]["accepted"] is True


def test_the_toolkit_equation_table_equals_the_record(record):
    assert {key: dict(texts) for key, texts in hp.EQUATION_SET_TEXTS.items()} == _recorded_texts(record)


@pytest.mark.parametrize(
    ("field", "value"),
    [(field, value) for field, codes in hp.EQUATION_CODES.items() for value in codes],
)
def test_preflight_refuses_a_value_with_no_entry(monkeypatch, field, value):
    table = {
        key: {v: t for v, t in texts.items() if (key, v) != (field, value)}
        for key, texts in hp.EQUATION_SET_TEXTS.items()
    }
    monkeypatch.setattr(hp, "EQUATION_SET_TEXTS", table)
    cfg = {"hecras_equation_set": "swe_elm", "hecras_pipe_equation_set": "diffusion_wave", field: value}
    result = ValidationResult()
    validation._validate_equation_sets(
        "hecras2dpipe", registry.descriptor("hecras2dpipe"), SimpleNamespace(**cfg), result
    )
    assert [error.field for error in result.errors] == [f"analysis.{field}"]
