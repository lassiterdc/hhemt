"""The consolidation vocabulary gate (DR-8, AC-E1-1): an unknown variable name is refused before any write.

Every writer family that mutates the analysis consolidated store checks the dataset it is about to write against
hhemt's CF tables plus the extension of the one adapter that owns the group, once, before its first mutation.
The tests drive each writer on a stub of ``TRITONSWMM_analysis_post_processing`` whose store-facing calls are
recorded, so a refusal is observed as "the write never started" and not as an exception from deeper in.
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pandas as pd
import pytest
import xarray as xr

import hhemt.processing_analysis as pa
from hhemt import cf_conventions
from hhemt.adapters import base, registry
from hhemt.adapters.license import LicenseDeclaration
from hhemt.exceptions import ProcessingError

PP = pa.TRITONSWMM_analysis_post_processing

KNOWN = "max_flood_depth"
UNKNOWN = "test_unregistered_metric"


@pytest.fixture
def isolated_registry(monkeypatch):
    """An empty registry view for one test; the process-global state is restored at teardown."""
    monkeypatch.setattr(registry, "_ADAPTERS", {})
    monkeypatch.setattr(registry, "_DESCRIPTORS", {})
    monkeypatch.setattr(registry, "_REGISTRATION_ORDER", [])
    monkeypatch.setattr(registry, "_FAMILY_TO_KEY", {})
    monkeypatch.setattr(registry, "_IMPORTED_MODULES", set())
    monkeypatch.setattr(registry, "ADAPTER_MODULES", {})
    monkeypatch.delenv(registry.TEST_ADAPTER_MODULES_ENV, raising=False)
    modules_before = set(sys.modules)
    yield
    for name in set(sys.modules) - modules_before:
        del sys.modules[name]


class _FakeAdapter:
    """A six-act adapter whose only varying parts are its key, tree family and vocabulary extension."""

    def __init__(self, key: str, tree_family: str | None = None, extension: dict | None = None) -> None:
        self._descriptor = base.Descriptor(
            key=key,
            label="Fake",
            launch_capabilities=base.LaunchCapabilities(frozenset({base.ParallelForm.SERIAL})),
            tree_family=tree_family,
            license_declaration=LicenseDeclaration(),
            vocabulary_extension=extension or {},
        )

    def declare(self) -> base.Descriptor:
        return self._descriptor

    def provision(self, system) -> None:
        pass

    def build_inputs(self, scenario) -> None:
        pass

    def compose_launch(self, run, *, pickup_where_leftoff: bool, debug: bool = False, verbose: bool = True):
        raise NotImplementedError

    def judge_completion(self, run, stage):
        raise NotImplementedError

    def consolidate(self, scenario) -> None:
        pass


# ---------------------------------------------------------------------------------------
# A stub post-processing object whose store-facing calls are recorded
# ---------------------------------------------------------------------------------------


class _Spy:
    """Records the groups the writers append and the datasets each vocabulary check saw."""

    def __init__(self) -> None:
        self.appended: list[str] = []
        self.refused: list[tuple[tuple[str, ...], str]] = []

    def append_zarr(self, ds, store, *, group, **kwargs) -> None:
        self.appended.append(group)


@pytest.fixture
def spy(monkeypatch):
    recorder = _Spy()
    monkeypatch.setattr(pa, "append_zarr", recorder.append_zarr)
    monkeypatch.setattr(pa, "deferred_consolidation", lambda store: nullcontext())
    return recorder


@pytest.fixture
def stub(tmp_path, spy):
    """A post-processing stub over a store path that does not exist, recording each vocabulary check."""
    obj = PP.__new__(PP)
    obj._analysis = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_datatree_zarr=tmp_path / "analysis_datatree.zarr"),
        cfg_analysis=SimpleNamespace(target_processed_output_type="zarr"),
        df_sims=pd.DataFrame(index=[0, 1]),
    )
    obj._event_slug = lambda event_iloc: f"e{int(event_iloc)}"
    obj._prepare_summary_group = lambda ds, level: (ds, {})
    obj._summary_records = lambda mode: {}
    real = obj._refuse_unknown_variables

    def counted(ds, group):
        spy.refused.append((tuple(str(v) for v in ds.data_vars), group))
        real(ds, group)

    obj._refuse_unknown_variables = counted
    return obj


def _store(stub):
    return stub._analysis.analysis_paths.analysis_datatree_zarr


def _event_ds(*names: str) -> xr.Dataset:
    """One event of a summary or series group: each name a data variable over ``event_iloc``."""
    return xr.Dataset({name: (("event_iloc",), [1.0]) for name in names}, coords={"event_iloc": [0]})


def _refused_with(raised, group: str, name: str = UNKNOWN) -> None:
    message = str(raised.value)
    assert group in message
    assert name in message
    assert "vocabulary" in message


# ---------------------------------------------------------------------------------------
# The vocabulary lookup
# ---------------------------------------------------------------------------------------


def test_variable_entry_is_the_lookup_apply_cf_attributes_stamps_from():
    entry = cf_conventions.variable_entry(KNOWN, "tritonswmm_swmm_node")
    assert entry is not None
    ds = xr.Dataset({KNOWN: (("event_iloc",), [1.0])})
    cf_conventions.apply_cf_attributes(ds, "tritonswmm_swmm_node")
    assert ds[KNOWN].attrs.get("long_name") == entry.get("long_name")
    assert cf_conventions.variable_entry(UNKNOWN, "tritonswmm_swmm_node") is None


def test_known_names_are_the_cf_tables_and_only_the_owners_extension(isolated_registry):
    alpha = _FakeAdapter("alpha", extension={"alpha_only": {"units": "1"}})
    beta = _FakeAdapter("beta")
    registry.register(alpha)
    registry.register(beta)

    toolkit = cf_conventions.known_variable_names()
    assert KNOWN in toolkit
    assert "alpha_only" not in toolkit
    assert "alpha_only" in cf_conventions.known_variable_names(alpha)
    assert "alpha_only" not in cf_conventions.known_variable_names(beta)


def test_a_malformed_vocabulary_extension_is_refused_at_declaration():
    with pytest.raises(ValueError, match="vocabulary_extension"):
        _FakeAdapter("alpha", extension={"alpha_only": {"units": 1}})
    with pytest.raises(ValueError, match="vocabulary_extension"):
        _FakeAdapter("alpha", extension={"": {"units": "1"}})


# ---------------------------------------------------------------------------------------
# G3 Q1: one owner per tree family
# ---------------------------------------------------------------------------------------


def test_two_adapters_declaring_one_tree_family_are_refused_at_the_second(isolated_registry):
    alpha = _FakeAdapter("alpha", tree_family="shared_family")
    registry.register(alpha)
    with pytest.raises(registry.AdapterRegistrationError) as raised:
        registry.register(_FakeAdapter("beta", tree_family="shared_family"))
    assert "alpha" in str(raised.value)
    assert "beta" in str(raised.value)
    assert registry.owner_of_group("shared_family/node/summary") is alpha
    assert "beta" not in registry.keys()


def test_reregistering_the_same_instance_stays_allowed_and_names_the_owner(isolated_registry):
    alpha = _FakeAdapter("alpha", tree_family="alpha_tree")
    registry.register(alpha)
    registry.register(alpha)
    assert registry.owner_of_group("alpha_tree/node/summary") is alpha
    assert registry.owner_of_group("alpha_tree") is alpha


def test_a_toolkit_group_and_a_masters_member_prefix_resolve_their_owner(isolated_registry):
    alpha = _FakeAdapter("alpha", tree_family="alpha_tree")
    registry.register(alpha)
    assert registry.owner_of_group("performance/summary") is None
    assert registry.owner_of_group("member_001/alpha_tree/node/summary") is alpha


# ---------------------------------------------------------------------------------------
# The gate at each T5 entry: refused before mutation, checked once per write
# ---------------------------------------------------------------------------------------


def test_summary_group_refuses_an_unknown_name_before_any_write_and_checks_once(stub, spy):
    group = "tritonswmm/swmm_node/summary"
    with pytest.raises(ProcessingError) as raised:
        stub._write_summary_group(_store(stub), group, _event_ds(UNKNOWN))
    _refused_with(raised, group)
    assert spy.appended == []
    assert len(spy.refused) == 1


def test_summary_group_with_a_known_name_is_written_after_one_check(stub, spy):
    group = "tritonswmm/swmm_node/summary"
    stub._write_summary_group(_store(stub), group, _event_ds(KNOWN))
    assert spy.appended == [group]
    assert len(spy.refused) == 1


def test_first_event_hydrology_summary_is_refused_before_the_group_is_created(stub, spy):
    group = "tritonswmm/swmm_node_hydro/summary"
    stub._timeseries_group_state = lambda store, grp: None
    with pytest.raises(ProcessingError) as raised:
        stub._hydrology_write_summary(_store(stub), group, _event_ds(UNKNOWN), 0, 5)
    _refused_with(raised, group)
    assert spy.appended == []


def test_later_event_hydrology_summary_is_checked_once_and_not_again_by_the_by_event_writer(stub, spy):
    group = "tritonswmm/swmm_node_hydro/summary"
    delegated = []
    stub._timeseries_group_state = lambda store, grp: (["inflow_max"], [0])
    stub._write_summary_group_by_event = lambda *args: delegated.append(args)
    stub._hydrology_write_summary(_store(stub), group, _event_ds("inflow_max"), 1, 5)
    assert len(delegated) == 1
    assert len(spy.refused) == 1


def test_hydrology_series_is_refused_before_the_store_is_read(stub, spy):
    group = "tritonswmm/swmm_node_hydro/timeseries"

    def not_reached(store, grp):
        raise AssertionError("the store was read before the vocabulary check")

    stub._timeseries_group_state = not_reached
    with pytest.raises(ProcessingError) as raised:
        stub._hydrology_write_series(_store(stub), group, _event_ds(UNKNOWN), 0)
    _refused_with(raised, group)
    assert spy.appended == []


def test_observation_summary_is_refused_before_the_store_is_read(stub, spy):
    series_group = "triton_only/observation/timeseries"

    def not_reached(store, grp):
        raise AssertionError("the store was read before the vocabulary check")

    stub._timeseries_group_state = not_reached
    stub._observation_summary_from_slice = lambda series: _event_ds(UNKNOWN)
    with pytest.raises(ProcessingError) as raised:
        stub._write_observation_summary(_store(stub), series_group, _event_ds("anything"), 0)
    _refused_with(raised, "triton_only/observation/summary")
    assert spy.appended == []


def _timeseries_stub(stub, tmp_path, monkeypatch, *, source_exists: bool, state):
    source_path = tmp_path / "scenario_series.zarr"
    if source_exists:
        source_path.mkdir()
    monkeypatch.setitem(PP._TIMESERIES_MODE_CONFIG, "probe_ts", "series_path")
    stub._timeseries_group_state = lambda store, grp: state
    stub._timeseries_slice = lambda *args: _event_ds(UNKNOWN)
    joined = []
    stub._join_series_outer = lambda *args: joined.append(args)
    return SimpleNamespace(scen_paths=SimpleNamespace(series_path=source_path)), joined


def test_a_new_timeseries_event_with_an_unknown_name_is_refused_before_the_join(stub, spy, tmp_path, monkeypatch):
    group = "triton_only/triton/timeseries"
    scen, joined = _timeseries_stub(stub, tmp_path, monkeypatch, source_exists=True, state=None)
    with pytest.raises(ProcessingError) as raised:
        stub._plan_timeseries_write(scen, "probe_ts", group, 0, pd.Timestamp("2020-01-01"), 1.0, None, False)
    _refused_with(raised, group)
    assert joined == []
    assert spy.appended == []


def test_a_recorded_cleared_timeseries_event_with_no_source_resumes_verified_without_a_check(
    stub, spy, tmp_path, monkeypatch
):
    group = "triton_only/triton/timeseries"
    scen, joined = _timeseries_stub(stub, tmp_path, monkeypatch, source_exists=False, state=([KNOWN], [0]))
    outcome = stub._plan_timeseries_write(scen, "probe_ts", group, 0, pd.Timestamp("2020-01-01"), 1.0, None, True)
    assert outcome == ("verified", None, None)
    assert spy.refused == []
    assert joined == []
    assert spy.appended == []


def _coupling_stub(stub, tmp_path, monkeypatch, *, second_capture_names: tuple[str, ...]):
    """Two captures over two scenarios, each store a real Zarr store holding the named variables."""
    names = {"cap_ok": (KNOWN,), "cap_second": second_capture_names}
    for capture, variables in names.items():
        for event_iloc in (0, 1):
            xr.Dataset({name: (("step",), [1.0, 2.0]) for name in variables}).to_zarr(
                tmp_path / f"{capture}_{event_iloc}.zarr", mode="w"
            )
    monkeypatch.setattr(pa, "TRITONSWMM_scenario", lambda event_iloc, analysis: SimpleNamespace(scen_paths=event_iloc))
    monkeypatch.setattr(
        "hhemt.process_simulation.coupling_capture_store_path",
        lambda scen_paths, capture, out_type: tmp_path / f"{capture}_{scen_paths}.zarr",
    )
    stub._coupling_captures = lambda: tuple(SimpleNamespace(name=name, raw_file="raw") for name in names)
    stub._timeseries_group_state = lambda store, grp: None


def test_coupling_diagnostics_refuse_a_later_capture_before_the_first_is_written(stub, spy, tmp_path, monkeypatch):
    _coupling_stub(stub, tmp_path, monkeypatch, second_capture_names=(UNKNOWN,))
    with pytest.raises(ProcessingError) as raised:
        stub._consolidate_coupling_diagnostics(_store(stub))
    _refused_with(raised, "tritonswmm/coupling_diagnostics/cap_second")
    assert spy.appended == []


def test_coupling_diagnostics_with_known_names_write_each_capture_after_one_check_each(
    stub, spy, tmp_path, monkeypatch
):
    _coupling_stub(stub, tmp_path, monkeypatch, second_capture_names=(KNOWN,))
    written = stub._consolidate_coupling_diagnostics(_store(stub))
    assert written == ["tritonswmm/coupling_diagnostics/cap_ok", "tritonswmm/coupling_diagnostics/cap_second"]
    assert spy.appended == written
    assert [group for _, group in spy.refused] == written


def _by_rank_stub(stub, monkeypatch, *, names_by_mode: dict[str, str]):
    groups = {mode: (f"tritonswmm/{mode}/summary_by_rank", "summary_attr", "series_attr") for mode in names_by_mode}
    monkeypatch.setattr(PP, "_PERFORMANCE_BY_RANK_GROUPS", groups)
    monkeypatch.setattr(
        pa,
        "TRITONSWMM_scenario",
        lambda event_iloc, analysis: SimpleNamespace(
            scen_paths=SimpleNamespace(summary_attr="p"), event_iloc=event_iloc
        ),
    )
    stub._event_performance_by_rank = lambda scen, mode, summary_attr, series_attr: xr.Dataset(
        {names_by_mode[mode]: (("Rank",), [1.0])}
    )
    stub._timeseries_group_state = lambda store, grp: None


def test_performance_by_rank_refuses_a_later_group_before_the_first_is_written(stub, spy, monkeypatch):
    rank_variable = next(iter(cf_conventions._CF_PERFORMANCE_SUMMARY_BY_RANK_VARIABLES))
    _by_rank_stub(stub, monkeypatch, names_by_mode={"mode_one": rank_variable, "mode_two": UNKNOWN})
    with pytest.raises(ProcessingError) as raised:
        stub._consolidate_performance_by_rank(_store(stub))
    _refused_with(raised, "tritonswmm/mode_two/summary_by_rank")
    assert spy.appended == []


def test_performance_by_rank_with_known_names_writes_every_group(stub, spy, monkeypatch):
    rank_variable = next(iter(cf_conventions._CF_PERFORMANCE_SUMMARY_BY_RANK_VARIABLES))
    _by_rank_stub(stub, monkeypatch, names_by_mode={"mode_one": rank_variable, "mode_two": rank_variable})
    written = stub._consolidate_performance_by_rank(_store(stub))
    assert written == ["tritonswmm/mode_one/summary_by_rank", "tritonswmm/mode_two/summary_by_rank"]
    assert spy.appended == written
    assert len(spy.refused) == 2


# ---------------------------------------------------------------------------------------
# An extension is private to its adapter
# ---------------------------------------------------------------------------------------

EXTENSION_NAME = "alpha_private_metric"


def _alpha_and_beta():
    registry.register(_FakeAdapter("alpha", tree_family="alpha_tree", extension={EXTENSION_NAME: {"units": "1"}}))
    registry.register(_FakeAdapter("beta", tree_family="beta_tree"))


def test_an_extension_name_passes_on_its_own_adapters_group_and_is_refused_on_anothers(stub, spy, isolated_registry):
    _alpha_and_beta()
    stub._write_summary_group(_store(stub), "alpha_tree/node/summary", _event_ds(EXTENSION_NAME))
    assert spy.appended == ["alpha_tree/node/summary"]

    with pytest.raises(ProcessingError) as raised:
        stub._write_summary_group(_store(stub), "beta_tree/node/summary", _event_ds(EXTENSION_NAME))
    _refused_with(raised, "beta_tree/node/summary", EXTENSION_NAME)
    assert spy.appended == ["alpha_tree/node/summary"]


def test_an_extension_is_private_whether_or_not_its_adapter_is_enabled(stub, spy, isolated_registry):
    _alpha_and_beta()
    stub._analysis.cfg_analysis.adapter_keys = ["beta"]
    with pytest.raises(ProcessingError):
        stub._write_summary_group(_store(stub), "beta_tree/node/summary", _event_ds(EXTENSION_NAME))
    assert spy.appended == []


def test_a_toolkit_owned_group_gets_no_extension(stub, spy, isolated_registry):
    _alpha_and_beta()
    with pytest.raises(ProcessingError):
        stub._write_summary_group(_store(stub), "performance/summary", _event_ds(EXTENSION_NAME))
    assert spy.appended == []


def test_the_refusal_names_the_table_to_extend(stub, isolated_registry):
    registry.register(_FakeAdapter("alpha", tree_family="alpha_tree"))
    with pytest.raises(ProcessingError) as owned:
        stub._write_summary_group(_store(stub), "alpha_tree/node/summary", _event_ds(UNKNOWN))
    assert "vocabulary_extension" in str(owned.value)
    assert "'alpha'" in str(owned.value)
    with pytest.raises(ProcessingError) as toolkit:
        stub._write_summary_group(_store(stub), "performance/summary", _event_ds(UNKNOWN))
    assert "cf_conventions" in str(toolkit.value)
