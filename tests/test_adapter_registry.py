"""The adapter registry: key grammar, pinned families, persisted names, test modules.

AC-1.1: "the registry refuses ``Triton`` and ``2d`` at registration, imports a module
named in ``HHEMT_TEST_ADAPTER_MODULES`` at first use, and the conformance suite passes
against the double."

The registry is process-global, so a test that registers a key either uses the double the
conformance suite already imports or runs under ``isolated_registry``, which snapshots the
registry's state and the module table and restores both: registered adapters, descriptors,
registration order, the imported-module set, ``ADAPTER_MODULES`` and every module the test
imported. A probe key left behind would otherwise be visible to any later test that calls
``registry.keys()``.
"""

from __future__ import annotations

import re
import sys

import pytest

from hhemt.adapters import base, registry
from hhemt.adapters.license import LicenseDeclaration
from tests.adapter_double import double_adapter

DOUBLE = double_adapter.DOUBLE_KEY

pytestmark = pytest.mark.usefixtures("registered_double")


@pytest.fixture
def isolated_registry(monkeypatch):
    """Run one test against an empty registry view, then restore the process-global state.

    ``monkeypatch.setattr`` swaps in a fresh object, so the test mutates that and teardown
    puts the original back; the ``sys.modules`` sweep removes the probe modules the test
    imported, which would otherwise outlive the keys they registered. A probe key is thus
    invisible to any later test that calls ``registry.keys()``.
    """
    monkeypatch.setattr(registry, "_ADAPTERS", {})
    monkeypatch.setattr(registry, "_DESCRIPTORS", {})
    monkeypatch.setattr(registry, "_REGISTRATION_ORDER", [])
    monkeypatch.setattr(registry, "_IMPORTED_MODULES", set())
    monkeypatch.setattr(registry, "ADAPTER_MODULES", {})
    modules_before = set(sys.modules)
    yield
    for name in set(sys.modules) - modules_before:
        del sys.modules[name]


class _FakeAdapter:
    """A six-act adapter whose only varying part is its declared descriptor."""

    def __init__(self, key: str, tree_family: str | None = None) -> None:
        self._descriptor = base.Descriptor(
            key=key,
            label="Fake",
            launch_capabilities=base.LaunchCapabilities(frozenset({base.ParallelForm.SERIAL})),
            tree_family=tree_family,
            license_declaration=LicenseDeclaration(),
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
# Key grammar
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["Triton", "2d", "tri-ton", "tri_t", " triton", "triton ", "Triton2", "2dmesh"])
def test_registration_refuses_a_key_outside_the_grammar(key):
    """``Triton`` and ``2d`` are AC-1.1's two named refusals; the rest are the same grammar."""
    with pytest.raises(registry.AdapterKeyError):
        registry.register(_FakeAdapter(key))


def test_the_grammar_accepts_a_lowercase_alphanumeric_key():
    assert registry.validate_key("tritonswmm") == "tritonswmm"
    assert registry.validate_key("swmm2d") == "swmm2d"


@pytest.mark.parametrize("key", ["", "Triton", "2d"])
def test_lookup_refuses_a_key_outside_the_grammar(key):
    with pytest.raises(registry.AdapterKeyError):
        registry.get(key)


def test_lookup_of_a_grammar_valid_unregistered_key_names_the_registered_set():
    with pytest.raises(registry.AdapterKeyError) as raised:
        registry.get("nosuchadapter")
    assert "nosuchadapter" in str(raised.value)
    assert DOUBLE in str(raised.value)


def test_a_duplicate_key_is_refused_and_leaves_the_first_registration_in_place():
    with pytest.raises(registry.AdapterRegistrationError):
        registry.register(_FakeAdapter(DOUBLE))
    assert registry.get(DOUBLE).declare().label == "Test Double"


def test_an_object_missing_an_act_cannot_register():
    class _Partial:
        def declare(self) -> base.Descriptor:
            return base.Descriptor(
                key="partial",
                label="Partial",
                launch_capabilities=base.LaunchCapabilities(frozenset({base.ParallelForm.SERIAL})),
            )

    with pytest.raises(registry.AdapterRegistrationError):
        registry.register(_Partial())


def test_registration_order_is_stable_and_duplicate_free():
    first = registry.keys()
    assert registry.keys() == first
    assert len(set(first)) == len(first)
    assert DOUBLE in first


def test_a_registered_key_resolves_to_its_adapter_and_descriptor():
    assert registry.is_registered(DOUBLE)
    adapter = registry.get(DOUBLE)
    assert isinstance(adapter, base.SolverAdapter)
    declared = registry.descriptor(DOUBLE)
    assert declared.key == DOUBLE
    assert declared.label == "Test Double"


# ---------------------------------------------------------------------------------------
# Tree families
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "family"),
    [("triton", "triton_only"), ("tritonswmm", "tritonswmm"), ("swmm", "swmm_only")],
)
def test_the_three_existing_keys_are_pinned(key, family):
    assert registry.resolve_tree_family(key, None) == family
    assert registry.resolve_tree_family(key, family) == family


def test_a_declared_family_that_contradicts_a_pin_is_refused():
    with pytest.raises(registry.AdapterRegistrationError):
        registry.resolve_tree_family("triton", "triton")


def test_a_new_key_defaults_to_its_own_name_and_may_declare_another():
    assert registry.resolve_tree_family("sfincs", None) == "sfincs"
    assert registry.resolve_tree_family("sfincs", "shared_surface_tree") == "shared_surface_tree"


def test_a_family_that_cannot_be_a_path_segment_is_refused():
    with pytest.raises(registry.AdapterRegistrationError):
        registry.resolve_tree_family("sfincs", "Shared Family")


def test_family_for_reads_the_registered_descriptor():
    assert registry.family_for(DOUBLE) == DOUBLE


# ---------------------------------------------------------------------------------------
# Persisted names
# ---------------------------------------------------------------------------------------

#: (kind, key, fragments, the name today's source writes). Every expected value is copied
#: from the site the template's docstring names, so a template that drifts from the live
#: spelling fails here rather than writing an unreadable name.
TODAYS_NAMES = [
    ("run_rule", "triton", {}, "run_triton"),
    ("run_token", "tritonswmm", {"event_id": "3"}, "run_tritonswmm_evt-3"),
    ("run_sentinel", "swmm", {"event_id": "3"}, "run_swmm_evt-3.json"),
    ("sim_log", "triton", {"event_id": "0"}, "model_triton_evt-0.log"),
    (
        "member_sim_log",
        "tritonswmm",
        {"analysis_id": "sa_gpu_0_r1", "event_id": "0"},
        "model_tritonswmm_sa_gpu_0_r1_evt-0.log",
    ),
    ("scenario_log", "swmm", {}, "log_swmm.json"),
    ("sim_flag", "triton", {"event_id": "0"}, "_status/c_run_triton_evt-0_complete.flag"),
    (
        "member_sim_flag",
        "tritonswmm",
        {"member_id": "1", "event_id": "0"},
        "_status/c_run_tritonswmm_member-1_evt-0_complete.flag",
    ),
    ("process_flag", "swmm", {"event_id": "0"}, "_status/d_process_swmm_evt-0_complete.flag"),
    (
        "member_process_flag",
        "triton",
        {"member_id": "12", "event_id": "0"},
        "_status/d_process_triton_member-12_evt-0_complete.flag",
    ),
    ("gpu_bind_record", "tritonswmm", {}, "_status/gpu_bind_tritonswmm.json"),
    ("gpu_bind_dir", "triton", {}, "_status/_gpu_bind/triton"),
    ("output_dir", "triton", {}, "out_triton"),
    ("provenance_run_activity", "tritonswmm", {"member_id": "1", "event_id": "0"}, "#run-1-0-tritonswmm"),
]


@pytest.mark.parametrize(("kind", "key", "fragments", "expected"), TODAYS_NAMES)
def test_a_persisted_name_reproduces_its_todays_spelling(kind, key, fragments, expected):
    assert registry.persisted_name(kind, key, **fragments) == expected


@pytest.mark.parametrize(("kind", "key", "fragments", "expected"), TODAYS_NAMES)
def test_a_generated_name_matches_its_own_pattern(kind, key, fragments, expected):
    matched = registry.persisted_name_pattern(kind).fullmatch(expected)
    assert matched is not None
    assert matched.group("key") == key
    for field, value in fragments.items():
        assert matched.group(field) == value


@pytest.mark.parametrize("kind", sorted(registry.PERSISTED_NAME_PATTERNS))
def test_every_kind_round_trips_for_every_registered_key(kind):
    """Totality: no template and no registered key can produce a name the pattern misses."""
    template = registry.PERSISTED_NAME_PATTERNS[kind]
    fragments = {name: "x1" for name in re.findall(r"\{([a-z_]+)\}", template) if name != "key"}
    for key in registry.keys():
        name = registry.persisted_name(kind, key, **fragments)
        matched = registry.persisted_name_pattern(kind).fullmatch(name)
        assert matched is not None, f"{kind} generated {name!r}, which its own pattern misses"
        assert matched.group("key") == key


def test_the_key_pattern_rejects_a_name_built_from_a_malformed_key():
    assert registry.persisted_name_pattern("run_rule").fullmatch("run_Triton") is None


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda: registry.persisted_name("sim_log", "triton", event_id="0/1"), ValueError),
        (lambda: registry.persisted_name("sim_log", "triton"), TypeError),
        (lambda: registry.persisted_name("run_rule", "triton", event_id="0"), TypeError),
        (lambda: registry.persisted_name("no_such_kind", "triton"), KeyError),
    ],
)
def test_a_persisted_name_call_is_checked_rather_than_formatted(call, error):
    with pytest.raises(error):
        call()


# ---------------------------------------------------------------------------------------
# Test-module import (HHEMT_TEST_ADAPTER_MODULES)
# ---------------------------------------------------------------------------------------

_PROBE_MODULE = '''
"""A probe adapter registered on import, reached only through the registry."""

from hhemt.adapters import base, registry
from hhemt.adapters.license import LicenseDeclaration


class ProbeAdapter:
    def declare(self):
        return base.Descriptor(
            key="{key}",
            label="{label}",
            launch_capabilities=base.LaunchCapabilities(frozenset({{base.ParallelForm.SERIAL}})),
            license_declaration=LicenseDeclaration(),
        )

    def provision(self, system):
        pass

    def build_inputs(self, scenario):
        pass

    def compose_launch(self, run, *, pickup_where_leftoff, debug=False, verbose=True):
        raise NotImplementedError

    def judge_completion(self, run, stage):
        raise NotImplementedError

    def consolidate(self, scenario):
        pass


registry.register(ProbeAdapter())
'''


def _write_probe(directory, module_name: str, key: str) -> None:
    (directory / f"{module_name}.py").write_text(_PROBE_MODULE.format(key=key, label=key.title()))


def test_first_use_imports_a_module_named_in_the_env_var(tmp_path, monkeypatch, isolated_registry):
    _write_probe(tmp_path, "hhemt_probe_adapter", "probe")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv(registry.TEST_ADAPTER_MODULES_ENV, raising=False)
    assert not registry.is_registered("probe")

    monkeypatch.setenv(registry.TEST_ADAPTER_MODULES_ENV, "hhemt_probe_adapter")
    assert registry.is_registered("probe")
    assert registry.get("probe").declare().label == "Probe"


def test_a_module_added_to_the_env_var_after_first_use_is_imported_on_the_next_lookup(
    tmp_path, monkeypatch, isolated_registry
):
    """The variable is read on every lookup, so a test session's order cannot decide this."""
    _write_probe(tmp_path, "hhemt_probe_first", "probefirst")
    _write_probe(tmp_path, "hhemt_probe_second", "probesecond")
    monkeypatch.syspath_prepend(str(tmp_path))

    monkeypatch.setenv(registry.TEST_ADAPTER_MODULES_ENV, "hhemt_probe_first")
    assert registry.is_registered("probefirst")
    assert not registry.is_registered("probesecond")

    monkeypatch.setenv(registry.TEST_ADAPTER_MODULES_ENV, "hhemt_probe_first:hhemt_probe_second")
    assert registry.is_registered("probesecond")


def test_the_env_var_accepts_several_colon_separated_modules(tmp_path, monkeypatch, isolated_registry):
    _write_probe(tmp_path, "hhemt_probe_colon_a", "colona")
    _write_probe(tmp_path, "hhemt_probe_colon_b", "colonb")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(registry.TEST_ADAPTER_MODULES_ENV, " hhemt_probe_colon_a : hhemt_probe_colon_b ")
    assert registry.get("colona").declare().key == "colona"
    assert registry.get("colonb").declare().key == "colonb"


def test_in_tree_keys_register_before_test_module_keys(tmp_path, monkeypatch, isolated_registry):
    """``keys()`` documents ADAPTER_MODULES order "followed by any test module registered later".

    DR-4 makes the registration order the page order, so a test double that registered first
    would lead every page in a session that set ``HHEMT_TEST_ADAPTER_MODULES``.
    """
    _write_probe(tmp_path, "hhemt_probe_intree", "intree")
    _write_probe(tmp_path, "hhemt_probe_testmod", "testmod")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(registry.ADAPTER_MODULES, "intree", "hhemt_probe_intree")
    monkeypatch.setenv(registry.TEST_ADAPTER_MODULES_ENV, "hhemt_probe_testmod")

    assert registry.keys() == ("intree", "testmod")


@pytest.mark.parametrize("lookup", [registry.get, registry.is_registered, registry.descriptor])
def test_a_single_lookup_also_imports_the_in_tree_module_first(tmp_path, monkeypatch, isolated_registry, lookup):
    """``get``/``is_registered``/``descriptor`` register keys too, so the same order binds them."""
    _write_probe(tmp_path, "hhemt_probe_intree", "intree")
    _write_probe(tmp_path, "hhemt_probe_testmod", "testmod")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(registry.ADAPTER_MODULES, "intree", "hhemt_probe_intree")
    monkeypatch.setenv(registry.TEST_ADAPTER_MODULES_ENV, "hhemt_probe_testmod")

    lookup("intree")
    assert registry.keys() == ("intree", "testmod")


def test_the_probe_tests_leave_no_key_registered_behind():
    """The env-var tests above run under ``isolated_registry``; nothing they register survives."""
    probes = {"probe", "probefirst", "probesecond", "colona", "colonb", "intree", "testmod"}
    assert not probes & set(registry.keys())
