"""End-to-end tests for the toolkit-managed flag-write system.

Per cleanup-rerun-delete-redesign Phase 4.
"""

from __future__ import annotations

import json

import pytest

from hhemt.exceptions import ConfigurationError
from hhemt.workflow import ResolvedForceRerunSpec

# The model axis is REQUIRED on the resolved spec (no default, deliberately). These
# tests are model-agnostic: they seed flag names across arms and assert on the SUBJECT
# axis, so every arm is named and the model axis is inert here.
_ALL_MODELS = ("triton", "tritonswmm", "swmm")


@pytest.mark.contract("status-flag-writes-and-force-rerun")
def test_run_emits_flag_and_sidecar(golden_multisim_analysis):
    """After a completed run, every `_status/*.flag` carries a `.flag.json` sidecar."""
    analysis = golden_multisim_analysis
    status_dir = analysis.analysis_paths.analysis_dir / "_status"
    flags = list(status_dir.glob("*.flag"))
    assert flags, "expected at least one flag file after completed run"
    for flag in flags:
        sidecar = flag.with_suffix(flag.suffix + ".json")
        assert sidecar.exists(), f"sidecar missing for {flag}"
        payload = json.loads(sidecar.read_text())
        assert "rule_name" in payload
        assert "written_at" in payload


def test_override_force_rerun_unknown_member_id_raises(synth_sensitivity_analysis):
    """Unknown member_id values in override_force_rerun raise ConfigurationError at API entry."""
    analysis = synth_sensitivity_analysis
    with pytest.raises(ConfigurationError, match="contains unknown values"):
        analysis._validate_force_rerun_targets({"sa_id": ["999"]})


def test_override_force_rerun_event_iloc_on_sensitivity_fails(synth_sensitivity_analysis):
    """force_rerun.event_iloc is not allowed when toggle_sensitivity_analysis=True."""
    analysis = synth_sensitivity_analysis
    with pytest.raises(ConfigurationError, match="event_iloc requires toggle_sensitivity_analysis=False"):
        analysis._validate_force_rerun_targets({"event_iloc": [0]})


def test_override_force_rerun_member_id_on_non_sensitivity_fails(synth_multi_sim_analysis):
    """force_rerun.member_id is not allowed when toggle_sensitivity_analysis=False."""
    analysis = synth_multi_sim_analysis
    with pytest.raises(ConfigurationError, match="sa_id requires toggle_sensitivity_analysis=True"):
        analysis._validate_force_rerun_targets({"sa_id": ["0"]})


def test_build_force_rerun_spec_all_none():
    """ "all"/"none" map directly to scope tokens with no token list."""
    from hhemt.analysis import TRITONSWMM_analysis  # noqa: F401

    # Pure dataclass shape test — no analysis fixture needed.
    spec_all = ResolvedForceRerunSpec(scope="all", tokens=(), stage="simulate", models=_ALL_MODELS)
    spec_none = ResolvedForceRerunSpec(scope="none", tokens=(), stage="simulate", models=_ALL_MODELS)
    assert spec_all.scope == "all"
    assert spec_none.scope == "none"


def test_delete_flags_for_force_rerun_member_prefix_no_false_match(tmp_path, synth_sensitivity_analysis):
    """`member-1` glob must NOT match `member-10`, `member-11`, `member-100`.

    Regression test for the delimiter-anchored glob (per the FQ3 canonical
    flag-name table). Substring-only `*member-{v}*.flag` would false-match the
    multi-digit ids; the helper uses `*member-{v}_*.flag` AND `*member-{v}.flag`.
    """
    analysis = synth_sensitivity_analysis
    status_dir = analysis.analysis_paths.analysis_dir / "_status"
    status_dir.mkdir(parents=True, exist_ok=True)

    # Seed flags spanning a prefix-substring trap: member-1, member-10, member-11, member-100.
    seeded = [
        "c_run_tritonswmm_member-1_evt-x_complete.flag",
        "c_run_tritonswmm_member-10_evt-x_complete.flag",
        "c_run_tritonswmm_member-11_evt-x_complete.flag",
        "c_run_tritonswmm_member-100_evt-x_complete.flag",
        "e_consolidate_member-1_complete.flag",
        "e_consolidate_member-10_complete.flag",
    ]
    for name in seeded:
        (status_dir / name).touch()
        (status_dir / (name + ".json")).touch()

    builder = analysis._workflow_builder
    spec = ResolvedForceRerunSpec(scope="member", tokens=("1",), stage="simulate", models=_ALL_MODELS)
    builder._delete_flags_for_force_rerun(spec)

    # The two member-1 flags should be gone; member-10 / member-11 / member-100 untouched.
    assert not (status_dir / "c_run_tritonswmm_member-1_evt-x_complete.flag").exists()
    assert not (status_dir / "e_consolidate_member-1_complete.flag").exists()
    # Sidecars also gone.
    assert not (status_dir / "c_run_tritonswmm_member-1_evt-x_complete.flag.json").exists()
    assert not (status_dir / "e_consolidate_member-1_complete.flag.json").exists()
    # Multi-digit neighbors preserved.
    assert (status_dir / "c_run_tritonswmm_member-10_evt-x_complete.flag").exists()
    assert (status_dir / "c_run_tritonswmm_member-11_evt-x_complete.flag").exists()
    assert (status_dir / "c_run_tritonswmm_member-100_evt-x_complete.flag").exists()
    assert (status_dir / "e_consolidate_member-10_complete.flag").exists()


def test_delete_flags_for_force_rerun_none_scope_noop(synth_sensitivity_analysis):
    """scope='none' is a fast-path no-op even when flags exist."""
    analysis = synth_sensitivity_analysis
    status_dir = analysis.analysis_paths.analysis_dir / "_status"
    status_dir.mkdir(parents=True, exist_ok=True)
    seeded = status_dir / "c_run_tritonswmm_member-0_evt-x_complete.flag"
    seeded.touch()

    builder = analysis._workflow_builder
    spec = ResolvedForceRerunSpec(scope="none", tokens=(), stage="simulate", models=_ALL_MODELS)
    builder._delete_flags_for_force_rerun(spec)

    assert seeded.exists()


def test_delete_flags_for_force_rerun_all_clears_status_dir(synth_sensitivity_analysis):
    """scope='all' widens the SUBJECT, not the STAGE.

    The default `simulate` floor clears `c_run_*` and everything downstream and leaves the
    UPSTREAM `a_setup_*` / `b_prepare_*` flags intact. The `_status/` families are ordered
    by their letter prefix -- a_setup -> b_prepare -> c_run -> d_process -> e_consolidate ->
    f_consolidate -- and the stage axis starts at `c_run`, because that is what "force
    re-run" has always meant. `a_setup_*` gates compilation and DEM/Manning's
    preprocessing; regenerating scenario inputs is `from_scratch`, not `force_rerun`.

    Previously this asserted that scope='all' deleted EVERY `*.flag` via a bare glob. That
    described the implementation rather than a contract, and the glob silently triggered a
    recompile on every `force_rerun: "all"`.
    """
    analysis = synth_sensitivity_analysis
    status_dir = analysis.analysis_paths.analysis_dir / "_status"
    status_dir.mkdir(parents=True, exist_ok=True)
    upstream = "a_setup_complete.flag"
    in_axis = "c_run_tritonswmm_member-0_evt-x_complete.flag"
    for name in (upstream, in_axis):
        (status_dir / name).touch()
        (status_dir / (name + ".json")).touch()

    builder = analysis._workflow_builder
    spec = ResolvedForceRerunSpec(scope="all", tokens=(), stage="simulate", models=_ALL_MODELS)
    builder._delete_flags_for_force_rerun(spec)

    # In-axis: deleted, with its sidecar.
    assert not (status_dir / in_axis).exists()
    assert not (status_dir / (in_axis + ".json")).exists()
    # Upstream of the axis: SURVIVES. This is the assertion that would catch a regression
    # to the bare-glob behaviour, which is why it replaces the old one rather than the old
    # one simply being deleted.
    assert (status_dir / upstream).exists()
    assert (status_dir / (upstream + ".json")).exists()


@pytest.mark.contract("status-flag-writes-and-force-rerun")
def test_override_force_rerun_clears_processing_log_outputs(golden_sensitivity_analysis):
    """After override_force_rerun, the per-scenario per-model log
    processing_log.outputs MUST be cleared so _already_written returns False.

    Per cleanup-rerun-delete-redesign Phase 4 + B-mechanism. Without this
    invalidation, the runner subprocess re-fires (flags deleted) but
    every _export_* early-returns -> fresh flags + stale outputs.
    """
    from hhemt.scenario import TRITONSWMM_scenario

    sensitivity = golden_sensitivity_analysis.sensitivity
    analysis = sensitivity.experiment

    # Identify the first member_id and capture pre-invalidation log state.
    first_member_id = next(iter(sensitivity.members.keys()))
    sub = sensitivity.members[first_member_id]
    scen = TRITONSWMM_scenario(0, sub)
    model_type = scen.run.model_types_enabled[0]
    log_before = scen.get_log(model_type)
    assert len(log_before.processing_log.outputs) > 0, "expected at least one processing-log entry after completed run"

    # Invoke the force-rerun helper directly (no Snakemake side effects).
    analysis._apply_force_rerun({"sa_id": [first_member_id]})

    # Re-read the log from disk to confirm invalidation persisted.
    scen2 = TRITONSWMM_scenario(0, sub)
    log_after = scen2.get_log(model_type)
    assert log_after.processing_log.outputs == {}, (
        f"expected empty processing_log.outputs after force-rerun; got {list(log_after.processing_log.outputs.keys())}"
    )


@pytest.mark.contract("status-flag-writes-and-force-rerun")
def test_override_force_rerun_does_not_clear_other_member_processing_log(golden_sensitivity_analysis):
    """force_rerun={"sa_id":[<first>]} MUST NOT touch other member's processing log."""
    from hhemt.scenario import TRITONSWMM_scenario

    sensitivity = golden_sensitivity_analysis.sensitivity
    analysis = sensitivity.experiment
    member_ids = list(sensitivity.members.keys())
    if len(member_ids) < 2:
        import pytest as _pytest

        _pytest.skip("requires >= 2 members for cross-member isolation check")

    target_member, other_member = member_ids[0], member_ids[1]
    other_sub = sensitivity.members[other_member]
    other_scen = TRITONSWMM_scenario(0, other_sub)
    other_model_type = other_scen.run.model_types_enabled[0]
    other_log_before = dict(other_scen.get_log(other_model_type).processing_log.outputs)

    analysis._apply_force_rerun({"sa_id": [target_member]})

    other_scen2 = TRITONSWMM_scenario(0, other_sub)
    other_log_after = dict(other_scen2.get_log(other_model_type).processing_log.outputs)
    assert other_log_before == other_log_after, (
        f"member_{other_member}'s processing_log.outputs MUST be unchanged when "
        f"force-rerun targets member_{target_member} only"
    )


@pytest.mark.contract("status-flag-writes-and-force-rerun")
def test_override_force_rerun_event_iloc_invalidates_only_named_events(golden_multisim_analysis):
    """Non-sensitivity force-rerun: event_iloc=[1] invalidates the named event's
    log but leaves the other event_iloc untouched."""
    from hhemt.scenario import TRITONSWMM_scenario

    analysis = golden_multisim_analysis
    n_sims = len(analysis.df_sims)
    if n_sims < 2:
        import pytest as _pytest

        _pytest.skip("requires >= 2 sims for cross-event isolation check")

    target_iloc = 1
    other_iloc = 0
    target_scen = TRITONSWMM_scenario(target_iloc, analysis)
    other_scen = TRITONSWMM_scenario(other_iloc, analysis)
    model_type = target_scen.run.model_types_enabled[0]
    other_log_before = dict(other_scen.get_log(model_type).processing_log.outputs)

    analysis._apply_force_rerun({"event_iloc": [target_iloc]})

    target_scen2 = TRITONSWMM_scenario(target_iloc, analysis)
    other_scen2 = TRITONSWMM_scenario(other_iloc, analysis)
    target_log_after = target_scen2.get_log(model_type).processing_log.outputs
    other_log_after = dict(other_scen2.get_log(model_type).processing_log.outputs)
    assert target_log_after == {}, (
        f"target event_iloc={target_iloc} log must be invalidated; got {list(target_log_after.keys())}"
    )
    assert other_log_before == other_log_after, f"non-target event_iloc={other_iloc} log must be unchanged"
