"""Schema-level tests for the toolkit's configuration models.

A malformed config should fail when it is loaded, with the offending field named,
rather than hours later inside a workflow. These tests build minimal system,
analysis, report and synthetic-experiment configs in memory and assert which values
load, how they are normalized, and which are refused. Beside the config models they
cover the reporting-set registry and how its sets compose, the category-sort
comparator the report surgery writes into the rendered HTML, and the default Globus
exclude list. No test here compiles or runs a solver.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from hhemt.config.analysis import analysis_config
from hhemt.config.loaders import load_system_config_from_dict
from hhemt.config.synthetic_experiment import synthetic_experiment_config
from hhemt.config.system import system_config
from tests.fixtures.surface_stanza import surface_stanza


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("test")
    return path


def _minimal_system_config_dict(tmp_path: Path) -> dict:
    system_dir = tmp_path / "system"
    # Not what makes this dict validate: system_directory is a toolkit-owned output
    # and is exempt from the load-time existence check (test_toolkit_owned_output_*
    # below validates it absent). Not established: whether any importer of this
    # helper relies on the directory existing, so the mkdir stays.
    system_dir.mkdir(parents=True, exist_ok=True)
    # A shapefile input is a set of files: the emit and the ingest refuse a .shp with no .shx or .dbf beside it, so the
    # stand-in carries the two a read needs (content is never opened here).
    _touch(tmp_path / "inputs" / "watershed.shx")
    _touch(tmp_path / "inputs" / "watershed.dbf")
    return {
        "system_directory": str(system_dir),
        "watershed_gis_polygon": str(_touch(tmp_path / "inputs" / "watershed.shp")),
        "surface_preparation": surface_stanza(str(_touch(tmp_path / "inputs" / "dem.tif")), horizontal_epsg=4326),
        "SWMM_model": str(_touch(tmp_path / "inputs" / "model.inp")),
        "TRITONSWMM_software_directory": str(tmp_path / "triton"),
        "TRITONSWMM_git_URL": "https://example.com/triton.git",
        "SWMM_git_URL": "https://example.com/swmm.git",
        "toggle_use_swmm_for_hydrology": False,
        "toggle_use_constant_mannings": True,
        "target_dem_resolution": 5.0,
        "constant_mannings": 0.05,
        "crs": {"horizontal_epsg": 4326, "vertical_epsg": 5703},
    }


def _minimal_analysis_config_dict(tmp_path: Path) -> dict:
    return {
        "analysis_id": "analysis_01",
        # The model selection is the analysis's adapter list (ADR-4); one key is enough here.
        "adapter_keys": ["tritonswmm"],
        "hhemt_sha": "0" * 40,  # schema-only tests; never compared to a running identity
        "weather_event_indices": ["event_id"],
        "weather_timeseries": str(_touch(tmp_path / "inputs" / "weather.nc")),
        "weather_time_series_timestep_dimension_name": "timestep",
        "weather_time_series_spatial_mean_rainfall_datavar": "RG_synth",
        "rainfall_units": "mm/hr",
        "run_mode": "serial",
        "multi_sim_run_method": "local",
        "toggle_sensitivity_analysis": False,
        "toggle_external_boundaries": False,
        "weather_events_to_simulate": str(_touch(tmp_path / "inputs" / "events.csv")),
        "manhole_diameter": 1.0,
        "manhole_loss_coefficient": 0.1,
        "hydraulic_timestep_s": 1.0,
        "TRITON_courant_number": 0.5,
        "TRITON_hextra_m": 0.001,
        "TRITON_reporting_timestep_s": 60,
        "open_boundaries": 1,
        "report": {},
        "clear_raw": "none",
        "toggle_consolidate_timeseries": True,
        "timeseries_keep_triton_gridded": None,
        "force_rerun": "none",
    }


_SEVEN_CC_LICENSES = (
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "CC-BY-NC-4.0",
    "CC-BY-NC-SA-4.0",
    "CC-BY-ND-4.0",
    "CC-BY-NC-ND-4.0",
)


def test_analysis_config_dataset_license_is_optional_and_one_of_seven(tmp_path: Path):
    """Property: the dataset license has NO default and accepts exactly the seven CC licenses.

    Class: a config that omits the field, every one of the seven values, and every value
    outside them. Why required: a license is needed only to publish, so an omitted one must
    load as None rather than as a license nobody chose, and an unknown id must fail at load
    rather than at deposit. Killed by: a default of any license (the omitted case reads that
    license, not None), or a vocabulary missing or adding a member. Second correct
    implementation under which this still passes: the same seven declared as a separate
    Literal alias referenced by the field.
    """
    cfg = _minimal_analysis_config_dict(tmp_path)
    assert "dataset_license" not in cfg
    assert analysis_config.model_validate(cfg).dataset_license is None
    for spdx in _SEVEN_CC_LICENSES:
        cfg["dataset_license"] = spdx
        assert analysis_config.model_validate(cfg).dataset_license == spdx
    cfg["dataset_license"] = "MIT"
    with pytest.raises(ValidationError):
        analysis_config.model_validate(cfg)


def test_system_config_forbids_unknown_keys(tmp_path: Path):
    cfg = _minimal_system_config_dict(tmp_path)
    cfg["unexpected_extra"] = "should fail"

    with pytest.raises(ValidationError, match="extra_forbidden"):
        load_system_config_from_dict(cfg)


def test_system_config_explicit_toggle_dependency(tmp_path: Path):
    cfg = _minimal_system_config_dict(tmp_path)
    cfg["toggle_use_constant_mannings"] = True
    cfg["constant_mannings"] = None

    with pytest.raises(ValidationError, match="constant_mannings"):
        system_config.model_validate(cfg)


@pytest.mark.parametrize("limit", [0.0, -1.0])
def test_system_config_refuses_a_top_inlet_burial_limit_that_is_not_positive(tmp_path: Path, limit: float):
    cfg = _minimal_system_config_dict(tmp_path)
    cfg["hecras_pipe_top_inlet_burial_limit_m"] = limit

    with pytest.raises(ValidationError, match="hecras_pipe_top_inlet_burial_limit_m must be a positive finite depth"):
        load_system_config_from_dict(cfg)


def test_system_config_accepts_a_positive_top_inlet_burial_limit_and_leaves_it_unset_by_default(tmp_path: Path):
    cfg = _minimal_system_config_dict(tmp_path)
    assert load_system_config_from_dict(cfg).hecras_pipe_top_inlet_burial_limit_m is None
    cfg["hecras_pipe_top_inlet_burial_limit_m"] = 1.0
    assert load_system_config_from_dict(cfg).hecras_pipe_top_inlet_burial_limit_m == 1.0


def test_system_config_refuses_a_burial_exemption_listed_twice(tmp_path: Path):
    cfg = _minimal_system_config_dict(tmp_path)
    cfg["hecras_pipe_top_inlet_burial_limit_m"] = 1.0
    cfg["hecras_pipe_top_inlet_burial_exempt_nodes"] = ["P1", "P2", "P1"]

    with pytest.raises(
        ValidationError, match=r"hecras_pipe_top_inlet_burial_exempt_nodes lists \['P1'\] more than once"
    ):
        load_system_config_from_dict(cfg)


def test_system_config_refuses_burial_exemptions_without_a_burial_limit(tmp_path: Path):
    cfg = _minimal_system_config_dict(tmp_path)
    cfg["hecras_pipe_top_inlet_burial_exempt_nodes"] = ["P1"]

    with pytest.raises(ValidationError, match="hecras_pipe_top_inlet_burial_limit_m is unset"):
        load_system_config_from_dict(cfg)


def test_system_config_accepts_burial_exemptions_with_a_burial_limit_and_defaults_to_none(tmp_path: Path):
    cfg = _minimal_system_config_dict(tmp_path)
    assert load_system_config_from_dict(cfg).hecras_pipe_top_inlet_burial_exempt_nodes == []
    cfg["hecras_pipe_top_inlet_burial_limit_m"] = 1.0
    cfg["hecras_pipe_top_inlet_burial_exempt_nodes"] = ["P1", "P2"]
    assert load_system_config_from_dict(cfg).hecras_pipe_top_inlet_burial_exempt_nodes == ["P1", "P2"]


def test_analysis_config_explicit_toggle_dependency(tmp_path: Path):
    cfg = _minimal_analysis_config_dict(tmp_path)
    cfg["toggle_external_boundaries"] = True

    with pytest.raises(ValidationError, match="external_boundary_gis"):
        analysis_config.model_validate(cfg)


# ---------------------------------------------------------------------------
# report_config schema validation, and the run-entry checks that tie its
# sensitivity block to the sensitivity CSV
# ---------------------------------------------------------------------------


def _write_report_yaml(path: Path, body: str) -> Path:
    path.write_text(body)
    return path


def test_report_config_loads_default(tmp_path: Path):
    from hhemt.config.loaders import yaml_to_model
    from hhemt.config.report import report_config

    yaml_path = _write_report_yaml(
        tmp_path / "report.yaml",
        "figure_defaults:\n  dpi: 120\n",
    )
    cfg = yaml_to_model(yaml_path, report_config)
    assert cfg.figure_defaults.dpi == 120
    assert cfg.sensitivity is None


def test_report_config_rejects_unknown_field(tmp_path: Path):
    """An unknown report key fails at load (`extra='forbid'`) rather than being
    silently ignored, so a misspelled key such as `system-map` is caught."""
    from hhemt.config.loaders import yaml_to_model
    from hhemt.config.report import report_config

    yaml_path = _write_report_yaml(
        tmp_path / "report.yaml",
        "system-map:\n  target_epsg: 4326\n",  # hyphen, not underscore
    )
    from hhemt.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="extra_forbidden") as excinfo:
        yaml_to_model(yaml_path, report_config)
    assert isinstance(excinfo.value.__cause__, ValidationError)


def test_report_config_sensitivity_missing_independent_vars(tmp_path: Path):
    from hhemt.config.loaders import yaml_to_model
    from hhemt.config.report import report_config

    yaml_path = _write_report_yaml(
        tmp_path / "report.yaml",
        "sensitivity:\n  mode: benchmarking\n",  # missing independent_vars
    )
    from hhemt.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="independent_vars"):
        yaml_to_model(yaml_path, report_config)


def test_validate_sensitivity_independent_vars_missing_columns(tmp_path: Path):
    import pandas as pd

    from hhemt.config.report import (
        SensitivityReportConfig,
        report_config,
        validate_sensitivity_independent_vars,
    )
    from hhemt.exceptions import ConfigurationError

    csv_path = tmp_path / "member.csv"
    pd.DataFrame({"n_omp_threads": [1, 2], "run_mode": ["serial", "parallel"]}).to_csv(csv_path, index=False)
    cfg = report_config(sensitivity=SensitivityReportConfig(independent_vars=["n_omp_threads", "missing_col"]))
    with pytest.raises(ConfigurationError) as exc:
        validate_sensitivity_independent_vars(cfg, csv_path)
    assert "missing_col" in str(exc.value)


def test_validate_sensitivity_independent_vars_charset(tmp_path: Path):
    """An independent_vars name outside the Snakemake-wildcard-safe charset (here one
    containing a space) is refused, because each name is substituted into the
    `independent_var` Snakemake wildcard."""
    import pandas as pd

    from hhemt.config.report import (
        SensitivityReportConfig,
        report_config,
        validate_sensitivity_independent_vars,
    )
    from hhemt.exceptions import ConfigurationError

    csv_path = tmp_path / "member.csv"
    pd.DataFrame({"bad name": [1, 2]}).to_csv(csv_path, index=False)
    cfg = report_config(sensitivity=SensitivityReportConfig(independent_vars=["bad name"]))
    with pytest.raises(ConfigurationError, match="charset"):
        validate_sensitivity_independent_vars(cfg, csv_path)


def test_validate_sensitivity_fails_when_block_missing_but_csv_present(tmp_path: Path):
    """A sensitivity CSV with no sensitivity block in the report config raises."""
    from hhemt.config.report import (
        report_config,
        validate_sensitivity_independent_vars,
    )
    from hhemt.exceptions import ConfigurationError

    csv_path = tmp_path / "member.csv"
    csv_path.write_text("col\n1\n")
    cfg = report_config()  # no sensitivity block
    with pytest.raises(ConfigurationError, match="must be set"):
        validate_sensitivity_independent_vars(cfg, csv_path)


def test_validate_sensitivity_fails_when_block_present_but_no_csv(tmp_path: Path):
    from hhemt.config.report import (
        SensitivityReportConfig,
        report_config,
        validate_sensitivity_independent_vars,
    )
    from hhemt.exceptions import ConfigurationError

    cfg = report_config(sensitivity=SensitivityReportConfig(independent_vars=["col"]))
    with pytest.raises(ConfigurationError, match="no sensitivity CSV path"):
        validate_sensitivity_independent_vars(cfg, None)


def test_test_reference_report_scoping_passes_and_guard_intact():
    """analysis.test()'s _test/ reference scopes the inherited benchmarking report
    block (sensitivity=None, reporting_set='default'), so a non-sensitivity single
    run passes validate_active_reporting_set -- WHILE the validator's real
    sensitivity-config<->sensitivity-analysis guard still fires for an UN-scoped
    benchmarking report on a non-sensitivity run.

    This pins, at the validator layer, the overlay-scoping recipe in
    TRITONSWMM_analysis._build_test_analyses: it nulls report.sensitivity and
    resets report.reporting_set to the 'default' sentinel for the reference member.
    """
    from hhemt.config.report import (
        SensitivityReportConfig,
        report_config,
        validate_active_reporting_set,
    )
    from hhemt.exceptions import ConfigurationError

    # Unscoped: a member cfg inherits the sensitivity master's report block verbatim
    # onto a non-sensitivity reference (explicit benchmarking-validator reporting_set
    # + a sensitivity: benchmarking block). The guard must still fire here, because the
    # scoping lives in the overlay recipe and not in the validator: a validator
    # carve-out that let this pass would also pass a genuinely misconfigured run.
    unscoped = report_config(
        reporting_set="benchmarking",
        sensitivity=SensitivityReportConfig(independent_vars=["n_devices"]),
    )
    # MOVED REFERENT: this match= string was written against
    # validate_sensitivity_independent_vars. validate_active_reporting_set now
    # compares the selected set's declared shape with the analysis shape FIRST, and
    # a benchmarking set (shape "sensitivity") on a non-sensitivity run fails that
    # comparison, so the literal is now produced by the shape branch. The test still
    # calls validate_active_reporting_set; only the branch producing this literal
    # moved. Recorded so this assertion is not read as still exercising
    # validate_sensitivity_independent_vars.
    with pytest.raises(ConfigurationError, match="not a sensitivity analysis"):
        validate_active_reporting_set(unscoped, is_sensitivity=False, sensitivity_csv_path=None)

    # Scoped state: the overlay-scoping recipe nulls sensitivity and resets
    # reporting_set to the 'default' sentinel. A non-sensitivity reference then
    # resolves to the standard set and passes validation.
    scoped = report_config.model_validate({**unscoped.model_dump(), "sensitivity": None, "reporting_set": "default"})
    resolved = validate_active_reporting_set(scoped, is_sensitivity=False, sensitivity_csv_path=None)
    assert resolved.name == "default"


# ---------------------------------------------------------------------------
# Named reporting sets: the registry, the reporting_set selector, and how a
# selection resolves and is validated
# ---------------------------------------------------------------------------


def test_reporting_sets_registry_imports_cleanly():
    """Registry smoke (no import cycle): REPORTING_SETS holds exactly the
    shipped sets and benchmarking carries its run-entry validator key."""
    from hhemt.report_renderers._reporting_sets import (
        REPORTING_SETS,
        get_reporting_set,
    )

    # Exact-set equality (NOT a subset check) so an accidental registry member
    # still fails. `combined` (the cross-experiment report), `compute-sensitivity`
    # (the in-report compute-sensitivity EDA), `dem-resolution` (the four-figure
    # DEM-resolution EDA family) and `b4b` (the raw-output byte-for-byte
    # comparison family) are shipped, exercised sets; the assertion simply trailed
    # their landing.
    assert set(REPORTING_SETS) == {
        "default",
        "benchmarking",
        "sensitivity",
        "combined",
        "compute_sensitivity",
        "dem_resolution",
        "compute_config_byte_identity",
        "model_selection",
    }
    assert get_reporting_set("benchmarking").validator_key == "benchmarking"
    assert get_reporting_set("default").validator_key == "none"


def test_reporting_set_field_defaults_to_default():
    from hhemt.config.report import report_config

    # The default is the one-element list ["default"] (the sentinel), and the
    # field_validator keeps every accepted value in that list form.
    assert report_config().reporting_set == ["default"]


def test_reporting_set_field_normalizes_a_bare_string_to_a_list():
    """A bare string is coerced to a one-element list.

    A fix that only rejected bad lists and passed every other value through would
    pass every list arm and fail here, which is why this arm, and not a two-name
    list, is the one that tells the two apart.
    """
    from hhemt.config.report import report_config

    assert report_config(reporting_set="benchmarking").reporting_set == ["benchmarking"]


def test_reporting_set_field_preserves_member_order():
    """The ORDER arm. First-appearance order determines renderer merge order, so a
    normalization through sorted(set(...)) is wrong and is indistinguishable from a
    correct one on every other arm in this file."""
    from hhemt.config.report import report_config

    IN_A = ["dem_resolution", "compute_sensitivity"]
    IN_B = ["compute_sensitivity", "dem_resolution"]
    a = report_config(reporting_set=IN_A).reporting_set
    b = report_config(reporting_set=IN_B).reporting_set
    assert a == IN_A
    assert b == IN_B
    # The two inputs are the same multiset in two different orders, so every
    # order-insensitive normalization returns one list for both, and the two equality
    # assertions above then catch it. Guarded here rather than asserted about the
    # results, because an inequality between the results is entailed by those two
    # assertions and cannot fail, while an edit to these two literals can silently
    # make this test assert nothing.
    assert sorted(IN_A) == sorted(IN_B)
    assert IN_A != IN_B


def test_resolve_active_reporting_set_sentinel_resolution():
    """The 'default' sentinel resolves to 'sensitivity' for sensitivity
    analyses and to the standard 'default' set otherwise (CSV-free)."""
    from hhemt.config.report import (
        report_config,
        resolve_active_reporting_set,
    )

    cfg = report_config()  # reporting_set == ["default"]
    assert resolve_active_reporting_set(cfg, is_sensitivity=False).name == "default"
    assert resolve_active_reporting_set(cfg, is_sensitivity=True).name == "sensitivity"


def test_resolve_active_reporting_set_explicit_value_taken_verbatim():
    from hhemt.config.report import (
        report_config,
        resolve_active_reporting_set,
    )

    cfg = report_config(reporting_set="benchmarking")
    # Explicit value is honored regardless of is_sensitivity.
    assert resolve_active_reporting_set(cfg, is_sensitivity=False).name == "benchmarking"


def test_resolve_active_reporting_set_unknown_raises():
    """An unknown reporting_set raises ConfigurationError naming the
    registered sets (CSV-free resolver; this is what the render-path fail-soft
    catches before degrading to 'default')."""
    from hhemt.config.report import (
        report_config,
        resolve_active_reporting_set,
    )
    from hhemt.exceptions import ConfigurationError

    cfg = report_config(reporting_set="does_not_exist")
    with pytest.raises(ConfigurationError) as exc:
        resolve_active_reporting_set(cfg, is_sensitivity=False)
    msg = str(exc.value)
    assert "does_not_exist" in msg
    assert "benchmarking" in msg and "default" in msg  # registered sets named


# --- resolve_reporting_set_names: the shared name-taking helper ---
#
# resolve_active_reporting_set above is now a thin config-object wrapper over
# this helper. The helper exists so raw-dict callers -- specifically the bundle
# Snakefile harvest, which holds a yaml.safe_load'd cfg_analysis and no
# report_config -- share ONE implementation of the sentinel-plus-validation rule
# instead of reimplementing the sentinel half and silently dropping validation.


def test_resolve_reporting_set_names_sentinel_matches_config_object_path():
    """The helper and its config-object wrapper agree on the sentinel."""
    from hhemt.config.report import (
        report_config,
        resolve_active_reporting_set,
        resolve_reporting_set_names,
    )

    cfg = report_config()  # reporting_set == ["default"]
    for is_sensitivity in (False, True):
        assert resolve_reporting_set_names("default", is_sensitivity=is_sensitivity) == (
            resolve_active_reporting_set(cfg, is_sensitivity=is_sensitivity).name,
        )


# ---------------------------------------------------------------------------
# The four spellings of an ABSENT report.reporting_set, held once so the
# resolver-side and model-side oracles below cannot drift apart: the property
# under test is that both entry points treat every absent form as the 'default'
# sentinel.
#
#   None  -- a blank YAML scalar, and what `_report.get("reporting_set")`
#            returns at the three bundle-harvest call sites when the key is
#            absent.
#   ""    -- an explicitly-blank YAML scalar.
#   []    -- an explicitly-empty YAML sequence.
#   ()    -- not reachable from YAML; it is reachable from the resolver's
#            published signature, which admits tuple[str, ...]. The model's
#            mode="before" field validator in config/report.py also receives ()
#            as-is and treats it as absent by membership in
#            ABSENT_REPORTING_SET_FORMS. Kept so both entry points are pinned on it.
# ---------------------------------------------------------------------------
_ABSENT_FORMS = (None, "", [], ())
_ABSENT_IDS = ("none", "empty-string", "empty-list", "empty-tuple")

# The sentinel's two resolutions. Keyed by is_sensitivity so a mutant that
# hardcodes either arm is red in exactly one column.
_SENTINEL_NAME = {False: "default", True: "sensitivity"}


@pytest.mark.parametrize("is_sensitivity", [False, True], ids=["main", "sensitivity"])
@pytest.mark.parametrize("absent", _ABSENT_FORMS, ids=_ABSENT_IDS)
def test_resolve_reporting_set_names_treats_none_and_empty_as_the_sentinel(absent, is_sensitivity):
    """Raw-resolver half: all four absent forms take the sentinel path."""
    from hhemt.config.report import resolve_reporting_set_names

    assert resolve_reporting_set_names(absent, is_sensitivity=is_sensitivity) == (_SENTINEL_NAME[is_sensitivity],)


@pytest.mark.parametrize("is_sensitivity", [False, True], ids=["main", "sensitivity"])
@pytest.mark.parametrize("absent", _ABSENT_FORMS, ids=_ABSENT_IDS)
def test_absent_reporting_set_resolves_to_the_sentinel_through_the_model(absent, is_sensitivity):
    """Config-model half -- the entry point a user's YAML actually takes.

    Asserted on the RESOLVED set name only. The stored value is pinned separately,
    by test_reporting_set_field_treats_every_absent_form_as_the_default below, so
    this oracle covers the resolution and that one the storage.
    """
    from hhemt.config.report import report_config, resolve_active_reporting_set

    cfg = report_config(reporting_set=absent)
    assert resolve_active_reporting_set(cfg, is_sensitivity=is_sensitivity).name == (_SENTINEL_NAME[is_sensitivity])


@pytest.mark.parametrize("is_sensitivity", [False, True], ids=["main", "sensitivity"])
def test_omitted_reporting_set_resolves_to_the_sentinel_through_the_model(is_sensitivity):
    """The reference the four forms above are claimed EQUAL to.

    Not a case of that parametrize: an omitted field takes its value from the Field
    default (["default"]) rather than from the caller. That value still passes
    through the mode="before" normalization, because the field sets
    validate_default=True, so what this pins is that the default itself takes the
    sentinel path.
    """
    from hhemt.config.report import report_config, resolve_active_reporting_set

    cfg = report_config()
    assert resolve_active_reporting_set(cfg, is_sensitivity=is_sensitivity).name == (_SENTINEL_NAME[is_sensitivity])


@pytest.mark.parametrize("falsy", [0, set()], ids=["zero", "empty-set"])
def test_falsy_reporting_set_is_a_type_error_at_the_resolver(falsy):
    """The absent forms must not be recognised by TRUTHINESS.

    The guard under test is membership in ABSENT_REPORTING_SET_FORMS, which
    compares by `==`. 0 == False == 0.0, so membership cannot tell those three
    apart and 0 stands for all of them. set() stands for the falsy containers that
    are neither a str, a list nor a tuple, which the resolver's type check refuses.
    A truthiness test (`if not value:`) would take both as absent.
    """
    from hhemt.config.report import resolve_reporting_set_names
    from hhemt.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError):
        resolve_reporting_set_names(falsy, is_sensitivity=False)


@pytest.mark.parametrize("falsy", [0, 0.0], ids=["zero", "zero-float"])
def test_falsy_scalar_reporting_set_is_rejected_by_the_model(falsy):
    """Same guard at the model, restricted to the SCALAR class.

    The non-scalar falsy forms (set(), {}, b"") are also refused at the model, and
    test_reporting_set_field_refuses_a_falsy_non_selection below pins them there.
    """
    from hhemt.config.report import report_config

    with pytest.raises(ValidationError):
        report_config(reporting_set=falsy)


def test_resolve_reporting_set_names_takes_non_default_verbatim():
    """A non-sentinel name is honored regardless of is_sensitivity."""
    from hhemt.config.report import resolve_reporting_set_names

    for is_sensitivity in (False, True):
        assert resolve_reporting_set_names("dem_resolution", is_sensitivity=is_sensitivity) == ("dem_resolution",)


def test_resolve_reporting_set_names_unknown_raises_naming_the_requested_value():
    """The VALIDATION half -- the property the bundle path had lost.

    The message must name the value the CALLER supplied, not just the resolved
    one, so a typo is greppable in the error.
    """
    from hhemt.config.report import resolve_reporting_set_names
    from hhemt.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError) as exc:
        resolve_reporting_set_names("dem-resolutoin", is_sensitivity=True)
    msg = str(exc.value)
    assert "reporting_set" in msg
    assert "dem-resolutoin" in msg
    assert "dem_resolution" in msg  # registered sets named


def test_resolve_reporting_set_names_fences_the_sentinel_in_a_list():
    """'default' cannot be listed alongside another set -- it is a
    sentinel that resolves by analysis shape, so it has no meaning as one member
    of a composition."""
    from hhemt.config.report import resolve_reporting_set_names
    from hhemt.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError) as exc:
        resolve_reporting_set_names(["default", "dem_resolution"], is_sensitivity=False)
    msg = str(exc.value)
    assert "default" in msg
    assert "dem_resolution" in msg


def test_compose_single_name_returns_registry_object():
    """A one-name composition returns the registered object itself, not a copy, so
    a single-set selection cannot differ from the registered set in any field."""
    from hhemt.report_renderers._reporting_sets import (
        REPORTING_SETS,
        compose_reporting_sets,
    )

    for name in REPORTING_SETS:
        assert compose_reporting_sets([name]) is REPORTING_SETS[name]


def test_validate_composed_disabled_renderers_accepts_a_key_only_one_member_carries():
    """disabled_renderers is checked against the COMPOSED key set, not per member:
    a key valid in member 2 must not raise against member 1."""
    from hhemt.config.report import (
        report_config,
        validate_active_reporting_set,
    )

    cfg = report_config(
        reporting_set=["sensitivity", "compute_sensitivity"],
        disabled_renderers=["eda_compute_sensitivity"],
    )
    active = validate_active_reporting_set(
        cfg,
        is_sensitivity=True,
        sensitivity_csv_path=None,
        varied_axes=frozenset({"n_omp_threads"}),
    )
    assert active.name == "sensitivity+compute_sensitivity"


def test_validate_active_reporting_set_unknown_raises():
    """validate_active_reporting_set surfaces the same unknown-set error
    at run-entry."""
    from hhemt.config.report import (
        report_config,
        validate_active_reporting_set,
    )
    from hhemt.exceptions import ConfigurationError

    cfg = report_config(reporting_set="nope")
    with pytest.raises(ConfigurationError, match="nope"):
        validate_active_reporting_set(cfg, is_sensitivity=False, sensitivity_csv_path=None)


def test_validate_active_reporting_set_benchmarking_delegates_csv(tmp_path: Path):
    """The 'benchmarking' set's validator_key routes run-entry validation to
    validate_sensitivity_independent_vars — a missing CSV column raises."""
    import pandas as pd

    from hhemt.config.report import (
        SensitivityReportConfig,
        report_config,
        validate_active_reporting_set,
    )
    from hhemt.exceptions import ConfigurationError

    csv_path = tmp_path / "member.csv"
    pd.DataFrame({"n_omp_threads": [1, 2]}).to_csv(csv_path, index=False)
    cfg = report_config(
        reporting_set="benchmarking",
        sensitivity=SensitivityReportConfig(independent_vars=["n_omp_threads", "missing_col"]),
    )
    # Named explicitly: the "default" sentinel now resolves to "sensitivity" on a
    # sensitivity analysis, whose validator_key is "none", so only an explicit
    # "benchmarking" selection reaches the CSV check this test exercises.
    with pytest.raises(ConfigurationError, match="missing_col"):
        validate_active_reporting_set(
            cfg,
            is_sensitivity=True,
            sensitivity_csv_path=csv_path,
            varied_axes=frozenset({"n_omp_threads"}),
        )


def test_validate_active_reporting_set_returns_the_composed_set(tmp_path: Path):
    """Happy path: an explicit 'benchmarking' selection on a sensitivity analysis whose
    independent_vars all match the CSV returns that SET. A one-name selection
    composes to the registered object ITSELF, so the selection cannot differ from
    the registered set in any field."""
    import pandas as pd

    from hhemt.config.report import (
        SensitivityReportConfig,
        report_config,
        validate_active_reporting_set,
    )
    from hhemt.report_renderers._reporting_sets import REPORTING_SETS

    csv_path = tmp_path / "member.csv"
    pd.DataFrame({"n_omp_threads": [1, 2]}).to_csv(csv_path, index=False)
    cfg = report_config(
        reporting_set="benchmarking",
        sensitivity=SensitivityReportConfig(independent_vars=["n_omp_threads"]),
    )
    active = validate_active_reporting_set(
        cfg,
        is_sensitivity=True,
        sensitivity_csv_path=csv_path,
        varied_axes=frozenset({"n_omp_threads"}),
    )
    assert active.name == "benchmarking"
    assert active is REPORTING_SETS["benchmarking"]


def test_composition_preserves_first_appearance_order():
    """Composed order is pinned by nothing else in this file.

    Every other order assertion stops at the field or resolver layer, and the
    composed-set emission check in test_synth_05_sensitivity_analysis_with_snakemake.py
    compares rule-name SETS, so compose_reporting_sets could emit its merged templates
    reversed or sorted and every other assertion would stay green.

    Asserted over the TEMPLATE sequence, not the builder_key sequence: for this pair
    the builder_key sequences are IDENTICAL in both orders because both members carry
    the same ten keys, so a builder_key assertion is red on correct code.

    And asserted by RELATIVE POSITION, not by a total or an offset. `len(ab) == 15`
    and `ab[-5]` are both true today and both go red on correct code the moment either
    EDA family gains a template.
    """
    from hhemt.report_renderers._reporting_sets import REPORTING_SETS, compose_reporting_sets

    def _t(s):
        return [t.rule_name for sel in s.renderer_selection for t in sel.rule_spec_template]

    A, B = REPORTING_SETS["dem_resolution"], REPORTING_SETS["compute_sensitivity"]
    ab = _t(compose_reporting_sets(("dem_resolution", "compute_sensitivity")))
    ba = _t(compose_reporting_sets(("compute_sensitivity", "dem_resolution")))

    # Together these two kill a sorted- or set-based merge.
    assert ab != ba, "composition is order-insensitive"
    assert set(ab) == set(ba), "the two orders must carry the same templates"

    a_only = [n for n in ab if n in set(_t(A)) - set(_t(B))]
    b_only = [n for n in ab if n in set(_t(B)) - set(_t(A))]
    assert a_only and b_only, "the pair must have templates unique to each member"
    assert ab.index(a_only[0]) < ab.index(b_only[0])
    assert ba.index(b_only[0]) < ba.index(a_only[0])


def test_required_axes_derivation_matches_template_wildcards():
    """Every set's `required_axes` is EMPTY iff its selection carries no axis-wildcarded
    template. `required_axes` is derivable from the registry's own templates but stored
    by hand, so nothing else checks the two agree.

    SCOPE LIMIT, measured and recorded rather than implied: this is a biconditional on
    EMPTINESS only. It catches an `()` that silently becomes false when a set gains an
    axis-plotting figure. It catches NOTHING about a wrong NON-empty value -- swap
    `dem-resolution`'s `(("target_dem_resolution",),)` for the compute-config tuple and
    this test still passes, because both are non-empty. `dem-resolution` is in fact the
    set that proves the limit: its only axis wildcard is `independent_var`, inherited
    with `sensitivity_benchmarking`, while the axis it requires is a system-config field
    that no template is wildcarded on.

    Not established from this file: the failing direction. Violating registries can be
    derived with `dataclasses.replace` (a frozen dataclass blocks mutation, not
    derivation) -- for example a `sensitivity` set given the benchmarking axis figure
    while keeping its `()`, the exact regression this test exists to catch -- and three
    such registries were reported to make this assertion raise, but none is built here.
    """
    from hhemt.report_renderers._reporting_sets import REPORTING_SETS

    # member_id / event_id index the (member, event) product, not a sensitivity axis.
    non_axis = {"member_id", "event_id"}
    for name, rset in REPORTING_SETS.items():
        wildcards = {w for sel in rset.renderer_selection for tmpl in sel.rule_spec_template for w in tmpl.wildcards}
        has_axis_figure = bool(wildcards - non_axis)
        assert bool(rset.required_axes) == has_axis_figure, (
            f"reporting set {name!r}: required_axes={rset.required_axes!r} but its templates "
            f"carry axis wildcards {sorted(wildcards - non_axis)!r}. A set with an "
            f"axis-plotted figure must declare an axis requirement, and a set without one "
            f"must declare the empty tuple."
        )


# ---------------------------------------------------------------------------
# _react_surgery: the sidebar category order a reporting set threads into the
# rendered report's category sort comparator
# ---------------------------------------------------------------------------


def test_react_surgery_order_js_none_default_is_byte_identical():
    """The ORDER literal a caller gets when it passes no category_order is pinned
    verbatim, so a change to _react_surgery's module default -- which reorders the
    sidebar of every report rendered without an explicit order -- fails here.

    It does not equal the ORDER dict the comparator hardcoded before the order became
    configurable: that dict also ranked "Simulation Health (placeholder)" fifth, and
    the module default no longer carries that category.
    """
    from hhemt.report_renderers._react_surgery import (
        _DEFAULT_CATEGORY_ORDER,
        _order_js,
    )

    expected = (
        '{"Workflow Status": 1, "Errors and Warnings": 2, "Key Results": 3, '
        '"System Information": 4, "Per Simulation Results": 5}'
    )
    assert _order_js(_DEFAULT_CATEGORY_ORDER) == expected


def test_react_surgery_threads_config_driven_category_order():
    """A config-driven category_order produces a 1-indexed ORDER literal in the
    surgered comparator (not the alphabetical fallback)."""
    from hhemt.report_renderers._react_surgery import (
        apply_post_process_surgery,
    )

    html = "sort((a, b) => a.localeCompare(b))"
    custom_order = ["Key Results", "Workflow Status", "Errors and Warnings"]
    out = apply_post_process_surgery(html, category_order=custom_order)
    assert "a.localeCompare(b)" in out  # kept as the tie-breaker
    assert '"Key Results": 1' in out
    assert '"Workflow Status": 2' in out
    assert '"Errors and Warnings": 3' in out
    # The bare alphabetical comparator must be gone (config order applied).
    assert "(a, b) => a.localeCompare(b)" not in out


def test_react_surgery_none_default_matches_hardcoded_comparator():
    """Render regression: with category_order=None the surgered comparator embeds
    _react_surgery's module default order, the five-category standard sidebar order.
    This is the render-path observable for that default; the ORDER literal it pins is
    the one the test above pins at _order_js."""
    from hhemt.report_renderers._react_surgery import (
        apply_post_process_surgery,
    )

    html = "sort((a, b) => a.localeCompare(b))"
    out = apply_post_process_surgery(html)  # no category_order -> the module default order
    assert (
        '(a, b) => {const ORDER = {"Workflow Status": 1, "Errors and Warnings": 2, '
        '"Key Results": 3, "System Information": 4, '
        '"Per Simulation Results": 5}; '
        "const rank = k => ORDER[k] ?? ORDER[Object.keys(ORDER).find("
        "o => o.toLowerCase() === k.toLowerCase())] ?? 99; "
        "return rank(a) - rank(b) || a.localeCompare(b);}"
    ) in out


def test_report_artifacts_not_in_globus_exclude_patterns():
    """No default Globus exclude pattern may match a report artifact, so the default
    transfer carries the rendered report and its plots."""
    from hhemt.config.globus import DEFAULT_EXCLUDE_PATTERNS

    for bad in ("plots", "report", "analysis_report.html"):
        assert not any(bad in p for p in DEFAULT_EXCLUDE_PATTERNS), (
            f"{bad!r} would match an entry of DEFAULT_EXCLUDE_PATTERNS "
            f"{DEFAULT_EXCLUDE_PATTERNS}; report artifacts (plots, the report "
            "directory and analysis_report.html) must be included in the default Globus transfer."
        )


def test_pydantic_config_field_names_are_snakemake_wildcard_safe():
    """Every system_config and analysis_config field name MUST match
    `^[A-Za-z0-9_.]+$` so the prefixed-column overlay mechanism (which routes
    `system.{field}` / `analysis.{field}` cells into Snakemake wildcards) cannot
    silently break on a future field addition with a hyphen or other unsafe char.

    Developer-facing assertion against the codebase's Pydantic model schemas.
    Failure indicates a toolkit author has introduced a bad field name.
    """
    import re

    charset = re.compile(r"^[A-Za-z0-9_.]+$")
    offenders: list[str] = []
    for model_name, model in [
        ("system_config", system_config),
        ("analysis_config", analysis_config),
    ]:
        for field_name in model.model_fields:
            if not charset.match(field_name):
                offenders.append(f"{model_name}.{field_name}")
    assert not offenders, (
        f"Pydantic field names outside Snakemake-wildcard-safe charset "
        f"^[A-Za-z0-9_.]+$ (toolkit author defect, not a user-config issue): "
        f"{offenders}."
    )


# ---------------------------------------------------------------------------
# clear_raw and force_rerun (raw-output cleanup and forced reruns), and the
# in-flight wait bound
# ---------------------------------------------------------------------------


def test_clear_raw_defaults_to_none(tmp_path: Path):
    """Loading an analysis_config without `clear_raw` takes the default 'all' (D24 (a)).

    The node keeps its historical name so the chunk gate's credit follows it; the default it pins is no longer
    'none'. Must-fire control: an explicit 'none' loads as 'none'.
    """
    cfg = _minimal_analysis_config_dict(tmp_path)
    del cfg["clear_raw"]
    loaded = analysis_config.model_validate(cfg)
    assert loaded.clear_raw == "all"
    cfg["clear_raw"] = "none"
    assert analysis_config.model_validate(cfg).clear_raw == "none"


def test_force_rerun_defaults_to_none(tmp_path: Path):
    """Loading an analysis_config without `force_rerun` defaults to 'none' (re-run nothing)."""
    cfg = _minimal_analysis_config_dict(tmp_path)
    del cfg["force_rerun"]
    loaded = analysis_config.model_validate(cfg)
    assert loaded.force_rerun.subject == "none"


@pytest.mark.parametrize(
    "value",
    ["all", "none", ["tritonswmm"], ["triton", "swmm"], ["tritonswmm", "triton", "swmm"]],
)
def test_clear_raw_accepts_valid_shapes(value, tmp_path: Path):
    cfg = _minimal_analysis_config_dict(tmp_path)
    cfg["clear_raw"] = value
    result = analysis_config.model_validate(cfg)
    assert result.clear_raw == value


@pytest.mark.parametrize(
    "value",
    [
        ["all"],  # sentinel inside list
        ["none"],  # sentinel inside list
        [],  # empty list
        ["tritonswmm", "tritonswmm"],  # duplicates
        "unknown",  # not in Literal arm
    ],
)
def test_clear_raw_rejects_invalid(value, tmp_path: Path):
    cfg = _minimal_analysis_config_dict(tmp_path)
    cfg["clear_raw"] = value
    with pytest.raises(ValidationError):
        analysis_config.model_validate(cfg)


def test_force_rerun_accepts_all_none_sentinels(tmp_path: Path):
    cfg = _minimal_analysis_config_dict(tmp_path)
    # force_rerun is a ForceRerunSpec: the sentinel round-trips on the SUBJECT axis, and
    # the stage floor defaults to "simulate" (the historical meaning of a bare sentinel).
    cfg["force_rerun"] = "all"
    spec = analysis_config.model_validate(cfg).force_rerun
    assert spec.subject == "all"
    assert spec.stage == "simulate"
    cfg["force_rerun"] = "none"
    spec = analysis_config.model_validate(cfg).force_rerun
    assert spec.subject == "none"
    assert spec.stage == "simulate"


def test_force_rerun_event_iloc_accepts_list(tmp_path: Path):
    cfg = _minimal_analysis_config_dict(tmp_path)
    cfg["toggle_sensitivity_analysis"] = False
    cfg["force_rerun"] = {"event_iloc": [3, 7]}
    result = analysis_config.model_validate(cfg)
    # Same claim against the field's new representation: the subject round-trips unchanged
    # and a legacy dict form defaults to the simulate floor.
    assert result.force_rerun.subject == {"event_iloc": [3, 7]}
    assert result.force_rerun.stage == "simulate"


def test_force_rerun_member_id_requires_sensitivity_toggle(tmp_path: Path):
    cfg = _minimal_analysis_config_dict(tmp_path)
    cfg["toggle_sensitivity_analysis"] = False
    cfg["force_rerun"] = {"sa_id": ["0", "5"]}
    with pytest.raises(ValidationError, match="toggle_sensitivity_analysis=True"):
        analysis_config.model_validate(cfg)


def test_force_rerun_event_iloc_requires_no_sensitivity(tmp_path: Path):
    cfg = _minimal_analysis_config_dict(tmp_path)
    cfg["toggle_sensitivity_analysis"] = True
    cfg["sensitivity_analysis"] = str(_touch(tmp_path / "inputs" / "sensitivity.csv"))
    cfg["force_rerun"] = {"event_iloc": [3, 7]}
    with pytest.raises(ValidationError, match="toggle_sensitivity_analysis=False"):
        analysis_config.model_validate(cfg)


@pytest.mark.parametrize(
    "value,match",
    [
        ({"sa_id": [], "event_iloc": [1]}, "exactly one key"),
        ({"bad_key": [1]}, "'sa_id' or 'event_iloc'"),
        ({"sa_id": []}, "non-empty list"),
        ({"sa_id": ["0", "0"]}, "duplicates"),
        ({"sa_id": ["bad id with spaces"]}, r"\^\[A-Za-z0-9_\.\]\+\$"),
    ],
)
def test_force_rerun_rejects_invalid_dict_shapes(value, match, tmp_path: Path):
    cfg = _minimal_analysis_config_dict(tmp_path)
    # Sensitivity is on so the `sa_id` cases are legal on the toggle axis. It no longer
    # decides which error fires: the dict-shape rules live on ForceRerunSpec and run
    # during field validation, ahead of analysis_config's cross-field toggle check, so
    # their error is raised first even with sensitivity off.
    cfg["toggle_sensitivity_analysis"] = True
    cfg["sensitivity_analysis"] = str(_touch(tmp_path / "inputs" / "sensitivity.csv"))
    cfg["force_rerun"] = value
    with pytest.raises(ValidationError, match=match):
        analysis_config.model_validate(cfg)


@pytest.mark.parametrize(
    "value,should_raise",
    [
        (60, False),
        (480, False),
        (10080, False),
        (59, True),
        (10081, True),
    ],
)
def test_hpc_max_wait_for_inflight_min_field_bounds(value, should_raise, tmp_path: Path):
    cfg = _minimal_analysis_config_dict(tmp_path)
    cfg["hpc_max_wait_for_inflight_min"] = value
    if should_raise:
        with pytest.raises(ValidationError, match="hpc_max_wait_for_inflight_min"):
            analysis_config.model_validate(cfg)
    else:
        result = analysis_config.model_validate(cfg)
        assert result.hpc_max_wait_for_inflight_min == value


# ---------------------------------------------------------------------------
# process_append_batch_memory_budget_mb resolver (job-RAM budget)
# ---------------------------------------------------------------------------


def test_process_append_batch_budget_resolves_from_job_ram(tmp_path: Path, monkeypatch):
    """None resolves to round(0.35 * hpc_mem_allocation_for_sim_output_processing_mb).

    The cgroup reader is monkeypatched to None so the assertion is deterministic
    regardless of the host's actual cgroup ceiling (which would only clamp lower).
    """
    import hhemt.config.analysis as cfg_mod

    monkeypatch.setattr(cfg_mod, "_read_cgroup_memory_limit_mib", lambda: None)
    cfg = _minimal_analysis_config_dict(tmp_path)
    cfg["hpc_mem_allocation_for_sim_output_processing_mb"] = 12000
    # process_append_batch_memory_budget_mb left unset (None) -> resolver fills it.
    model = analysis_config.model_validate(cfg)
    assert model.process_append_batch_memory_budget_mb == round(0.35 * 12000)  # 4200


def test_process_append_batch_budget_ceiling_raises(tmp_path: Path):
    """A hand-set value exceeding 0.5 * job_RAM raises."""
    cfg = _minimal_analysis_config_dict(tmp_path)
    cfg["hpc_mem_allocation_for_sim_output_processing_mb"] = 12000
    cfg["process_append_batch_memory_budget_mb"] = 7000  # > 0.5 * 12000 = 6000
    with pytest.raises(ValidationError, match="exceeds 0.5"):
        analysis_config.model_validate(cfg)


# ---------------------------------------------------------------------------
# static_plot_configs: per-plot publication config paths, existence-checked
# element by element
# ---------------------------------------------------------------------------


def test_static_plot_configs_defaults_to_empty(tmp_path: Path):
    """An analysis_config without `static_plot_configs` loads with the
    strict-safe empty default (yamls written before the field load cleanly)."""
    cfg = _minimal_analysis_config_dict(tmp_path)
    loaded = analysis_config.model_validate(cfg)
    assert loaded.static_plot_configs == []


def test_static_plot_configs_existent_list_validates(tmp_path: Path):
    """A list of existent paths validates and is normalized to Path objects."""
    cfg = _minimal_analysis_config_dict(tmp_path)
    p1 = _touch(tmp_path / "plots" / "plot_a.yaml")
    p2 = _touch(tmp_path / "plots" / "plot_b.yaml")
    cfg["static_plot_configs"] = [str(p1), str(p2)]
    loaded = analysis_config.model_validate(cfg)
    assert loaded.static_plot_configs == [Path(p1), Path(p2)]
    assert all(isinstance(p, Path) for p in loaded.static_plot_configs)


def test_static_plot_configs_nonexistent_path_raises(tmp_path: Path):
    """A list element that does not exist raises at config-load —
    the dedicated list-aware validator, since the base `*` validator only
    existence-checks scalar Path fields."""
    cfg = _minimal_analysis_config_dict(tmp_path)
    existent = _touch(tmp_path / "plots" / "plot_a.yaml")
    missing = tmp_path / "plots" / "does_not_exist.yaml"
    cfg["static_plot_configs"] = [str(existent), str(missing)]
    with pytest.raises(ValidationError, match="static_plot_configs path does not exist"):
        analysis_config.model_validate(cfg)


# ---------------------------------------------------------------------------
# toolkit-owned-output path exemption from the load-time existence check
# ---------------------------------------------------------------------------


def test_toolkit_owned_output_dirs_exempt_from_existence_check(tmp_path: Path):
    """A toolkit-owned-output software-dir field validates even when its value is a
    non-existent Path: the json_schema_extra sentinel exempts it BEFORE the
    isinstance(v, Path) existence check, which under mode="after" is reached by
    every entry shape, the model_dump(mode="python") re-validation path included.
    A genuine INPUT path field still fails fast on a non-existent Path."""
    cfg = _minimal_system_config_dict(tmp_path)
    # A non-existent Path. The "(not str)" qualifier this comment used to carry is
    # obsolete under mode="after": pydantic coerces a str to Path before the validator
    # runs, so the isinstance(v, Path) branch is reached either way and the Path
    # construction is now a readability choice, not the thing that arms the check.
    cfg["TRITONSWMM_software_directory"] = tmp_path / "_software" / "triton"  # absent
    cfg["SWMM_software_directory"] = (
        tmp_path / "_software" / "swmm"
    )  # absent, Optional field SET to a non-existent Path
    validated = system_config.model_validate(cfg)
    assert not validated.TRITONSWMM_software_directory.exists()
    assert (
        not validated.SWMM_software_directory.exists()
    )  # Optional sentinel field is exempted when SET to an absent Path (not merely when None)

    # system_directory carries the same sentinel (four fields do: the three directory
    # fields of system_config and analysis_config.analysis_dir). A FORWARD GUARD: it
    # was green before and after the sentinel was extended to it, so it demonstrates no
    # gap was open -- it fails only if a later change drops the sentinel or arms the
    # check ahead of the skip.
    outs = _minimal_system_config_dict(tmp_path)
    outs["system_directory"] = str(tmp_path / "absent_root" / "system")  # absent, exempt
    assert not Path(system_config.model_validate(outs).system_directory).exists()

    # A genuine INPUT Path field pointing at an absent file still raises.
    bad = _minimal_system_config_dict(tmp_path)
    # Deliberately a str here, not a Path: under mode="after" both are coerced, and a
    # str is the shape a YAML load actually produces -- which is the entry path this
    # check was inert on before the mode flip.
    bad["surface_preparation"]["sources"][0]["path"] = str(tmp_path / "inputs" / "does_not_exist.tif")  # absent
    with pytest.raises(ValidationError, match="does not exist"):
        system_config.model_validate(bad)


def test_toolkit_owned_output_exempt_under_overlay_revalidation(tmp_path: Path):
    """Reproduce the sensitivity overlay-revalidation round-trip that
    TRITONSWMM_sensitivity_analysis._build_unique_system_targets performs —
    base.model_dump() (mode='python') yields the software dirs as PosixPath, then
    model_validate({**dumped, **overlay}) re-fires the `*` field validator,
    cfgBaseModel._check_paths_exist, against those Paths. Without the
    toolkit_owned_output sentinel this raises on the absent software dirs, which is
    what every per-row system config on a fresh checkout meets before the clone step
    creates them; covered here WITHOUT the compile toolchain."""
    base = system_config.model_validate(_minimal_system_config_dict(tmp_path))
    dumped = base.model_dump()  # mode='python' -> PosixPath preserved
    dumped["TRITONSWMM_software_directory"] = tmp_path / "_software" / "triton"  # absent
    dumped["SWMM_software_directory"] = tmp_path / "_software" / "swmm"  # absent
    overlay = {"target_dem_resolution": 10.0}  # a representative overlaid cell
    revalidated = system_config.model_validate({**dumped, **overlay})
    assert revalidated.target_dem_resolution == 10.0
    assert not revalidated.TRITONSWMM_software_directory.exists()
    assert not revalidated.SWMM_software_directory.exists()


# VALIDATION - SYNTHETIC EXPERIMENT MODEL ARMS
def _synth_cfg(tmp_path: Path, **overrides) -> synthetic_experiment_config:
    """Build a synthetic_experiment_config for model_arms rejection tests.

    ``hpc_system_config_yaml`` only has to EXIST here: ``_validate_model_arms`` is a
    field validator, and pydantic runs every field validator before any
    ``mode="after"`` model validator — so a model_arms rejection short-circuits
    ``_validate_caps``, which is the only thing that would parse the YAML body.
    """
    return synthetic_experiment_config(
        hpc_system_config_yaml=_touch(tmp_path / "hpc.yaml"),
        ensemble_partition="gpu-a6000",
        setup_partition="standard",
        **overrides,
    )


def test_model_arms_rejects_empty(tmp_path: Path):
    """An empty arm set would produce zero sibling masters — no experiment at all."""
    with pytest.raises(ValidationError, match="model_arms cannot be empty"):
        _synth_cfg(tmp_path, model_arms=())


def test_model_arms_rejects_duplicates(tmp_path: Path):
    """A duplicated arm would generate two identical masters racing one output tree."""
    with pytest.raises(ValidationError, match="duplicates"):
        _synth_cfg(tmp_path, model_arms=("tritonswmm", "tritonswmm"))


def test_model_arms_rejects_unknown_arm(tmp_path: Path):
    """A typo must fail at config-load naming the field, not as a bare KeyError
    from inside `_build_case` in scripts/experiments/synth_compute_config.py (which
    gives the operator no field name)."""
    with pytest.raises(ValidationError, match="unknown arm"):
        _synth_cfg(tmp_path, model_arms=("tritonswmm", "tritn"))


def test_model_arms_exempt_from_pydantic_protected_namespace():
    """`model_arms` collides with pydantic's default `model_` protected namespace.

    The model relaxes the namespace for itself; dropping that relaxation
    reintroduces a UserWarning on every import of this config module. Asserted on
    the resolved config rather than by capturing a warning, because re-emitting it
    would require reloading the module and swapping the class object other tests
    already hold a reference to.
    """
    assert synthetic_experiment_config.model_config.get("protected_namespaces") == ()
    # The relaxation must not clobber the strictness guard inherited from cfgBaseModel.
    assert synthetic_experiment_config.model_config.get("extra") == "forbid"


# ---------------------------------------------------------------------------
# report.reporting_set field: its own normalization of absent forms, and the
# values it refuses
# ---------------------------------------------------------------------------


def test_reporting_set_field_treats_every_absent_form_as_the_default():
    """Absent forms normalize at the FIELD, not only at the resolver.

    A YAML `reporting_set:` with nothing after it parses to None; `reporting_set: ""`
    to the empty string; `reporting_set: []` to the empty list. All are ways of
    writing "I made no selection" and must store the default, exactly as an omitted
    key does. Before this arm, None was rejected by the ANNOTATION (so no validator
    ever ran) and "" was stored as [""], which the resolver then refused as an
    unknown set name. This arm asserts the STORED value (`== ["default"]`).
    test_absent_reporting_set_resolves_to_the_sentinel_through_the_model also enters
    through the field but asserts only the resolved set name, so the two together
    pin both the stored value and its resolution.
    """
    from hhemt.config.report import report_config

    for absent in (None, "", [], ()):
        assert report_config(reporting_set=absent).reporting_set == ["default"], absent
    assert report_config().reporting_set == ["default"]


def test_reporting_set_field_refuses_a_falsy_non_selection():
    """The trap the absent arm must not swallow.

    0, False and b"" are FALSY but are not selections; a truthiness test would turn
    each into the default set silently. Membership against the four absent forms is
    what keeps them a field-named error. b"" and set() are the arms that also
    require mode="before": at mode="after" the annotation coerces them to "" and []
    respectively, and the absent arm would then accept both.
    """
    from hhemt.config.report import report_config

    for bad in (0, False, 0.0, b"", set(), {}):
        with pytest.raises(ValidationError):
            report_config(reporting_set=bad)


def test_reporting_set_field_refuses_an_unordered_container():
    """First-appearance order is load-bearing, so an unordered input is refused.

    `reporting_set: !!set {a: null, b: null}` is reachable from a YAML config and
    parses to a Python set. When the field was annotated `str` it refused
    it; the list widening made the union's `list[str]` arm coerce ANY iterable,
    so a set began storing in whatever order that interpreter's hash seed
    produced -- observed to differ across fresh interpreters. mode="before" runs
    ahead of that coercion, so the isinstance guard sees the set and refuses it,
    matching what resolve_reporting_set_names has always done on the raw-dict
    path. This arm asserts that the FIELD and the RESOLVER both refuse a set, so the
    two entry points agree on this one shape.
    """
    from hhemt.config.report import report_config, resolve_reporting_set_names
    from hhemt.exceptions import ConfigurationError

    unordered = {"dem_resolution", "compute_sensitivity"}
    with pytest.raises(ValidationError):
        report_config(reporting_set=unordered)
    with pytest.raises(ConfigurationError):
        resolve_reporting_set_names(unordered, is_sensitivity=False)


def test_reporting_set_rename_model_rewrites_an_old_key_with_one_warning():
    """An old reporting-set key loads at the model as its new key, announced by exactly one warning.

    Property: for each old key, ``report_config(reporting_set=X).reporting_set`` equals
    the one-element list of the new key, for X the bare string AND the one-element list,
    and the load emits exactly one warning that begins ``report.reporting_set: renamed``
    and names ``{old} -> {new}``.
    Class: NEW CAPABILITY. The plausible wrong implementation is a table applied only on
    the list branch, so a bare ``b4b`` (the common spelling) is stored unchanged and
    dumped into every bundle's ``cfg_analysis.yaml``; this test reds under it.
    Reachability: a bare string reaches the validator's scalar arm, which returned early
    before the table could run; artifact: ``config/report.py::_normalize_reporting_set_value``.
    Both-states anchor: the assertion turns on the stored value and the warning count, both
    present in the old code (stored value unchanged, zero warnings), not on new wording.
    Counting is done under ``simplefilter("always")`` because ``pytest.warns`` tolerates
    extra warnings and so cannot tell one rename announcement from three.
    Second correct implementation: a table applied inside a ``model_validator(mode="before")``
    rather than the field validator still passes, since the test reads only the stored value.
    """
    import warnings

    from hhemt.config.report import report_config

    renames = (
        ("b4b", "compute_config_byte_identity"),
        ("compute-sensitivity", "compute_sensitivity"),
        ("dem-resolution", "dem_resolution"),
    )
    for old, new in renames:
        for spelling in (old, [old]):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cfg = report_config(reporting_set=spelling)
            assert cfg.reporting_set == [new]
            renamed = [w for w in caught if str(w.message).startswith("report.reporting_set: renamed")]
            assert len(renamed) == 1, [str(w.message) for w in caught]
            assert f"{old} -> {new}" in str(renamed[0].message)


def test_reporting_set_rename_resolver_rewrites_an_old_key_with_one_warning():
    """The raw-dict resolver returns the new key for an old one, with exactly one warning.

    Property: ``resolve_reporting_set_names(X, is_sensitivity=True)`` returns the
    one-tuple of the new key for X the bare string and the one-element list, with exactly
    one ``report.reporting_set: renamed`` warning.
    Class: NEW CAPABILITY. The plausible wrong implementation is the table applied in the
    model only: a bundle's ``cfg_analysis.yaml`` is read as a raw dict and never passes
    through the model, so ``generate_regeneration_snakefile`` would refuse an old bundle.
    Reachability: the bundle callers pass the raw value to this function; artifact:
    ``bundle/snakefile_generator.py`` calls ``resolve_reporting_set_names``.
    Both-states anchor: the assertion turns on the returned tuple and the warning count,
    properties of the old code as well (a refusal is not a tuple), not on message wording
    beyond the stable prefix.
    Second correct implementation: renaming inside rule 2's normalization rather than
    between rules 2 and 3 still passes, since only the returned tuple is read.
    """
    import warnings

    from hhemt.config.report import resolve_reporting_set_names

    renames = (
        ("b4b", "compute_config_byte_identity"),
        ("compute-sensitivity", "compute_sensitivity"),
        ("dem-resolution", "dem_resolution"),
    )
    for old, new in renames:
        for spelling in (old, [old]):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                resolved = resolve_reporting_set_names(spelling, is_sensitivity=True)
            assert resolved == (new,)
            renamed = [w for w in caught if str(w.message).startswith("report.reporting_set: renamed")]
            assert len(renamed) == 1, [str(w.message) for w in caught]
            assert f"{old} -> {new}" in str(renamed[0].message)


def test_reporting_set_rename_register_eda_plot_returns_the_new_key():
    """Registering an EDA plot against an old set key is renamed rather than refused.

    Property: ``register_eda_plot_in_reporting_set("config_diff_maps", "compute-sensitivity")``
    returns a record whose ``set_name`` is ``compute_sensitivity``.
    Class: NEW CAPABILITY. The plausible wrong implementation applies the table at the
    registry lookup (``REPORTING_SETS[set_name]``), which the membership check above it
    never lets an old name reach, so the old name is refused with ``ValueError``.
    Reachability: the membership check runs first on every call; artifact:
    ``eda/_promote.py::register_eda_plot_in_reporting_set``.
    Both-states anchor: the assertion turns on the returned record's ``set_name``, which
    the old code produced for a registered name, not on a new message.
    Second correct implementation: renaming through a private helper shared with the model
    validator, or inline in this function, both pass since only the record is read.
    """
    import warnings

    from hhemt.eda._promote import register_eda_plot_in_reporting_set

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = register_eda_plot_in_reporting_set("config_diff_maps", "compute-sensitivity")
    assert record.set_name == "compute_sensitivity"


def test_reporting_set_rename_refuses_an_old_and_a_new_key_for_one_set_as_a_duplicate():
    """An old key listed beside its own new key is a duplicate at the model and at the resolver.

    Property: ``["b4b", "compute_config_byte_identity"]`` is refused at the model
    (``ValidationError``) AND at the resolver (``ConfigurationError``), each matched on
    the message text ``names the same set more than once``.
    Class: NEW CAPABILITY. The plausible wrong implementation renames AFTER the duplicate
    check, so both spellings pass it and the merge doubles the set's templates.
    Reachability: the two spellings are distinct strings until the table runs; artifact:
    the duplicate arm in ``_normalize_reporting_set_value`` and rule 3 of the resolver.
    Both-states anchor: the assertion turns on the duplicate message text, which exists in
    the old code. At the resolver the exception type alone does not discriminate, because
    before this chunk the new key is unregistered and rule 5 raises ``ConfigurationError``
    for it; the message match is what keeps the pre-chunk red from being vacuous.
    Second correct implementation: renaming before rule 2's tuple conversion passes too.
    """
    import warnings

    from hhemt.config.report import report_config, resolve_reporting_set_names
    from hhemt.exceptions import ConfigurationError

    pair = ["b4b", "compute_config_byte_identity"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValidationError, match="names the same set more than once"):
            report_config(reporting_set=pair)
        with pytest.raises(ConfigurationError, match="names the same set more than once"):
            resolve_reporting_set_names(pair, is_sensitivity=True)


def test_reporting_set_rename_new_keys_load_and_resolve_without_a_warning():
    """A new key loads at the model and resolves at the resolver, and announces nothing.

    Property: each new key, bare and listed, loads at the model and resolves at the
    resolver with ZERO ``report.reporting_set: renamed`` warnings.
    Class: NEW CAPABILITY. The plausible wrong implementation warns on every load
    (for example by warning whenever the table is consulted rather than when a member is
    rewritten); it passes the one-warning test for an old key and reds here.
    Reachability: every config naming a new key reaches the table lookup; artifact:
    ``config/report.py::_apply_reporting_set_renames``.
    Both-states anchor: the assertion turns on the warning count and the stored value,
    which are properties of the old code too (before this chunk the resolver half raises
    because the new keys are not registered, the model half passes because it checks
    shape only).
    Second correct implementation: warning once per call after the loop rather than per
    member passes, since only the count of rename announcements is read.
    """
    import warnings

    from hhemt.config.report import report_config, resolve_reporting_set_names

    new_keys = ("compute_config_byte_identity", "compute_sensitivity", "dem_resolution")
    for new in new_keys:
        for spelling in (new, [new]):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cfg = report_config(reporting_set=spelling)
                resolved = resolve_reporting_set_names(spelling, is_sensitivity=True)
            assert cfg.reporting_set == [new]
            assert resolved == (new,)
            renamed = [w for w in caught if str(w.message).startswith("report.reporting_set: renamed")]
            assert renamed == [], [str(w.message) for w in renamed]


def test_reporting_set_rename_table_pins_old_keys_to_registered_new_keys():
    """The rename table maps exactly the three old keys onto registered keys, and no registered key.

    Property: every value of ``_REPORTING_SET_RENAMES`` is a key of ``REPORTING_SETS``,
    none of its keys is, and its keys equal the three old keys by literal.
    Class: NEW CAPABILITY. Plausible wrong implementations: a value that misspells a
    registry key (the rename then resolves to an unregistered set and rule 5 refuses it
    for a reason that looks like a user typo), and an old key left registered beside its
    replacement (two sets for one family).
    Reachability: the table and the registry are plain module attributes; artifact:
    ``config/report.py::_REPORTING_SET_RENAMES`` and ``_reporting_sets.REPORTING_SETS``.
    Both-states anchor: the assertion turns on set membership, a property that holds or
    fails whatever the wording of any message.
    The import is inside the body because a module-level import of the table makes this
    whole module fail collection before the table exists, which satisfies the pre-chunk
    red vacuously and stops the module's other tests.
    Second correct implementation: a table built from a function rather than a dict
    literal still passes, since only the mapping is read.
    """
    from hhemt.config.report import _REPORTING_SET_RENAMES
    from hhemt.report_renderers._reporting_sets import REPORTING_SETS

    assert set(_REPORTING_SET_RENAMES) == {"b4b", "compute-sensitivity", "dem-resolution"}
    assert all(new in REPORTING_SETS for new in _REPORTING_SET_RENAMES.values())
    assert not any(old in REPORTING_SETS for old in _REPORTING_SET_RENAMES)


def test_reporting_set_rename_warning_lists_each_rename_once_in_table_order():
    """The rename warning lists each applied rename once, in the rename table's order.

    Property: for every ordering of a list naming two old keys, and for a list naming one
    old key twice, the one ``report.reporting_set: renamed`` warning emitted by the model
    and by the resolver carries the same bracketed list: each applied rename once, ordered
    as ``_REPORTING_SET_RENAMES`` orders its keys.
    Class: the input class is a selection naming two or more old-key members, in any member
    order, including a repeated old key.
    Why it is required: the warning text is fixed with its order, so a configuration that
    lists ``dem-resolution`` before ``b4b`` must announce the same text as one listing them
    the other way; a member-ordered list makes the announcement depend on spelling order and
    repeats a rename that was applied once.
    What kills it: building the applied list while iterating the selection's members rather
    than the table's items.
    Second correct implementation: collecting the applied old keys into a set and then
    filtering the table's items by membership in it passes too, since only the emitted text
    is read.
    """
    import warnings

    from hhemt.config.report import report_config, resolve_reporting_set_names
    from hhemt.exceptions import ConfigurationError

    expected = "report.reporting_set: renamed [b4b -> compute_config_byte_identity, dem-resolution -> dem_resolution]"
    for spelling in (["dem-resolution", "b4b"], ["b4b", "dem-resolution"]):
        for load in (
            lambda s: report_config(reporting_set=s),
            lambda s: resolve_reporting_set_names(s, is_sensitivity=True),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                load(spelling)
            renamed = [str(w.message) for w in caught if str(w.message).startswith("report.reporting_set: renamed")]
            assert len(renamed) == 1, renamed
            assert renamed[0].startswith(expected), renamed[0]
    once = "report.reporting_set: renamed [compute-sensitivity -> compute_sensitivity];"
    for load, refusal in (
        (lambda s: report_config(reporting_set=s), ValidationError),
        (lambda s: resolve_reporting_set_names(s, is_sensitivity=True), ConfigurationError),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(refusal, match="names the same set more than once"):
                load(["compute-sensitivity", "compute-sensitivity"])
        renamed = [str(w.message) for w in caught if str(w.message).startswith("report.reporting_set: renamed")]
        assert len(renamed) == 1, renamed
        assert renamed[0].startswith(once), renamed[0]


@pytest.mark.parametrize(
    ("old", "new", "teaching"),
    [
        ("toggle_storm_tide_boundary", "toggle_external_boundaries", "Replacement: toggle_external_boundaries."),
        ("storm_tide_boundary_line_gis", "external_boundary_gis", "Replacement: external_boundary_gis."),
        (
            "storm_tide_units",
            "water_level_boundary_units",
            "Replacement: water_level_boundary_variable_units, for example {VARIABLE: m}, and "
            "water_level_boundary_variable_datum_offsets, for example {VARIABLE: 0}",
        ),
        (
            "weather_time_series_storm_tide_datavar",
            "weather_time_series_water_level_datavar",
            "Replacement: water_level_boundary_outfall_variables, for example {OUTFALL_ID: VARIABLE} for every outfall "
            "your boundary layer names.",
        ),
    ],
)
def test_a_refused_boundary_key_is_refused_at_load_naming_the_replacement(old, new, teaching):
    """Each refused key, in its coastal and its neutral spelling where one exists, names what to write instead."""
    from hhemt.config.analysis import _REFUSED_BOUNDARY_KEYS

    with pytest.raises(ValidationError) as excinfo:
        analysis_config.model_validate({old: True})
    message = str(excinfo.value)
    assert f"'{old}' is not an analysis config field" in message
    assert teaching in message
    # Control that varies the property (the key is a refused one), not the call: a neutral spelling that is still a
    # field draws no refusal at all, and one a map replaced draws the teaching text and not the coastal wording.
    with pytest.raises(ValidationError) as control:
        analysis_config.model_validate({new: True})
    if new in _REFUSED_BOUNDARY_KEYS:
        assert teaching in str(control.value) and "coastal terms" not in str(control.value)
    else:
        assert "is not an analysis config field" not in str(control.value)


def test_a_validation_issue_renders_its_write_and_edit_blocks_last():
    from hhemt.validation import IssueLevel, ValidationIssue

    issue = ValidationIssue(
        level=IssueLevel.ERROR,
        field="analysis.swmm_outfalls_to_keep",
        message="two outfalls have no decision",
        current_value="[]",
        fix_hint="Name each in the layer.",
        config_line="swmm_outfalls_to_keep: [OF_A, OF_B]",
        layer_edit="column outfall of layer.geojson, record 0: OF_A",
    )
    lines = str(issue).splitlines()
    assert lines[-3:] == [
        "  Write:",
        "    swmm_outfalls_to_keep: [OF_A, OF_B]",
        "  Edit: column outfall of layer.geojson, record 0: OF_A",
    ]
    assert lines[-4] == "  Fix: Name each in the layer."
    # Control: an issue with neither block renders exactly as before.
    plain = ValidationIssue(level=IssueLevel.WARNING, field="f", message="m")
    assert str(plain) == "[WARNING] f\n  Problem: m"
