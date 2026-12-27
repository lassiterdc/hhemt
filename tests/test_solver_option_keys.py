"""Scenario preparation refuses a solver option that the TRITON build of the run would ignore.

The rows of ``triton_cfg.SOLVER_OPTIONS`` are cfg keys that a build reads through ``argsd`` in
``src/config_utils.h``. Each field is set off its default on the stand-in scenario of
``tests/test_scenario_boundary_guards.py``, against a made-up clone that holds only that header. No solver runs.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt import scenario as scenario_module
from hhemt.exceptions import ConfigurationError
from hhemt.model_defects import SHA_TRITON_CUSTOM_OPTION_KEYS_PIN
from hhemt.triton_cfg import SOLVER_OPTIONS
from tests.test_scenario_boundary_guards import _scenario_for_coupled_cfg

pytestmark = pytest.mark.contract("solver-option-key-refusal")

_FIELDS = tuple(dict.fromkeys(option.field for option in SOLVER_OPTIONS))

# A value off the default for each field that is not a switch.
_VALUES = {
    "swmm_diagnostic_links": "ALL",
    "swmm_diagnostic_node_trace": "/nodes.txt",
    "swmm_coupling_interval": 4,
    "swmm_coupling_lag": 1,
    "swmm_flood_head_cap": 1,
}
_UNLISTED_SHA = "0" * 40

# The keys src/config_utils.h of one solver commit reads; the first line names the commit.
_HEADER_KEYS = Path(__file__).parent / "fixtures" / "solver_config_keys.txt"
# Drops /* */ and // comments, whichever opens first, and keeps string literals.
_DROP_COMMENTS = r"""perl -0pe 's{("(?:\\.|[^"\\\n])*")|/\*.*?\*/|//[^\n]*}{$1}gs'"""
_TAKE_THE_LIST = (
    "take the list again from a clone of the TRITON fork, writing into this repository: "
    f"{{ echo '# commit: {SHA_TRITON_CUSTOM_OPTION_KEYS_PIN}'; "
    f"git show {SHA_TRITON_CUSTOM_OPTION_KEYS_PIN}:src/config_utils.h | {_DROP_COMMENTS} | "
    f"grep -o 'argsd(\"[^\"]*\"' | cut -d'\"' -f2 | LC_ALL=C sort -u; }} > {shlex.quote(str(_HEADER_KEYS))}"
)


def _clone(path, *, without: str | None = None):
    """A clone whose config_utils.h reads every solver option key, except the keys of ``without``."""
    (path / "src").mkdir(parents=True)
    keys = [option.key for option in SOLVER_OPTIONS if option.field != without]
    lines = [f'argsd("{key}", argmap, "0");\n' for key in (*keys, "swmm_coupling_nodes")]
    (path / "src" / "config_utils.h").write_text("".join(lines))
    return path


def _scenario(tmp_path, monkeypatch, field, *, coupled=True, **build):
    tmp_path.mkdir(exist_ok=True)
    scen, cfg = _scenario_for_coupled_cfg(tmp_path, monkeypatch, rim_from_dem=False, **build)
    scen._system.enabled_adapter_keys = ("tritonswmm",) if coupled else ("triton",)
    setattr(scen._analysis.cfg_analysis, field, _VALUES.get(field, True))
    return scen, cfg


@pytest.mark.parametrize("field", _FIELDS)
def test_a_native_build_must_read_the_key_of_a_set_field(tmp_path, monkeypatch, field):
    lacking = _clone(tmp_path / "lacking", without=field)
    scen, cfg = _scenario(tmp_path / "refused", monkeypatch, field, software_dir=lacking)
    with pytest.raises(ConfigurationError) as caught:
        scen._generate_TRITON_SWMM_cfg()
    assert caught.value.field == field
    assert not cfg.exists()
    reading = _clone(tmp_path / "reading")
    scen, cfg = _scenario(tmp_path / "written", monkeypatch, field, software_dir=reading)
    scen._generate_TRITON_SWMM_cfg()
    assert cfg.is_file()


@pytest.mark.parametrize("field", _FIELDS)
def test_a_triton_only_cfg_is_judged_for_the_surface_captures_alone(tmp_path, monkeypatch, field):
    scen, _ = _scenario(tmp_path, monkeypatch, field, coupled=False, software_dir=tmp_path / "no-clone")
    cfg = scen.scen_paths.triton_cfg

    def write():
        return scen._write_surface_triton_cfg(
            "triton",
            cfg_attr="triton_cfg",
            hyg_timeseries_attr="hyg_timeseries",
            hyg_locs_attr="hyg_locs",
            case_suffix="_triton_only",
            n_sources=0,
        )

    if field == "toggle_coupling_diagnostics":
        with pytest.raises(ConfigurationError) as caught:
            write()
        assert caught.value.field == field
        assert not cfg.exists()
    else:
        assert write()
        assert cfg.is_file()


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize("sha", [SHA_TRITON_CUSTOM_OPTION_KEYS_PIN, _UNLISTED_SHA], ids=["listed", "unlisted"])
def test_a_container_image_needs_a_commit_listed_for_the_key(tmp_path, monkeypatch, field, sha):
    scen, cfg = _scenario(tmp_path, monkeypatch, field, environment="container", branch_key=sha, recorded_sha=sha)
    option = next(o for o in SOLVER_OPTIONS if o.field == field)
    listed = sha == SHA_TRITON_CUSTOM_OPTION_KEYS_PIN and sha in option.container_shas
    if listed:
        scen._generate_TRITON_SWMM_cfg()
        assert cfg.is_file()
    else:
        with pytest.raises(ConfigurationError) as caught:
            scen._generate_TRITON_SWMM_cfg()
        assert caught.value.field == field
        assert not cfg.exists()


def test_the_recorded_key_list_is_the_pinned_commits():
    header = _HEADER_KEYS.read_text().splitlines()[0]
    assert header == f"# commit: {SHA_TRITON_CUSTOM_OPTION_KEYS_PIN}", _TAKE_THE_LIST


@pytest.mark.parametrize("option", SOLVER_OPTIONS, ids=lambda option: option.key)
def test_a_key_is_listed_for_the_pin_exactly_when_the_pinned_header_reads_it(option):
    keys = set(_HEADER_KEYS.read_text().splitlines()[1:])
    assert (option.key in keys) == (SHA_TRITON_CUSTOM_OPTION_KEYS_PIN in option.container_shas)


def test_nothing_written_reads_no_build():
    scenario_module.require_triton_reading_solver_options(SimpleNamespace(), [])
