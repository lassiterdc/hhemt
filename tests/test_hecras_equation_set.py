"""DR-7: the configured HEC-RAS equation sets reach the plan text, preflight and the compiled-plan read-back."""

from __future__ import annotations

import importlib.machinery
import importlib.util
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from hhemt import validation
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_project as hp
from hhemt.adapters import registry
from hhemt.config.analysis import analysis_config
from hhemt.exceptions import ConfigurationError
from hhemt.validation import ValidationResult

pytestmark = pytest.mark.contract("hecras-equation-set")

_SCRIPT = Path(family.__file__).with_name("hecras_prepare.py.in")
_HECRAS_KEYS = ("hecras2d", "hecras2dloose", "hecras2dpipe")


def _plan(**kwargs) -> list[str]:
    settings = hp.UnsteadySettings(3600, 1)
    return hp.write_plan_text(datetime(2020, 1, 1), datetime(2020, 1, 2), settings, **kwargs).splitlines()


def test_the_fields_have_the_stated_defaults():
    assert analysis_config.model_fields["hecras_equation_set"].default is None
    assert analysis_config.model_fields["hecras_pipe_equation_set"].default == "diffusion_wave"


@pytest.mark.parametrize(("value", "code"), [("diffusion_wave", 0), ("swe_elm", 1), ("swe_em", 2)])
def test_the_2d_key_follows_the_area_name(value, code):
    lines = _plan(equation_set=value)
    assert lines[lines.index("UNET D2 Name=Perimeter 1") + 1] == f"UNET D2 Equation= {code}"
    assert not [line for line in lines if line.startswith("PS ")]


@pytest.mark.parametrize(("value", "code"), [("diffusion_wave", 0), ("shallow_water", 1)])
def test_the_pipe_keys_name_each_network(value, code):
    lines = _plan(equation_set="swe_elm", pipe_systems=("sewer", "drain"), pipe_equation_set=value)
    assert lines[-4:] == ["PS Name=sewer", f"PS Equation= {code}", "PS Name=drain", f"PS Equation= {code}"]


@pytest.mark.parametrize("key", _HECRAS_KEYS)
def test_preflight_refuses_an_unset_2d_set_for_each_hecras_key(key):
    result = ValidationResult()
    cfg = SimpleNamespace(hecras_equation_set=None, hecras_pipe_equation_set="diffusion_wave")
    validation._validate_equation_sets(key, registry.descriptor(key), cfg, result)
    (error,) = result.errors
    assert error.field == "analysis.hecras_equation_set"
    for value in ("diffusion_wave", "swe_elm", "swe_em", "full momentum based"):
        assert value in error.fix_hint


@pytest.mark.parametrize("key", _HECRAS_KEYS)
def test_the_pipe_set_is_judged_for_the_pipe_key_alone(key):
    result = ValidationResult()
    cfg = SimpleNamespace(hecras_equation_set="swe_elm", hecras_pipe_equation_set="nonsense")
    validation._validate_equation_sets(key, registry.descriptor(key), cfg, result)
    assert [error.field for error in result.errors] == (
        ["analysis.hecras_pipe_equation_set"] if key == "hecras2dpipe" else []
    )


def test_the_adapter_capability_check_runs_the_equation_check(monkeypatch):
    monkeypatch.setattr(
        validation, "_licensed_adapter_descriptors", lambda _cfg: [("hecras2d", registry.descriptor("hecras2d"))]
    )
    result = ValidationResult()
    cfg = SimpleNamespace(
        hecras_equation_set=None, open_boundaries=0, open_boundaries_by_adapter={}, external_boundary_gis=None
    )
    monkeypatch.setattr("hhemt.water_level_boundary.boundary_records_for", lambda _a, _s: ((), ()))
    system = SimpleNamespace(hecras_mesh=SimpleNamespace(mode="grid_matched"))
    validation._validate_adapter_capabilities(system, cfg, result)
    assert [error.field for error in result.errors] == ["analysis.hecras_equation_set"]


def test_expected_texts_refuse_an_unset_set_and_carry_the_pipe_text_only_with_a_network():
    cfg = SimpleNamespace(hecras_equation_set="swe_elm", hecras_pipe_equation_set="shallow_water")
    assert family.expected_equation_texts(cfg, pipe=False) == {"2D Equation Set": "SWE-ELM"}
    assert family.expected_equation_texts(cfg, pipe=True) == {
        "2D Equation Set": "SWE-ELM",
        "PS Equation Set": "SWE-ELM",
    }
    with pytest.raises(ConfigurationError, match="hecras_equation_set"):
        family.expected_equation_texts(SimpleNamespace(hecras_equation_set=None), pipe=False)


@pytest.fixture(scope="module")
def script():
    loader = importlib.machinery.SourceFileLoader("hecras_prepare_under_test_eq", str(_SCRIPT))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def _compiled(tmp_path: Path, attributes: dict[str, list[str]]) -> None:
    (tmp_path / "proj.prj").write_text("")
    with h5py.File(tmp_path / "proj.p01.tmp.hdf", "w") as hdf:
        attrs = hdf.create_group("Plan Data/Plan Parameters").attrs
        for name, texts in attributes.items():
            attrs[name] = np.array([t.encode() for t in texts])


def _check(script, tmp_path, expected):
    params = {"project_dir": str(tmp_path), "plan": "01", "equation_sets": expected}
    return script._check_equation_sets(params)


_TWO = "2D Equation Set"
_PS = "PS Equation Set"
_EXPECTED = {_TWO: "SWE-ELM", _PS: "Diffusion Wave"}


def test_the_read_back_passes_when_every_area_and_network_holds_the_text(script, tmp_path):
    _compiled(tmp_path, {_TWO: ["SWE-ELM", "SWE-ELM"], _PS: ["Diffusion Wave"]})
    assert _check(script, tmp_path, _EXPECTED) == {_TWO: ["SWE-ELM"], _PS: ["Diffusion Wave"]}


@pytest.mark.parametrize("wrong_key", [_TWO, _PS])
@pytest.mark.parametrize(
    "texts",
    [None, ["SWE-EM"], ["Something Else"], ["<right>", "SWE-EM"]],
    ids=["missing", "another-value", "unrecognized", "one-of-two-wrong"],
)
def test_the_read_back_fails_for_either_setting_while_the_other_matches(script, tmp_path, capsys, wrong_key, texts):
    attributes = {name: [text] for name, text in _EXPECTED.items()}
    if texts is None:
        del attributes[wrong_key]
    else:
        attributes[wrong_key] = [_EXPECTED[wrong_key] if t == "<right>" else t for t in texts]
    _compiled(tmp_path, attributes)
    with pytest.raises(RuntimeError, match=wrong_key):
        _check(script, tmp_path, _EXPECTED)
    printed = capsys.readouterr().out
    for text in attributes.get(wrong_key, []):
        assert text in printed


def test_the_read_back_follows_preprocessing_in_the_event_stage_only(script):
    steps = script.EVENT_STEPS
    assert steps.index("check_equation_sets") == steps.index("preprocess_plan") + 1
    assert "check_equation_sets" not in script.SHARED_STEPS
