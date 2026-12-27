"""Review of the vocabulary gate: it accepts every variable the coupling-diagnostics readers decode.

``_consolidate_coupling_diagnostics`` refuses a data variable outside hhemt's tables and the owning adapter's
``vocabulary_extension``. The ``tritonswmm`` adapter declares the names its capture readers decode; the first test
derives those names from the reader source, so a decoded name the adapter lacks, or one it lists that no reader
decodes, fails. The other tests decode small synthetic captures through the real readers.
"""

from __future__ import annotations

import ast
import inspect
import struct

import pytest

from hhemt import coupling_diagnostics
from hhemt.adapters import _swmm_family, registry
from hhemt.cf_conventions import known_variable_names
from hhemt.coupling_diagnostics import read_dt_limiter, read_swmm_step_diag, read_wet_cells
from hhemt.process_simulation import COUPLING_CAPTURES

GROUP = "tritonswmm/coupling_diagnostics"


def _owner_names(capture: str) -> frozenset[str]:
    return known_variable_names(registry.owner_of_group(f"{GROUP}/{capture}"))


def _unknown(ds, capture: str) -> list[str]:
    known = _owner_names(capture)
    return sorted(str(name) for name in ds.data_vars if str(name) not in known)


def _names_bound_to(reader: ast.FunctionDef, variable: str) -> set[str]:
    """The string keys of the dict literal ``variable`` is assigned in ``reader``, plus each
    ``variable["name"] = ...``."""
    names: set[str] = set()
    for node in ast.walk(reader):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == variable and isinstance(node.value, ast.Dict):
                names |= {key.value for key in node.value.keys if isinstance(key, ast.Constant)}
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == variable
                and isinstance(target.slice, ast.Constant)
            ):
                names.add(target.slice.value)
    return names


def _decoded_names(reader_name: str) -> set[str]:
    """The data-variable names ``reader_name`` builds: the string keys of each ``xr.Dataset({...})`` it constructs.

    ``read_domain_balance`` builds its variables from the header columns it accepts, so those are added by name.
    """
    tree = ast.parse(inspect.getsource(coupling_diagnostics))
    reader = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == reader_name)
    names: set[str] = set()
    for node in ast.walk(reader):
        is_dataset = isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "Dataset"
        if is_dataset and node.args and isinstance(node.args[0], ast.Dict):
            names |= {key.value for key in node.args[0].keys if isinstance(key, ast.Constant)}
        elif is_dataset and node.args and isinstance(node.args[0], ast.Name):
            names |= _names_bound_to(reader, node.args[0].id)
    if reader_name == "read_domain_balance":
        columns = [c for header in coupling_diagnostics._DOMAIN_BALANCE_HEADERS for c in header]
        names |= set(columns) - {coupling_diagnostics._DOMAIN_BALANCE_TIME_COLUMN}
    return names


def test_every_name_a_capture_reader_decodes_is_in_the_vocabulary_and_the_extension_lists_no_other():
    decoded: dict[str, set[str]] = {capture.name: _decoded_names(capture.reader) for capture in COUPLING_CAPTURES}
    assert all(decoded.values()), "a capture reader decoded no variable name: the derivation is broken"
    for capture, names in decoded.items():
        missing = sorted(names - _owner_names(capture))
        assert missing == [], f"capture {capture} decodes {missing}, which the vocabulary does not name"

    extension = set(registry.owner_of_group(GROUP).declare().vocabulary_extension) - set(_swmm_family.REPORT_VOCABULARY)
    assert extension, "the tritonswmm adapter declares no extension"
    never_decoded = sorted(extension - set().union(*decoded.values()))
    assert never_decoded == [], f"the extension lists {never_decoded}, which no capture reader decodes"


def test_swmm_step_capture_variables_are_in_the_vocabulary(tmp_path):
    path = tmp_path / "swmm_step_diag.bin"
    header = struct.pack("<iiii", 0x44535031, 1, 8, 0)
    record = struct.pack("<ddiiddd", 10.0, 0.5, 4, 0, 100.0, -20.0, 7.0)
    path.write_bytes(header + record)
    assert _unknown(read_swmm_step_diag(path), "swmm_step") == []


def test_dt_limiter_capture_variables_are_in_the_vocabulary(tmp_path):
    path = tmp_path / "dt_limiter.bin"
    header = struct.pack("<iiii", 0x44444C31, 1, 8, 0)
    record = struct.pack("<ddiiiidd", 1.0, 0.25, 6, 11, 22, 0, 1.5, 9.75)
    path.write_bytes(header + record)
    assert _unknown(read_dt_limiter(path), "dt_limiter") == []


def test_wet_cells_capture_variables_are_in_the_vocabulary(tmp_path):
    path = tmp_path / "wet_cells.csv"
    path.write_text("%print_id, simtime, rank, wet_mean, wet_at_print\n1,120.0,0,1.5,2\n")
    assert _unknown(read_wet_cells(path), "wet_cells") == []


def test_a_name_no_reader_decodes_is_still_refused_on_a_coupling_group():
    assert "test_unregistered_metric" not in _owner_names("swmm_step")


@pytest.mark.parametrize("capture", [c.name for c in COUPLING_CAPTURES])
def test_each_capture_group_has_the_one_tritonswmm_owner(capture):
    owner = registry.owner_of_group(f"{GROUP}/{capture}")
    assert owner is not None and owner.declare().key == "tritonswmm"
