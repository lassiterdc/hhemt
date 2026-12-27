"""The HEC-RAS solve-image recipe lays the solver and the two MKL vector-math libraries where the adapter looks."""

from __future__ import annotations

from pathlib import Path

from hhemt.adapters._hecras_family import NATIVE_SOLVER_IN_IMAGE
from hhemt.adapters._hecras_solve import solve_stage_script

_RECIPE = Path(__file__).resolve().parents[1] / "src" / "hhemt" / "sif" / "solver_recipes" / "hecras-solve.def"
_MKL_FILES = ("libmkl_vml_def.so.1", "libmkl_vml_cmpt.so.1")


def _section(start: str, end: str) -> str:
    return _RECIPE.read_text().split(start, 1)[1].split(end, 1)[0]


def test_files_section_copies_the_solver_folder_to_the_path_the_adapter_runs():
    assert _section("%files", "%post").split() == ["Linux/Linux", NATIVE_SOLVER_IN_IMAGE]
    assert f"SOLVER={NATIVE_SOLVER_IN_IMAGE}\n" in _section("%post", "%help")


def test_mkl_libraries_land_in_a_folder_the_solve_stage_puts_on_ld_library_path():
    post = _section("%post", "%help")
    script = solve_stage_script(Path("/ev"), NATIVE_SOLVER_IN_IMAGE, 1)
    assert f"{NATIVE_SOLVER_IN_IMAGE}/libs/mkl:" in script
    assert '-d "$SOLVER/libs/mkl"' in post
    for name in _MKL_FILES:
        assert f'"mkl-2021.4.0.data/data/lib/{name}"' in post
        assert f'test -f "$SOLVER/libs/mkl/{name}"' in post


def test_wheel_download_is_verified_before_it_is_unpacked():
    post = _section("%post", "%help")
    assert post.index("sha256sum -c -") < post.index("unzip -q")
