"""Tenth set of Rivanna launch patches of the Norfolk HEC-RAS ensemble, upstreamed: the shared build's geometry
preprocess is given a Ras.exe timeout of its own, because the preparation script's 600 s default is too short for the
1.10 m terrain.

Every check runs on stand-ins; no Wine, image or solver runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_names as names

#: The preparation script's own default for ``ras_timeout_s`` when the parameters carry none.
SCRIPT_DEFAULT_TIMEOUT_S = 600


@pytest.mark.contract("hecras-published-result")
def test_the_shared_build_passes_the_preparation_script_a_timeout_longer_than_its_default(tmp_path, monkeypatch):
    dem = tmp_path / "dem.asc"
    header = "ncols 6\nnrows 4\nxllcorner 0.0\nyllcorner 0.0\ncellsize 10.0\nNODATA_value -9999\n"
    dem.write_text(header + ("1 " * 6 + "\n") * 4)

    def entry(sha):
        return SimpleNamespace(sha256=sha, engine_dir=None)

    cfg = SimpleNamespace(
        hecras_mesh=SimpleNamespace(
            mode="grid_matched", nominal_cell_size_m=10.0, breaklines=[], refinement_regions=[]
        ),
        system_directory=tmp_path / "sys",
        solver_images={"hecras2d": {"prepare": entry("a" * 64), "solve": entry("b" * 64)}},
        crs=SimpleNamespace(horizontal_epsg=32618),
        toggle_use_constant_mannings=True,
        constant_mannings=0.03,
    )
    system = SimpleNamespace(
        cfg_system=cfg,
        sys_paths=SimpleNamespace(dem_processed=dem),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(hecras_equation_set="swe_elm")),
    )
    monkeypatch.setattr(family, "shared_geometry_inputs", lambda _system, _source: ([], []))
    mesh, grid = family._mesh_settings(cfg), family.prepared_grid(system)
    seen = {}

    def run_stage(_system, _key, _stage, *, image, executable, arguments, logfile, workdir):
        seen["params"] = json.loads((Path(workdir) / "hecras_prepare.json").read_text())
        (Path(workdir) / "shared_result.json").write_text(json.dumps({"steps": [{"step": "mesh", "ok": True}]}))
        (Path(workdir) / f"{names.PROJECT_STEM}.g{names.GEOMETRY_NUMBER}.hdf").write_bytes(b"")
        return 0

    family.build_shared(system, "hecras2d", mesh, grid, tmp_path / "build", run_stage=run_stage, recompile=False)
    assert seen["params"]["ras_timeout_s"] == family.SHARED_BUILD_TIMEOUT_S
    assert family.SHARED_BUILD_TIMEOUT_S > SCRIPT_DEFAULT_TIMEOUT_S
