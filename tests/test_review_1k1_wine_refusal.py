"""Reviewer probes: route wine of ``hecras2dpipe`` is refused before the family composes anything."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt.adapters.hecras2dpipe import Hecras2dPipeAdapter
from hhemt.exceptions import ConfigurationError

pytestmark = pytest.mark.contract("hecras-launch-phases")


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("pickup", [False, True])
def test_wine_refusal_precedes_the_family_composition_and_keeps_earlier_results(tmp_path, flag, pickup):
    folder = tmp_path / "sim" / "out_hecras2dpipe"
    folder.mkdir(parents=True)
    for name in ("proj.p01.hdf", "proj.p01.tmp.hdf", "launch_inputs.sha256", "solve.log"):
        (folder / name).write_bytes(name.encode())
    # No solver image is configured, so reaching the family's composition would fail with another error.
    run = SimpleNamespace(
        _analysis=SimpleNamespace(
            cfg_analysis=SimpleNamespace(n_omp_threads=2, hecras_solve_requires_launch_manifest=flag),
            _system=SimpleNamespace(cfg_system=SimpleNamespace(solver_images={})),
        ),
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis_level_model_logfile=lambda key: tmp_path / "model.log",
    )
    before = {path: path.read_bytes() if path.is_file() else None for path in tmp_path.rglob("*")}

    with pytest.raises(ConfigurationError, match="completion contract"):
        Hecras2dPipeAdapter("wine").compose_launch(run, pickup_where_leftoff=pickup)

    assert {path: path.read_bytes() if path.is_file() else None for path in tmp_path.rglob("*")} == before
    assert not hasattr(run, "_hecras_solve_attempt")
