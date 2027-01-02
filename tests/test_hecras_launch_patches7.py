"""Seventh set of Rivanna launch patches of the Norfolk HEC-RAS ensemble, upstreamed: the shared build stamp of
``hecras2dpipe`` carries the digest of the translator's source, so a translator change is a new build and a cached
shared build is never reused stale.

Every check runs on stand-ins; no Wine, image or solver runs.
"""

from __future__ import annotations

from types import SimpleNamespace

from hhemt.adapters import registry
from hhemt.adapters.hecras2dpipe import KEY, Hecras2dPipeAdapter


def _system(tmp_path):
    swmm = tmp_path / "model.inp"
    swmm.write_text("[TITLE]\n")
    dem = tmp_path / "dem.asc"
    dem.write_text("ncols 1\nnrows 1\nxllcorner 0\nyllcorner 0\ncellsize 10\nNODATA_value -9999\n1.0\n")
    return SimpleNamespace(
        cfg_system=SimpleNamespace(SWMM_model=swmm, supplementary_inputs=None),
        sys_paths=SimpleNamespace(dem_processed=dem),
    )


def test_stamp_changes_with_translator_digest(tmp_path, monkeypatch):
    adapter = registry.get(KEY)
    system = _system(tmp_path)
    before = adapter.shared_stamp_extra(system)
    monkeypatch.setattr(Hecras2dPipeAdapter, "_translator_digest", staticmethod(lambda: "changed"))
    after = adapter.shared_stamp_extra(system)
    assert before != after
    assert "translator:changed" in after


def test_stamp_is_stable_without_translator_change(tmp_path):
    adapter = registry.get(KEY)
    system = _system(tmp_path)
    assert adapter.shared_stamp_extra(system) == adapter.shared_stamp_extra(system)
