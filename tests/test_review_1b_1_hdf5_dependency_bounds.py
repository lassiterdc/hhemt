"""Reviewer regression: the HDF5 bounds that make h5py's chunk_iter available (DR-4, AC-C2-1)."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _version(spec: str) -> tuple[int, ...]:
    return tuple(int(p) for p in spec.split(".") if p.isdigit())


def _lower_bound(entries: list, name: str) -> tuple[int, ...] | None:
    for entry in entries:
        if not isinstance(entry, str):
            continue
        m = re.fullmatch(rf"{re.escape(name)}\s*>=\s*([0-9][0-9.]*)", entry.strip())
        if m:
            return _version(m.group(1))
    return None


def test_pyproject_bounds_h5py():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    assert _lower_bound(deps, "h5py") == (3, 8)


def test_environment_yaml_bounds_h5py_and_hdf5():
    deps = yaml.safe_load((ROOT / "environment.yaml").read_text())["dependencies"]
    assert _lower_bound(deps, "h5py") == (3, 8)
    assert _lower_bound(deps, "hdf5") == (1, 12, 3)


def test_conda_lock_satisfies_bounds():
    deps = yaml.safe_load((ROOT / "environment-lock.yaml").read_text())["dependencies"]
    pins = {d.split("=")[0]: d.split("=")[1] for d in deps if isinstance(d, str) and d.count("=") >= 2}
    assert _version(pins["h5py"]) >= (3, 8)
    assert _version(pins["hdf5"]) >= (1, 12, 3)


def test_uv_lock_satisfies_h5py_bound():
    data = tomllib.loads((ROOT / "uv.lock").read_text())
    versions = [p["version"] for p in data["package"] if p["name"] == "h5py"]
    assert versions and all(_version(v) >= (3, 8) for v in versions)
