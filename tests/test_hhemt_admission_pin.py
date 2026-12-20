"""Pin the pytest-admission declaration in the hhemt environment specification (C15, DR-16)."""

from pathlib import Path

import yaml

ENVIRONMENT_YAML = Path(__file__).resolve().parents[1] / "environment.yaml"


def _pip_specs() -> list[str]:
    deps = yaml.safe_load(ENVIRONMENT_YAML.read_text())["dependencies"]
    pip_blocks = [d["pip"] for d in deps if isinstance(d, dict) and "pip" in d]
    assert len(pip_blocks) == 1
    return pip_blocks[0]


def test_pytest_admission_pinned_exactly() -> None:
    specs = [s for s in _pip_specs() if s.split("==")[0].strip() == "pytest-admission"]
    assert specs == ["pytest-admission==0.7.0"]
