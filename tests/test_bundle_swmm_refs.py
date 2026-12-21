"""The bundle carries the files a SWMM model names, rewrites the model's FILE rows, and records digests.

Obligations pinned here:
- AC-A1-1: an emit over a model whose ``[TIMESERIES] FILE`` rows name absolute per-user paths carries both
  files under ``hhemt_ref_timeseries_{index}`` names, the carried model names only those names, and the
  zero-user-info check passes on the model member.
- AC-A1-2: renaming a source file (stem or extension) changes no byte of the rewritten model or of any
  carried name; a ``[RAINGAGES] FILE`` row and a ``[BACKDROP] FILE`` row are rewritten and not carried; an
  absent ``[TEMPERATURE] FILE`` input refuses at planning time naming section and row index.
- AC-A1-3: a declared input holding a per-user path is refused before any member is staged or written.

SOLVER-FREE: every arm writes inputs and configs over ``tmp_path`` and runs the real planner, scanner or
``emit_bundle``. No fixture compiles or runs a solver.

Producer-shaped paths are BUILT FROM FRAGMENTS below, never written as literals, so this file is not itself
a hit for the repository's anonymization guard.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import zipfile
from contextlib import contextmanager
from pathlib import Path

import pytest

from hhemt.bundle import _emit
from hhemt.bundle._swmm_refs import plan_model
from hhemt.exceptions import ConfigurationError, ProcessingError
from tests.test_publish_deposit_paths import _put, _world

_HOME_DIR = "ho" + "me"
_USER_DIR = "some" + "one"
_ACCOUNT = "hydro" + "-lab"


def _per_user_dir(tmp_path: Path) -> Path:
    """A temporary directory whose path carries a synthetic per-user root segment."""
    return tmp_path / _HOME_DIR / _USER_DIR


def _model_text(body: str) -> str:
    return "[OPTIONS]\nFLOW_UNITS CMS\n\n" + body


def _prepare_emit(monkeypatch, world) -> None:
    """Quiet the emit's environment and give the analysis an empty figure manifest to harvest."""
    monkeypatch.delenv("HHEMT_REPREX_BLOCKLIST", raising=False)
    monkeypatch.setattr(getpass, "getuser", lambda: "zz")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/nonexistent-home-for-the-test")))
    monkeypatch.setattr(_emit, "_get_toolkit_git_sha", lambda strict=True: "deadbeef0000")
    plots = world.ad / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    (plots / "fig.manifest.json").write_text(json.dumps({"source_paths_relative": []}))


@contextmanager
def _forbid_staging(entered: list[bool]):
    entered.append(True)
    raise AssertionError("emit entered staging")
    yield  # pragma: no cover


def test_emit_rewrites_swmm_model_and_carries_timeseries_files(tmp_path, monkeypatch):
    """AC-A1-1 and DR-3: both TIMESERIES files are carried under minted names and the manifest records digests.

    Property: the carried model holds only ``hhemt_ref_timeseries_{index}`` names, both referenced files are
        archived under those names beside the model, and ``bundle_manifest.json`` records the model's before
        and after sha256 and each carried file's minted name, section, row index and sha256.
    Kills it: carrying SWMM_model byte for byte, leaving a source path in the model, carrying a file under its
        source name, or omitting the manifest digests.
    """
    refdir = _per_user_dir(tmp_path)
    rain_bytes = b"01/01/2020 00:00 1.0\n01/01/2020 00:05 2.0\n"
    level_bytes = b"01/01/2020 00:00 0.25\n"
    rain = _put(refdir / "rain.dat", rain_bytes)
    level = _put(refdir / "level.ts", level_bytes)
    model = _put(
        tmp_path / "network.inp",
        _model_text(f'[TIMESERIES]\nrain FILE "{rain}"\nlevel FILE {level}\n'),
    )
    world = _world(tmp_path, system_over={"SWMM_model": str(model)})
    _prepare_emit(monkeypatch, world)

    archive = _emit.emit_bundle(world.analysis, world.base / "bundles" / "bundle.zip")
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        carried_model = zf.read("external/network.inp")
        manifest = json.loads(zf.read("bundle_manifest.json"))
        carried_rain = zf.read("external/hhemt_ref_timeseries_000")
        carried_level = zf.read("external/hhemt_ref_timeseries_001")

    assert "external/hhemt_ref_timeseries_000" in names
    assert "external/hhemt_ref_timeseries_001" in names
    assert carried_rain == rain_bytes
    assert carried_level == level_bytes
    joined_names = "\n".join(names)
    for source in (rain, level):
        assert source.name not in joined_names

    text = carried_model.decode()
    assert 'rain FILE "hhemt_ref_timeseries_000"' in text
    assert "level FILE hhemt_ref_timeseries_001" in text
    assert str(refdir) not in text
    assert "rain.dat" not in text and "level.ts" not in text

    record = manifest["swmm_model_refs"]
    assert record["model_sha256_before"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert record["model_sha256_after"] == hashlib.sha256(carried_model).hexdigest()
    assert {entry["name"]: entry for entry in record["carried_files"]} == {
        "hhemt_ref_timeseries_000": {
            "name": "hhemt_ref_timeseries_000",
            "section": "TIMESERIES",
            "row_index": 0,
            "sha256": hashlib.sha256(rain_bytes).hexdigest(),
        },
        "hhemt_ref_timeseries_001": {
            "name": "hhemt_ref_timeseries_001",
            "section": "TIMESERIES",
            "row_index": 1,
            "sha256": hashlib.sha256(level_bytes).hexdigest(),
        },
    }
    assert manifest["zero_user_info"]["pattern_rules"] == "checked"
    manifest_text = json.dumps(manifest)
    assert str(refdir) not in manifest_text
    assert "rain.dat" not in manifest_text and "level.ts" not in manifest_text


def test_renaming_a_source_file_changes_no_rewritten_byte_or_minted_name(tmp_path):
    """AC-A1-2: a source stem or extension never reaches the rewritten model or a minted name.

    Property: two models identical except for the referenced file's stem and extension (one extension equal to
        an account-like string) rewrite to the same bytes and the same minted names.
    Kills it: deriving a minted name or row text from the source filename, stem or extension.
    """
    refdir = _per_user_dir(tmp_path)
    payload = b"01/01/2020 00:00 1.0\n"
    first = _put(refdir / "storm.dat", payload)
    second = _put(refdir / f"other.{_ACCOUNT}", payload)
    plan_first = plan_model(_put(tmp_path / "a.inp", f'[TIMESERIES]\nrain FILE "{first}"\n'))
    plan_second = plan_model(_put(tmp_path / "b.inp", f'[TIMESERIES]\nrain FILE "{second}"\n'))

    assert plan_first.carried_model == plan_second.carried_model
    assert [ref.minted_name for ref in plan_first.carried] == ["hhemt_ref_timeseries_000"]
    assert [ref.minted_name for ref in plan_second.carried] == ["hhemt_ref_timeseries_000"]
    expected = b'[TIMESERIES]\nrain FILE "hhemt_ref_timeseries_000"\n'
    assert plan_first.carried_model == expected
    assert b"storm.dat" not in plan_first.carried_model
    assert _ACCOUNT.encode() not in plan_second.carried_model
    assert _ACCOUNT not in plan_second.carried[0].minted_name


def test_table_t1_dispositions_and_absent_temperature_refusal(tmp_path):
    """AC-A1-2 and DR-1: every FILE-row kind takes its table T1 disposition; an absent carried input refuses.

    Property: ``[FILES] USE`` and ``[TEMPERATURE] FILE`` are carried and rewritten; ``[FILES] SAVE``,
        ``[RAINGAGES] FILE`` and ``[BACKDROP] FILE`` are rewritten and not carried, even when their files do
        not exist; an absent ``[TEMPERATURE] FILE`` input raises during planning naming section and row index.
    Kills it: carrying SAVE/RAINGAGES/BACKDROP files, skipping their rewrite, or not refusing an absent
        engine-opened input with its section and row index.
    """
    rain = _put(tmp_path / "rain.dat", "01/01/2020 00:00 1.0\n")
    temp = _put(tmp_path / "temp.dat", "01/01/2020 00:00 10.0\n")
    model = _put(
        tmp_path / "m.inp",
        _model_text(
            "[TIMESERIES]\nrain FILE rain.dat\n\n"
            "[TEMPERATURE]\nFILE temp.dat\n\n"
            "[FILES]\nUSE RAINFALL rain.dat\nSAVE OUTFLOWS out.dat\n\n"
            "[RAINGAGES]\nRG INTENSITY 00:05 1.0 FILE absent_rain.dat STA IN\n\n"
            "[BACKDROP]\nFILE absent_bg.png\n"
        ),
    )
    plan = plan_model(model)
    assert [(ref.minted_name, ref.section, ref.row_index, ref.source) for ref in plan.carried] == [
        ("hhemt_ref_timeseries_000", "TIMESERIES", 0, rain),
        ("hhemt_ref_temperature_000", "TEMPERATURE", 0, temp),
        ("hhemt_ref_files_000", "FILES", 0, rain),
    ]
    text = plan.carried_model.decode()
    for minted in (
        "hhemt_ref_timeseries_000",
        "hhemt_ref_temperature_000",
        "hhemt_ref_files_000",
        "hhemt_ref_files_001",
        "hhemt_ref_raingages_000",
        "hhemt_ref_backdrop_000",
    ):
        assert minted in text
    for absent in ("out.dat", "absent_rain.dat", "absent_bg.png"):
        assert absent not in text
    assert plan.row_count == 6
    assert plan.manifest_record()["carried_files"] == [
        {
            "name": ref.minted_name,
            "section": ref.section,
            "row_index": ref.row_index,
            "sha256": ref.sha256,
        }
        for ref in plan.carried
    ]

    absent_model = _put(
        tmp_path / "bad.inp",
        _model_text("[TEMPERATURE]\nSNOWMELT 0 0 0 0 0 0\nFILE gone.dat\n"),
    )
    with pytest.raises(ConfigurationError) as info:
        plan_model(absent_model)
    message = str(info.value)
    assert "[TEMPERATURE]" in message
    assert "row 1" in message


def test_declared_input_holding_a_per_user_path_is_refused_before_staging(tmp_path, monkeypatch):
    """AC-A1-3 and DR-5: the pre-staging scan refuses a declared input carrying a per-user path.

    Property: an emit over a world whose declared lookup file holds a per-user path raises ``ProcessingError``
        naming the member and the pattern layer, never enters staging, and writes no output.
    Kills it: scanning only after staging/archive write, or missing a text declared input.
    """
    secret = _per_user_dir(tmp_path) / "secret.txt"
    _put(secret, "data\n")
    lookup = _put(tmp_path / "lookup.csv", f"class,{secret}\n")
    world = _world(tmp_path, system_over={"landuse_lookup_file": str(lookup)})
    _prepare_emit(monkeypatch, world)
    entered: list[bool] = []
    monkeypatch.setattr(_emit, "_staging_dir", lambda parent: _forbid_staging(entered))
    output = world.base / "bundles" / "bundle.zip"

    with pytest.raises(ProcessingError) as info:
        _emit.emit_bundle(world.analysis, output)

    message = str(info.value)
    assert entered == []
    assert "external/lookup.csv" in message
    assert "pattern_rules" in message
    assert str(secret) not in message
    assert not output.exists()
    assert not list(output.parent.iterdir())


def test_rewritten_model_with_unrewritten_per_user_path_is_refused_before_staging(tmp_path, monkeypatch):
    """DR-5: the rewritten SWMM model is scanned before staging, so a path its FILE rows do not cover refuses.

    Property: a model whose ``[TIMESERIES] FILE`` row is rewritten but whose ``[TITLE]`` still names a
        per-user path raises before staging and writes no output.
    Kills it: scanning only the source model before rewrite, or scanning the rewritten model only after staging.
    """
    refdir = _per_user_dir(tmp_path)
    rain = _put(refdir / "rain.dat", b"01/01/2020 00:00 1.0\n")
    model = _put(
        tmp_path / "network.inp",
        _model_text(f'[TITLE]\nsee {rain}\n\n[TIMESERIES]\nrain FILE "{rain}"\n'),
    )
    world = _world(tmp_path, system_over={"SWMM_model": str(model)})
    _prepare_emit(monkeypatch, world)
    entered: list[bool] = []
    monkeypatch.setattr(_emit, "_staging_dir", lambda parent: _forbid_staging(entered))
    output = world.base / "bundles" / "bundle.zip"

    with pytest.raises(ProcessingError) as info:
        _emit.emit_bundle(world.analysis, output)

    message = str(info.value)
    assert entered == []
    assert "external/network.inp" in message
    assert "pattern_rules" in message
    assert str(rain) not in message
    assert not output.exists()
