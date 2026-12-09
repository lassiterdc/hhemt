"""AC-F3-1 (DR-12): the Licensing subsection of the metadata section and the bundle's unset-license finding.

The subsection maps every input dataset and every program to its license: the retrieved layers from their source
descriptors, the user-supplied layers from the license the configuration declares (unset reads ``unknown``), the
datasets of each prebuilt model directory and the programs of each adapter license declaration from the RO-Crate, and
hhemt itself. Items sharing one license share a row. It enforces nothing.

The crate entities are written by ``provenance._solver_license_records``, the writer the real crate uses, so a change to
the crate's license vocabulary fails here rather than rendering a silently empty table. Every test writes only
``tmp_path`` files; none compiles or runs a solver.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from hhemt.bundle._emit import _unset_layer_license_findings, _write_bundle_manifest
from hhemt.config.report import report_config
from hhemt.provenance import _solver_license_records
from hhemt.report_renderers import metadata
from hhemt.retrieval.registry import get_descriptor
from hhemt.surface.config import InputReference, SurfacePreparation

_REFUSE = {"method": "refuse"}
_HHEMT_LICENSE = "AGPL-3.0-or-later"


def _stanza(*sources: dict, footprints: dict | None = None) -> SurfacePreparation:
    """A surface stanza over the given sources; a path source names the horizontal and vertical EPSG it requires."""
    return SurfacePreparation.model_validate(
        {
            "sources": [
                {"horizontal_epsg": 6347, "vertical_epsg": 5703, **source} if "path" in source else source
                for source in sources
            ],
            "missing_values": {"inside_source": _REFUSE, "between_sources": _REFUSE, "outside_sources": _REFUSE},
            "outside_watershed": {"treatment": "open"},
            "footprints": footprints,
        }
    )


def _analysis(stanza: SurfacePreparation, analysis_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_dir=analysis_dir),
        cfg_analysis=SimpleNamespace(analysis_id="A1", prebuilt_model_directories=None),
        cfg_hpc_system=None,
        _system=SimpleNamespace(cfg_system=SimpleNamespace(surface_preparation=stanza)),
    )


def _crate(analysis: SimpleNamespace, *keys: str) -> dict:
    """A crate document holding the license entities the real writer emits for the adapters ``keys``."""
    _records, entities = _solver_license_records(analysis, keys, {})
    return {"@context": "https://w3id.org/ro/crate/1.1/context", "@graph": entities}


@pytest.fixture(autouse=True)
def _pinned_hhemt_license(monkeypatch: pytest.MonkeyPatch) -> None:
    """hhemt's own license is read from its installed distribution, which an editable install can leave stale."""
    monkeypatch.setattr(metadata, "_hhemt_license", lambda: _HHEMT_LICENSE)


def _rows(html: str, heading_id: str) -> dict[str, str]:
    """``{license: row html}`` of the table that follows the ``<h4 id=heading_id>`` heading."""
    section = html.split(f'<h4 id="{heading_id}">', 1)[1]
    table = section.split("</table>", 1)[0]
    return dict(re.findall(r"<tr><td><code>(.*?)</code></td>(.*?)</tr>", table, flags=re.DOTALL))


def _surface_layers() -> SurfacePreparation:
    return _stanza(
        {"name": "dem", "path": "/data/dem.tif"},
        {"name": "landcover", "descriptor": "nlcd"},
        footprints={"descriptor": "ms_building_footprints"},
    )


def test_subsection_lists_descriptor_user_and_adapter_licenses(tmp_path: Path) -> None:
    """NLCD and Microsoft footprints by descriptor, a user DEM with no license, and the triton adapter."""
    analysis = _analysis(_surface_layers(), tmp_path)
    html = metadata._build_licensing_html(_crate(analysis, "triton"), analysis)

    data = _rows(html, "licensing-data")
    nlcd = get_descriptor("nlcd")
    assert "ms_building_footprints" in data["ODbL-1.0"]
    assert "landcover" in data[nlcd.license_applied]
    assert "dem: user-supplied file" in data["unknown"]
    # The statements a descriptor quotes travel with its row.
    assert nlcd.license_statements[0]["url"] in data[nlcd.license_applied]

    software = _rows(html, "licensing-software")
    assert "TRITON (adapter triton)" in software["TRITON Software License"]
    assert "hhemt" in software[_HHEMT_LICENSE]


def test_items_sharing_one_license_share_a_row_and_unknown_sorts_last(tmp_path: Path) -> None:
    stanza = _stanza(
        {"name": "dem_a", "path": "/data/a.tif", "license": "CC-BY-4.0"},
        {"name": "dem_b", "path": "/data/b.tif", "license": "CC-BY-4.0"},
        {"name": "dem_c", "path": "/data/c.tif", "license": "CC0-1.0"},
        {"name": "dem_d", "path": "/data/d.tif"},
    )
    html = metadata._build_licensing_html(None, _analysis(stanza, tmp_path))

    data = _rows(html, "licensing-data")
    assert list(data) == ["CC-BY-4.0", "CC0-1.0", "unknown"]
    assert "dem_a" in data["CC-BY-4.0"] and "dem_b" in data["CC-BY-4.0"]
    assert "dem_c" not in data["CC-BY-4.0"]


def test_prebuilt_directory_datasets_come_from_the_crate(tmp_path: Path) -> None:
    prebuilt = {
        "@id": "#prebuilt-tritonswmm",
        "@type": "CreativeWork",
        "datasetLicenses": [
            {"dataset": "hydraulic network", "license": "CC-BY-4.0"},
            {"dataset": "rainfall", "license": "unknown"},
        ],
    }
    analysis = _analysis(_stanza({"name": "dem", "path": "/data/dem.tif", "license": "CC0-1.0"}), tmp_path)
    html = metadata._build_licensing_html({"@graph": [prebuilt]}, analysis)

    data = _rows(html, "licensing-data")
    assert "hydraulic network (prebuilt model directory of tritonswmm)" in data["CC-BY-4.0"]
    assert "rainfall" in data["unknown"]


def test_missing_crate_states_that_no_adapter_declaration_is_shown(tmp_path: Path) -> None:
    html = metadata._build_licensing_html(None, _analysis(_surface_layers(), tmp_path))
    assert "no adapter license declaration is shown" in html
    # hhemt itself needs no crate.
    assert "hhemt" in _rows(html, "licensing-software")[_HHEMT_LICENSE]


def test_rendered_page_carries_the_licensing_section(tmp_path: Path) -> None:
    analysis_dir = tmp_path / "analysis"
    analysis_dir.mkdir()
    analysis = _analysis(_surface_layers(), analysis_dir)
    (analysis_dir / "ro-crate-metadata.json").write_text(json.dumps(_crate(analysis, "triton")))

    output = analysis_dir / "plots" / "metadata.html"
    metadata.render(analysis, report_config(), output)
    html = output.read_text()

    assert 'id="licensing"' in html and 'href="#licensing"' in html
    assert "ODbL-1.0" in html
    # Each retrieved layer's manifest is declared as a source, by its descriptor, whether or not it exists.
    manifest = json.loads(output.with_name("metadata.manifest.json").read_text())
    declared = manifest["source_paths_relative"]
    for key in ("nlcd", "ms_building_footprints"):
        assert any(path.endswith(f"/{key}/manifest.json") for path in declared)


def test_bundle_reports_one_finding_for_the_unset_layer(tmp_path: Path) -> None:
    """Only a user-supplied layer with no license is a finding; a descriptor and an explicit ``unknown`` are not."""
    stanza = _stanza(
        {"name": "dem", "path": "/data/dem.tif"},
        {"name": "bathymetry", "path": "/data/bathy.tif", "license": "unknown"},
        {"name": "landcover", "descriptor": "nlcd"},
        footprints={"descriptor": "ms_building_footprints"},
    )
    findings = _unset_layer_license_findings(_analysis(stanza, tmp_path))
    assert len(findings) == 1 and "'dem'" in findings[0]

    staging = tmp_path / "staging"
    staging.mkdir()
    _write_bundle_manifest(staging, {}, "A1", "deadbeef", unset_layer_license_findings=findings)
    assert json.loads((staging / "bundle_manifest.json").read_text())["unset_layer_license_findings"] == findings

    clean = tmp_path / "clean"
    clean.mkdir()
    _write_bundle_manifest(clean, {}, "A1", "deadbeef", unset_layer_license_findings=[])
    assert "unset_layer_license_findings" not in json.loads((clean / "bundle_manifest.json").read_text())


def test_license_is_refused_beside_a_descriptor() -> None:
    with pytest.raises(ValidationError, match="descriptor records its own license"):
        InputReference(descriptor="nlcd", license="CC0-1.0")
    assert InputReference(path="/data/dem.tif").license is None


def _write_manifest(directory: Path, key: str, license_applied: str, url: str) -> Path:
    """A retrieval manifest as ``fetcher.fetch`` writes it, carrying a license the registry does not."""
    path = directory / key / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "descriptor_key": key,
                "license_applied": license_applied,
                "license_reason": None,
                "license_statements": [{"text": "from the manifest", "url": url, "read_date": "2026-01-02"}],
            }
        )
    )
    return path


def test_retrieved_layer_license_comes_from_the_manifest_not_the_registry(tmp_path: Path) -> None:
    system_directory = tmp_path / "system"
    _write_manifest(
        system_directory / "surface" / "retrieved", "nlcd", "CC-BY-4.0", "https://example.org/manifest-terms"
    )
    analysis = _analysis(_surface_layers(), tmp_path / "analysis")
    analysis._system.cfg_system.system_directory = system_directory

    data = _rows(metadata._build_licensing_html(None, analysis), "licensing-data")

    assert "landcover" in data["CC-BY-4.0"] and "https://example.org/manifest-terms" in data["CC-BY-4.0"]
    assert get_descriptor("nlcd").license_applied not in data
    # The footprints layer has no manifest here, so its row names the registry as its source.
    assert "descriptor registry" in data["ODbL-1.0"]


def test_bundle_archives_each_manifest_under_its_descriptor_and_the_bundle_page_reads_it(tmp_path: Path) -> None:
    from hhemt.bundle._emit import _harvest_sources

    system_directory = tmp_path / "system"
    retrieved = system_directory / "surface" / "retrieved"
    nlcd = _write_manifest(retrieved, "nlcd", "CC-BY-4.0", "https://example.org/nlcd")
    footprints = _write_manifest(retrieved, "ms_building_footprints", "ODbL-1.0", "https://example.org/ms")
    analysis_dir = tmp_path / "analysis"
    analysis_dir.mkdir()

    entries, _absent, _shallow = _harvest_sources({"metadata": [nlcd, footprints]}, analysis_dir)
    assert sorted(entries) == [
        "external/retrieved/ms_building_footprints/manifest.json",
        "external/retrieved/nlcd/manifest.json",
    ]

    # Re-rendered from the bundle: the live cache is gone and the page reads the archived copies.
    for archive_name, source in entries.items():
        target = analysis_dir / archive_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    bundle_analysis = _analysis(_surface_layers(), analysis_dir)
    bundle_analysis._system.cfg_system.system_directory = tmp_path / "gone"
    data = _rows(metadata._build_licensing_html(None, bundle_analysis), "licensing-data")
    assert "https://example.org/nlcd" in data["CC-BY-4.0"] and "ms_building_footprints" in data["ODbL-1.0"]
    assert "descriptor registry" not in data["ODbL-1.0"]


def test_publish_lists_the_unset_layer_license_beside_the_prebuilt_findings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from hhemt import publishing

    class _Target:
        def publish(self, **_kwargs):
            return {"target": "zenodo", "data_doi": None}

    monkeypatch.setattr(publishing, "_sidecar_declares_license", lambda _dir: True)
    monkeypatch.setattr(publishing, "_read_license_from_sidecar", lambda _dir: "CC-BY-4.0")
    monkeypatch.setattr(publishing, "_deposit_set", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        publishing, "validate_deposit_size", lambda *_a, **_k: {"fits": True, "total_bytes": 0, "limit_bytes": 0}
    )
    monkeypatch.setattr(publishing, "_TARGETS", {"zenodo": _Target})
    stanza = _stanza(
        {"name": "dem", "path": "/data/dem.tif"}, {"name": "bathy", "path": "/data/b.tif", "license": "CC0-1.0"}
    )
    analysis = _analysis(stanza, tmp_path)
    analysis.cfg_analysis.dataset_license = "CC-BY-4.0"

    result = publishing.publish_analysis(analysis, target="zenodo")

    assert result["findings"] == _unset_layer_license_findings(analysis)
    assert len(result["findings"]) == 1 and "'dem'" in result["findings"][0]
