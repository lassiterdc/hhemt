"""An unreadable fill layer is a preflight issue, not an exception."""

import pytest

from hhemt.surface.config import StorageDispositions
from hhemt.validation import preflight_validate
from tests.test_surface_storage_dispositions import configs  # noqa: F401


@pytest.mark.parametrize("content", [None, "not a vector layer"], ids=["absent", "unrecognised"])
def test_preflight_reports_unreadable_fill_layer(configs, tmp_path, content):  # noqa: F811
    system, analysis = configs
    layer = tmp_path / "storage.gpkg"
    if content is not None:
        layer.write_text(content)
    system.surface_preparation.storage = StorageDispositions(
        fill_layer=layer, node_attribute="node", fill_elevation_attribute="level_m"
    )
    result = preflight_validate(system, analysis)
    assert any(issue.field == "system.surface_preparation.storage.fill_layer" for issue in result.errors), str(result)
