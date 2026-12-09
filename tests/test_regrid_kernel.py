"""The one regrid kernel and the native-mesh layout (DR-9): what it computes and what it refuses.

Fields are planes (or steps) so the expected value of every target cell is known without running the kernel.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_origin

from hhemt import regrid
from hhemt.exceptions import ProcessingError
from tests.adapter_double.surface_double import triangulated_grid

CRS_A = CRS.from_epsg(3857)
CRS_B = CRS.from_epsg(32618)
DST = from_origin(0.0, 6.0, 1.0, 1.0)
DST_SHAPE = (6, 6)


def plane(x, y):
    return 5.0 + 2.0 * x - 0.5 * y


def native_grid(origin_x, origin_y, shape):
    transform = from_origin(origin_x, origin_y, 1.0, 1.0)
    xs, ys = regrid.cell_centres(transform, shape)
    return transform, plane(*np.meshgrid(xs, ys))


def regrid_plane(values, transform, **overrides):
    arguments = {
        "src_crs": CRS_A,
        "src_transform": transform,
        "dst_crs": CRS_A,
        "dst_transform": DST,
        "dst_shape": DST_SHAPE,
    }
    return regrid.regrid_regular(values, **{**arguments, **overrides})


def test_a_regular_grid_offset_by_half_a_cell_is_restated_exactly_at_the_prepared_cell_centres():
    transform, values = native_grid(-0.5, 6.5, (7, 7))
    out = regrid_plane(values, transform)
    expected = plane(*np.meshgrid(*regrid.cell_centres(DST, DST_SHAPE)))
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_every_leading_axis_is_restated_independently():
    transform, values = native_grid(-0.5, 6.5, (7, 7))
    out = regrid_plane(np.stack([values, values + 10.0]), transform)
    np.testing.assert_allclose(out[1] - out[0], 10.0, atol=1e-12)


def test_an_aligned_grid_is_not_poisoned_by_a_missing_value_no_target_cell_reads():
    transform, values = native_grid(0.0, 6.0, DST_SHAPE)
    values[0, 0] = np.nan
    out = regrid_plane(values, transform, min_valid_fraction=0.9)
    assert np.isnan(out[0, 0])
    assert np.isfinite(out).sum() == out.size - 1
    np.testing.assert_allclose(out[1:], values[1:])


def test_a_target_cell_beyond_the_hull_of_source_centres_has_no_value():
    transform, values = native_grid(1.0, 6.0, (5, 5))
    out = regrid_plane(values, transform, min_valid_fraction=0.1)
    assert np.isnan(out[:, 0]).all()
    assert np.isfinite(out[:5, 1:]).all()


def test_a_crs_other_than_the_targets_is_refused_not_reprojected():
    transform, values = native_grid(-0.5, 6.5, (7, 7))
    with pytest.raises(ProcessingError, match="CRS mismatch"):
        regrid_plane(values, transform, src_crs=CRS_B)


def test_a_grid_that_is_not_north_up_is_refused():
    _, values = native_grid(-0.5, 6.5, (7, 7))
    south_up = from_origin(-0.5, 6.5, 1.0, -1.0)
    with pytest.raises(ProcessingError, match="not north-up"):
        regrid_plane(values, south_up)
    with pytest.raises(ProcessingError, match="not north-up"):
        regrid_plane(values, from_origin(-0.5, 6.5, 1.0, 1.0), dst_transform=south_up)


def test_a_disjoint_extent_is_refused():
    transform, values = native_grid(100.0, 106.0, DST_SHAPE)
    with pytest.raises(ProcessingError, match="does not overlap"):
        regrid_plane(values, transform)


def test_a_result_below_the_valid_fraction_is_refused_and_one_at_it_is_not():
    transform, values = native_grid(1.0, 6.0, (5, 5))
    valid = np.isfinite(regrid_plane(values, transform, min_valid_fraction=0.1)).mean()
    assert regrid_plane(values, transform, min_valid_fraction=valid) is not None
    with pytest.raises(ProcessingError, match="below the configured minimum"):
        regrid_plane(values, transform, min_valid_fraction=valid + 0.01)


def test_the_valid_fraction_is_judged_on_the_worst_leading_slice():
    transform, values = native_grid(-0.5, 6.5, (7, 7))
    sparse = values.copy()
    sparse[:, ::2] = np.nan
    with pytest.raises(ProcessingError, match="below the configured minimum"):
        regrid_plane(np.stack([values, sparse]), transform, min_valid_fraction=0.9)


@pytest.mark.parametrize("fraction", [0.0, 1.5])
def test_a_valid_fraction_outside_zero_to_one_is_refused(fraction):
    transform, values = native_grid(-0.5, 6.5, (7, 7))
    with pytest.raises(ProcessingError, match="min_valid_fraction"):
        regrid_plane(values, transform, min_valid_fraction=fraction)


# --- the mesh rasterizer -------------------------------------------------------------------------------------------


def mesh_dataset(face_value=lambda x, y: np.where(x < 3.0, 11.0, 12.0), face_ids=None):
    mesh = triangulated_grid(CRS_A, DST, DST_SHAPE)
    faces = mesh.face_nodes
    value = face_value(mesh.node_x[faces].mean(axis=1), mesh.node_y[faces].mean(axis=1))
    return xr.Dataset(
        {"max_water_surface_elevation": ((regrid.MESH_FACE_DIM,), value)},
        coords={
            regrid.MESH_FACE_ID: (regrid.MESH_FACE_DIM, np.arange(len(faces)) if face_ids is None else face_ids),
            regrid.MESH_NODE_ID: (regrid.MESH_NODE_DIM, np.arange(len(mesh.node_x))),
            regrid.MESH_NODE_X: (regrid.MESH_NODE_DIM, mesh.node_x),
            regrid.MESH_NODE_Y: (regrid.MESH_NODE_DIM, mesh.node_y),
            regrid.MESH_FACE_NODES: ((regrid.MESH_FACE_DIM, regrid.MESH_VERTEX_DIM), faces),
        },
        attrs={regrid.MESH_CRS_ATTR: CRS_A.to_wkt()},
    )


def rasterize(ds, **overrides):
    arguments = {"dst_crs": CRS_A, "dst_transform": DST, "dst_shape": DST_SHAPE}
    return regrid.rasterize_mesh(ds, ds["max_water_surface_elevation"], **{**arguments, **overrides})


def test_a_prepared_cell_takes_the_value_of_the_face_that_contains_its_centre():
    out = rasterize(mesh_dataset())
    assert out.shape == DST_SHAPE
    np.testing.assert_array_equal(out[:, :3], 11.0)
    np.testing.assert_array_equal(out[:, 3:], 12.0)


def test_a_mesh_that_leaves_cells_uncovered_is_refused_below_the_valid_fraction_and_leaves_them_empty_above_it():
    ds = mesh_dataset().isel({regrid.MESH_FACE_DIM: slice(0, 36)})
    out = rasterize(ds, min_valid_fraction=0.1)
    assert np.isnan(out).any() and np.isfinite(out).any()
    with pytest.raises(ProcessingError, match="below the configured minimum"):
        rasterize(ds, min_valid_fraction=0.99)


def test_a_mesh_in_another_crs_is_refused():
    with pytest.raises(ProcessingError, match="CRS mismatch"):
        rasterize(mesh_dataset(), dst_crs=CRS_B)


def test_a_mesh_beyond_the_target_extent_is_refused():
    with pytest.raises(ProcessingError, match="does not overlap"):
        rasterize(mesh_dataset(), dst_transform=from_origin(500.0, 506.0, 1.0, 1.0))


# --- the mesh layout -----------------------------------------------------------------------------------------------


def test_a_well_formed_mesh_store_passes():
    regrid.check_mesh_store(mesh_dataset(), "g/mesh/summary")


@pytest.mark.parametrize("name", [regrid.MESH_FACE_ID, regrid.MESH_NODE_ID])
def test_a_duplicated_identifier_is_refused_naming_the_variable(name):
    ds = mesh_dataset()
    ids = ds[name].values.copy()
    ids[1] = ids[0]
    with pytest.raises(ProcessingError, match=f"{name} is not unique"):
        regrid.check_mesh_store(ds.assign_coords({name: (ds[name].dims, ids)}), "g/mesh/summary")


@pytest.mark.parametrize("name", [regrid.MESH_FACE_ID, regrid.MESH_NODE_ID])
def test_a_missing_identifier_variable_is_refused(name):
    with pytest.raises(ProcessingError, match=f"no {name}"):
        regrid.check_mesh_store(mesh_dataset().drop_vars(name), "g/mesh/summary")


def test_connectivity_naming_a_node_the_store_lacks_is_refused():
    ds = mesh_dataset()
    faces = ds[regrid.MESH_FACE_NODES].values.copy()
    faces[0, 0] = ds.sizes[regrid.MESH_NODE_DIM]
    with pytest.raises(ProcessingError, match="outside"):
        regrid.check_mesh_store(
            ds.assign_coords({regrid.MESH_FACE_NODES: (ds[regrid.MESH_FACE_NODES].dims, faces)}), "g"
        )


def test_a_store_that_does_not_name_its_crs_is_refused():
    ds = mesh_dataset()
    ds.attrs = {}
    with pytest.raises(ProcessingError, match=regrid.MESH_CRS_ATTR):
        regrid.check_mesh_store(ds, "g/mesh/summary")


def test_the_layout_is_recognised_by_its_dimensions_or_its_identifiers_and_by_its_group_path():
    ds = mesh_dataset()
    assert regrid.is_mesh_dataset(ds)
    assert regrid.is_mesh_dataset(ds.drop_vars([regrid.MESH_FACE_ID, regrid.MESH_NODE_ID]))
    assert not regrid.is_mesh_dataset(xr.Dataset({"max_flood_depth": (("y", "x"), np.zeros((2, 2)))}))
    assert regrid.is_mesh_group("/doublemesh/mesh/summary")
    assert not regrid.is_mesh_group("/triton_only/surface/summary")
