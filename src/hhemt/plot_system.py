from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import rioxarray as rxr

from hhemt.exceptions import ProcessingError
from hhemt.plot_utils import plot_continuous_raster

if TYPE_CHECKING:
    from hhemt.surface.locator import SurfaceProducts

    from .system import TRITONSWMM_system


class TRITONSWMM_system_plotting:
    def __init__(self, system: "TRITONSWMM_system") -> None:
        self._system = system
        self.cfg_system = system.cfg_system
        self.sys_paths = system.sys_paths

    def _require_prepared_dem(self) -> "SurfaceProducts":
        from hhemt.surface.locator import SurfaceProducts

        products = SurfaceProducts.for_system(self.cfg_system)
        if not products.dem.is_file():
            raise ProcessingError(
                "plot prepared DEM",
                products.dem,
                "Re-run system setup for this analysis to rebuild the prepared surface.",
            )
        return products

    def processed_dem(self, ax=None):
        return self._plot_prepared_dem(self._require_prepared_dem(), ax=ax)

    def _plot_prepared_dem(self, products: "SurfaceProducts", ax=None):
        from hhemt.surface.outside_watershed import outside_watershed_sentinel

        dem_outside_watershed_height = outside_watershed_sentinel(self.cfg_system)
        dem_building_height = self.cfg_system.dem_building_height
        watershed_shapefile = self.cfg_system.watershed_gis_polygon
        res = self.cfg_system.target_dem_resolution
        ax_title = f"DEM ({res}m)"

        # The native terrain: the merged lattice once setup has published it, else the first local source file.
        if products.merged_native.exists():
            rds_dem_unprocessed = rxr.open_rasterio(products.merged_native, masked=True)
        else:
            first = next(entry.path for entry in self.cfg_system.surface_preparation.sources if entry.path is not None)
            rds_dem_unprocessed = rxr.open_rasterio(first)
        rds_dem_processed = rxr.open_rasterio(products.dem, masked=True)

        rds_dem_fullres_for_plotting = self._process_dem_for_plotting(
            rds_dem_unprocessed, dem_outside_watershed_height, dem_building_height
        )
        vmin = rds_dem_fullres_for_plotting.min()
        vmax = rds_dem_fullres_for_plotting.max()
        if ax is None:
            fig, ax = plt.subplots(1, 2, figsize=(5, 4), layout="constrained")
        ax2 = plot_continuous_raster(
            rds_dem_processed,  # type: ignore
            cbar_lab="elevation",
            cmap="terrain",
            watershed_shapefile=watershed_shapefile,
            watershed_shapefile_color="red",
            vmin=vmin,
            vmax=vmax,
            ax=ax,
            set_over="white",
        )
        ax2.set_title(ax_title)
        return ax

    def processed_mannings(self, ax=None):
        rds_mannings = self._system.mannings_rds
        vmin = rds_mannings.min()
        vmax = rds_mannings.max()
        watershed_shapefile = self.cfg_system.watershed_gis_polygon
        res = self.cfg_system.target_dem_resolution
        ax_title = f"Mannings ({res}m)"
        if ax is None:
            fig, ax = plt.subplots(1, 2, figsize=(5, 4), layout="constrained")
        ax2 = plot_continuous_raster(
            rds_mannings,
            cbar_lab="mannings",
            cmap="viridis",
            watershed_shapefile=watershed_shapefile,
            watershed_shapefile_color="red",
            vmin=vmin,
            vmax=vmax,
            ax=ax,
        )
        ax2.set_title(ax_title)
        return ax

    def dem_and_mannings(self):
        products = self._require_prepared_dem()
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        self._plot_prepared_dem(products, ax=axes[0])
        self.processed_mannings(ax=axes[1])

    def _process_dem_for_plotting(self, rds_dem, dem_out_of_watershed=None, dem_building_height=None):
        """
        Docstring for _process_dem_for_plotting

        :param rds_dem: dem dataset
        :param dem_out_of_watershed: height assigned to DEM outside of watershed
        :param dem_building_height: height assigned to DEM where it overlaps buildings

        This assigns n/a to all dem grid cells that are outside of the watershed or represent buildings
        """
        rds_dem_plot_ready = rds_dem.copy()
        if dem_out_of_watershed is not None:
            mask_not_out_of_shed = rds_dem != dem_out_of_watershed
            rds_dem_plot_ready = rds_dem_plot_ready.where(mask_not_out_of_shed)
        if dem_building_height is not None:
            mask_not_building = rds_dem != dem_building_height
            rds_dem_plot_ready = rds_dem_plot_ready.where(mask_not_building)
        return rds_dem_plot_ready
