"""Map setup for the plots of the region."""

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt

from swing3.config import REGION


def setup_map(ax: plt.Axes, left_labels: bool = True, bottom_labels: bool = True) -> None:
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=cfeature.COLORS["water"])
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=cfeature.COLORS["land"])
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=1)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, linestyle="--")
    gridlines = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.6)
    gridlines.top_labels = False
    gridlines.right_labels = False
    gridlines.left_labels = left_labels
    gridlines.bottom_labels = bottom_labels
    ax.set_extent(
        [REGION["lon_min"], REGION["lon_max"], REGION["lat_min"], REGION["lat_max"]], crs=ccrs.PlateCarree()
    )
