"""The study set-up: the region, the samples each model and analysis uses, and which data exist.

Reads the staged and temporal_prediction results (through the per-sample tables), the
regridded observations (swing3.observations) and the model grid.
"""

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from swing3.features import model_grid
from swing3.figures import style
from swing3.figures.data import sample_table
from swing3.figures.registry import figure, save


def _years_text(years: tuple[int, int]) -> str:
    return f"{years[0]} to {years[1]}"


# Region ------------------------------------------------------------------------------


@figure("poster", "study_region_map")
def study_region_map():
    """The region on the T42 grid: the ocean cells used and the land cells left out."""
    table = sample_table("CAM5")
    lat, lon = model_grid("CAM5")
    used = {(round(a, 2), round(b, 2)) for a, b in zip(table["lat"], table["lon"])}
    lat_spacing, lon_spacing = abs(lat[0] - lat[1]), abs(lon[1] - lon[0])
    lat_edges = np.sort(np.append(lat - lat_spacing / 2, lat.max() + lat_spacing / 2))
    lon_edges = np.append(lon - lon_spacing / 2, lon.max() + lon_spacing / 2)
    cell_used = np.array(
        [[(round(a, 2), round(b, 2)) in used for b in lon] for a in np.sort(lat)], dtype=float
    )
    style.apply()
    fig = plt.figure(figsize=(11.0, 5.2))
    ax = fig.add_axes([0.06, 0.15, 0.88, 0.60], projection=ccrs.PlateCarree())
    labels = [
        ("Greenland", -16, 73.6),
        ("Greenland Sea", -4, 83),
        ("Svalbard", 17.5, 82.4),
        ("Norwegian Sea", -4, 65.2),
        ("Barents Sea", 27, 77),
        ("Norway", 24.5, 66.8),
    ]
    # the larger poster text would put these two labels over the cells or the axis
    labels = [label for label in labels if label[0] not in ("Greenland", "Barents Sea")]
    for text, label_lon, label_lat in labels:
        ax.text(
            label_lon, label_lat, text, transform=ccrs.PlateCarree(),
            fontsize=12, color=style.INK_2, style="italic", ha="center", zorder=6,
        )  # fmt: skip
    ax.set_extent([-19, 30, 64, 84], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor="#e4eef6")
    ax.add_feature(cfeature.LAND, facecolor="#e6e5e0")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor=style.INK_2)
    ax.pcolormesh(
        lon_edges,
        lat_edges,
        cell_used,
        cmap=ListedColormap(["#9a9893", style.SERIES[0]]),
        vmin=0,
        vmax=1,
        alpha=0.55,
        edgecolors=style.SURFACE,
        linewidth=0.8,
        transform=ccrs.PlateCarree(),
    )
    gridlines = ax.gridlines(draw_labels=True, linewidth=0.5, color=style.INK_3, alpha=0.5, linestyle="--")
    gridlines.top_labels = gridlines.right_labels = False
    gridlines.xlabel_style = gridlines.ylabel_style = {"size": 12, "color": style.INK_2}
    fig.legend(
        handles=[
            Patch(facecolor=style.SERIES[0], alpha=0.55, label="Ocean cell (used)"),
            Patch(facecolor="#9a9893", alpha=0.55, label="Land cell (excluded)"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        fontsize=14,
    )
    save(fig, "study_region_map")
