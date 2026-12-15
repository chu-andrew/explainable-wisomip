"""Low cloud: how much it adds to the prediction of PE, and its January-April climatology.

Reads the group_shapley result and each model's cloud file (swing3.clouds). CAM5 has no cloud
output.
"""

import cartopy.crs as ccrs
import matplotlib.pyplot as plt

from swing3.clouds import low_cloud_climatology, low_cloud_climatology_t42
from swing3.config import MODELS, PERIOD_TEXT, model_groups
from swing3.figures.maps import setup_map
from swing3.figures.registry import figure, save


def _cloud_models() -> list[str]:
    """The models with cloud output."""
    return [m for m in MODELS if "clouds" in model_groups(m)]


# Exploratory ---------------------------------------------------------------------------


def _climatology_panels(climatology_of, title: str, name: str) -> None:
    """Mean low cloud of every model, one map each; models without cloud output get an empty map."""
    n_columns = 2
    n_rows = (len(MODELS) + n_columns - 1) // n_columns
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(n_columns * 6, n_rows * 2.75),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    fig.suptitle(title, fontsize=18)
    mesh = None
    for ax, model in zip(axes.ravel(), MODELS):
        setup_map(ax)
        if model in _cloud_models():
            climatology = climatology_of(model)
            mesh = ax.pcolormesh(
                climatology["lon"].values, climatology["lat"].values, climatology.values,
                transform=ccrs.PlateCarree(), cmap="inferno",
            )  # fmt: skip
        ax.set_title(model, fontsize=14)
    for ax in axes.ravel()[len(MODELS) :]:
        ax.set_visible(False)
    fig.subplots_adjust(left=0.14, right=0.88, top=0.95, bottom=0.10, wspace=0.2, hspace=0.05)
    colorbar_ax = fig.add_axes([0.20, 0.05, 0.60, 0.02])
    fig.colorbar(mesh, cax=colorbar_ax, orientation="horizontal").set_label(
        "Low cloud fraction (%)", fontsize=14
    )
    save(fig, name, dpi=150, bbox_inches="tight")


@figure("exploratory/clouds", "low_cloud_climatology_map", "low_cloud_climatology_map_t42")
def low_cloud_climatology_exploratory():
    """Mean January-April low cloud of every model, on its own grid and on the T42 grid."""
    _climatology_panels(
        low_cloud_climatology,
        f"WisoMIP Mean Low Cloud Fraction ({PERIOD_TEXT})",
        "low_cloud_climatology_map",
    )
    _climatology_panels(
        low_cloud_climatology_t42,
        f"WisoMIP Mean Low Cloud Fraction on T42 Grid ({PERIOD_TEXT})",
        "low_cloud_climatology_map_t42",
    )
