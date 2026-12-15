"""How well the predictors reconstruct PE: cross-validated R² against R² on later, unseen years.

Reads the staged and temporal_prediction results, and the samples of each model (features.load_samples)
to place the out-of-time predictions on the map.
"""

import cartopy.crs as ccrs
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from swing3.config import LAST_YEAR, MODELS
from swing3.features import load_samples, model_grid
from swing3.figures.data import result
from swing3.figures.maps import setup_map
from swing3.figures.registry import figure, save
from swing3.results import result_settings

YEAR_COLORMAP = plt.cm.plasma


def _test_years() -> tuple[int, int]:
    """First and last year of the out-of-time test (the years after the training cutoff)."""
    cutoffs = {result_settings(m, "temporal_prediction").temporal_cutoff for m in MODELS}
    if len(cutoffs) != 1:
        raise ValueError(f"The models were tested on different years (training cutoffs {sorted(cutoffs)})")
    return cutoffs.pop() + 1, LAST_YEAR


# Exploratory ---------------------------------------------------------------------------


def _panel_grid(n_panels: int, panel_size: tuple[float, float], **subplot_kw):
    """A grid of four panels per row; the unused panels are hidden."""
    n_cols = 4
    n_rows = (n_panels + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(panel_size[0] * n_cols, panel_size[1] * n_rows), squeeze=False,
        constrained_layout=True, **subplot_kw,
    )  # fmt: skip
    for ax in axes.ravel()[n_panels:]:
        ax.set_visible(False)
    return fig, axes


@figure("exploratory/predict", "predicted_vs_actual")
def predicted_vs_actual():
    """Scatter of predicted against actual PE in the test years, coloured by year."""
    first, last = _test_years()
    temporal = {m: result(m, "temporal_prediction") for m in MODELS}
    fig, axes = _panel_grid(len(MODELS), (5.5, 6))
    values = np.concatenate(
        [array for m in MODELS for array in (temporal[m]["y_true_test"], temporal[m]["y_pred_test"])]
    )
    low, high = np.nanpercentile(values, [1, 99])
    for ax, m in zip(axes.flat, MODELS):
        years = temporal[m]["years_test"]
        colours = YEAR_COLORMAP((years - first) / max(last - first, 1))
        ax.scatter(
            temporal[m]["y_true_test"],
            temporal[m]["y_pred_test"],
            c=colours,
            s=20,
            alpha=0.4,
            rasterized=True,
        )
        ax.plot([low, high], [low, high], "k-", linewidth=0.8, alpha=0.6)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_title(m, fontsize=16, pad=6)
        ax.text(
            0.05, 0.95, rf"$R^2 = {temporal[m]['r2_test_mean']:.3f} \pm {temporal[m]['r2_test_std']:.3f}$",
            transform=ax.transAxes, fontsize=12, va="top",
        )  # fmt: skip
        ax.set_xlabel("Actual PE (%)", fontsize=14)
        ax.set_ylabel("Predicted PE (%)", fontsize=14)
        ax.tick_params(labelsize=12)
    mappable = plt.cm.ScalarMappable(cmap=YEAR_COLORMAP, norm=plt.Normalize(first, last))
    mappable.set_array([])
    colorbar = fig.colorbar(mappable, ax=axes.ravel().tolist(), shrink=0.5, pad=0.02, aspect=30)
    colorbar.set_label("Test year", fontsize=14)
    colorbar.set_ticks(list(range(first, last + 1)))
    colorbar.ax.tick_params(labelsize=12)
    fig.suptitle(f"Predicted vs Actual PE (test {first}-{last})", fontsize=18)
    save(fig, "predicted_vs_actual", dpi=150, bbox_inches="tight")


@figure("exploratory/predict", "residuals_by_year")
def residuals_by_year():
    """Box plot of actual minus predicted PE per test year, one panel per model."""
    fig, axes = _panel_grid(len(MODELS), (5, 5), sharey=True)
    for ax, m in zip(axes.flat, MODELS):
        temporal = result(m, "temporal_prediction")
        residuals = temporal["y_true_test"] - temporal["y_pred_test"]
        years = temporal["years_test"]
        model_years = sorted(np.unique(years).tolist())
        ax.boxplot(
            [residuals[years == year] for year in model_years],
            tick_labels=model_years,
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 1.5},
            boxprops={"facecolor": "steelblue", "alpha": 0.6},
            flierprops={"marker": ".", "markersize": 3, "alpha": 0.5},
            whiskerprops={"linewidth": 0.9},
            capprops={"linewidth": 0.9},
        )
        ax.axhline(0, color="red", linewidth=0.9, linestyle="--", alpha=0.7)
        ax.set_title(m, fontsize=16, pad=6)
        ax.set_xlabel("Test Year", fontsize=14)
        ax.tick_params(labelsize=12)
    for ax in axes[:, 0]:
        ax.set_ylabel("Residual PE (%)", fontsize=14)
    fig.suptitle("Residuals by Year", fontsize=18)
    save(fig, "residuals_by_year", dpi=150, bbox_inches="tight")


def _test_period_maps(model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean actual PE, mean predicted PE and their difference per cell over the test years.

    Returns (lat, lon, actual, predicted, actual - predicted).
    """
    temporal = result(model, "temporal_prediction")
    settings = result_settings(model, "temporal_prediction")
    where = load_samples(model, settings).where
    test = where[where["year"] > settings.temporal_cutoff]
    if len(test) != len(temporal["y_pred_test"]):
        raise ValueError(f"[{model}] {len(temporal['y_pred_test'])} predictions but {len(test)} test samples")
    lat, lon = model_grid(model)
    cell = (np.searchsorted(lat, test["lat"].values), np.searchsorted(lon, test["lon"].values))
    predicted_sum = np.zeros((len(lat), len(lon)))
    actual_sum = np.zeros((len(lat), len(lon)))
    count = np.zeros((len(lat), len(lon)), dtype=int)
    np.add.at(predicted_sum, cell, temporal["y_pred_test"])
    np.add.at(actual_sum, cell, temporal["y_true_test"])
    np.add.at(count, cell, 1)
    with np.errstate(invalid="ignore"):
        covered = count > 0
        predicted = np.where(covered, predicted_sum / count, np.nan)
        actual = np.where(covered, actual_sum / count, np.nan)
    return lat, lon, actual, predicted, actual - predicted


@figure("exploratory/predict", "spatial_pe_comparison")
def spatial_pe_comparison():
    """Maps of mean actual PE, predicted PE and their difference over the test years, one row per model."""
    first, last = _test_years()
    maps = {m: _test_period_maps(m) for m in MODELS}
    pe = np.concatenate([array for m in MODELS for array in (maps[m][2].ravel(), maps[m][3].ravel())])
    pe = pe[np.isfinite(pe)]
    pe_norm = mcolors.Normalize(vmin=float(np.percentile(pe, 2)), vmax=float(np.percentile(pe, 98)))
    difference = np.concatenate([maps[m][4].ravel() for m in MODELS])
    difference = difference[np.isfinite(difference)]
    limit = float(np.percentile(np.abs(difference), 98))
    difference_norm = mcolors.Normalize(vmin=-limit, vmax=limit)

    fig, axes = plt.subplots(
        len(MODELS), 3, figsize=(3 * 6, len(MODELS) * 2.75),
        subplot_kw={"projection": ccrs.PlateCarree()}, squeeze=False,
    )  # fmt: skip
    column_labels = ["Actual PE (%)", "Predicted PE (%)", "Actual - Predicted (%)"]
    colormaps = ["inferno", "inferno", "RdBu_r"]
    norms = [pe_norm, pe_norm, difference_norm]
    for row, m in enumerate(MODELS):
        lat, lon, actual, predicted, actual_minus_predicted = maps[m]
        for column, values in enumerate([actual, predicted, actual_minus_predicted]):
            ax = axes[row, column]
            setup_map(ax)
            mesh = ax.pcolormesh(
                lon, lat, values, transform=ccrs.PlateCarree(), cmap=colormaps[column], norm=norms[column]
            )
            if column < 2:
                pe_mesh = mesh
            else:
                difference_mesh = mesh
            if row == 0:
                ax.set_title(column_labels[column], fontsize=13, pad=5, fontweight="bold")
            if column == 0:
                ax.text(
                    -0.22,
                    0.5,
                    m,
                    transform=ax.transAxes,
                    fontsize=12,
                    va="center",
                    ha="right",
                    fontweight="bold",
                )
    fig.subplots_adjust(left=0.14, right=0.90, top=0.95, bottom=0.09, wspace=0.18, hspace=0.12)
    pe_axes = fig.add_axes([0.10, 0.045, 0.37, 0.018])
    fig.colorbar(pe_mesh, cax=pe_axes, orientation="horizontal").set_label("PE (%)", fontsize=12)
    difference_axes = fig.add_axes([0.55, 0.045, 0.30, 0.018])
    fig.colorbar(difference_mesh, cax=difference_axes, orientation="horizontal").set_label(
        "Bias (%)", fontsize=12
    )
    fig.suptitle(f"Spatial mean PE -- actual vs predicted (test {first}-{last})", fontsize=16, y=0.98)
    save(fig, "spatial_pe_comparison", dpi=150, bbox_inches="tight")
