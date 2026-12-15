"""Precipitation efficiency (PE) against the marine cold-air outbreak index (MCAO).

The hexbin and density plots read the model files directly: every January-April cell-month,
with other model fields as colours.
"""

from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.stats import gaussian_kde

from swing3.config import (
    DD_BOUNDARY_LAYER_LEVELS,
    DD_FREE_TROPOSPHERE_LEVELS,
    MODELS,
    P_850,
)
from swing3.features import compute_mcao, model_months
from swing3.figures.registry import figure, save
from swing3.model_specs import MODEL_SPECS
from swing3.months import season_positions
from swing3.paths import MEMORY, MODEL_FILES, open_file
from swing3.region import crop_region
from swing3.results import result_settings
from swing3.sst import load_sst
from swing3.variables import MODEL_VARIABLES as variables

# Exploratory: model fields of every January-April cell-month -----------------------------


class Overlay(NamedTuple):
    """A model field shown as the colour of the hexbins."""

    key: str  # file name suffix
    variable: str | None  # in the model file (None: derived)
    label: str
    reduce: str  # "median" or "mean" of the cell-months in a hexagon
    levels: tuple[int, ...] | None = None  # pressure levels averaged (hPa)
    log_colour: bool = False


OVERLAYS = [
    Overlay("dDp_median", "dDp", r"Median $\delta D$ precipitation (per mil)", "median"),
    Overlay("dexcessp_median", "dexcessp", r"Median d-excess precipitation (per mil)", "median"),
    Overlay("sh_median", "sh", r"Median surface specific humidity (kg/kg)", "median"),
    Overlay(
        "dD_free_troposphere_mean",
        "dD",
        r"Mean $\delta D$ vapor, 700 and 600 hPa (per mil)",
        "mean",
        DD_FREE_TROPOSPHERE_LEVELS,
    ),
    Overlay(
        "dD_boundary_layer_mean",
        "dD",
        r"Mean $\delta D$ vapor, 925 and 850 hPa (per mil)",
        "mean",
        DD_BOUNDARY_LAYER_LEVELS,
    ),
    Overlay("pr_mean", "pr", r"Mean surface precipitation rate (mm/day)", "mean"),
    Overlay("ev_mean", "ev", r"Mean surface evaporation rate (mm/day)", "mean"),
    Overlay(
        "pr_over_ev_mean",
        None,
        r"Mean $\ln$(surface precipitation/evaporation rate)",
        "mean",
        log_colour=True,
    ),
]
REDUCE = {"median": np.nanmedian, "mean": np.nanmean}


@MEMORY.cache
def _load_model_fields(model: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """MCAO, PE and the overlay fields of one model, as (month, lat, lon) arrays of the
    January-April months the model file shares with ERA5 SST."""
    time_dim = MODEL_SPECS[model].time_dim
    months = season_positions(model_months(model))
    sst = crop_region(load_sst()).values[months]
    with open_file(MODEL_FILES[model], decode_times=False) as ds:

        def select(variable: str) -> xr.DataArray:
            return ds[variable].isel({time_dim: months})

        t850 = crop_region(select(variables.temperature).sel({variables.pressure: P_850})).load().values
        pe = crop_region(select(variables.precip_efficiency)).load().values
        fields = {}
        for overlay in OVERLAYS:
            if overlay.variable is None:
                continue
            da = select(overlay.variable)
            if overlay.levels is not None:
                da = da.sel({variables.pressure: list(overlay.levels)}).mean(dim=variables.pressure)
            fields[overlay.key] = crop_region(da).load().values
    with np.errstate(divide="ignore", invalid="ignore"):
        fields["pr_over_ev_mean"] = np.where(
            fields["ev_mean"] > 0, fields["pr_mean"] / fields["ev_mean"], np.nan
        )
    return compute_mcao(t850, sst), pe, fields


def _hexbin_data(model: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Flat MCAO, PE and overlay fields of the cell-months with finite MCAO and PE up to the
    pe_max the analyses ran with."""
    mcao, pe, fields = _load_model_fields(model)
    mcao, pe = mcao.ravel(), pe.ravel()
    keep = np.isfinite(mcao) & np.isfinite(pe)
    keep[keep] = pe[keep] <= result_settings(model, "staged").pe_max
    return mcao[keep], pe[keep], {key: values.ravel()[keep] for key, values in fields.items()}


def _hexbins_by_model(data: dict, name: str, overlay: Overlay | None = None) -> None:
    """PE against MCAO, one hexbin panel per model, coloured by the share of cell-months
    (overlay None) or by the median or mean of an overlay field."""
    n_columns = 4
    n_rows = (len(MODELS) + n_columns - 1) // n_columns
    margin = 1
    mcao_limits = (
        min(d[0].min() for d in data.values()) - margin,
        max(d[0].max() for d in data.values()) + margin,
    )
    pe_limits = (
        min(d[1].min() for d in data.values()) - margin,
        max(d[1].max() for d in data.values()) + margin,
    )
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(4.5 * n_columns, 4.5 * n_rows), squeeze=False)
    hexbins = []
    for i, model in enumerate(MODELS):
        row, column = divmod(i, n_columns)
        ax = axes[row, column]
        mcao, pe, fields = data[model]
        extent = [*mcao_limits, *pe_limits]
        if overlay is None:
            hexbin = ax.hexbin(mcao, pe, gridsize=30, cmap="inferno", mincnt=1, extent=extent)
            counts = hexbin.get_array()
            hexbin.set_array(counts / counts.sum())
        else:
            colour = fields[overlay.key]
            if overlay.log_colour:
                with np.errstate(divide="ignore", invalid="ignore"):
                    colour = np.where(colour > 0, np.log(colour), np.nan)
            hexbin = ax.hexbin(
                mcao, pe, C=colour, reduce_C_function=REDUCE[overlay.reduce], gridsize=30, cmap="inferno",
                mincnt=1, extent=extent,
            )  # fmt: skip
        hexbins.append(hexbin)
        ax.grid(True, alpha=0.4, color="white")
        ax.set_xlim(mcao_limits)
        ax.set_ylim(pe_limits)
        ax.set_title(model, fontsize=16)
        ax.set_title(f"(n={len(mcao):,})", fontsize=10, loc="right", color="gray")
        ax.set_xlabel("MCAO (K)", fontsize=11)
        if column == 0:
            ax.set_ylabel("PE (%)", fontsize=11)
    for i in range(len(MODELS), n_rows * n_columns):
        axes[divmod(i, n_columns)].set_visible(False)

    if overlay is None:
        low, high = 0, max(hexbin.get_array().max() for hexbin in hexbins)
        colour_label = "Fraction of observations"
    else:
        colours = np.concatenate([np.asarray(hexbin.get_array(), dtype=float) for hexbin in hexbins])
        colours = colours[np.isfinite(colours)]
        low, high = np.min(colours), np.max(colours)
        colour_label = overlay.label
    for hexbin in hexbins:
        hexbin.set_clim(low, high)
    fig.subplots_adjust(right=0.90, top=0.90, hspace=0.30)
    fig.colorbar(hexbins[-1], cax=fig.add_axes([0.92, 0.15, 0.02, 0.70]), label=colour_label)
    title = (
        f"PE vs MCAO colored by {overlay.label[0].lower() + overlay.label[1:]}"
        if overlay
        else "Precipitation efficiency vs MCAO by WisoMIP model"
    )
    fig.suptitle(title, fontsize=18)
    save(fig, name, dpi=150, bbox_inches="tight")


def _density_by_model(data: dict) -> None:
    """Density of MCAO and of PE for every model, with each model's mean ± SD beneath."""
    colours = plt.cm.plasma(np.linspace(0, 0.8, len(MODELS)))
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), gridspec_kw={"height_ratios": [3, 1]})
    (mcao_density_ax, pe_density_ax), (mcao_spread_ax, pe_spread_ax) = axes
    mcao_density_ax.sharex(mcao_spread_ax)
    pe_density_ax.sharex(pe_spread_ax)

    def density(ax, per_model: list[np.ndarray], title: str) -> None:
        pooled = np.concatenate(per_model)
        pooled = pooled[np.isfinite(pooled)]
        x = np.linspace(pooled.min(), pooled.max(), 300)
        pooled_density = gaussian_kde(pooled)(x)
        ax.fill_between(x, pooled_density, alpha=0.12, color="gray")
        ax.plot(x, pooled_density, color="gray", alpha=0.5, linewidth=1.5, label="All")
        for values, colour, model in zip(per_model, colours, MODELS):
            ax.plot(x, gaussian_kde(values)(x), color=colour, linewidth=2, label=model)
        ax.set_xlim(*np.percentile(pooled, [1, 99]))
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title(title, fontsize=15)
        ax.legend(fontsize=10, ncol=2)
        ax.grid(True, alpha=0.3)
        plt.setp(ax.get_xticklabels(), visible=False)

    def spread(ax, per_model: list[np.ndarray], xlabel: str) -> None:
        for i, (values, colour) in enumerate(zip(per_model, colours)):
            ax.errorbar(
                np.mean(values), i, xerr=np.std(values), fmt="o", color=colour, markersize=7, capsize=4,
                linewidth=1.8, zorder=5,
            )  # fmt: skip
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels(MODELS, fontsize=9)
        ax.set_ylim(-0.8, len(MODELS) - 0.2)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel, fontsize=11)
        ax.grid(True, alpha=0.3, axis="x")
        ax.axvline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)

    mcao = [data[m][0][np.isfinite(data[m][0])] for m in MODELS]
    pe = [data[m][1][np.isfinite(data[m][1])] for m in MODELS]
    density(mcao_density_ax, mcao, "MCAO")
    density(pe_density_ax, pe, "PE")
    spread(mcao_spread_ax, mcao, "MCAO (K)")
    spread(pe_spread_ax, pe, "PE (%)")
    fig.suptitle("MCAO and precipitation efficiency distributions by WisoMIP model", fontsize=18)
    plt.tight_layout()
    save(fig, "kde_by_model", dpi=150, bbox_inches="tight")


@figure(
    "exploratory/mcao_pe",
    "pe_vs_mcao_hexbin_by_model",
    "kde_by_model",
    *[f"pe_vs_mcao_hexbin_{overlay.key}" for overlay in OVERLAYS],
)
def mcao_pe_exploratory():
    """Hexbins of PE against MCAO (by count and by each overlay field), and their densities."""
    data = {model: _hexbin_data(model) for model in MODELS}
    _hexbins_by_model(data, "pe_vs_mcao_hexbin_by_model")
    _density_by_model(data)
    for overlay in OVERLAYS:
        _hexbins_by_model(data, f"pe_vs_mcao_hexbin_{overlay.key}", overlay)
