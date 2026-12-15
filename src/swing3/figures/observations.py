"""Models against observations: the poster panels.

Reads the observed precipitation and water vapour (GPCP, IMERG, RSS TPW, ERA5) and each model's
precipitation and column water vapour (swing3.observations), the model scores against each
reference (swing3.tables.observation_scores), and the temporal_prediction settings for the
out-of-time test years. Every comparison uses the observation sample: the cell-months where RSS
TPW covers at least MIN_RSS_COVERAGE of the T42 cell.

The exploratory plots of the same data are in swing3.figures.observation_checks.
"""

from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from swing3 import observation_scores, tables
from swing3.config import LAST_YEAR, MIN_RSS_COVERAGE, MODELS, OBSERVATION_YEARS, SEASON_MONTHS
from swing3.figures import style
from swing3.figures.registry import figure, save
from swing3.observations import load_model_precipitation_and_vapour, load_references
from swing3.results import result_settings

SEASON = "January to April"
COVERAGE_TEXT = f"cells where RSS TPW covers at least {MIN_RSS_COVERAGE:.0%} of the T42 cell"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PRIMARY = "GPCP / RSS TPW"  # the main reference: GPCP precipitation over RSS TPW water vapour
IMERG = "IMERG / RSS TPW"


def n_years(years: tuple[int, int]) -> int:
    return years[1] - years[0] + 1


@cache
def references() -> tuple[dict[str, tuple[xr.DataArray, xr.DataArray]], xr.DataArray]:
    """{reference: (precipitation, water vapour)} and the observation sample."""
    return load_references()


@cache
def model_fields(model: str) -> tuple[xr.DataArray, xr.DataArray]:
    """A model's monthly precipitation and column water vapour."""
    return load_model_precipitation_and_vapour(model)


def _scores_against(reference: str) -> pd.DataFrame:
    """One row per model: PE biases, correlations and RMSEs against one reference."""
    scores = tables.observation_scores()[0]
    return scores[scores["Reference"] == reference].set_index("Model").loc[MODELS]


# PE bias ------------------------------------------------------------------------------


def _bias_spread_over_years(n_resamples=500, seed=0) -> dict[str, tuple[float, float]]:
    """SD of each model's relative (water vapour, precipitation) bias against GPCP / RSS TPW when
    the years are resampled with replacement."""
    reference_fields, sample = references()
    observed_precipitation, observed_vapour = reference_fields[PRIMARY]
    by_year = observation_scores.field_components
    observed_p = by_year(observed_precipitation, sample, OBSERVATION_YEARS)[0]
    observed_q = by_year(observed_vapour, sample, OBSERVATION_YEARS)[0]
    rng = np.random.default_rng(seed)
    resamples = [rng.integers(0, len(observed_p), len(observed_p)) for _ in range(n_resamples)]
    spread = {}
    for model in MODELS:
        precipitation, vapour = model_fields(model)
        model_p = by_year(precipitation, sample, OBSERVATION_YEARS)[0].sel(year=observed_p["year"]).values
        model_q = by_year(vapour, sample, OBSERVATION_YEARS)[0].sel(year=observed_q["year"]).values
        precipitation_bias = [100 * (model_p[i].mean() / observed_p.values[i].mean() - 1) for i in resamples]
        vapour_bias = [100 * (model_q[i].mean() / observed_q.values[i].mean() - 1) for i in resamples]
        spread[model] = (float(np.std(vapour_bias)), float(np.std(precipitation_bias)))
    return spread


@figure("poster", "precipitation_vs_vapour_bias")
def precipitation_vs_vapour_bias():
    """Each model's precipitation and water-vapour bias against GPCP / RSS TPW, and the PE bias."""
    spread = _bias_spread_over_years()
    scores = _scores_against(PRIMARY)
    order = sorted(MODELS, key=lambda m: scores.loc[m, "PE bias (%)"])
    style.apply()
    fig, ax = plt.subplots(figsize=(11.0, 6.6))
    rain, vapour = style.SERIES[0], "#8a8985"
    height = 0.34
    for i, model in enumerate(order):
        for dy, colour, column, k in (
            (-height / 2, rain, "Precip bias (%)", 1),
            (height / 2, vapour, "Moisture bias (%)", 0),
        ):
            value, sd = scores.loc[model, column], spread[model][k]
            ax.barh(i + dy, value, height=height, color=colour, edgecolor=style.SURFACE, linewidth=1.5)
            ax.errorbar(
                value, i + dy, xerr=sd, fmt="none", ecolor=style.INK, elinewidth=1.3, capsize=2.5, alpha=0.7
            )
        pe_bias = scores.loc[model, "PE bias (%)"]
        ax.text(
            1.01,
            i,
            f"{pe_bias:+.0f}%",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=14,
            fontweight="bold",
            color=style.INK,
        )
    ax.text(
        1.01,
        len(order) - 0.35,
        "PE bias",
        transform=ax.get_yaxis_transform(),
        va="center",
        ha="left",
        fontsize=12.5,
        color=style.INK_3,
    )
    ax.axvline(0, color=style.INK_3, linewidth=1)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(-22, 38)
    ax.set_ylim(-0.6, len(order) - 0.3)
    ax.set_xlabel("GCM minus observation, % of observation")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=[Patch(facecolor=rain, label="Precipitation"), Patch(facecolor=vapour, label="Water vapor")],
        fontsize=14,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.0),
        ncol=2,
    )
    fig.subplots_adjust(left=0.09, right=0.86, top=0.76, bottom=0.17)
    save(fig, "precipitation_vs_vapour_bias")


# Cell-month agreement -------------------------------------------------------------------


def _test_years() -> tuple[int, int]:
    """The out-of-time test years of the temporal prediction."""
    return result_settings(MODELS[0], "temporal_prediction").temporal_cutoff + 1, LAST_YEAR


@cache
def _cell_month_pe_pairs() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per model: observed PE (GPCP / RSS TPW) and model PE of the same cell-months, January to
    April of the test years."""
    reference_fields, sample = references()
    window = slice(*(str(year) for year in _test_years()))

    def pe_cells(precipitation, vapour):
        precipitation, vapour, inside = xr.align(precipitation, vapour, sample, join="inner")
        precipitation, vapour, inside = (a.sel(time=window) for a in (precipitation, vapour, inside))
        keep = inside & precipitation["time.month"].isin(SEASON_MONTHS)
        return observation_scores.cell_month_pe(precipitation, vapour).where(keep)

    observed = pe_cells(*reference_fields[PRIMARY])
    pairs = {}
    for model in MODELS:
        observed_values, model_values = xr.align(observed, pe_cells(*model_fields(model)), join="inner")
        observed_values, model_values = observed_values.values.ravel(), model_values.values.ravel()
        both = np.isfinite(observed_values) & np.isfinite(model_values)
        pairs[model] = (observed_values[both], model_values[both])
    return pairs


def _correlations() -> dict[str, float]:
    return {m: np.corrcoef(*pairs)[0, 1] for m, pairs in _cell_month_pe_pairs().items()}


@figure("poster", "pe_agreement_with_observations")
def pe_agreement_with_observations():
    """One bar per model: correlation of cell-month PE with observed PE in the test years."""
    correlation = _correlations()
    order = sorted(MODELS, key=lambda m: correlation[m])
    style.apply()
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    for i, model in enumerate(order):
        # grey: on the poster, blue stands for thermodynamics and precipitation
        ax.barh(i, correlation[model], height=0.62, color=style.INK_2)
        ax.text(
            correlation[model] + 0.01, i, f"{correlation[model]:.2f}", va="center", ha="left", fontsize=14,
            color=style.INK,
        )  # fmt: skip
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Correlation with observed PE")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.74, bottom=0.17)
    save(fig, "pe_agreement_with_observations")


# Timelines ----------------------------------------------------------------------------


@figure("poster", "lspe_timeline")
def lspe_timeline():
    """January-April PE by year: range and mean of the models, ERA5 and GPCP / RSS TPW."""
    reference_fields, sample = references()

    def pe_by_year(fields):
        return observation_scores.pe_components(*fields, sample, OBSERVATION_YEARS)[0]

    observed = pe_by_year(reference_fields[PRIMARY])
    era5 = pe_by_year(reference_fields["ERA5"])
    models = [pe_by_year(model_fields(m)) for m in MODELS]
    style.apply()
    fig, ax = plt.subplots(figsize=(11.0, 6.66))
    # The models as one band (range) and their mean; pe_trends shows each model.
    stack = np.vstack([a.values for a in models])
    years = models[0]["year"].values
    mean = stack.mean(axis=0)
    ax.fill_between(
        years, stack.min(axis=0), stack.max(axis=0), color=style.SERIES[0], alpha=0.18, linewidth=0, zorder=2
    )
    ax.plot(years, mean, color=style.SERIES[0], linewidth=2.6, zorder=5)
    ax.plot(era5["year"], era5, color=style.INK_3, linewidth=2.6, linestyle="--", zorder=6)
    ax.plot(observed["year"], observed, color=style.INK, linewidth=3.4, zorder=7)
    ax.legend(
        handles=[
            Line2D([], [], color=style.INK, linewidth=3.4, label="Observed"),
            Line2D([], [], color=style.INK_3, linewidth=2.6, linestyle="--", label="ERA5"),
            Line2D([], [], color=style.SERIES[0], linewidth=2.6, label="GCM mean"),
            Patch(facecolor=style.SERIES[0], alpha=0.18, label="GCM range"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        fontsize=14,
        handlelength=2.2,
        columnspacing=1.6,
    )
    ax.set_xlim(OBSERVATION_YEARS[0] - 0.5, OBSERVATION_YEARS[1] + 0.5)
    ax.set_xticks(range(1990, 2021, 5))
    ax.set_xlabel("Year")
    ax.set_ylabel("PE (% per day)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.17)
    save(fig, "lspe_timeline")
