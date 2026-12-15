"""Models against observations: exploratory checks.

Reads the observed precipitation, water vapour and MCAO (GPCP, IMERG and its diagnostics, RSS
TPW and its coverage of each cell, ERA5), each model's precipitation, column water vapour and
MCAO, and the model scores against each reference (swing3.tables.observation_scores).
Unless noted, every curve uses the observation sample (the cell-months where RSS TPW covers at
least MIN_RSS_COVERAGE of the T42 cell) and OBSERVATION_YEARS; IMERG is limited to IMERG_YEARS.
Trend lines are plain least-squares fits to the plotted years, without significance testing.
"""

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from swing3 import observation_scores, tables
from swing3.config import IMERG_YEARS, MIN_RSS_COVERAGE, MODELS, OBSERVATION_YEARS, REGION, SEASON_MONTHS
from swing3.features import model_mcao
from swing3.figures import style
from swing3.figures.data import n_observation_text
from swing3.figures.observations import (
    COVERAGE_TEXT,
    IMERG,
    MONTH_NAMES,
    PRIMARY,
    SEASON,
    model_fields,
    n_years,
    references,
)
from swing3.figures.registry import figure, save
from swing3.observations import load_references, load_regridded, rss_coverage

FOLDER = "exploratory/observations"
MEAN_OF_MODELS = f"Mean of {len(MODELS)} models"
MEAN_COLOUR = "#7a7975"


def _years_text(years: tuple[int, int]) -> str:
    return f"{years[0]}-{years[1]}"


# Precipitation, water vapour and PE by year, month and latitude ---------------------------


def _trend(label, x, y):
    """The label with the least-squares slope, and the fitted line (None with fewer than 2 points)."""
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 2:
        return label, None
    slope, intercept = np.polyfit(x[finite], y[finite], 1)
    return f"{label} ({slope:+.3f}/yr)", (x[finite], slope * x[finite] + intercept)


def _mean_of(components):
    """Mean of several (by year, by month, by latitude) tuples."""
    return tuple(sum(c[i] for c in components) / len(components) for i in range(3))


def _three_panels(name, headline, ylabel, models, observed):
    """By year, by month and by latitude of one quantity. `models` maps a model to its
    components; `observed` lists (label, components, (colour, line style, marker))."""
    style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    fig.set_size_inches(18, 7.2)
    style.header(
        fig,
        headline,
        "January to April by year (left), month of the year (middle) and latitude (right). Coloured: models. "
        "Grey dash-dot: their mean. Black: references. Straight lines: trends, untested.",
        f"{style.REGION}; {OBSERVATION_YEARS[0]} to {OBSERVATION_YEARS[1]} unless noted; {COVERAGE_TEXT}.",
        n_observation_text(),
    )
    curves = [  # label, components, line style, trend line, latitude-panel marker
        *[
            (
                model,
                components,
                dict(color=style.MODEL_COLORS[model], alpha=0.9, linewidth=2, zorder=5),
                False,
                None,
            )
            for model, components in models.items()
        ],
        (
            MEAN_OF_MODELS,
            _mean_of(list(models.values())),
            dict(color=MEAN_COLOUR, linestyle="-.", linewidth=4, zorder=8),
            True,
            None,
        ),
        *[
            (label, components, dict(color=colour, linestyle=line, linewidth=3, zorder=10), True, marker)
            for label, components, (colour, line, marker) in observed
        ],
    ]
    for label, (by_year, by_month, by_latitude), line_style, with_trend, marker in curves:
        x, y = by_year["year"].values.astype(float), by_year.values
        legend_label, trend_line = _trend(label, x, y) if with_trend else (label, None)
        if trend_line is not None:
            axes[0].plot(
                *trend_line, color=line_style["color"], linewidth=2, alpha=0.5, zorder=line_style["zorder"]
            )
        axes[0].plot(x, y, label=legend_label, **line_style)
        axes[1].plot(by_month["month"], by_month, label=label, **line_style)
        axes[2].plot(
            by_latitude, by_latitude["lat"], label=label, marker=marker or "o", markersize=4, **line_style
        )

    axes[0].set_title("January-April mean by year", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Year", fontsize=11, fontweight="bold")
    axes[0].set_ylabel(ylabel, fontsize=11, fontweight="bold")
    axes[1].set_title("Seasonal cycle (all months)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Month", fontsize=11, fontweight="bold")
    axes[1].set_xticks(range(1, 13))
    axes[2].set_title("Latitude profile (January-April)", fontsize=13, fontweight="bold")
    axes[2].set_xlabel(ylabel, fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Latitude", fontsize=11, fontweight="bold")
    lats = sorted(next(iter(models.values()))[2]["lat"].values)
    axes[2].set_yticks(lats, [f"{v:.1f}°N" for v in lats])
    for ax in axes:
        ax.grid(True, alpha=0.3, linestyle="--")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.06), ncol=6, fontsize=10.5, frameon=False
    )
    fig.tight_layout(rect=(0, 0.15, 1, 0.80))
    save(fig, name, dpi=150)


@figure(FOLDER, "precipitation_trends", "water_vapour_trends", "pe_trends")
def observation_trends():
    """Precipitation, water vapour and PE of every model and reference by year, month and latitude."""
    reference_fields, sample = references()
    era5_precipitation, era5_vapour = reference_fields["ERA5"]
    gpcp, rss = reference_fields[PRIMARY]
    imerg = reference_fields[IMERG][0]
    fields = {m: model_fields(m) for m in MODELS}
    imerg_suffix = f" ({_years_text(IMERG_YEARS)})"

    def components(field, years=OBSERVATION_YEARS):
        return observation_scores.field_components(field, sample, years)

    def pe(precipitation, vapour, years=OBSERVATION_YEARS):
        return observation_scores.pe_components(precipitation, vapour, sample, years)

    _three_panels(
        "precipitation_trends",
        "Modelled precipitation spans the observed range; IMERG is far lower",
        "Precipitation (mm/day)",
        {m: components(f[0]) for m, f in fields.items()},
        [
            ("ERA5 (nudged)", components(era5_precipitation), ("black", "-", "s")),
            ("GPCP", components(gpcp), ("black", ":", "^")),
            ("IMERG" + imerg_suffix, components(imerg, IMERG_YEARS), ("black", "--", "v")),
        ],
    )
    _three_panels(
        "water_vapour_trends",
        "Models and RSS TPW agree on water vapour within a few mm, with CAM5 and GSM wettest",
        "Total column water vapour (mm)",
        {m: components(f[1]) for m, f in fields.items()},
        [
            ("ERA5 (nudged)", components(era5_vapour), ("black", "-", "s")),
            ("RSS TPW", components(rss), ("black", "--", "D")),
        ],
    )
    _three_panels(
        "pe_trends",
        "Modelled PE brackets ERA5 and GPCP / RSS TPW, but IMERG is far lower",
        "PE (%/day)",
        {m: pe(*f) for m, f in fields.items()},
        [
            ("ERA5 (nudged)", pe(era5_precipitation, era5_vapour), ("black", "-", "s")),
            (PRIMARY, pe(gpcp, rss), ("black", ":", "^")),
            (IMERG + imerg_suffix, pe(imerg, rss, IMERG_YEARS), ("black", "--", "v")),
        ],
    )


# Scores against each reference ----------------------------------------------------------

REFERENCE_LABELS = {
    PRIMARY: PRIMARY,
    "GPCP / ERA5": "GPCP / ERA5 water vapour",
    "ERA5": "ERA5 (nudged)",
    IMERG: IMERG,
}
REFERENCE_MARKERS = {PRIMARY: "o", "GPCP / ERA5": "s", "ERA5": "^", IMERG: "D"}
REFERENCE_COLOURS = {
    PRIMARY: style.SERIES[0],
    "GPCP / ERA5": style.SERIES[1],
    "ERA5": style.SERIES[2],
    IMERG: style.SERIES[6],
}


@figure(FOLDER, "pe_model_reliability")
def pe_model_reliability():
    """RMSE against GPCP / RSS TPW, and mean bias and year-to-year correlation against every reference."""
    scores, observed = tables.observation_scores()
    primary = scores[scores["Reference"] == PRIMARY].sort_values("Sum of RMSEs")
    order = list(primary["Model"])
    x = np.arange(len(order))

    style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(18, 7.2))

    ax = axes[0]
    primary = primary.set_index("Model").loc[order]
    for i, (column, colour) in enumerate(
        zip(
            ["Interannual RMSE", "Seasonal RMSE", "Spatial RMSE"],
            [style.SERIES[0], style.SERIES[3], style.SERIES[5]],
        )
    ):
        ax.bar(
            x + (i - 1) * 0.27,
            primary[column],
            width=0.27,
            label=column.replace("RMSE", "").strip(),
            color=colour,
            edgecolor=style.SURFACE,
        )
    ax.set_xticks(x, order, rotation=45, ha="right")
    ax.set_ylabel("RMSE (%/day)")
    ax.set_title(f"A. RMSE against {REFERENCE_LABELS[PRIMARY]}", loc="left", fontsize=14)
    ax.legend(title="RMSE of", frameon=False, fontsize=12)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for ax, column, title, ylabel in (
        (axes[1], "Bias", "B. Mean bias (model - reference)", "Bias (%/day)"),
        (axes[2], "Anomaly correlation", "C. Interannual anomaly correlation", "r"),
    ):
        for reference, rows in scores.groupby("Reference", sort=False):
            rows = rows.set_index("Model").loc[order]
            ax.scatter(
                x, rows[column], marker=REFERENCE_MARKERS[reference], color=REFERENCE_COLOURS[reference], s=70,
                label=REFERENCE_LABELS[reference], zorder=3,
            )  # fmt: skip
        ax.set_xticks(x, order, rotation=45, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=14)
        ax.grid(alpha=0.3, linestyle="--")
    axes[1].axhline(0, color=style.INK_3, linewidth=0.8)
    axes[2].set_ylim(-0.05, 1.05)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Reference",
        loc="lower center",
        ncol=4,
        fontsize=11,
        title_fontsize=11,
        frameon=False,
        bbox_to_anchor=(0.5, 0.075),
    )
    observed_text = "; ".join(
        f"{row['Reference']} {row['Observed JFMA PE (%/day)']:.1f}%/day ({row['Years']})"
        for _, row in observed.iterrows()
    )
    style.header(
        fig,
        "PE biases are mostly offsets; MIROC has the largest errors against GPCP / RSS TPW",
        "A: error in the yearly, monthly and latitude profiles. B: mean bias. C: year-to-year correlation. "
        "Models run from smallest to largest summed RMSE against GPCP / RSS TPW.",
        f"{style.REGION}; {SEASON}; {COVERAGE_TEXT}. Observed regional PE: {observed_text}.",
        n_observation_text(),
    )
    fig.tight_layout(rect=(0, 0.17, 1, 0.78))
    save(fig, "pe_model_reliability", dpi=150)


# IMERG ---------------------------------------------------------------------------------


@figure(FOLDER, "imerg_evaluation")
def imerg_evaluation():
    """IMERG precipitation against ERA5, GPCP and the models, with IMERG's liquid probability,
    quality index and random error, by month over the IMERG years."""
    reference_fields, sample = references()

    def climatology(field):
        return observation_scores.monthly_climatology(field, sample, IMERG_YEARS)

    era5 = climatology(reference_fields["ERA5"][0])
    gpcp = climatology(reference_fields[PRIMARY][0])
    imerg = climatology(load_regridded("imerg", "pr"))
    liquid = climatology(load_regridded("imerg", "liquid_probability"))
    quality = climatology(load_regridded("imerg", "quality_index"))
    error = climatology(load_regridded("imerg", "random_error"))
    models = np.mean([climatology(model_fields(m)[0]).values for m in MODELS], axis=0)
    months = np.arange(1, 13)

    style.apply()
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 6.3))
    style.header(
        fig,
        "IMERG is far below ERA5 and GPCP in winter, when its liquid-precipitation probability is lowest",
        f"Left: precipitation by month, {IMERG_YEARS[0]} to {IMERG_YEARS[1]}, with IMERG's probability that "
        "precipitation is liquid. Right: IMERG's quality index (the file does not define it) and its random error "
        "as a share of precipitation.",
        f"{style.REGION}; {COVERAGE_TEXT}; {n_years(IMERG_YEARS)} years.",
        n_observation_text(),
    )

    twin = left.twinx()
    liquid_line = twin.plot(
        months,
        liquid.values,
        color=style.SERIES[0],
        linestyle="--",
        linewidth=2.5,
        marker="o",
        markersize=6,
        label="IMERG liquid precipitation probability (%)",
        zorder=3,
    )
    twin.fill_between(months, 0, liquid.values, color=style.SERIES[0], alpha=0.12, zorder=2)
    twin.set_ylabel("Liquid precipitation probability (%)", color=style.INK_2, fontsize=12)
    twin.tick_params(axis="y", labelcolor=style.INK_2)
    twin.set_ylim(0, 100)
    lines = (
        left.plot(
            months, era5.values, color=style.INK, linestyle="-", linewidth=3, label="ERA5 (nudged)", zorder=10
        )
        + left.plot(months, gpcp.values, color=style.INK, linestyle=":", linewidth=3, label="GPCP", zorder=10)
        + left.plot(
            months, models, color=MEAN_COLOUR, linestyle="-.", linewidth=3.5, label=MEAN_OF_MODELS, zorder=8
        )
        + left.plot(
            months, imerg.values, color=style.INK, linestyle="--", linewidth=3, label="IMERG", zorder=10
        )
        + liquid_line
    )
    left.set_title("Precipitation and IMERG phase", fontsize=15, loc="left")
    left.set_xlabel("Month", fontsize=12)
    left.set_ylabel("Precipitation (mm/day)", fontsize=12)
    left.set_xticks(months, MONTH_NAMES)
    left.set_ylim(bottom=0)
    left.grid(True, linestyle="--", alpha=0.4)
    left.legend(
        lines, [line.get_label() for line in lines], loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3,
        fontsize=11, frameon=False,
    )  # fmt: skip

    twin = right.twinx()
    quality_line = right.plot(
        months,
        quality.values,
        color=style.SERIES[2],
        marker="s",
        markersize=6,
        linewidth=2.5,
        label="IMERG precipitationQualityIndex (as provided)",
        zorder=5,
    )
    right.set_ylabel("IMERG precipitationQualityIndex", color=style.INK_2, fontsize=12)
    right.tick_params(axis="y", labelcolor=style.INK_2)
    error_line = twin.plot(
        months,
        100 * error.values / imerg.values,
        color=style.SERIES[6],
        marker="^",
        markersize=6,
        linestyle="--",
        linewidth=2.5,
        label="Random error / precipitation (%)",
        zorder=5,
    )
    twin.set_ylabel("Random error / precipitation (%)", color=style.INK_2, fontsize=12)
    twin.tick_params(axis="y", labelcolor=style.INK_2)
    right.set_title("IMERG quality index and random error", fontsize=15, loc="left")
    right.set_xlabel("Month", fontsize=12)
    right.set_xticks(months, MONTH_NAMES)
    right.grid(True, linestyle="--", alpha=0.4)
    lines = quality_line + error_line
    right.legend(
        lines, [line.get_label() for line in lines], loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
        fontsize=11, frameon=False,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 0.80))
    save(fig, "imerg_evaluation")


# Seasonal cycles ------------------------------------------------------------------------


@figure(FOLDER, "era5_seasonal_cycle")
def era5_seasonal_cycle():
    """Seasonal cycles of precipitation, water vapour, PE and MCAO: models, ERA5 and observations."""
    reference_fields, sample = references()

    def climatology(field, years=OBSERVATION_YEARS):
        return observation_scores.monthly_climatology(field, sample, years)

    era5_precipitation = climatology(reference_fields["ERA5"][0])
    era5_vapour = climatology(reference_fields["ERA5"][1])
    era5 = {
        "pr": era5_precipitation,
        "tcwv": era5_vapour,
        "pe": era5_precipitation / era5_vapour * 100,
        "mcao": climatology(load_regridded("era5", "mcao")),
    }
    observed = {
        "pr": [
            (f"GPCP ({_years_text(OBSERVATION_YEARS)})", climatology(reference_fields[PRIMARY][0]), ":"),
            (
                f"IMERG ({_years_text(IMERG_YEARS)})",
                climatology(reference_fields[IMERG][0], IMERG_YEARS),
                "--",
            ),
        ],
        "tcwv": [
            (f"RSS TPW ({_years_text(OBSERVATION_YEARS)})", climatology(reference_fields[PRIMARY][1]), "--")
        ],
    }
    models = {"pr": {}, "tcwv": {}, "pe": {}, "mcao": {}}
    for model in MODELS:
        precipitation, vapour = (climatology(field) for field in model_fields(model))
        models["pr"][model], models["tcwv"][model] = precipitation, vapour
        models["pe"][model] = precipitation / vapour * 100
        models["mcao"][model] = climatology(model_mcao(model))
    panels = [
        ("pr", "Precipitation (mm/day)"),
        ("tcwv", "Total column water vapour (mm)"),
        ("pe", "Precipitation efficiency (%/day)"),
        ("mcao", "MCAO (K)"),
    ]
    style.apply()
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
    for ax, (variable, title) in zip(axes.flatten(), panels):
        for model in MODELS:
            curve = models[variable][model]
            ax.plot(
                curve["month"],
                curve,
                color=style.MODEL_COLORS[model],
                alpha=0.9,
                linewidth=1.8,
                zorder=5,
                label=model,
            )
        mean = sum(models[variable][m] for m in MODELS) / len(MODELS)
        ax.plot(
            mean["month"],
            mean,
            color=MEAN_COLOUR,
            linewidth=3.5,
            linestyle="-.",
            zorder=8,
            label=MEAN_OF_MODELS,
        )
        ax.plot(
            era5[variable]["month"],
            era5[variable],
            marker="o",
            linewidth=2.5,
            color=style.INK,
            zorder=10,
            label=f"ERA5 (nudged, {_years_text(OBSERVATION_YEARS)})",
        )
        for label, curve, line in observed.get(variable, []):
            ax.plot(
                curve["month"], curve, color=style.INK, linewidth=2.5, linestyle=line, zorder=10, label=label
            )
        ax.axvspan(1, 4, color="#e4eef6", alpha=1, zorder=0, label="Jan-Apr")
        ax.set_title(title, fontsize=15, loc="left")
        ax.set_xlabel("Month", fontsize=13)
        ax.set_xticks(range(1, 13))
        ax.grid(True, linestyle="--", alpha=0.3)
    style.header(
        fig,
        "Every model reproduces the seasonal cycle; spread between models is largest in winter",
        "Regional mean by month of the year. Coloured: models. Grey dash-dot: their mean. Black: ERA5 (nudged) and "
        "the observation-based references. Blue band: January to April.",
        f"{style.REGION}; {COVERAGE_TEXT}.",
        n_observation_text(),
    )
    handles = {}
    for ax in axes.flatten():
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    fig.legend(
        list(handles.values()),
        list(handles.keys()),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=5,
        fontsize=10.5,
        frameon=False,
    )
    plt.tight_layout(rect=(0, 0.09, 1, 0.84))
    save(fig, "era5_seasonal_cycle", dpi=150)


# Observation coverage maps --------------------------------------------------------------


def _cell_edges(centres: np.ndarray) -> np.ndarray:
    """Ascending edges of a regular grid's cells: midpoints between centres, half a cell beyond the ends."""
    centres = np.sort(centres)
    middle = (centres[1:] + centres[:-1]) / 2
    return np.r_[centres[0] - (middle[0] - centres[0]), middle, centres[-1] + (centres[-1] - middle[-1])]


def _in_observation_season(da: xr.DataArray, years=OBSERVATION_YEARS) -> xr.DataArray:
    """January to April of the given years."""
    da = da.sel(time=slice(str(years[0]), str(years[1])))
    return da.sel(time=da["time.month"].isin(SEASON_MONTHS))


def _map_axes(ax):
    """Land, coastline and region extent of one map panel."""
    ax.set_extent(
        [REGION["lon_min"], REGION["lon_max"] + 1, REGION["lat_min"], REGION["lat_max"]],
        crs=ccrs.PlateCarree(),
    )
    ax.add_feature(cfeature.LAND, facecolor="#e0e0e0", edgecolor="black", linewidth=0.7, zorder=2)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.9, zorder=3)


def _gridlines(ax):
    gridlines = ax.gridlines(draw_labels=True, linewidth=0.4, color="gray", alpha=0.5, linestyle="--")
    gridlines.top_labels = False
    gridlines.right_labels = False


def _cell_text(ax, values, lons, lats, fmt, colour_of):
    for r, c in np.ndindex(values.shape):
        value = values[r, c]
        if np.isnan(value):
            continue
        ax.text(
            lons[c], lats[r], fmt.format(value), ha="center", va="center", fontsize=7.5, fontweight="bold",
            color=colour_of(value), transform=ccrs.PlateCarree(), zorder=4,
        )  # fmt: skip


def _map_panel(fig, ax, values, lons, lats, title, colorbar_label, cmap, vmin, vmax, fmt, text_threshold):
    """One cell map with the value printed in each cell."""
    _map_axes(ax)
    image = ax.pcolormesh(
        _cell_edges(lons),
        _cell_edges(lats),
        np.flipud(values),  # rows run north to south
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        transform=ccrs.PlateCarree(),
        zorder=1,
        edgecolors="gray",
        linewidth=0.5,
    )
    _cell_text(ax, values, lons, lats, fmt, lambda value: "white" if value > text_threshold else "black")
    colorbar = fig.colorbar(image, ax=ax, orientation="horizontal", pad=0.06, shrink=0.85)
    colorbar.set_label(colorbar_label, fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold")
    _gridlines(ax)


@figure(FOLDER, "observation_data_frequency_map")
def observation_data_frequency_map():
    """Per T42 cell: how often RSS TPW observes it, how much of it, IMERG quality, and how often
    the cell enters the model-observation comparison."""
    observed = load_references(min_coverage=0.0)[1]  # wherever RSS TPW is valid, however little of the cell
    coverage = rss_coverage(observed)
    used = observed & (coverage >= MIN_RSS_COVERAGE)

    season_observed = _in_observation_season(observed)
    n_months = season_observed.sizes["time"]
    frequency = 100 * season_observed.sum("time") / n_months
    area = 100 * _in_observation_season(coverage).where(season_observed).mean("time")
    used_share = (100 * _in_observation_season(used).sum("time") / n_months).values
    ever = observed.sel(time=slice(*(str(year) for year in OBSERVATION_YEARS))).any("time").values
    quality = _in_observation_season(load_regridded("imerg", "quality_index"), IMERG_YEARS).mean("time")

    lons, lats = observed["lon"].values, observed["lat"].values
    first, last = OBSERVATION_YEARS
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), subplot_kw={"projection": ccrs.PlateCarree()})
    fig.suptitle(
        "Observational data availability on the WISOMIP T42 grid\n"
        f"CAESAR region, {len(lats)} x {len(lons)} cells, January-April",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    _map_panel(
        fig, axes[0, 0], frequency.values, lons, lats,
        f"A. RSS TPW observed in the cell (any part), {first}-{last}",
        f"Share of {n_months} January-April months (%)", plt.cm.YlGnBu, 0, 100, "{:.0f}%", 60,
    )  # fmt: skip
    _map_panel(
        fig, axes[0, 1], area.values, lons, lats,
        "B. Share of the cell's area with RSS TPW data, when observed",
        "Mean valid area (%)", plt.cm.YlGnBu, 0, 100, "{:.0f}%", 60,
    )  # fmt: skip
    _map_panel(
        fig, axes[1, 0], quality.values, lons, lats,
        f"C. IMERG precipitationQualityIndex, January-April {_years_text(IMERG_YEARS)}",
        "IMERG precipitationQualityIndex\n(definition not given in the file; values above 6 saturate)",
        plt.cm.viridis, 2.0, 6.0, "{:.1f}", 4.5,
    )  # fmt: skip

    category = np.select(
        [~ever, used_share == 0, used_share < 50, used_share < 100], [0, 1, 2, 3], default=4
    ).astype(float)
    colours = ["#808080", "#d95f02", "#e6ab02", "#7570b3", "#1b9e77"]
    labels = ["Never observed", "Never used", "Used <50%", "Used 50-99%", "Used 100%"]
    ax = axes[1, 1]
    _map_axes(ax)
    image = ax.pcolormesh(
        _cell_edges(lons),
        _cell_edges(lats),
        np.flipud(category),
        cmap=mcolors.ListedColormap(colours),
        vmin=-0.5,
        vmax=4.5,
        transform=ccrs.PlateCarree(),
        zorder=1,
        edgecolors="white",
        linewidth=0.5,
    )
    _cell_text(ax, used_share, lons, lats, "{:.0f}%", lambda value: "white")
    colorbar = fig.colorbar(image, ax=ax, orientation="horizontal", pad=0.06, shrink=0.85, ticks=range(5))
    colorbar.ax.set_xticklabels(labels, fontsize=8)
    colorbar.set_label(
        "Share of January-April months used in the evaluation\n"
        f"(RSS TPW present and at least {MIN_RSS_COVERAGE:.0%} of the cell covered)",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_title("D. Use of each cell in the model-observation comparison", fontsize=11, fontweight="bold")
    _gridlines(ax)
    save(fig, "observation_data_frequency_map", dpi=150, bbox_inches="tight")


# Water vapour against precipitation --------------------------------------------------------


def _flat_samples(precipitation, vapour, mcao, sample):
    """Water vapour, precipitation and MCAO of the January-April cell-months of the observation
    sample with precipitation above zero, and the share of cell-months left out for zero precipitation."""
    precipitation, vapour, mcao, sample = xr.align(precipitation, vapour, mcao, sample, join="inner")
    window = slice(*(str(year) for year in OBSERVATION_YEARS))
    precipitation, vapour, mcao, sample = (a.sel(time=window) for a in (precipitation, vapour, mcao, sample))
    keep = sample & precipitation["time.month"].isin(SEASON_MONTHS)
    precipitation, vapour, mcao = (a.where(keep).values.ravel() for a in (precipitation, vapour, mcao))
    finite = np.isfinite(precipitation) & np.isfinite(vapour) & np.isfinite(mcao)
    positive = finite & (precipitation > 0)
    return (
        vapour[positive],
        precipitation[positive],
        mcao[positive],
        1 - positive.sum() / max(finite.sum(), 1),
    )


@figure(FOLDER, "water_vapour_vs_precipitation_mcao_hexbin")
def water_vapour_vs_precipitation_mcao_hexbin():
    """Water vapour against precipitation, coloured by mean MCAO: ERA5 and every model."""
    reference_fields, sample = references()
    samples = {
        "ERA5 (nudged)": _flat_samples(*reference_fields["ERA5"], load_regridded("era5", "mcao"), sample)
    }
    for model in MODELS:
        samples[model] = _flat_samples(*model_fields(model), model_mcao(model), sample)

    vapour_limits = (
        max(0, min(np.percentile(v[0], 0.1) for v in samples.values()) - 1),
        max(np.percentile(v[0], 99.9) for v in samples.values()) + 1,
    )
    precipitation_low = min(np.percentile(v[1], 0.1) for v in samples.values())
    precipitation_high = max(np.percentile(v[1], 99.9) for v in samples.values())
    log_precipitation_limits = (np.log10(max(1e-2, precipitation_low)), np.log10(precipitation_high) + 0.1)

    n_columns = 4
    n_rows = (len(samples) + n_columns - 1) // n_columns
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(5 * n_columns, 4.5 * n_rows + 1.2), squeeze=False)
    hexbins = []
    for index, (name, (vapour, precipitation, mcao, _)) in enumerate(samples.items()):
        ax = axes[divmod(index, n_columns)]
        hexbins.append(
            ax.hexbin(
                vapour,
                precipitation,
                C=mcao,
                reduce_C_function=np.nanmean,
                gridsize=30,
                cmap=style.sequential_cmap(),
                mincnt=5,
                extent=[*vapour_limits, *log_precipitation_limits],
                xscale="linear",
                yscale="log",
            )
        )
        ax.grid(True, alpha=0.4, color="white")
        ax.set_title(f"{name}  (n = {len(vapour):,})", fontsize=13, loc="left")
        ax.set_xlim(vapour_limits)
        ax.set_ylim(10 ** log_precipitation_limits[0], 10 ** log_precipitation_limits[1])
        if index // n_columns == n_rows - 1 or index + n_columns >= len(samples):
            ax.set_xlabel("Column water vapour (mm)", fontsize=12)
        if index % n_columns == 0:
            ax.set_ylabel("Surface precipitation (mm/day)", fontsize=12)
    for index in range(len(samples), n_rows * n_columns):
        axes[divmod(index, n_columns)].set_visible(False)

    # one colour scale for every panel
    values = np.concatenate([np.asarray(h.get_array(), dtype=float) for h in hexbins])
    values = values[np.isfinite(values)]
    for h in hexbins:
        h.set_clim(values.min(), values.max())
    fig.subplots_adjust(left=0.05, right=0.90, top=0.74, hspace=0.35)
    fig.colorbar(hexbins[0], cax=fig.add_axes([0.92, 0.12, 0.015, 0.58]), label="Mean MCAO (K)")
    style.header(
        fig,
        "Strong cold-air outbreaks occur at low water vapour in ERA5 and in every model",
        "Water vapour against precipitation, one dot-cloud per cell-month, coloured by mean MCAO. "
        "Samples with no precipitation are left out (log axis).",
        f"{style.REGION}; {SEASON} {OBSERVATION_YEARS[0]} to {OBSERVATION_YEARS[1]}; {COVERAGE_TEXT}.",
        n_observation_text(),
    )
    save(fig, "water_vapour_vs_precipitation_mcao_hexbin", dpi=150, bbox_inches="tight")
