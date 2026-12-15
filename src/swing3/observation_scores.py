"""How well each model's precipitation efficiency (PE) matches the observations.

PE is 100 * precipitation / column water vapour for each cell-month (% per day), then averaged.
Models and references are compared on the observation sample (see swing3.observations), in
the years each reference covers, up to LAST_YEAR.
"""

import numpy as np
import pandas as pd
import xarray as xr

from swing3.config import LAST_YEAR, MIN_RSS_COVERAGE, MODELS, SEASON_MONTHS
from swing3.observations import load_model_precipitation_and_vapour, load_references

# (by year: January-April regional mean; by month: regional mean climatology;
#  by latitude: January-April mean over time and longitude)
Components = tuple[xr.DataArray, xr.DataArray, xr.DataArray]


def in_season(da: xr.DataArray) -> xr.DataArray:
    """The January to April months of a monthly field."""
    return da.sel(time=da["time.month"].isin(SEASON_MONTHS))


def restrict(da: xr.DataArray, sample: xr.DataArray, years: tuple[int, int]) -> xr.DataArray:
    """The field in the given years, NaN outside the observation sample."""
    da, sample = xr.align(da, sample, join="inner")
    window = slice(str(years[0]), str(years[1]))
    return da.sel(time=window).where(sample.sel(time=window))


def cell_month_pe(precipitation: xr.DataArray, vapour: xr.DataArray) -> xr.DataArray:
    """PE of each cell-month, % per day."""
    return 100 * precipitation / vapour


def field_components(da: xr.DataArray, sample: xr.DataArray, years: tuple[int, int]) -> Components:
    """A field by year, by month and by latitude, on the observation sample."""
    da = restrict(da, sample, years)
    season = in_season(da)
    by_year = season.mean(["lat", "lon"], skipna=True).groupby("time.year").mean("time", skipna=True)
    by_month = da.mean(["lat", "lon"], skipna=True).groupby("time.month").mean("time", skipna=True)
    by_latitude = season.mean(["time", "lon"], skipna=True)
    return by_year, by_month, by_latitude


def pe_components(
    precipitation: xr.DataArray, vapour: xr.DataArray, sample: xr.DataArray, years: tuple[int, int]
) -> Components:
    """PE by year, by month and by latitude: PE of each cell-month (the quantity the
    machine-learning models predict), then averaged over the observation sample."""
    return field_components(cell_month_pe(precipitation, vapour), sample, years)


def monthly_climatology(da: xr.DataArray, sample: xr.DataArray, years: tuple[int, int]) -> xr.DataArray:
    """Regional mean by calendar month, on the observation sample."""
    return field_components(da, sample, years)[1]


def seasonal_mean(da: xr.DataArray, sample: xr.DataArray, years: tuple[int, int]) -> float:
    """January to April regional mean over the years, on the observation sample."""
    return float(field_components(da, sample, years)[0].mean())


def _rmse(a: xr.DataArray, b: xr.DataArray) -> float:
    a, b = xr.align(a, b, join="inner")
    return float(np.sqrt(((a - b) ** 2).mean()))


def _mean_bias(a: xr.DataArray, b: xr.DataArray) -> float:
    a, b = xr.align(a, b, join="inner")
    return float((a - b).mean())


def score(
    model: Components,
    observed: Components,
    model_means: tuple[float, float] | None = None,
    observed_means: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Biases, anomaly correlation and the three RMSEs of a model's PE against a reference.

    With the regional mean (precipitation, water vapour) of both given, also the relative
    precipitation and moisture biases and the PE bias they imply for a ratio of means,
    (1 + d_pr) / (1 + d_q) - 1, which is only approximately the PE bias of the mean cell-month PE.
    """
    model_by_year, observed_by_year = xr.align(model[0], observed[0], join="inner")
    anomaly_correlation = float(
        np.corrcoef(model_by_year - model_by_year.mean(), observed_by_year - observed_by_year.mean())[0, 1]
    )
    scores = {
        "Bias": float((model_by_year - observed_by_year).mean()),
        "Seasonal-cycle bias": _mean_bias(model[1], observed[1]),
        "Spatial-profile bias": _mean_bias(model[2], observed[2]),
        "Anomaly correlation": anomaly_correlation,
        "Interannual RMSE": _rmse(model[0], observed[0]),
        "Seasonal RMSE": _rmse(model[1], observed[1]),
        "Spatial RMSE": _rmse(model[2], observed[2]),
        "N years": float(observed_by_year.sizes["year"]),
        "PE bias (%)": 100 * (float(model_by_year.mean()) / float(observed_by_year.mean()) - 1),
    }
    if model_means is not None and observed_means is not None:
        precipitation_bias = model_means[0] / observed_means[0] - 1
        moisture_bias = model_means[1] / observed_means[1] - 1
        scores["Precip bias (%)"] = 100 * precipitation_bias
        scores["Moisture bias (%)"] = 100 * moisture_bias
        scores["PE bias implied by precip and moisture (%)"] = 100 * (
            (1 + precipitation_bias) / (1 + moisture_bias) - 1
        )
    return scores


def reference_years(
    precipitation: xr.DataArray, vapour: xr.DataArray, sample: xr.DataArray
) -> tuple[int, int]:
    """The years a reference and the observation sample both cover, up to LAST_YEAR."""
    first = max(int(a["time.year"].min()) for a in (precipitation, vapour, sample))
    last = min(int(precipitation["time.year"].max()), int(vapour["time.year"].max()), LAST_YEAR)
    return first, last


def score_models(
    models: list[str] = MODELS, min_coverage: float = MIN_RSS_COVERAGE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every model against every reference on the observation sample.

    Returns a table with one row per (reference, model), and a table of the observed
    January-April PE, precipitation and water vapour of each reference.
    """
    references, sample = load_references(min_coverage)
    model_fields = {m: load_model_precipitation_and_vapour(m) for m in models}

    def means(precipitation, vapour, years):
        return seasonal_mean(precipitation, sample, years), seasonal_mean(vapour, sample, years)

    rows, observed_rows = [], []
    for name, (precipitation, vapour) in references.items():
        years = reference_years(precipitation, vapour, sample)
        observed = pe_components(precipitation, vapour, sample, years)
        observed_means = means(precipitation, vapour, years)
        observed_rows.append(
            {
                "Reference": name,
                "Years": f"{years[0]}-{years[1]}",
                "Observed JFMA PE (%/day)": float(observed[0].mean()),
                "Observed precipitation (mm/day)": observed_means[0],
                "Observed water vapour (mm)": observed_means[1],
            }
        )
        for model, (model_precipitation, model_vapour) in model_fields.items():
            scores = score(
                pe_components(model_precipitation, model_vapour, sample, years),
                observed,
                means(model_precipitation, model_vapour, years),
                observed_means,
            )
            rows.append({"Reference": name, "Model": model, **scores})
    table = pd.DataFrame(rows)
    table["Sum of RMSEs"] = table[["Interannual RMSE", "Seasonal RMSE", "Spatial RMSE"]].sum(axis=1)
    table["Rank (sum of RMSEs)"] = table.groupby("Reference")["Sum of RMSEs"].rank(method="min").astype(int)
    table["Min RSS coverage"] = min_coverage
    return table, pd.DataFrame(observed_rows)
