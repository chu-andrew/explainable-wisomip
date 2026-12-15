"""What the figures read: saved results, per-sample tables, and the sample sizes in footers."""

from functools import cache

import numpy as np
import pandas as pd
import xarray as xr

from swing3.config import ICE_LIKE_SST_K, MODELS, OBSERVATION_YEARS
from swing3.features import load_samples
from swing3.observations import observation_sample
from swing3.region import crop_region
from swing3.results import StagedResult, final_stage, load_result, result_settings
from swing3.sst import load_sst
from swing3.variables import ERA5_SST_VARIABLES

result = load_result  # result(model, analysis): a saved result, cached


def final(model: str) -> StagedResult:
    """The staged result with every predictor group the model has."""
    return final_stage(result(model, "staged"))


@cache
def sample_table(model: str) -> pd.DataFrame:
    """One row per sample: year, month, lat, lon, ERA5 SST, ice_like, PE (y_true) and its
    out-of-sample prediction by the full model (y_pred, NaN for the few samples never held out)."""
    staged = final(model)
    table = load_samples(model, result_settings(model, "staged")).where.copy()
    if len(table) != len(staged["y_full"]):
        raise ValueError(f"[{model}] the samples differ from the saved result; rerun the analyses")
    sst = crop_region(load_sst())
    dates = pd.to_datetime({"year": table["year"], "month": table["month"], "day": 1})
    table["sst"] = sst.sel(
        {
            ERA5_SST_VARIABLES.time: xr.DataArray(dates.values, dims="sample"),
            "lat": xr.DataArray(table["lat"].values, dims="sample"),
            "lon": xr.DataArray(table["lon"].values, dims="sample"),
        },
        method="nearest",
    ).values
    table["ice_like"] = table["sst"] < ICE_LIKE_SST_K
    table["y_true"] = np.asarray(staged["y_full"])
    table["y_pred"] = np.asarray(staged["prediction"])
    return table


def in_observation_sample(table: pd.DataFrame, first_year: int = OBSERVATION_YEARS[0]) -> np.ndarray:
    """Rows of a sample table inside the observation sample (see swing3.observations)."""
    sample = observation_sample()
    dates = pd.to_datetime({"year": table["year"], "month": table["month"], "day": 1})
    inside = sample.sel(
        time=xr.DataArray(dates.values, dims="sample"),
        lat=xr.DataArray(table["lat"].values, dims="sample"),
        lon=xr.DataArray(table["lon"].values, dims="sample"),
        method="nearest",
    ).values.astype(bool)
    return inside & (table["year"].values >= first_year)


# Sample sizes for the figure footers ---------------------------------------------------


def value_range(values, fmt="{:,}") -> str:
    """'low to high', or a single value when they are equal."""
    low, high = fmt.format(min(values)), fmt.format(max(values))
    return low if low == high else f"{low} to {high}"


@cache
def n_observation_text() -> str:
    sizes = [int(in_observation_sample(sample_table(m)).sum()) for m in MODELS]
    return f"n = {value_range(sizes)} cell-months per model in the observation sample."
