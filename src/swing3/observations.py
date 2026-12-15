"""Observed precipitation, water vapour and MCAO on the model grid, and the sample they are
compared on.

References: GPCP and IMERG precipitation, RSS TPW water vapour, and ERA5 precipitation, water
vapour and MCAO. `python -m swing3.observations crop-rss` crops the downloaded RSS file to the
region; `python -m swing3.observations regrid` regrids every reference to the model's T42 grid
(CDO conservative remapping) and writes them to data/regridded/.

The observation sample: the cell-months where RSS water vapour is valid and covers at least
MIN_RSS_COVERAGE of the T42 cell's area. Models and every reference are compared on this
same sample, so precipitation and water vapour are always averaged over identical cells.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from swing3.config import MIN_RSS_COVERAGE, OBSERVATION_YEARS, REGION
from swing3.features import compute_mcao
from swing3.model_specs import MODEL_SPECS
from swing3.months import monthly_dates
from swing3.paths import (
    ERA5_PRECIPITATION,
    ERA5_SST,
    ERA5_TEMPERATURE,
    ERA5_WATER_VAPOUR,
    GPCP,
    GRID_FILE,
    IMERG,
    MODEL_FILES,
    REGRIDDED_FILES,
    RSS,
    RSS_CROPPED,
    open_file,
)

# Reference name -> (precipitation source, water vapour source)
REFERENCES = {
    "GPCP / RSS TPW": ("gpcp", "rss"),
    "GPCP / ERA5": ("gpcp", "era5"),
    "ERA5": ("era5", "era5"),
    "IMERG / RSS TPW": ("imerg", "rss"),
}


# Cropping and regridding --------------------------------------------------------------


def crop_rss() -> None:
    """Crop the downloaded RSS TPW file to the region, with month-start dates.

    The file's time axis is in fractional years, monthly from January 1988.
    """
    with xr.open_dataset(RSS, decode_times=False) as ds:
        vapour = ds["merged_vapor"].transpose("time", "latitude", "longitude").load()
    vapour["time"] = pd.date_range(f"{OBSERVATION_YEARS[0]}-01-01", periods=vapour.sizes["time"], freq="MS")
    vapour = vapour.sel(
        latitude=slice(REGION["lat_min"], REGION["lat_max"]),
        longitude=slice(REGION["lon_min"], REGION["lon_max"]),
    )
    vapour.to_dataset(name="merged_vapor").to_netcdf(RSS_CROPPED)


def _remap(source: Path, destination: Path, operators: str = "") -> None:
    """Conservative remap of a file onto the model grid with CDO."""
    command = [
        "cdo",
        f"-remapcon,{GRID_FILE}",
        *([operators] if operators else []),
        str(source),
        str(destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"CDO failed: {' '.join(command)}\n{result.stderr}")


def _regridded(source: Path, operators: str = "") -> xr.Dataset:
    """A file remapped onto the model grid, loaded into memory, on the model's exact coordinates."""
    with tempfile.TemporaryDirectory() as folder:
        destination = Path(folder) / "remapped.nc"
        _remap(source, destination, operators)
        with xr.open_dataset(destination, decode_times=False) as ds:
            ds = ds.load()
    with open_file(GRID_FILE, decode_times=False) as grid:
        return ds.assign_coords(lat=grid["lat"].values, lon=grid["lon"].values)


def _era5_month_start(ds: xr.Dataset) -> xr.Dataset:
    ds = xr.decode_cf(ds)
    ds = ds.drop_vars("expver", errors="ignore").rename({"valid_time": "time"})
    return ds.assign_coords(time=ds["time"].dt.floor("D"))


def _write(variables: dict[str, xr.DataArray], name: str) -> None:
    path = REGRIDDED_FILES[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(variables).transpose("time", "lat", "lon").to_netcdf(path)
    print(f"Wrote {path}")


def regrid_era5() -> None:
    """ERA5 precipitation (mm/day), water vapour (mm) and MCAO (K), from the ERA5 SST start."""
    precipitation = _era5_month_start(_regridded(ERA5_PRECIPITATION))["tp"] * 1000.0  # m/day to mm/day
    vapour = _era5_month_start(_regridded(ERA5_WATER_VAPOUR))["tcwv"]
    t850 = _era5_month_start(_regridded(ERA5_TEMPERATURE))["t"].squeeze("pressure_level", drop=True)
    with open_file(ERA5_SST, decode_times=False) as ds:
        sst = ds["sst"].rename({"valid_time": "time"}).load()
    sst = sst.assign_coords(time=monthly_dates(sst.sizes["time"]), lat=t850["lat"], lon=t850["lon"])
    sst, t850 = xr.align(sst, t850, join="inner")
    mcao = t850.copy(data=compute_mcao(t850.values - 273.15, sst.values))
    precipitation, vapour, mcao = xr.align(precipitation, vapour, mcao, join="inner")
    _write({"pr": precipitation, "tcwv": vapour, "mcao": mcao}, "era5")


def regrid_gpcp() -> None:
    """GPCP monthly precipitation (mm/day)."""
    ds = _regridded(GPCP, "-delvar,lat_bnds,lon_bnds,time_bnds")
    with xr.open_dataset(GPCP, drop_variables=["time_bnds"]) as raw:
        ds = ds.assign_coords(time=raw["time"].values)
    _write({"pr": ds["precip"]}, "gpcp")


def regrid_rss() -> None:
    """RSS TPW monthly water vapour (mm)."""
    ds = xr.decode_cf(_regridded(RSS_CROPPED))
    _write({"tcwv": ds["merged_vapor"]}, "rss")


def regrid_imerg() -> None:
    """IMERG monthly precipitation and its error (mm/day), liquid probability and quality index."""
    ds = xr.decode_cf(_regridded(IMERG))
    _write(
        {
            "pr": ds["precipitation"] * 24.0,  # mm/hour to mm/day
            "random_error": ds["randomError"] * 24.0,
            "liquid_probability": ds["probabilityLiquidPrecipitation"],
            "quality_index": ds["precipitationQualityIndex"],
        },
        "imerg",
    )


# Loading ------------------------------------------------------------------------------


def month_start(da: xr.DataArray) -> xr.DataArray:
    """The field with every time stamp moved to the first of its month, loaded into memory."""
    times = pd.to_datetime(da["time"].values).to_period("M").to_timestamp()
    return da.assign_coords(time=times).load()


def load_regridded(name: str, variable: str) -> xr.DataArray:
    """One variable of a regridded observation file (era5, gpcp, rss or imerg)."""
    with xr.open_dataset(REGRIDDED_FILES[name]) as ds:
        return month_start(ds[variable])


def _cell_edges(centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper edge of each cell of a regular grid (any order of centres)."""
    c = np.asarray(centres, float)
    order = np.argsort(c)
    s = c[order]
    mid = (s[1:] + s[:-1]) / 2
    edges = np.r_[s[0] - (mid[0] - s[0]), mid, s[-1] + (s[-1] - mid[-1])]
    lower, upper = np.empty(len(c)), np.empty(len(c))
    lower[order], upper[order] = edges[:-1], edges[1:]
    return lower, upper


def rss_coverage(like: xr.DataArray) -> xr.DataArray:
    """Fraction of each T42 cell's area covered by valid raw (1 degree) RSS data, per month.

    The conservative remap fills a T42 cell from whatever part of it has data, so a cell can be
    valid with only a few percent of its area observed. The overlaps are exact spherical areas
    of the raw cells inside each T42 cell. `like` gives the months and grid of the result.
    """
    with xr.open_dataset(RSS_CROPPED) as raw, open_file(GRID_FILE, decode_times=False) as grid:
        model_lat_lower, model_lat_upper = _cell_edges(grid["lat"].values)
        model_lon_lower, model_lon_upper = _cell_edges(grid["lon"].values)
        raw_lat_lower, raw_lat_upper = _cell_edges(raw["latitude"].values)
        raw_lon_lower, raw_lon_upper = _cell_edges(raw["longitude"].values)
        valid = np.isfinite(raw["merged_vapor"].transpose("time", "latitude", "longitude").values).astype(
            float
        )
        raw_times = pd.to_datetime(raw["time"].values).to_period("M").to_timestamp()

    def sin(degrees: np.ndarray) -> np.ndarray:
        return np.sin(np.deg2rad(degrees))

    lat_weight = np.maximum(
        0,
        sin(np.minimum(model_lat_upper[:, None], raw_lat_upper[None]))
        - sin(np.maximum(model_lat_lower[:, None], raw_lat_lower[None])),
    )
    lon_weight = np.maximum(
        0,
        np.minimum(model_lon_upper[:, None], raw_lon_upper[None])
        - np.maximum(model_lon_lower[:, None], raw_lon_lower[None]),
    )
    covered = np.einsum("ar,trs,bs->tab", lat_weight, valid, lon_weight)
    total = np.einsum("ar,rs,bs->ab", lat_weight, np.ones(valid.shape[1:]), lon_weight)
    if not (raw_times == pd.DatetimeIndex(like["time"].values)).all():
        raise ValueError("The raw and regridded RSS files cover different months")
    return like.copy(data=covered / total)


def load_references(
    min_coverage: float = MIN_RSS_COVERAGE,
) -> tuple[dict[str, tuple[xr.DataArray, xr.DataArray]], xr.DataArray]:
    """{reference name: (precipitation, water vapour)} and the observation sample.

    The sample is True where RSS water vapour is valid and covers at least `min_coverage` of
    the cell (min_coverage=0: wherever RSS is valid).
    """
    sources = {
        "gpcp": (load_regridded("gpcp", "pr"), None),
        "imerg": (load_regridded("imerg", "pr"), None),
        "era5": (load_regridded("era5", "pr"), load_regridded("era5", "tcwv")),
        "rss": (None, load_regridded("rss", "tcwv")),
    }
    references = {
        name: (sources[precipitation][0], sources[vapour][1])
        for name, (precipitation, vapour) in REFERENCES.items()
    }
    rss = sources["rss"][1]
    sample = rss.notnull()
    if min_coverage > 0:
        sample = sample & (rss_coverage(sample) >= min_coverage)
    return references, sample


def observation_sample(min_coverage: float = MIN_RSS_COVERAGE) -> xr.DataArray:
    return load_references(min_coverage)[1]


def load_model_precipitation_and_vapour(model: str) -> tuple[xr.DataArray, xr.DataArray]:
    """Monthly precipitation (mm/day) and column water vapour (mm) of one model, every month."""
    time_dim = MODEL_SPECS[model].time_dim
    with open_file(MODEL_FILES[model], decode_times=False) as ds:
        dates = monthly_dates(ds.sizes[time_dim])
        fields = [ds[v].rename({time_dim: "time"}).assign_coords(time=dates).load() for v in ("pr", "qvsum")]
    return fields[0], fields[1]


def regrid_all() -> None:
    regrid_era5()
    regrid_gpcp()
    regrid_rss()
    regrid_imerg()


if __name__ == "__main__":
    import sys

    {"crop-rss": crop_rss, "regrid": regrid_all}[sys.argv[1]]()
