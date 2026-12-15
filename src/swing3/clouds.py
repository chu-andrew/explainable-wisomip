"""Low-cloud fraction of each model, from its separate cloud file.

Every model stores cloud differently (variable, units, time axis, grid), as described in
swing3.model_specs. The result is January-April monthly low cloud in percent, regridded
conservatively onto the model grid of the other predictors.
"""

import tempfile

import numpy as np
import pandas as pd
import xarray as xr
from cdo import Cdo

from swing3.config import FIRST_YEAR, LAST_YEAR, SEASON_MONTHS
from swing3.model_specs import MODEL_SPECS
from swing3.paths import CLOUD_FILES, GRID_FILE, MEMORY, open_file
from swing3.region import crop_region
from swing3.variables import MODEL_VARIABLES as variables


@MEMORY.cache
def load_low_cloud(model: str) -> xr.DataArray:
    """January-April low-cloud fraction (%) over the region on the model's own cloud grid.

    A missing or empty cloud file is an error: crop it from the research drive (Snakemake
    rule crop_cloud).
    """
    spec = MODEL_SPECS[model]
    if spec.cloud is None:
        raise ValueError(f"{model} has no cloud output")
    path = CLOUD_FILES[model]
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"[{model}] cloud file {path} is missing or empty; crop it from the research drive "
            "(Snakemake rule crop_cloud)"
        )

    decode_times = xr.coders.CFDatetimeCoder(use_cftime=True) if spec.cloud_decode_times else False
    with open_file(path, decode_times=decode_times) as ds:
        da = crop_region(_fix_time(ds, model)[spec.cloud.variable])
        if spec.cloud.low_cloud_top_hpa is not None:
            below = da[variables.pressure] > spec.cloud.low_cloud_top_hpa
            da = da.sel({variables.pressure: below}).max(dim=variables.pressure)
        if spec.cloud_daily:
            da = da.resample({spec.time_dim: "MS"}).mean()
        da = _select_season(da, spec.time_dim).load()

    cloud = da * spec.cloud.scale
    if not np.isfinite(cloud.values).any():
        raise ValueError(f"[{model}] cloud data in {path} are all NaN")
    cloud.attrs.update(units="%", long_name="Low cloud fraction")
    return cloud


def load_low_cloud_t42(model: str) -> xr.DataArray:
    """load_low_cloud regridded conservatively onto the model grid (T42) with CDO."""
    da = load_low_cloud(model)
    lat, lon = _model_grid()
    on_grid = da.lat.size == lat.size and da.lon.size == lon.size
    if on_grid and np.allclose(da.lat.values, lat) and np.allclose(da.lon.values, lon):
        return da

    time_dim = MODEL_SPECS[model].time_dim
    da = da.rename({time_dim: "time"}) if time_dim != "time" else da.copy()
    da["lat"].attrs.update(units="degrees_north", axis="Y")  # CDO needs these to see the grid
    da["lon"].attrs.update(units="degrees_east", axis="X")
    with (
        tempfile.NamedTemporaryFile(suffix=".nc") as source,
        tempfile.NamedTemporaryFile(suffix=".txt") as grid,
    ):
        grid.write(_cdo_grid_description(lat, lon).encode())
        grid.flush()
        da.rename("cloud").to_netcdf(source.name)
        regridded = Cdo().remapcon(grid.name, input=source.name, returnXDataset=True)["cloud"]
    return regridded.rename({"time": time_dim})


def low_cloud_climatology(model: str) -> xr.DataArray:
    """Mean January-April low cloud (%) on the model's own cloud grid."""
    return load_low_cloud(model).mean(dim=MODEL_SPECS[model].time_dim)


def low_cloud_climatology_t42(model: str) -> xr.DataArray:
    """Mean January-April low cloud (%) on the model grid."""
    return load_low_cloud_t42(model).mean(dim=MODEL_SPECS[model].time_dim)


@MEMORY.cache
def _model_grid() -> tuple[np.ndarray, np.ndarray]:
    """Latitudes and longitudes of the model grid over the region (all models share it)."""
    with open_file(GRID_FILE, decode_times=False) as ds:
        pe = crop_region(ds[variables.precip_efficiency].isel(time=0))
        return pe.lat.values, pe.lon.values


def _cdo_grid_description(lat: np.ndarray, lon: np.ndarray) -> str:
    """CDO grid description listing the exact cell centres (T42 latitudes are Gaussian, not evenly spaced)."""
    return (
        "gridtype = lonlat\n"
        f"xsize    = {lon.size}\n"
        f"ysize    = {lat.size}\n"
        f"xvals    = {' '.join(f'{x:.8f}' for x in lon)}\n"
        f"yvals    = {' '.join(f'{y:.8f}' for y in lat)}\n"
    )


def _fix_time(ds: xr.Dataset, model: str) -> xr.Dataset:
    """Give the cloud file month-stamped dates, however the model encodes its time axis."""
    spec = MODEL_SPECS[model]
    time_dim = spec.time_dim
    if spec.cloud_time_fix == "day_as_number":
        # GISS: "day as %Y%m%d.%f", e.g. 19790115.0
        number = ds[time_dim].values.astype(int)
        dates = pd.to_datetime([f"{n // 10000:04d}-{(n // 100) % 100:02d}-{n % 100:02d}" for n in number])
        ds = ds.assign_coords({time_dim: dates})
    elif spec.cloud_time_fix == "months_since":
        # "months since 1979-1-15"
        ds = ds.assign_coords({time_dim: pd.date_range("1979-01-01", periods=ds.sizes[time_dim], freq="MS")})
    elif spec.cloud_time_fix == "interval_start":
        # CAM stamps a monthly mean at the end of its interval (January is stamped 1 February);
        # use the interval start from time_bnds so the stamp falls in the data month
        ds = ds.assign_coords({time_dim: ds["time_bnds"].values[:, 0]})
    return ds


def _select_season(da: xr.DataArray, time_dim: str) -> xr.DataArray:
    """The January-April months of FIRST_YEAR to LAST_YEAR; an error if any is missing."""
    t = da[time_dim]
    keep = (t.dt.year >= FIRST_YEAR) & (t.dt.year <= LAST_YEAR) & t.dt.month.isin(list(SEASON_MONTHS))
    expected = (LAST_YEAR - FIRST_YEAR + 1) * len(SEASON_MONTHS)
    if int(keep.sum()) != expected:
        raise ValueError(
            f"Expected {expected} January-April months, found {int(keep.sum())}; check the time axis"
        )
    return da.isel({time_dim: keep.values})
