"""Predictors and the PE target of one model, one row per sample.

A sample is a cell-month: one January-April month of 1979-2021 at one cell of the cropped
T42 grid. Samples with PE outside [pe_min, pe_max] or a missing predictor are dropped
(low cloud and omega at 925 hPa may be missing; XGBoost handles that).
"""

from dataclasses import dataclass

import metpy.calc as mpcalc
import numpy as np
import pandas as pd
import xarray as xr
from metpy.units import units

from swing3.clouds import load_low_cloud_t42
from swing3.config import (
    DD_BOUNDARY_LAYER_LEVELS,
    DD_FREE_TROPOSPHERE_LEVELS,
    P_700,
    P_850,
    P_925,
    Settings,
    sample_key,
)
from swing3.model_specs import MODEL_SPECS
from swing3.months import monthly_dates, season_positions
from swing3.omega import load_omega
from swing3.paths import MEMORY, MODEL_FILES, open_file
from swing3.region import crop_region
from swing3.sst import load_sst
from swing3.variables import MODEL_VARIABLES as variables

# Predictors that may be missing in a sample: low cloud (none in CAM5) and omega at 925 hPa
# (below the surface in some cells)
MAY_BE_MISSING = frozenset({"low_cloud", "omega_925"})


@dataclass(frozen=True)
class Samples:
    """The retained samples of one model."""

    features: pd.DataFrame  # one column per predictor
    target: np.ndarray  # PE, % per day
    groups: np.ndarray  # month number of each sample: the cross-validation group
    where: pd.DataFrame  # year, month, lat and lon of each sample

    @property
    def years(self) -> np.ndarray:
        return self.where["year"].values

    def subset(self, keep: np.ndarray) -> "Samples":
        return Samples(
            self.features[keep].reset_index(drop=True),
            self.target[keep],
            self.groups[keep],
            self.where[keep].reset_index(drop=True),
        )


def load_samples(model: str, settings: Settings) -> Samples:
    return _load_samples(model, sample_key(settings))


def model_grid(model: str) -> tuple[np.ndarray, np.ndarray]:
    """Latitudes and longitudes of the model's cropped grid (ascending)."""
    loaded = _load_fields(model)
    return loaded["lat"], loaded["lon"]


def compute_mcao(t850_degc: np.ndarray, sst_k: np.ndarray) -> np.ndarray:
    """Marine cold-air outbreak index: SST minus potential temperature at 850 hPa (K)."""
    theta850 = mpcalc.potential_temperature(P_850 * units.hPa, t850_degc * units.degC).to("K").magnitude
    return sst_k - theta850


def model_months(model: str) -> int:
    """Number of months the model file shares with ERA5 SST (the model files end earlier)."""
    with open_file(MODEL_FILES[model], decode_times=False) as ds:
        return min(ds.sizes[MODEL_SPECS[model].time_dim], len(load_sst()))


@MEMORY.cache
def model_mcao(model: str) -> xr.DataArray:
    """The model's MCAO in every month (not only January to April), as (time, lat, lon)."""
    time_dim = MODEL_SPECS[model].time_dim
    n_months = model_months(model)
    with open_file(MODEL_FILES[model], decode_times=False) as ds:
        t850 = ds[variables.temperature].sel({variables.pressure: P_850}).isel({time_dim: slice(0, n_months)})
        t850 = crop_region(t850).load().rename({time_dim: "time"})
    sst = crop_region(load_sst()).values[:n_months]
    mcao = t850.copy(data=compute_mcao(t850.values, sst))
    return mcao.assign_coords(time=monthly_dates(n_months))


def _dd_gradient(ds: xr.Dataset, time_dim: str, months: np.ndarray) -> np.ndarray:
    """δD of vapour in the free troposphere minus the boundary layer (each a mean of two levels)."""
    dd = crop_region(ds[variables.dD_vapor].isel({time_dim: months})).load()
    free_troposphere = (
        dd.sel({variables.pressure: list(DD_FREE_TROPOSPHERE_LEVELS)}).mean(variables.pressure).values
    )
    boundary_layer = (
        dd.sel({variables.pressure: list(DD_BOUNDARY_LAYER_LEVELS)}).mean(variables.pressure).values
    )
    return free_troposphere - boundary_layer


def _align_cloud(model: str, dates: pd.DatetimeIndex, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Low cloud on the model's grid in the given months, matched by year and month.

    Raises if the cloud grid differs from the PE grid or a month is missing.
    """
    if MODEL_SPECS[model].cloud is None:
        return np.full((len(dates), len(lat), len(lon)), np.nan)
    cloud = load_low_cloud_t42(model)
    time_dim = cloud.dims[0]
    if not (np.allclose(cloud["lat"].values, lat) and np.allclose(cloud["lon"].values, lon)):
        raise ValueError(f"[{model}] cloud grid does not match the PE grid")
    t = cloud[time_dim]
    wanted = dates.year * 100 + dates.month
    position = pd.Index((t.dt.year * 100 + t.dt.month).values).get_indexer(wanted)
    if (position < 0).any():
        raise ValueError(f"[{model}] cloud data missing for months {list(wanted[position < 0][:5])}...")
    return cloud.transpose(time_dim, "lat", "lon").values[position]


@MEMORY.cache
def _load_fields(model: str) -> dict:
    """Every predictor and PE on the (month, lat, lon) grid, with the grid's dates and coordinates."""
    time_dim = MODEL_SPECS[model].time_dim
    n_months = model_months(model)
    months = season_positions(n_months)
    dates = monthly_dates(n_months)[months]
    sst = crop_region(load_sst()).values[months]

    with open_file(MODEL_FILES[model], decode_times=False) as ds:

        def select(name: str, level: int | None = None) -> np.ndarray:
            da = ds[name] if level is None else ds[name].sel({variables.pressure: level})
            return crop_region(da.isel({time_dim: months})).load().values

        pe = crop_region(ds[variables.precip_efficiency].isel({time_dim: months})).load()
        u_wind, v_wind = select(variables.u_wind, P_925), select(variables.v_wind, P_925)
        flux_u, flux_v = select(variables.moisture_flux_u), select(variables.moisture_flux_v)
        fields = {
            "mcao": compute_mcao(select(variables.temperature, P_850), sst),
            "sh": select(variables.surface_specific_humidity),
            "qvsum": select(variables.precipitable_water),
            "q_700": select(variables.specific_humidity, P_700),
            "t_700": select(variables.temperature, P_700),
            "ts": select(variables.surface_temperature),
            "wind_925": mpcalc.wind_speed(u_wind * units("m/s"), v_wind * units("m/s")).to("m/s").magnitude,
            "ivt": np.sqrt(flux_u**2 + flux_v**2),
            "dD_gradient": _dd_gradient(ds, time_dim, months),
            "dDp": select(variables.dD_precip),
            "dexcessp": select(variables.dexcess_precip),
            "dDs": select(variables.dD_surface),
            "dexcesss": select(variables.dexcess_surface),
        }
        # PE target: pref = 100 * pr / qvsum in every model file (% per day), checked by the local tests
        target = pe.values
        lat, lon = pe["lat"].values, pe["lon"].values

    omega = load_omega(model, n_months)
    fields["omega_925"] = omega.sel(p=P_925).values
    fields["omega_700"] = omega.sel(p=P_700).values
    fields["low_cloud"] = _align_cloud(model, dates, lat, lon)

    for name, values in fields.items():
        if values.shape != target.shape:
            raise ValueError(f"[{model}] {name} has shape {values.shape}, expected {target.shape}")
    return {"fields": fields, "target": target, "dates": dates, "lat": lat, "lon": lon}


@MEMORY.cache
def _load_samples(model: str, pe_limits: tuple[float, float]) -> Samples:
    loaded = _load_fields(model)
    shape = loaded["target"].shape

    def flat(values: np.ndarray) -> np.ndarray:
        return np.broadcast_to(values, shape).ravel()

    dates = loaded["dates"]
    where = pd.DataFrame(
        {
            "year": flat(dates.year.values[:, None, None]),
            "month": flat(dates.month.values[:, None, None]),
            "lat": flat(loaded["lat"][None, :, None]),
            "lon": flat(loaded["lon"][None, None, :]),
        }
    )
    groups = flat(np.arange(shape[0])[:, None, None]).copy()
    features = pd.DataFrame({name: values.ravel() for name, values in loaded["fields"].items()})
    target = loaded["target"].ravel()

    pe_min, pe_max = pe_limits
    keep = np.isfinite(target) & (target >= pe_min) & (target <= pe_max)
    for name in features.columns:
        if name not in MAY_BE_MISSING:
            keep &= np.isfinite(features[name].values)
    return Samples(features, target, groups, where).subset(keep)
