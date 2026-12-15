"""Cropping to the analysis region (swing3.config.REGION)."""

import xarray as xr

from swing3.config import REGION


def crop_region(da: xr.DataArray) -> xr.DataArray:
    """Crop to REGION, with longitude in degrees East (-180 to 180) and lat/lon ascending.

    The local model files are already cropped to this box by the Snakemake crop rules, so
    for them this only normalises the coordinate order; it still matters for global inputs.
    """
    da = da.assign_coords(lon=((da.lon + 180) % 360 - 180)).sortby("lon")
    return da.sortby("lat").sel(
        lat=slice(REGION["lat_min"], REGION["lat_max"]),
        lon=slice(REGION["lon_min"], REGION["lon_max"]),
    )
