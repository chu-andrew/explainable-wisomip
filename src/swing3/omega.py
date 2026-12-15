"""Vertical velocity (omega), which the model files keep in a separate file."""

import xarray as xr

from swing3.months import season_positions
from swing3.paths import MEMORY, OMEGA_FILES, open_file
from swing3.region import crop_region


@MEMORY.cache
def load_omega(model: str, n_months: int) -> xr.DataArray:
    """Omega in the January-April months among the first n_months months, over the region.

    Share of cells with data in this region and season: 925 hPa 71-100% (MIROC 71%, CAM6 90%),
    850 hPa 88-100%, 700 hPa 100%.
    """
    with open_file(OMEGA_FILES[model], decode_times=False) as ds:
        return crop_region(ds["omega"].isel(time=season_positions(n_months))).load()
