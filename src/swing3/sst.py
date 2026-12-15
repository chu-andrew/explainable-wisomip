"""ERA5 sea-surface temperature, shared by every model (used for MCAO)."""

import xarray as xr

from swing3.months import monthly_dates
from swing3.paths import ERA5_SST, MEMORY, open_file
from swing3.variables import ERA5_SST_VARIABLES as variables


@MEMORY.cache
def load_sst() -> xr.DataArray:
    """Monthly ERA5 SST (K) over the region, with month-start dates from January 1979."""
    with open_file(ERA5_SST, decode_times=False) as ds:
        sst = ds[variables.sst].load()
    return sst.assign_coords({variables.time: monthly_dates(sst.sizes[variables.time])})
