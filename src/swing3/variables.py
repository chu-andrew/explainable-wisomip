"""Variable names in the model files and the ERA5 SST file."""

from dataclasses import dataclass


@dataclass(frozen=True)
class _Era5SstNames:
    time: str = "valid_time"
    sst: str = "sst"
    lat: str = "lat"
    lon: str = "lon"


@dataclass(frozen=True)
class _ModelNames:
    time: str = "time"
    temperature: str = "t"
    pressure: str = "p"
    precip_efficiency: str = "pref"  # LSPE = 100 * pr / qvsum, % per day (checked by the local tests)
    lat: str = "lat"
    lon: str = "lon"
    specific_humidity: str = "q"
    surface_specific_humidity: str = "sh"
    precipitable_water: str = "qvsum"
    surface_temperature: str = "ts"
    surface_pressure: str = "ps"
    u_wind: str = "u"
    v_wind: str = "v"
    moisture_flux_u: str = "iuq"
    moisture_flux_v: str = "ivq"
    precipitation: str = "pr"
    evaporation: str = "ev"
    dD_vapor: str = "dD"
    dD_precip: str = "dDp"
    dexcess_precip: str = "dexcessp"
    dD_surface: str = "dDs"
    dexcess_surface: str = "dexcesss"


ERA5_SST_VARIABLES = _Era5SstNames()
MODEL_VARIABLES = _ModelNames()
