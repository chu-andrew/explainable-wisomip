"""Where everything lives: inputs, results, figures and the cache. Paths are absolute."""

import ast
import hashlib
from contextlib import contextmanager
from pathlib import Path

import xarray as xr
from joblib import Memory

from swing3.config import MODELS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_FILE = PROJECT_ROOT / "config" / "swing3.yaml"  # experiment settings and models
DATA = PROJECT_ROOT / "data"

# Model output and ERA5 SST, cropped to the region by the Snakemake crop rules
CROPPED = DATA / "cropped"
MODEL_DIR = CROPPED / "wisonet" / "SWING3"
# "{model}" stands for the model name (the Snakefile uses these as patterns)
MODEL_FILE = MODEL_DIR / "Total.{model}_Monthly.nc"
OMEGA_FILE = MODEL_DIR / "omega" / "omega_Total.{model}_Monthly.nc"
CLOUD_FILE = MODEL_DIR / "cloud" / "{model}_cloud.nc"
MODEL_FILES = {m: Path(str(MODEL_FILE).format(model=m)) for m in MODELS}
OMEGA_FILES = {m: Path(str(OMEGA_FILE).format(model=m)) for m in MODELS}
CLOUD_FILES = {m: Path(str(CLOUD_FILE).format(model=m)) for m in MODELS}
ERA5_SST = CROPPED / "ERA5" / "SST" / "sst_all.nc"

# Observations as downloaded (see README, Data)...
ERA5_PRECIPITATION = DATA / "era5" / "total-precipitation.nc"
ERA5_WATER_VAPOUR = DATA / "era5" / "total-column-water-vapor.nc"
ERA5_TEMPERATURE = DATA / "era5" / "temperature.nc"
GPCP = DATA / "gpcp" / "precip.mon.mean.nc"
IMERG = DATA / "imerg" / "imerg_caesar_monthly_with_quality.nc"
RSS = DATA / "remss" / "merged_vapor_1988-2025.nc"
RSS_CROPPED = DATA / "remss" / "merged_vapor_1988-2025_cropped.nc"
# ...regridded to the model grid by `python -m swing3.observations regrid`
REGRIDDED = DATA / "regridded"
REGRIDDED_FILES = {name: REGRIDDED / f"{name}.nc" for name in ("era5", "gpcp", "rss", "imerg")}
# Every model shares one grid; observations are regridded onto CAM5's
GRID_FILE = MODEL_FILES["CAM5"]

# Outputs: one result per model and analysis, figures, tables
RESULTS = PROJECT_ROOT / "output" / "swing3"
RESULT_FILE = RESULTS / "{model}" / "{analysis}.pkl"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"


def _cache_fingerprint() -> str:
    """A hash of the analysis code and the cropped input files.

    joblib notices edits to a cached function itself, but not to the functions it calls or to
    its input files. Keying the cache folder on this hash means any change to the code in
    src/swing3/*.py (comments and formatting aside) or to a file in data/cropped/ starts a fresh
    cache. Figure modules (src/swing3/figures/) are not included: editing a figure keeps the cache.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + ast.dump(ast.parse(path.read_text())).encode())
    for path in sorted(CROPPED.rglob("*.nc")):
        stat = path.stat()
        digest.update(f"{path.relative_to(CROPPED)} {stat.st_size} {stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:12]


# Expensive steps (data loading, hyperparameter tuning) are cached here, in one folder per
# fingerprint. Folders of earlier fingerprints are no longer read and can be deleted.
CACHE = PROJECT_ROOT / "cache"
MEMORY = Memory(location=CACHE / _cache_fingerprint(), verbose=0)


@contextmanager
def open_file(path: Path | str, **kwargs):
    """Open a NetCDF file with xarray (netCDF4 engine)."""
    kwargs.setdefault("engine", "netcdf4")
    kwargs.setdefault("decode_timedelta", True)
    with xr.open_dataset(Path(path), **kwargs) as ds:
        yield ds
