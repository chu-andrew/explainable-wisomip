"""What the study is: models, region, period, predictors, and the experiment settings.

Every constant used in more than one place lives here. Paths live in swing3.paths.
"""

from dataclasses import dataclass, replace

# Models, in the order used in every table and figure
MODELS = ["CAM5", "CAM6", "ECHAM", "GISS", "GSM", "LMDZ", "MIROC"]

# Region: the CAESAR field-campaign box (https://data.eol.ucar.edu/project/CAESAR), degrees
REGION = {"lat_min": 66, "lat_max": 82, "lon_min": -14, "lon_max": 24}
REGION_TEXT = "CAESAR region (66 to 82 N, 14 W to 24 E), T42 grid"

# Period. Model files and ERA5 SST start in January 1979; the analysis stops at the end of 2021,
# the last year the model files cover.
FIRST_YEAR = 1979
LAST_YEAR = 2021
SEASON_MONTHS = (1, 2, 3, 4)  # January to April
PERIOD_TEXT = f"January to April, {FIRST_YEAR} to {LAST_YEAR}"

# Observations. RSS water vapour starts in 1988 and IMERG in 1998.
OBSERVATION_YEARS = (1988, LAST_YEAR)
IMERG_YEARS = (1998, LAST_YEAR)
# A T42 cell-month enters the observation comparison only if RSS water vapour covers at least
# this fraction of the cell. The value is arbitrary, and changing it changes which model scores best.
MIN_RSS_COVERAGE = 0.5
# ERA5 SST under sea ice is held near freezing (about 271.46 K); samples below this are "ice-like"
ICE_LIKE_SST_K = 271.6

# Pressure levels (hPa) of the predictors. All model files share one 17-level axis.
P_925 = 925
P_850 = 850  # MCAO uses potential temperature at 850 hPa
P_700 = 700
# δD gradient: free troposphere minus boundary layer, each the mean of two levels
DD_FREE_TROPOSPHERE_LEVELS = (700, 600)
DD_BOUNDARY_LAYER_LEVELS = (925, 850)

ISOTOPES = ["dD_gradient", "dDp", "dexcessp", "dDs", "dexcesss"]
# δD of precipitation is set by the same precipitation that sets PE, so as a predictor it is
# partly circular. Analyses with "without_ddp" in their name leave it out.
CIRCULAR_PREDICTORS = frozenset({"dDp"})
ISOTOPES_WITHOUT_DDP = [c for c in ISOTOPES if c not in CIRCULAR_PREDICTORS]

PREDICTOR_GROUPS: dict[str, list[str]] = {
    "thermodynamics": ["mcao", "sh", "qvsum", "q_700", "t_700", "ts"],
    "dynamics": ["wind_925", "ivt", "omega_925", "omega_700"],
    "clouds": ["low_cloud"],
    "isotopes": ISOTOPES,
}
GROUP_OF = {column: group for group, columns in PREDICTOR_GROUPS.items() for column in columns}
GROUP_LABELS = {
    "thermodynamics": "Thermodynamics",
    "dynamics": "Dynamics",
    "clouds": "Clouds",
    "isotopes": "Isotopes",
}

# The staged analysis adds one predictor group at a time
STAGES: list[tuple[str, list[str]]] = [
    ("Thermodynamics", ["thermodynamics"]),
    ("+ Dynamics", ["thermodynamics", "dynamics"]),
    ("+ Clouds", ["thermodynamics", "dynamics", "clouds"]),
    ("+ Isotopes", ["thermodynamics", "dynamics", "clouds", "isotopes"]),
]


def model_groups(model: str) -> list[str]:
    """The predictor groups a model has (CAM5 has no cloud output)."""
    from swing3.model_specs import MODEL_SPECS

    return [g for g in PREDICTOR_GROUPS if g not in MODEL_SPECS[model].excluded_groups]


def columns_for_groups(groups: list[str]) -> list[str]:
    return [column for group in groups for column in PREDICTOR_GROUPS[group]]


def stages_for_model(model: str) -> list[tuple[str, list[str]]]:
    """STAGES without the groups the model lacks; a stage that adds nothing is dropped
    (CAM5 has no "+ Clouds" stage)."""
    available = set(model_groups(model))
    stages, previous = [], set()
    for name, groups in STAGES:
        groups = [g for g in groups if g in available]
        if set(groups) != previous:
            stages.append((name, groups))
            previous = set(groups)
    return stages


@dataclass(frozen=True)
class Settings:
    """Experiment settings. Their values live in one place, config/swing3.yaml: a run reads them
    from there (swing3.results.load_settings), and figures and tables read the settings each
    result was made with (swing3.results.result_settings)."""

    n_seeds: int
    n_folds: int
    n_optuna_trials: int
    early_stopping_rounds: int
    n_estimators: int
    # temporal holdout: train on years up to and including this one, test on the rest
    temporal_cutoff: int
    # share of months held out for early stopping during hyperparameter tuning
    tuning_validation_size: float
    # PE samples outside [pe_min, pe_max] (% per day) are dropped
    pe_min: float
    pe_max: float
    # forward selection: the smallest number of predictors whose R² reaches this share of the best
    r2_threshold: float
    # share of months in each cross-validation test fold
    test_size: float
    # share of a fold's training months used for early stopping
    early_stopping_size: float
    # parallel workers within one analysis (-1 = all cores)
    n_jobs: int


def sample_key(settings: Settings) -> tuple[float, float]:
    """The settings that decide which samples are kept (cache key of the feature loader)."""
    return (settings.pe_min, settings.pe_max)


def tuning_key(settings: Settings) -> Settings:
    """settings with every field that does not affect hyperparameter tuning set to a fixed value.

    Used as the cache key of the tuning functions, so changing n_jobs, n_seeds or the
    cross-validation settings does not discard the (expensive) tuning cache. The fixed values
    are placeholders, not settings: they only have to stay the same.
    """
    return replace(
        settings,
        n_seeds=25,
        n_folds=5,
        temporal_cutoff=2012,
        r2_threshold=0.95,
        test_size=0.3,
        early_stopping_size=0.2,
        n_jobs=3,
    )


def minimal_k(r2_by_k: dict[int, float], threshold: float, first_k: int | None = None) -> int:
    """The smallest number of predictors whose R² reaches `threshold` times the best R²."""
    best = max(r2_by_k.values())
    return next(k for k in sorted(r2_by_k) if k >= (first_k or 0) and r2_by_k[k] >= threshold * best)
