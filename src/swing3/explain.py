"""Fit the XGBoost PE model on a predictor set and explain it with held-out SHAP values.

Every result averages settings.n_seeds seeds of grouped cross-validation (see
cross_validation.py), all with the same tuned hyperparameters.
"""

import logging

from joblib import Parallel, delayed

from swing3.config import (
    CIRCULAR_PREDICTORS,
    PREDICTOR_GROUPS,
    Settings,
    columns_for_groups,
    model_groups,
    stages_for_model,
)
from swing3.cross_validation import combine_seeds, cross_validate, xgboost_factory
from swing3.results import StagedResult
from swing3.tuning import tuned_parameters

logger = logging.getLogger(__name__)


def explain_predictors(model: str, columns: list[str], settings: Settings) -> StagedResult:
    """Tune once, cross-validate over settings.n_seeds seeds, and combine R², held-out SHAP
    values and out-of-sample predictions."""
    make_estimator = xgboost_factory(settings)
    params = tuned_parameters(model, columns, settings)
    runs = Parallel(n_jobs=settings.n_jobs)(
        delayed(cross_validate)(model, columns, params, settings, make_estimator, seed)
        for seed in range(settings.n_seeds)
    )
    result = combine_seeds(runs, settings)
    logger.info(
        "[%s] %d predictors: R² test %.3f ± %.3f",
        model,
        len(columns),
        result["r2_test_mean"],
        result["r2_test_std"],
    )
    return result


def run_staged_analysis(model: str, settings: Settings) -> dict[str, StagedResult]:
    """One result per stage: thermodynamics, + dynamics, + clouds, + isotopes."""
    return {
        stage: explain_predictors(model, columns_for_groups(groups), settings)
        for stage, groups in stages_for_model(model)
    }


def run_without_ddp(model: str, settings: Settings) -> StagedResult:
    """The full model without δD of precipitation (co-determined with PE)."""
    columns = [c for c in columns_for_groups(model_groups(model)) if c not in CIRCULAR_PREDICTORS]
    return explain_predictors(model, columns, settings)


def run_isotope_only(model: str, settings: Settings) -> StagedResult:
    """A model that sees only the isotope predictors."""
    return explain_predictors(model, PREDICTOR_GROUPS["isotopes"], settings)
