"""Out-of-time test: train on FIRST_YEAR to settings.temporal_cutoff, predict the later years.

Predictors come from forward selection run on the training years only (the smallest prefix
reaching r2_threshold of the best R²), and hyperparameters are tuned on the training years,
so the test years influence no choice. δD of precipitation is never selected.
"""

import logging

import numpy as np
from joblib import Parallel, delayed

from swing3.config import FIRST_YEAR, Settings, minimal_k
from swing3.cross_validation import EstimatorFactory, fit_fold, xgboost_factory
from swing3.features import Samples, load_samples
from swing3.forward_selection import run_forward_selection
from swing3.results import TemporalResult, TemporalRunResult
from swing3.tuning import tuned_parameters

logger = logging.getLogger(__name__)


def _one_seed(
    samples: Samples,
    columns: list[str],
    params: dict,
    settings: Settings,
    make_estimator: EstimatorFactory,
    seed: int,
) -> TemporalRunResult:
    """Fit on the training years (with grouped early stopping) and predict the test years."""
    train = samples.years <= settings.temporal_cutoff
    test = ~train
    x = samples.features[columns]
    _, r2_train, r2_test, prediction = fit_fold(
        x[train], samples.target[train], samples.groups[train], x[test], samples.target[test],
        params, settings, seed, make_estimator,
    )  # fmt: skip
    return {
        "r2_train": r2_train,
        "r2_test": r2_test,
        "y_pred_test": prediction.clip(settings.pe_min, settings.pe_max),
        "y_true_test": samples.target[test],
        "years_test": samples.years[test],
    }


def run_temporal_analysis(model: str, settings: Settings) -> TemporalResult:
    samples = load_samples(model, settings)
    years = samples.years
    if years.min() != FIRST_YEAR or years.max() <= settings.temporal_cutoff:
        raise ValueError(f"[{model}] unexpected years {years.min()}-{years.max()}")
    test = years > settings.temporal_cutoff
    logger.info(
        "[%s] %d training and %d test samples (%d test months)",
        model, (~test).sum(), test.sum(), len(np.unique(samples.groups[test])),
    )  # fmt: skip

    selection = run_forward_selection(model, settings, last_training_year=settings.temporal_cutoff)
    k = minimal_k(selection["r2_mean_by_k"], settings.r2_threshold)
    columns = selection["selection_order"][:k]
    logger.info("[%s] selected %d predictors: %s", model, len(columns), columns)
    params = tuned_parameters(model, columns, settings, last_training_year=settings.temporal_cutoff)

    make_estimator = xgboost_factory(settings)
    runs = Parallel(n_jobs=settings.n_jobs)(
        delayed(_one_seed)(samples, columns, params, settings, make_estimator, seed)
        for seed in range(settings.n_seeds)
    )
    r2_test = [r["r2_test"] for r in runs]
    r2_train = [r["r2_train"] for r in runs]
    result: TemporalResult = {
        "r2_train_mean": float(np.mean(r2_train)),
        "r2_train_std": float(np.std(r2_train)),
        "r2_test_mean": float(np.mean(r2_test)),
        "r2_test_std": float(np.std(r2_test)),
        "y_pred_test": np.mean([r["y_pred_test"] for r in runs], axis=0),
        "y_true_test": runs[0]["y_true_test"],
        "years_test": runs[0]["years_test"],
        "features_used": columns,
        "selection_order": selection["selection_order"],
        "best_params": params,
        "n_runs": len(runs),
    }
    logger.info("[%s] out-of-time R² %.3f ± %.3f", model, result["r2_test_mean"], result["r2_test_std"])
    return result
