"""XGBoost hyperparameter tuning with Optuna, cached per model and feature set.

Tuning is not nested inside the cross-validation folds: it runs once per feature set on a
grouped 70% subset of the samples, and the tuned values are then reused by every seed.
"""

from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from swing3.config import Settings, tuning_key
from swing3.cross_validation import fit_with_early_stopping, xgboost_factory
from swing3.features import load_samples
from swing3.paths import MEMORY

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.16),
        "subsample": trial.suggest_float("subsample", 0.5, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 5.0),
    }


def tune(
    x: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    settings: Settings,
    random_state: int = 0,
) -> dict[str, Any]:
    """Best XGBoost parameters by mean validation R² over three grouped splits.

    The search uses a grouped (1 - tuning_validation_size) subset of the samples, split three
    times into training and validation months.
    """
    subset, _ = next(
        GroupShuffleSplit(
            n_splits=1, test_size=settings.tuning_validation_size, random_state=random_state
        ).split(x, y, groups)
    )
    x, y, groups = x.iloc[subset], y[subset], groups[subset]
    splits = list(
        GroupShuffleSplit(
            n_splits=3, test_size=settings.tuning_validation_size, random_state=random_state
        ).split(x, y, groups)
    )
    # tuning fits one estimator at a time, so each gets all of the analysis's cores
    make_estimator = xgboost_factory(settings, threads=settings.n_jobs if settings.n_jobs > 0 else None)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial)
        scores = []
        for train, validation in splits:
            estimator = fit_with_early_stopping(
                make_estimator(params, random_state),
                x.iloc[train],
                y[train],
                x.iloc[validation],
                y[validation],
            )
            scores.append(estimator.score(x.iloc[validation], y[validation]))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=settings.n_optuna_trials, show_progress_bar=False)
    return study.best_params


def tuned_parameters(
    model: str, columns: list[str], settings: Settings, last_training_year: int | None = None
) -> dict[str, Any]:
    """Tuned parameters for one model and predictor set (cached).

    last_training_year: tune on samples from years up to this one only (temporal holdout).
    """
    return _tune(model, tuple(sorted(columns)), tuning_key(settings), last_training_year)


@MEMORY.cache
def _tune(
    model: str, columns: tuple[str, ...], settings: Settings, last_training_year: int | None
) -> dict[str, Any]:
    samples = load_samples(model, settings)
    if last_training_year is not None:
        samples = samples.subset(samples.years <= last_training_year)
    return tune(samples.features[list(columns)], samples.target, samples.groups, settings)
