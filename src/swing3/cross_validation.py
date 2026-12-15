"""Grouped cross-validation of the XGBoost PE model, with optional held-out SHAP values.

Samples are grouped by month (all cells of one month share a group), so a month is never
split between training and test rows. Each fold holds out `test_size` of the months; the
fold's training months are split again (`early_stopping_size`) for early stopping.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.model_selection import GroupShuffleSplit

from swing3.config import Settings
from swing3.features import Samples, load_samples
from swing3.results import RunResult, RunResultWithShap, StagedResult

# (hyperparameters, random seed) -> unfitted estimator
EstimatorFactory = Callable[[dict[str, Any], int], BaseEstimator]


def xgboost_factory(settings: Settings, threads: int | None = 1) -> EstimatorFactory:
    """XGBoost estimators with `threads` threads each. The default, 1, is for estimators fitted
    in settings.n_jobs parallel workers, so one analysis uses settings.n_jobs cores in all
    (the threads Snakemake reserves for it)."""

    def make_estimator(params: dict[str, Any], random_state: int) -> BaseEstimator:
        return xgb.XGBRegressor(
            n_estimators=settings.n_estimators,
            tree_method="hist",
            n_jobs=threads,
            random_state=random_state,
            early_stopping_rounds=settings.early_stopping_rounds,
            **params,
        )

    return make_estimator


def fit_with_early_stopping(
    estimator: BaseEstimator,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_validation: pd.DataFrame,
    y_validation: np.ndarray,
) -> BaseEstimator:
    """Fit with a validation set for early stopping."""
    estimator.fit(x_train, y_train, eval_set=[(x_validation, y_validation)], verbose=False)
    return estimator


def fit_fold(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    params: dict[str, Any],
    settings: Settings,
    random_state: int,
    make_estimator: EstimatorFactory,
) -> tuple[BaseEstimator, float, float, np.ndarray]:
    """Fit a fresh estimator on one fold's training months.

    Returns (estimator, R² on its training rows, R² on the test rows, test predictions).
    """
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=settings.early_stopping_size, random_state=random_state
    )
    fit_rows, stop_rows = next(splitter.split(x_train, y_train, groups_train))
    estimator = fit_with_early_stopping(
        make_estimator(params, random_state),
        x_train.iloc[fit_rows],
        y_train[fit_rows],
        x_train.iloc[stop_rows],
        y_train[stop_rows],
    )
    r2_train = float(estimator.score(x_train.iloc[fit_rows], y_train[fit_rows]))
    return estimator, r2_train, float(estimator.score(x_test, y_test)), estimator.predict(x_test)


class HeldOutExplanation(NamedTuple):
    """Per-row sums over the folds in which a row was a test row (divide by count)."""

    shap_sum: np.ndarray  # (n_rows, n_features)
    prediction_sum: np.ndarray  # (n_rows,)
    count: np.ndarray  # (n_rows,)
    base_values: list[float]  # expected value of each fold's estimator


def evaluate_folds(
    x: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    params: dict[str, Any],
    settings: Settings,
    random_state: int,
    make_estimator: EstimatorFactory,
    explain: bool = False,
) -> tuple[list[float], list[float], HeldOutExplanation | None]:
    """Training and test R² of each fold. With explain=True, each fold's estimator also computes
    SHAP values and predictions for its own test rows, so every SHAP value and residual is out
    of sample.
    """
    folds = GroupShuffleSplit(
        n_splits=settings.n_folds, test_size=settings.test_size, random_state=random_state
    )
    n_rows, n_features = x.shape
    held_out = None
    if explain:
        held_out = HeldOutExplanation(
            np.zeros((n_rows, n_features)), np.zeros(n_rows), np.zeros(n_rows, dtype=int), []
        )
    r2_train, r2_test = [], []
    for train, test in folds.split(x, y, groups):
        estimator, fold_r2_train, fold_r2_test, prediction = fit_fold(
            x.iloc[train], y[train], groups[train], x.iloc[test], y[test],
            params, settings, random_state, make_estimator,
        )  # fmt: skip
        r2_train.append(fold_r2_train)
        r2_test.append(fold_r2_test)
        if held_out is not None:
            explanation = shap.TreeExplainer(estimator)(x.iloc[test])
            held_out.shap_sum[test] += explanation.values
            held_out.prediction_sum[test] += prediction
            held_out.count[test] += 1
            held_out.base_values.append(float(np.mean(explanation.base_values)))
    return r2_train, r2_test, held_out


def cross_validate(
    model: str,
    columns: list[str],
    params: dict[str, Any],
    settings: Settings,
    make_estimator: EstimatorFactory,
    random_state: int = 0,
    compute_shap: bool = True,
    samples: Samples | None = None,
) -> RunResult | RunResultWithShap:
    """One seed of grouped cross-validation for one climate model and predictor set.

    samples replaces the model's full sample set, e.g. with training years only.
    """
    samples = samples or load_samples(model, settings)
    x = samples.features[columns]
    r2_train, r2_test, held_out = evaluate_folds(
        x,
        samples.target,
        samples.groups,
        params,
        settings,
        random_state,
        make_estimator,
        explain=compute_shap,
    )
    result: RunResult = {
        "r2_train_mean": float(np.mean(r2_train)),
        "r2_test_mean": float(np.mean(r2_test)),
        "r2_train_std": float(np.std(r2_train)),
        "r2_test_std": float(np.std(r2_test)),
        "feature_names": columns,
        "best_params": params,
    }
    if not compute_shap:
        return result
    return {**result, "held_out": held_out, "X_full": x, "y_full": samples.target}


def seed_r2(
    model: str,
    columns: list[str],
    params: dict[str, Any],
    settings: Settings,
    make_estimator: EstimatorFactory,
    seeds: range,
    samples: Samples | None = None,
) -> list[float]:
    """Cross-validated test R² of one predictor set, one value per seed (seeds run in parallel)."""
    runs = Parallel(n_jobs=settings.n_jobs)(
        delayed(cross_validate)(
            model, columns, params, settings, make_estimator, seed, compute_shap=False, samples=samples
        )
        for seed in seeds
    )
    return [run["r2_test_mean"] for run in runs]


def combine_seeds(runs: list[RunResultWithShap], settings: Settings) -> StagedResult:
    """Average the seeds: R² over seeds, SHAP values and predictions per row over every
    (seed, fold) in which the row was a test row. Rows never held out get NaN.
    """
    first = runs[0]
    shap_sum = np.sum([r["held_out"].shap_sum for r in runs], axis=0)
    prediction_sum = np.sum([r["held_out"].prediction_sum for r in runs], axis=0)
    count = np.sum([r["held_out"].count for r in runs], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        shap_values = shap_sum / count[:, None]
        prediction = (prediction_sum / count).clip(settings.pe_min, settings.pe_max)
    shap_values[count == 0] = np.nan
    prediction[count == 0] = np.nan
    r2_test = [r["r2_test_mean"] for r in runs]
    r2_train = [r["r2_train_mean"] for r in runs]
    return {
        "shap_values": shap.Explanation(
            values=shap_values,
            base_values=float(np.mean([b for r in runs for b in r["held_out"].base_values])),
            data=first["X_full"].values,
            feature_names=first["feature_names"],
        ),
        "X_full": first["X_full"],
        "y_full": first["y_full"],
        "prediction": prediction,
        "r2_train_mean": float(np.mean(r2_train)),
        "r2_test_mean": float(np.mean(r2_test)),
        "r2_train_std": float(np.std(r2_train)),
        "r2_test_std": float(np.std(r2_test)),
        "feature_names": first["feature_names"],
        "residuals": first["y_full"] - prediction,
        "shap_count": count,
        "best_params": first["best_params"],
        "n_runs": len(runs),
    }
