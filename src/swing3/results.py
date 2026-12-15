"""What each analysis returns, and how results are saved and loaded.

Every analysis writes one pickle per model: output/swing3/<MODEL>/<analysis>.pkl, with the
settings and git commit that produced it in <analysis>.config.json next to it.
"""

import json
import pickle
import subprocess
from dataclasses import asdict, fields
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from typing import Any, NotRequired, TypedDict

import numpy as np
import pandas as pd
import shap
import yaml

from swing3.config import Settings
from swing3.paths import RESULTS, SETTINGS_FILE


class RunResult(TypedDict):
    """One seed of cross_validation.cross_validate, without SHAP values."""

    r2_train_mean: float
    r2_test_mean: float
    r2_train_std: float
    r2_test_std: float
    feature_names: list[str]
    best_params: dict[str, Any]


class RunResultWithShap(RunResult):
    """One seed of cross_validation.cross_validate, with its held-out SHAP sums."""

    held_out: Any  # cross_validation.HeldOutExplanation
    X_full: pd.DataFrame
    y_full: np.ndarray


class StagedResult(TypedDict):
    """One predictor set over all seeds (cross_validation.combine_seeds).

    shap_values, prediction and residuals are out of sample: each row is averaged over the
    (seed, fold) estimators for which it was a test row; shap_count is that number.
    """

    shap_values: shap.Explanation
    X_full: pd.DataFrame  # predictors, one row per sample (see features.Samples)
    y_full: np.ndarray  # PE of each sample
    prediction: np.ndarray  # out-of-sample prediction of each sample
    residuals: np.ndarray  # y_full - prediction
    r2_train_mean: float
    r2_test_mean: float
    r2_train_std: float
    r2_test_std: float
    feature_names: list[str]
    shap_count: np.ndarray
    best_params: dict[str, Any]
    n_runs: int


class ShapleyResult(TypedDict):
    """Shapley attribution of R² among players (predictor groups, or single isotope predictors)."""

    shapley: dict[str, float]  # mean over seeds
    shapley_std: dict[str, float]
    coalition_r2: dict[frozenset[str], float]  # mean R² of every combination of players
    full_r2: float  # R² with every player


class ForwardSelectionStep(TypedDict):
    k: int
    feature: str
    selected: list[str]
    all_candidate_r2: dict[str, tuple[float, float]]  # candidate -> (mean, std) R² over seeds


class ForwardSelectionResult(TypedDict):
    selection_order: list[str]
    r2_mean_by_k: dict[int, float]  # R² of the first k predictors, on fresh seeds
    r2_std_by_k: dict[int, float]
    steps: list[ForwardSelectionStep]
    forced: NotRequired[list[str]]  # predictors included from the start, if any


class TemporalRunResult(TypedDict):
    r2_train: float
    r2_test: float
    y_pred_test: np.ndarray
    y_true_test: np.ndarray
    years_test: np.ndarray


class TemporalResult(TypedDict):
    """Trained on years up to settings.temporal_cutoff, tested on the later years."""

    r2_train_mean: float  # R² on the training rows of the fitted estimators
    r2_train_std: float
    r2_test_mean: float  # R² on the test years
    r2_test_std: float
    y_pred_test: np.ndarray  # mean prediction over seeds
    y_true_test: np.ndarray
    years_test: np.ndarray
    features_used: list[str]  # chosen by forward selection on the training years
    selection_order: list[str]
    best_params: dict[str, Any]
    n_runs: int


# Saving and loading -------------------------------------------------------------------

# Keys of config/swing3.yaml that are not Settings fields
WORKFLOW_KEYS = {"models"}


def load_settings(config: dict) -> Settings:
    """Settings from a config: the Snakemake config (config/swing3.yaml plus --config overrides)
    or the yaml itself. Every setting must be given, and nothing else."""
    settings = {f.name: f.type for f in fields(Settings)}
    unknown = set(config) - set(settings) - WORKFLOW_KEYS
    missing = set(settings) - set(config)
    if unknown or missing:
        raise ValueError(
            f"config/swing3.yaml: unknown keys {sorted(unknown)}, missing settings {sorted(missing)}"
        )
    # convert to the declared type, so "pe_min: 0" and "pe_min: 0.0" give the same settings and cache keys
    return Settings(**{name: kind(config[name]) for name, kind in settings.items()})


def settings_from_file() -> Settings:
    """The settings in config/swing3.yaml, for running an analysis outside Snakemake."""
    return load_settings(yaml.safe_load(SETTINGS_FILE.read_text()))


def result_path(model: str, analysis: str) -> Path:
    return RESULTS / model / f"{analysis}.pkl"  # paths.RESULT_FILE


def save(result: Any, path: str | Path, settings: Settings | None = None) -> None:
    """Pickle a result; with settings, also write them to <path>.config.json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(result, f)
    if settings is not None:
        info = {
            "config": asdict(settings),
            "git_commit": _git_commit(),
            "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        path.with_suffix(".config.json").write_text(json.dumps(info, indent=2) + "\n")


def load(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


@cache
def load_result(model: str, analysis: str) -> Any:
    """A saved result (cached, so figures can ask for the same result many times)."""
    return load(result_path(model, analysis))


def result_settings(model: str, analysis: str) -> Settings:
    """The settings a saved result was made with, from its .config.json."""
    info = result_path(model, analysis).with_suffix(".config.json")
    if not info.exists():
        raise FileNotFoundError(f"{info} is missing: rerun the analysis with Snakemake to write it")
    return Settings(**json.loads(info.read_text())["config"])


def final_stage(staged: dict[str, StagedResult]) -> StagedResult:
    """The last stage of a staged result: every predictor group the model has."""
    return list(staged.values())[-1]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
