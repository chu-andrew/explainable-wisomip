"""Shapley attribution of cross-validated R² to groups of predictors.

The "game" scores every coalition of players (predictor groups, or single predictors) by its
cross-validated test R², with an empty coalition worth 0. A player's Shapley value is its
average gain in R² when added to the coalitions of the other players, so the values sum to
the full model's R².
"""

import itertools
import logging
import math

import numpy as np

from swing3.config import ISOTOPES, ISOTOPES_WITHOUT_DDP, PREDICTOR_GROUPS, Settings, model_groups
from swing3.cross_validation import seed_r2, xgboost_factory
from swing3.results import ShapleyResult
from swing3.tuning import tuned_parameters

logger = logging.getLogger(__name__)


def shapley_values(coalition_r2: dict[frozenset[str], float], players: list[str]) -> dict[str, float]:
    """phi(g) = sum over coalitions S without g of |S|!(n-|S|-1)!/n! * [v(S + g) - v(S)]."""
    n = len(players)
    values = {}
    for g in players:
        others = [p for p in players if p != g]
        values[g] = sum(
            math.factorial(s)
            * math.factorial(n - s - 1)
            / math.factorial(n)
            * (coalition_r2[frozenset(c) | {g}] - coalition_r2[frozenset(c)])
            for s in range(n)
            for c in itertools.combinations(others, s)
        )
    return values


def _play(
    model: str,
    players: dict[str, list[str]],
    settings: Settings,
    tune_once: bool,
) -> tuple[dict[str, float], dict[str, float], dict[frozenset[str], float], float]:
    """Score every coalition over settings.n_seeds seeds and return
    (Shapley mean, Shapley std over seeds, mean R² per coalition, full-coalition R²).

    tune_once: tune hyperparameters on the full player set only (else per coalition).
    """
    names = list(players)
    make_estimator = xgboost_factory(settings)
    all_columns = [c for g in names for c in players[g]]
    shared_params = tuned_parameters(model, all_columns, settings) if tune_once else None

    r2_by_coalition = {frozenset(): [0.0] * settings.n_seeds}
    for size in range(1, len(names) + 1):
        for coalition in itertools.combinations(names, size):
            # columns in a fixed order (player order), so results do not depend on set ordering
            columns = [c for g in names if g in coalition for c in players[g]]
            params = shared_params if tune_once else tuned_parameters(model, columns, settings)
            r2 = seed_r2(model, columns, params, settings, make_estimator, range(settings.n_seeds))
            r2_by_coalition[frozenset(coalition)] = r2
            logger.info("[%s] %s: R² %.3f", model, sorted(coalition), np.mean(r2))

    per_seed = [
        shapley_values({k: v[i] for k, v in r2_by_coalition.items()}, names) for i in range(settings.n_seeds)
    ]
    mean = {g: float(np.mean([s[g] for s in per_seed])) for g in names}
    std = {g: float(np.std([s[g] for s in per_seed])) for g in names}
    coalition_r2 = {k: float(np.mean(v)) for k, v in r2_by_coalition.items()}
    full_r2 = coalition_r2[frozenset(names)]
    assert abs(sum(mean.values()) - full_r2) < 1e-6, "Shapley values must sum to the full R²"
    return mean, std, coalition_r2, full_r2


def run_group_shapley(model: str, settings: Settings, without_ddp: bool = False) -> ShapleyResult:
    """Shapley values of the predictor groups (thermodynamics, dynamics, clouds, isotopes).

    without_ddp: leave δD of precipitation out of the isotope group.
    A group the model lacks is left out of the game and reported as 0 (CAM5 has no clouds).
    """
    groups = {g: PREDICTOR_GROUPS[g] for g in model_groups(model)}
    if without_ddp:
        groups["isotopes"] = ISOTOPES_WITHOUT_DDP
    mean, std, coalition_r2, full_r2 = _play(model, groups, settings, tune_once=False)
    for g in PREDICTOR_GROUPS:
        if g not in groups:
            mean[g] = std[g] = 0.0
    return {"shapley": mean, "shapley_std": std, "coalition_r2": coalition_r2, "full_r2": full_r2}


def run_isotope_shapley(model: str, settings: Settings) -> ShapleyResult:
    """Shapley values of the five isotope predictors within an isotope-only model."""
    players = {c: [c] for c in ISOTOPES}
    mean, std, coalition_r2, full_r2 = _play(model, players, settings, tune_once=True)
    return {"shapley": mean, "shapley_std": std, "coalition_r2": coalition_r2, "full_r2": full_r2}
