"""Greedy forward selection: the smallest set of predictors that gives near-full skill.

Phase 1 (selection): starting from the forced predictors (or none), repeatedly add the
candidate with the highest mean cross-validated R² over seeds 0..n_seeds-1.
Phase 2 (evaluation): re-score every prefix of the selection order with independent seeds
n_seeds..2*n_seeds-1, so the reported R² curve is free of the selection's winner's curse.

δD of precipitation (dDp) is never a candidate: it is co-determined with PE.
"""

import logging

import numpy as np
from joblib import Parallel, delayed

from swing3.config import CIRCULAR_PREDICTORS, Settings, columns_for_groups, model_groups
from swing3.cross_validation import EstimatorFactory, cross_validate, seed_r2, xgboost_factory
from swing3.features import Samples, load_samples
from swing3.results import ForwardSelectionResult, ForwardSelectionStep
from swing3.tuning import tuned_parameters

logger = logging.getLogger(__name__)


class _Search:
    """What every step of one selection shares: model, settings, samples and tuning."""

    def __init__(self, model: str, settings: Settings, last_training_year: int | None):
        self.model = model
        self.settings = settings
        self.last_training_year = last_training_year
        self.make_estimator: EstimatorFactory = xgboost_factory(settings)
        self.samples: Samples = load_samples(model, settings)
        if last_training_year is not None:
            self.samples = self.samples.subset(self.samples.years <= last_training_year)

    def params(self, columns: list[str]) -> dict:
        return tuned_parameters(self.model, columns, self.settings, self.last_training_year)

    def r2(self, columns: list[str], params: dict, seed: int) -> float:
        run = cross_validate(
            self.model, columns, params, self.settings, self.make_estimator, seed,
            compute_shap=False, samples=self.samples,
        )  # fmt: skip
        return run["r2_test_mean"]


def _select(
    search: _Search, candidates: list[str], forced: list[str]
) -> tuple[list[str], list[ForwardSelectionStep]]:
    """Phase 1. Hyperparameters are tuned once per step, on the predictors selected so far."""
    n_seeds = search.settings.n_seeds
    selected = list(forced)
    remaining = [c for c in candidates if c not in selected]
    steps: list[ForwardSelectionStep] = []
    while remaining:
        params = search.params(selected or candidates)
        flat = Parallel(n_jobs=search.settings.n_jobs)(
            delayed(search.r2)(selected + [c], params, seed) for c in remaining for seed in range(n_seeds)
        )
        scores = {c: flat[i * n_seeds : (i + 1) * n_seeds] for i, c in enumerate(remaining)}
        candidate_r2 = {c: (float(np.mean(v)), float(np.std(v))) for c, v in scores.items()}
        best = max(candidate_r2, key=lambda c: candidate_r2[c][0])
        selected.append(best)
        remaining.remove(best)
        steps.append(
            {
                "k": len(selected),
                "feature": best,
                "selected": list(selected),
                "all_candidate_r2": candidate_r2,
            }
        )
        logger.info("[%s] k=%d: %s (R² %.3f)", search.model, len(selected), best, candidate_r2[best][0])
    return selected, steps


def _evaluate(
    search: _Search, selected: list[str], first_k: int
) -> tuple[dict[int, float], dict[int, float]]:
    """Phase 2: mean and std R² of each prefix selected[:k], k >= first_k, on fresh seeds."""
    n_seeds = search.settings.n_seeds
    mean, std = {}, {}
    for k in range(first_k, len(selected) + 1):
        prefix = selected[:k]
        r2 = seed_r2(
            search.model, prefix, search.params(prefix), search.settings, search.make_estimator,
            range(n_seeds, 2 * n_seeds), samples=search.samples,
        )  # fmt: skip
        mean[k], std[k] = float(np.mean(r2)), float(np.std(r2))
        logger.info("[%s] prefix k=%d: R² %.3f ± %.3f", search.model, k, mean[k], std[k])
    return mean, std


def run_forward_selection(
    model: str,
    settings: Settings,
    last_training_year: int | None = None,
    forced: list[str] | None = None,
) -> ForwardSelectionResult:
    """Forward selection over every predictor the model has, except dDp.

    last_training_year: select and tune on samples from years up to this one only (temporal holdout).
    forced: predictors in the model from the start (e.g. the isotopes); the R² curve then
        starts at the forced set.
    """
    search = _Search(model, settings, last_training_year)
    candidates = [c for c in columns_for_groups(model_groups(model)) if c not in CIRCULAR_PREDICTORS]
    forced = [c for c in (forced or []) if c in candidates]
    selected, steps = _select(search, candidates, forced)
    r2_mean, r2_std = _evaluate(search, selected, first_k=max(1, len(forced)))
    return {
        "selection_order": selected,
        "r2_mean_by_k": r2_mean,
        "r2_std_by_k": r2_std,
        "steps": steps,
        "forced": forced,
    }
