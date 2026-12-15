"""Every per-model analysis, by the name of its result file: output/swing3/<MODEL>/<name>.pkl.

The Snakemake rule `analysis` runs one entry for one model (workflow/scripts/run_analysis.py).
What each result holds is described in swing3.results.
"""

from collections.abc import Callable
from typing import Any

from swing3.config import ISOTOPES_WITHOUT_DDP, Settings
from swing3.explain import run_isotope_only, run_staged_analysis, run_without_ddp
from swing3.forward_selection import run_forward_selection
from swing3.group_shapley import run_group_shapley, run_isotope_shapley
from swing3.temporal import run_temporal_analysis

ANALYSES: dict[str, Callable[[str, Settings], Any]] = {
    # R², held-out SHAP values and out-of-sample predictions as predictor groups are added one
    # at a time (StagedResult per stage)
    "staged": run_staged_analysis,
    # the full model without δD of precipitation (StagedResult)
    "full_model_without_ddp": run_without_ddp,
    # a model that sees only the isotope predictors (StagedResult)
    "isotope_only": run_isotope_only,
    # Shapley share of R² for each predictor group (ShapleyResult)
    "group_shapley": run_group_shapley,
    # the same without δD of precipitation in the isotope group (ShapleyResult)
    "group_shapley_without_ddp": lambda model, settings: run_group_shapley(model, settings, without_ddp=True),
    # Shapley share of each isotope predictor within an isotope-only model (ShapleyResult)
    "isotope_shapley": run_isotope_shapley,
    # greedy forward selection of single predictors (ForwardSelectionResult)
    "forward_selection": run_forward_selection,
    # forward selection starting from the isotope predictors (ForwardSelectionResult)
    "forward_selection_from_isotopes": lambda model, settings: run_forward_selection(
        model, settings, forced=ISOTOPES_WITHOUT_DDP
    ),
    # train on the years up to settings.temporal_cutoff, predict the later years (TemporalResult)
    "temporal_prediction": run_temporal_analysis,
}

# Analyses that fit every combination of predictor groups and need more memory
HEAVY = {"group_shapley", "group_shapley_without_ddp", "isotope_shapley"}
