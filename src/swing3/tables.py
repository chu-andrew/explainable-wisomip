"""Tables written next to the figures, to output/swing3/tables/ (`python -m swing3.tables`).

- observation_scores.csv: every model's PE against every observational reference
  (swing3.observation_scores.score_models), one row per reference and model.
- observed_references.csv: the observed January-April PE, precipitation and water vapour of
  each reference.
- isotope_minimal_sets.csv: per model, the fewest predictors that, added to the isotopes,
  recover r2_threshold of the best R² (from the forward_selection_from_isotopes results).
"""

from functools import cache

import pandas as pd

from swing3.config import GROUP_OF, MODELS, minimal_k
from swing3.observation_scores import score_models
from swing3.paths import TABLES
from swing3.results import load_result, result_settings

# Groups that can be added to the isotopes
ADDED_GROUPS = ["thermodynamics", "dynamics", "clouds"]


@cache
def observation_scores() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scores of every model against every reference, observed values of each reference)."""
    return score_models()


def isotope_minimal_set(model: str) -> dict:
    """The smallest prefix of the selection from the isotopes whose R² reaches r2_threshold of the best."""
    selection = load_result(model, "forward_selection_from_isotopes")
    threshold = result_settings(model, "forward_selection_from_isotopes").r2_threshold
    order, r2_by_k = selection["selection_order"], selection["r2_mean_by_k"]
    n_forced = len(selection["forced"])
    best = max(r2_by_k.values())
    k = minimal_k(r2_by_k, threshold)
    added = order[n_forced:k]
    return {
        "Model": model,
        "Isotope predictors (forced)": ", ".join(selection["forced"]),
        "R2 isotopes only": r2_by_k[n_forced],
        "R2 best": best,
        f"R2 needed ({threshold:.0%})": threshold * best,
        "Predictors added": len(added),
        "Added predictors (in order)": ", ".join(added) if added else "(none)",
        "R2 reached": r2_by_k[k],
        **{f"added {group}": sum(GROUP_OF[c] == group for c in added) for group in ADDED_GROUPS},
    }


def isotope_minimal_sets() -> pd.DataFrame:
    return pd.DataFrame([isotope_minimal_set(m) for m in MODELS])


def write_tables() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    scores, observed = observation_scores()
    scores.to_csv(TABLES / "observation_scores.csv", index=False)
    observed.to_csv(TABLES / "observed_references.csv", index=False)
    isotope_minimal_sets().to_csv(TABLES / "isotope_minimal_sets.csv", index=False)
    print(f"Wrote the tables to {TABLES}")


if __name__ == "__main__":
    write_tables()
