"""Figures: the poster panels and exploratory plots.

Each module draws the figures of one topic; swing3.figures.registry lists every figure and
the files it writes. Draw them with `python -m swing3.figures` (see __main__.py) or the
Snakemake figure rules.
"""

TOPICS = [
    "setup",
    "skill",
    "shap",
    "selection",
    "shapley",
    "clouds",
    "pe_vs_mcao",
    "observations",
    "observation_checks",
]


def load_all() -> None:
    """Import every figure module, so each registers its figures."""
    import importlib

    for topic in TOPICS:
        importlib.import_module(f"swing3.figures.{topic}")
