"""Snakemake rule `analysis`: run one analysis (swing3.analyses.ANALYSES) for one model."""

import logging

from swing3.analyses import ANALYSES
from swing3.results import load_settings, save

logging.basicConfig(level=logging.INFO, format="%(message)s")

model = snakemake.wildcards.model  # noqa: F821
analysis = snakemake.wildcards.analysis  # noqa: F821
settings = load_settings(snakemake.config)  # noqa: F821
save(ANALYSES[analysis](model, settings), snakemake.output[0], settings)  # noqa: F821
