"""Check that everything the pipeline needs is in place, and say what to do if not.

.venv/bin/python -m swing3.check_setup
"""

import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

from swing3.model_specs import MODEL_SPECS
from swing3.paths import (
    CLOUD_FILES,
    ERA5_PRECIPITATION,
    ERA5_SST,
    ERA5_TEMPERATURE,
    ERA5_WATER_VAPOUR,
    GPCP,
    IMERG,
    MODEL_FILES,
    OMEGA_FILES,
    PROJECT_ROOT,
)

# Observation files that no pipeline rule makes (see README, "Data")
OBSERVATIONS = [ERA5_PRECIPITATION, ERA5_WATER_VAPOUR, ERA5_TEMPERATURE, GPCP, IMERG]


def _ok(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def main() -> int:
    problems = []

    if sys.version_info < (3, 13):
        problems.append(f"Python 3.13 or newer is needed (this is {sys.version.split()[0]}). Run: uv sync")
    if shutil.which("cdo") is None:
        problems.append(
            "The `cdo` command is not on PATH (needed to crop files). Install it, e.g. brew install cdo"
        )

    cropped = [*MODEL_FILES.values(), *OMEGA_FILES.values(), ERA5_SST]
    cropped += [CLOUD_FILES[m] for m, spec in MODEL_SPECS.items() if spec.cloud is not None]
    missing_cropped = [p for p in cropped if not _ok(p)]
    if missing_cropped:
        load_dotenv(PROJECT_ROOT / ".env")
        remote = os.environ.get("RDF_REMOTE")
        names = ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in missing_cropped)
        if not remote:
            problems.append(
                f"Missing or empty cropped files: {names}. Snakemake crops them from the research drive: "
                "copy .env.example to .env and set RDF_REMOTE to where the drive is mounted."
            )
        elif not Path(remote).is_dir():
            problems.append(
                f"Missing or empty cropped files: {names}. The research drive is not mounted at "
                f"RDF_REMOTE={remote} (set in .env)."
            )

    missing_observations = [str(p.relative_to(PROJECT_ROOT)) for p in OBSERVATIONS if not _ok(p)]
    if missing_observations:
        problems.append(
            "Missing observation files: " + ", ".join(missing_observations) + ". See README, Data."
        )

    if problems:
        print("Setup is not complete:\n")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("Setup looks complete. Run the pipeline with:")
    print("  .venv/bin/snakemake --profile workflow/profiles/local")
    return 0


if __name__ == "__main__":
    sys.exit(main())
