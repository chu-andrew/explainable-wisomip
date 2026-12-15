"""Draw figures.

    python -m swing3.figures                      every figure
    python -m swing3.figures region_map skill     the named drawing functions
    python -m swing3.figures --poster             the six poster panels
    python -m swing3.figures --list               every drawing function and its files

Figures read the saved results in output/swing3/<MODEL>/ and the observation files, so run
the analyses first (Snakemake does this in order).
"""

import argparse
import logging

import matplotlib

matplotlib.use("Agg")

from swing3.figures import load_all, style  # noqa: E402
from swing3.figures.registry import FIGURES_BY_FUNCTION, poster_functions  # noqa: E402
from swing3.paths import PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("functions", nargs="*", help="drawing functions to run (default: all)")
    parser.add_argument("--poster", action="store_true", help="draw the poster panels")
    parser.add_argument("--list", action="store_true", help="list the drawing functions and their files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    load_all()

    if args.list:
        for name, figure in FIGURES_BY_FUNCTION.items():
            files = ", ".join(str(f.relative_to(PROJECT_ROOT)) for f in figure.files)
            print(f"{name}: {files}")
        return
    names = args.functions or (poster_functions() if args.poster else list(FIGURES_BY_FUNCTION))
    unknown = [n for n in names if n not in FIGURES_BY_FUNCTION]
    if unknown:
        parser.error(f"unknown figures: {unknown} (see --list)")
    for name in names:
        logging.info("Drawing %s", name)
        matplotlib.rcdefaults()  # every figure starts from the same settings
        if FIGURES_BY_FUNCTION[name].folder == "poster":
            style.use_poster()
        else:
            style.use_default()
        FIGURES_BY_FUNCTION[name].draw()


if __name__ == "__main__":
    main()
