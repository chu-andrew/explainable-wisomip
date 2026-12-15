"""Every figure the pipeline draws, and where each file goes.

A drawing function is registered with the folder and names of the files it writes:

    @figure("poster", "group_shapley_contributions")
    def group_shapley_contributions(): ...

and calls save(fig, "group_shapley_contributions") for each of them. Files go to
output/swing3/figures/<folder>/<name>.png. A name may contain "{model}": the function then
writes one file per model. Functions in the "poster" folder draw the six poster panels, in
poster style (swing3.figures.style).
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

from swing3.config import MODELS
from swing3.figures import style
from swing3.paths import FIGURES


@dataclass(frozen=True)
class Figure:
    draw: Callable[[], None]
    folder: str  # under output/swing3/figures
    names: tuple[str, ...]  # file names without extension; "{model}" expands to each model

    @property
    def files(self) -> list[Path]:
        """Every file the function writes."""
        files = []
        for name in self.names:
            for model in MODELS if "{model}" in name else [None]:
                files.append(FIGURES / self.folder / f"{name.format(model=model)}.png")
        return files


FIGURES_BY_FUNCTION: dict[str, Figure] = {}
_FOLDER_OF: dict[str, str] = {}


def figure(folder: str, *names: str):
    """Register a drawing function with the folder and names of the files it writes."""

    def register(draw: Callable[[], None]) -> Callable[[], None]:
        FIGURES_BY_FUNCTION[draw.__name__] = Figure(draw, folder, names)
        for name in names:
            if name in _FOLDER_OF:
                raise ValueError(f"Two figures are called {name}")
            _FOLDER_OF[name] = folder
        return draw

    return register


def poster_functions() -> list[str]:
    """The drawing functions that make a poster panel."""
    return [f for f, fig in FIGURES_BY_FUNCTION.items() if fig.folder == "poster"]


def save(fig: plt.Figure, name: str, model: str | None = None, dpi: int = 200, **savefig_kwargs) -> None:
    """Save a registered figure (and close it). `model` fills a "{model}" name."""
    if name not in _FOLDER_OF:
        raise ValueError(f"{name} is not registered with @figure")
    file_name = name.format(model=model)
    folder = FIGURES / _FOLDER_OF[name]
    folder.mkdir(parents=True, exist_ok=True)
    if _FOLDER_OF[name] == "poster":
        style.finish_poster_figure(fig)
        # sharp enough to place at print size
        fig.savefig(folder / f"{file_name}.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    else:
        fig.savefig(folder / f"{file_name}.png", dpi=dpi, **savefig_kwargs)
    plt.close(fig)
