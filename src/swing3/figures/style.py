"""Shared figure style for the poster panels and the exploratory figures.

Models and predictor groups use a fixed list of seven colours (SERIES), chosen so that
neighbouring colours stay distinguishable for colour-blind readers. Text is drawn in the black
and greys below, not in the series colours.
"""

import textwrap

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text

from swing3.config import GROUP_LABELS, MODELS, PERIOD_TEXT, REGION_TEXT  # noqa: F401 (re-exported for figures)

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
MODEL_COLORS = dict(zip(MODELS, SERIES))
# Predictor groups use the first four colours, in this order, also in stacked bars.
GROUP_COLORS = {
    "thermodynamics": SERIES[0],
    "dynamics": SERIES[1],
    "clouds": SERIES[2],
    "isotopes": SERIES[3],
}

SURFACE = "#fcfcfb"  # figure background (use_poster and use_default change it)
# Text and axis colours: near-black, dark grey, light grey
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_3 = "#8a8985"
GRID = "#e4e3df"

PERIOD = PERIOD_TEXT
REGION = REGION_TEXT


def apply() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 16,
            "axes.titlesize": 16,
            "axes.labelsize": 16,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": INK_3,
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": SURFACE,
            "figure.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "grid.color": GRID,
            "grid.linewidth": 1.0,
            "lines.linewidth": 2.5,
            "lines.markersize": 9,
            "legend.frameon": False,
            "legend.fontsize": 14,
            "text.color": INK,
            "svg.fonttype": "none",
            # Maths text (italic variables such as R²) in the same typeface as the labels.
            "mathtext.fontset": "custom",
            "mathtext.rm": "Helvetica Neue",
            "mathtext.it": "Arial:italic",  # matplotlib cannot read the italic face inside HelveticaNeue.ttc
        }
    )


def footer(fig, text=None, n=None):
    """Small context line at the bottom: region, grid, period and sample size (n)."""
    line = (text or f"{REGION}; {PERIOD}.") + (f" {n}" if n else "")
    fig.text(0.015, 0.012, textwrap.fill(line, 165), fontsize=10.5, color=INK_3, ha="left", va="bottom")


def header(fig, title, method, footer_text=None, n=None):
    """Title, method line and footer on a figure whose axes are laid out by the caller (leave the top 20% free)."""
    fig.text(
        0.012,
        0.975,
        title,
        fontsize=22 if len(title) <= 62 else 19.5,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
    )
    fig.text(
        0.012,
        0.905,
        textwrap.fill(method, int(fig.get_figwidth() * 9.6)),
        fontsize=13.5,
        color=INK_2,
        ha="left",
        va="top",
    )
    footer(fig, footer_text, n)


# Poster panels ------------------------------------------------------------------------
# No titles (the poster carries the headings and captions); larger text, a purple isotope
# colour and a white background.
POSTER_SHRINK = 0.66
POSTER_SHRINK_H = 0.8  # less vertical shrink, so rows of labels keep their spacing
# The poster shows figures at about 1.4 to 1.6 times their saved width; with this scale most
# text prints at about 26 to 28 pt.
POSTER_FONT_SCALE = 1.25


def use_poster() -> None:
    """Poster colours for the following figures."""
    global SURFACE
    SURFACE = "#ffffff"  # match the white poster page
    GROUP_COLORS["isotopes"] = SERIES[6]  # purple on the poster; dark, so labels on it are white


def use_default() -> None:
    """Default colours for the following figures."""
    global SURFACE
    SURFACE = "#fcfcfb"
    GROUP_COLORS["isotopes"] = SERIES[3]


def finish_poster_figure(fig) -> None:
    """Poster text sizes and canvas, just before saving."""
    for text in fig.findobj(Text):
        if "R²" in text.get_text():
            text.set_text(text.get_text().replace("R²", "$R$²"))  # the poster sets R² in italic
        text.set_fontsize(text.get_fontsize() * POSTER_FONT_SCALE)
    # A smaller canvas with the same font sizes makes the text larger once the figure is scaled
    # to the poster column width.
    width, height = fig.get_size_inches()
    fig.set_size_inches(width * POSTER_SHRINK, height * POSTER_SHRINK_H)


def sequential_cmap():
    """One-hue blue ramp, light to dark, for magnitudes."""
    return LinearSegmentedColormap.from_list(
        "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
    )
