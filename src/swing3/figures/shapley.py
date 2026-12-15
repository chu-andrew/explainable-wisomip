"""Shapley attribution of R² to predictor groups and to single isotope predictors.

Reads the group_shapley, group_shapley_without_ddp and isotope_shapley results.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from swing3.config import GROUP_LABELS, ISOTOPES, MODELS, PREDICTOR_GROUPS
from swing3.figures import style
from swing3.figures.data import result
from swing3.figures.registry import figure, save

GROUPS = list(PREDICTOR_GROUPS)
# Height factor of the poster panel, so the image keeps the proportions of its slot on the poster
POSTER_HEIGHT = 0.948


def _coalitions(model: str) -> tuple[dict[frozenset, float], list[str]]:
    """R² of every combination of predictor groups, and the groups the model has."""
    coalition_r2 = result(model, "group_shapley")["coalition_r2"]
    groups = [g for g in GROUPS if any(g in coalition for coalition in coalition_r2)]
    return coalition_r2, groups


def _isotope_r2(model: str) -> tuple[float, float, float]:
    """R² of isotopes alone, of every other group, and of every group."""
    coalition_r2, groups = _coalitions(model)
    return (
        coalition_r2[frozenset({"isotopes"})],
        coalition_r2[frozenset(set(groups) - {"isotopes"})],
        coalition_r2[frozenset(groups)],
    )


# Poster ---------------------------------------------------------------------------


@figure("poster", "group_shapley_contributions")
def group_shapley_contributions():
    """One stacked bar per model: each group's Shapley share of R²."""
    shapley = {m: result(m, "group_shapley")["shapley"] for m in MODELS}
    totals = {m: sum(shapley[m].values()) for m in MODELS}
    order = sorted(MODELS, key=lambda m: totals[m])  # highest total at the top
    # isotopes first, so their segments share a common baseline
    groups = ["isotopes", "thermodynamics", "dynamics", "clouds"]
    style.apply()
    fig, ax = plt.subplots(figsize=(12.0, 6.2 * POSTER_HEIGHT))
    label_threshold = 0.1  # only segments wide enough for the poster text get a label
    for i, m in enumerate(order):
        has_clouds = "clouds" in _coalitions(m)[1]
        left = 0.0
        for g in groups:
            value = shapley[m].get(g)
            if value is None:
                continue
            ax.barh(
                i,
                value,
                left=left,
                height=0.62,
                color=style.GROUP_COLORS[g],
                edgecolor=style.SURFACE,
                linewidth=2,
            )
            if value >= label_threshold:
                ax.text(
                    left + value / 2,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=13.5,
                    color="white" if g == "isotopes" else style.INK,
                    fontweight="bold",
                )
            left += value
        note = "" if has_clouds else "  (no cloud predictor)"
        ax.text(
            left + 0.012,
            i,
            f"R² = {totals[m]:.2f}{note}",
            ha="left",
            va="center",
            fontsize=14,
            color=style.INK_2,
        )
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Shapley contribution to R²")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=[
            Patch(facecolor=style.GROUP_COLORS[g], edgecolor=style.SURFACE, label=GROUP_LABELS[g])
            for g in groups
        ],
        loc="lower center",
        bbox_to_anchor=(0.45, 1.0),
        ncol=4,
        handlelength=1.2,
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.25)
    save(fig, "group_shapley_contributions")


@figure("poster", "isotopes_alone_vs_rest")
def isotopes_alone_vs_rest():
    """Per model: R² of every non-isotope predictor, what isotopes add, and R² of isotopes alone."""
    alone = {m: _isotope_r2(m)[0] for m in MODELS}
    rest = {m: _isotope_r2(m)[1] for m in MODELS}
    full = {m: _isotope_r2(m)[2] for m in MODELS}
    order = sorted(MODELS, key=lambda m: alone[m])
    style.apply()
    fig, ax = plt.subplots(figsize=(12.0, 6.2))
    colour = style.GROUP_COLORS["isotopes"]
    for i, m in enumerate(order):
        ax.barh(i, rest[m], height=0.6, color="#c9c8c3")
        ax.barh(i, full[m] - rest[m], left=rest[m], height=0.6, color=colour)
        ax.scatter(alone[m], i, s=190, facecolor=style.SURFACE, edgecolor=colour, linewidth=3.2, zorder=4)
        ax.text(full[m] + 0.012, i, f"{full[m]:.2f}", va="center", ha="left", fontsize=14, color=style.INK)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(0, 0.9)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("R²")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=[
            Patch(facecolor="#c9c8c3", label="All other predictors"),
            Patch(facecolor=colour, label="Added by isotopes"),
            ax.scatter(
                [], [], s=150, facecolor=style.SURFACE, edgecolor=colour, linewidth=3, label="Isotopes alone"
            ),
        ],
        fontsize=14,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.0),
    )
    fig.subplots_adjust(left=0.1, right=0.97, top=0.74, bottom=0.14)
    save(fig, "isotopes_alone_vs_rest")


# Exploratory ---------------------------------------------------------------------------

ISOTOPE_COLORS = {
    "dD_gradient": "#7b2d8b",
    "dDp": "#c06dc8",
    "dexcessp": "#e0b0e8",
    "dDs": "#2d7b8b",
    "dexcesss": "#b0e4e8",
}


def _stacked_bars(ax, shapley: dict[str, dict[str, float]], players: list[str], colors, labels) -> None:
    x = np.arange(len(MODELS))
    bottom = np.zeros(len(MODELS))
    for player in players:
        values = np.array([shapley[m][player] for m in MODELS])
        ax.bar(
            x,
            values,
            bottom=bottom,
            label=labels[player],
            color=colors[player],
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")


@figure("exploratory/group_shapley", "group_shapley_attribution", "group_fraction_heatmap")
def group_shapley_exploratory():
    """Group Shapley values as stacked bars and as a fraction of the full R²."""
    results = {m: result(m, "group_shapley") for m in MODELS}
    shapley = {m: results[m]["shapley"] for m in MODELS}

    fig, ax = plt.subplots(figsize=(10, 6))
    _stacked_bars(ax, shapley, GROUPS, style.GROUP_COLORS, GROUP_LABELS)
    ax.set_ylabel("Group Shapley value ($R^2$ attribution)", fontsize=12)
    ax.set_title("Group-level PE attribution via Shapley values", fontsize=14)
    save(fig, "group_shapley_attribution", dpi=150, bbox_inches="tight")

    fraction = np.array(
        [
            [shapley[m][g] / results[m]["full_r2"] if results[m]["full_r2"] > 0 else 0 for g in GROUPS]
            for m in MODELS
        ]
    )
    dominant = fraction.argmax(axis=1)
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(fraction, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(GROUPS)))
    ax.set_xticklabels([GROUP_LABELS[g] for g in GROUPS], fontsize=11)
    ax.set_yticks(np.arange(len(MODELS)))
    ax.set_yticklabels(MODELS, fontsize=11)
    for i in range(len(MODELS)):
        for j in range(len(GROUPS)):
            value = fraction[i, j]
            ax.text(
                j, i, f"{value:.2f}", ha="center", va="center", fontsize=10,
                fontweight="bold" if j == dominant[i] else "normal", color="white" if value > 0.5 else "black",
            )  # fmt: skip
    fig.colorbar(image, ax=ax, label="Fraction of full-model R^2", shrink=0.8)
    ax.set_title("Group Shapley fraction of full-model R^2 per model\n(bold = dominant group)", fontsize=13)
    save(fig, "group_fraction_heatmap", dpi=150, bbox_inches="tight")


@figure("exploratory/isotope_shapley", "isotope_shapley_attribution")
def isotope_shapley_attribution():
    """Shapley values of the five isotope predictors within an isotope-only model."""
    shapley = {m: result(m, "isotope_shapley")["shapley"] for m in MODELS}
    fig, ax = plt.subplots(figsize=(10, 6))
    _stacked_bars(ax, shapley, ISOTOPES, ISOTOPE_COLORS, {c: c for c in ISOTOPES})
    ax.set_ylabel("Shapley value ($R^2$ attribution)", fontsize=12)
    ax.set_title("Isotope sub-group Shapley attribution", fontsize=14)
    save(fig, "isotope_shapley_attribution", dpi=150, bbox_inches="tight")
