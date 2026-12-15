"""Forward selection: how many predictors are needed, which come first, and what the isotopes leave out.

Reads the forward_selection result (predictors added one at a time, best first) and the
forward_selection_from_isotopes result (the same, starting from the isotope predictors without δD of
precipitation). "Enough" predictors means the smallest number whose R² reaches the result's
r2_threshold times the best R² (config.minimal_k).
"""

import matplotlib.pyplot as plt
import numpy as np

from swing3.config import MODELS
from swing3.figures.data import result
from swing3.figures.registry import figure, save
from swing3.results import result_settings
from swing3.tables import ADDED_GROUPS, isotope_minimal_sets

# Predictor names on two lines, for heatmap cells
SHORT_LABELS = {
    "mcao": "MCAO",
    "sh": "Surface\nhumidity",
    "qvsum": "Water\nvapour",
    "q_700": "Humidity\n700 hPa",
    "t_700": "Temp.\n700 hPa",
    "ts": "Surface\ntemp.",
    "wind_925": "Wind\n925 hPa",
    "ivt": "Moisture\ntransport",
    "omega_925": "ω\n925 hPa",
    "omega_700": "ω\n700 hPa",
    "low_cloud": "Low\ncloud",
    "dD_gradient": "δD\ngradient",
    "dDp": "δD\nprecip.",
    "dexcessp": "d-excess\nprecip.",
    "dDs": "δD\nvapour",
    "dexcesss": "d-excess\nvapour",
}
# Colours of the groups added to the isotopes, in the exploratory figure
ADDED_GROUP_COLORS = dict(zip(ADDED_GROUPS, ["#d73027", "#4575b4", "#1a9850"]))


def _threshold(analysis: str) -> float:
    """The r2_threshold every model's result was made with."""
    thresholds = {result_settings(m, analysis).r2_threshold for m in MODELS}
    if len(thresholds) != 1:
        raise ValueError(f"The {analysis} results use different r2_threshold values: {sorted(thresholds)}")
    return thresholds.pop()


# Exploratory ---------------------------------------------------------------------------


@figure("exploratory/forward_selection", "r2_vs_k", "selection_order_heatmap")
def forward_selection_exploratory():
    """R² against the number of predictors, and the step at which each predictor was chosen."""
    selections = {m: result(m, "forward_selection") for m in MODELS}
    colours = plt.cm.tab10(np.linspace(0, 0.9, len(MODELS)))

    fig, ax = plt.subplots(figsize=(10, 6))
    for m, colour in zip(MODELS, colours):
        ks = sorted(selections[m]["r2_mean_by_k"])
        means = np.array([selections[m]["r2_mean_by_k"][k] for k in ks])
        spread = np.array([selections[m]["r2_std_by_k"][k] for k in ks])
        ax.plot(ks, means, color=colour, label=m, linewidth=1.8)
        ax.fill_between(ks, means - spread, means + spread, color=colour, alpha=0.15)
    ax.set_xlabel("Number of features (k)", fontsize=12)
    ax.set_ylabel("Mean test R^2", fontsize=12)
    ax.set_title("Forward selection: R^2 vs. number of features", fontsize=13)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save(fig, "r2_vs_k", dpi=150, bbox_inches="tight")

    # Step at which each predictor was chosen; grey where a model lacks the predictor (low cloud in CAM5)
    columns = list(dict.fromkeys(c for m in MODELS for c in selections[m]["selection_order"]))
    n_steps = max(len(selections[m]["selection_order"]) for m in MODELS)
    steps = np.full((len(columns), len(MODELS)), np.nan)
    for j, m in enumerate(MODELS):
        for step, column in enumerate(selections[m]["selection_order"], start=1):
            steps[columns.index(column), j] = step
    fig, ax = plt.subplots(figsize=(9, 7))
    colormap = plt.cm.RdYlGn_r.copy()
    colormap.set_bad("lightgray")
    image = ax.imshow(steps, cmap=colormap, aspect="auto", vmin=1, vmax=n_steps)
    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_yticks(np.arange(len(columns)))
    ax.set_yticklabels(columns, fontsize=9)
    for i in range(len(columns)):
        for j in range(len(MODELS)):
            if np.isnan(steps[i, j]):
                ax.text(j, i, "--", ha="center", va="center", fontsize=9, color="gray")
            else:
                ax.text(j, i, str(int(steps[i, j])), ha="center", va="center", fontsize=9, color="black")
    fig.colorbar(image, ax=ax, label="Selection step (lower = selected earlier)", shrink=0.8)
    ax.set_title("Feature selection order per model\n(1 = first selected)", fontsize=12)
    fig.tight_layout()
    save(fig, "selection_order_heatmap", dpi=150, bbox_inches="tight")


@figure("exploratory/forward_selection", "isotope_conditional_r2")
def isotope_conditional_r2():
    """Skill recovered as predictors are added to the isotopes, and the groups of the added predictors."""
    threshold = _threshold("forward_selection_from_isotopes")
    sets = isotope_minimal_sets()
    fig, (curves, bars) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2, 1]})
    colours = plt.cm.tab10(np.linspace(0, 0.9, len(MODELS)))
    for m, colour in zip(MODELS, colours):
        selection = result(m, "forward_selection_from_isotopes")
        n_forced, r2 = len(selection["forced"]), selection["r2_mean_by_k"]
        best = max(r2.values())
        ks = [k for k in sorted(r2) if k >= n_forced]
        curves.plot(
            [k - n_forced for k in ks], [r2[k] / best for k in ks], marker="o", ms=4, color=colour, label=m
        )
    curves.axhline(threshold, color="k", ls="--", lw=1)
    curves.set_xlabel("Predictors added to the isotope predictors")
    curves.set_ylabel("R$^2$ as a fraction of the best R$^2$")
    curves.set_title("A. Skill recovered as predictors are added to isotopes")
    curves.legend(ncol=2, fontsize=9)
    curves.grid(alpha=0.3, linestyle="--")

    x = np.arange(len(MODELS))
    bottom = np.zeros(len(MODELS))
    for g, colour in ADDED_GROUP_COLORS.items():
        values = sets[f"added {g}"].to_numpy(float)
        bars.bar(x, values, bottom=bottom, color=colour, label=g, edgecolor="white")
        bottom += values
    bars.set_xticks(x, MODELS, rotation=45, ha="right")
    bars.set_ylabel("Features needed beyond the isotopes")
    bars.set_title(f"B. Minimal added set ({threshold:.0%} of full R$^2$)")
    bars.legend(title="Group")
    bars.grid(axis="y", alpha=0.3, linestyle="--")
    fig.suptitle("Given the isotope features, which other features recover skill?", fontweight="bold")
    fig.tight_layout()
    save(fig, "isotope_conditional_r2", dpi=150)
