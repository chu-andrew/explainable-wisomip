"""SHAP values: how much, and which way, each predictor pushes the predicted PE.

Reads the staged result (SHAP values, predictors, PE and out-of-sample prediction of every
stage), the isotope_only result, and the samples of each model (features.load_samples) to put
the residuals on the map. SHAP values are out of sample: each row is averaged over the
estimators for which it was a test row.
"""

import io
from functools import cache

import cartopy.crs as ccrs
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from swing3.config import GROUP_LABELS, GROUP_OF, MODELS, PREDICTOR_GROUPS, STAGES
from swing3.features import load_samples, model_grid
from swing3.figures import style
from swing3.figures.data import final, result
from swing3.figures.maps import setup_map
from swing3.figures.registry import figure, save
from swing3.results import result_settings

STAGE_NAMES = [name for name, _ in STAGES]
STAGE_COLORS = dict(zip(STAGE_NAMES, ["#d73027", "#4575b4", "#1a9850", "#762a83"]))

# Predictor names on two lines, for heatmap columns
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


# Exploratory: beeswarms ----------------------------------------------------------------


@figure("exploratory/shap", "{model}_beeswarms")
def shap_beeswarms():
    """Per model: a SHAP beeswarm of every stage, side by side."""
    for m in MODELS:
        stages = result(m, "staged")
        images = []
        for i, (stage, staged) in enumerate(stages.items()):
            with plt.rc_context({"font.size": 18, "xtick.labelsize": 14, "ytick.labelsize": 14}):
                np.random.seed(0)  # the beeswarm jitters points with numpy's global generator
                shap.plots.beeswarm(
                    staged["shap_values"],
                    show=False,
                    max_display=15,
                    color_bar=i == len(stages) - 1,
                    plot_size=(7, 10),
                )
                stage_fig = plt.gcf()
                stage_fig.suptitle(f"{stage}\n$R^2={staged['r2_test_mean']:.3f}$", fontsize=20, y=1.0)
            buffer = io.BytesIO()
            stage_fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
            plt.close(stage_fig)
            buffer.seek(0)
            images.append(plt.imread(buffer))
        fig, axes = plt.subplots(1, len(stages), figsize=(7 * len(stages), 10))
        for ax, image in zip(axes, images):
            ax.imshow(image)
            ax.axis("off")
        fig.suptitle(m, fontsize=24)
        plt.subplots_adjust(top=0.95, wspace=0)
        save(fig, "{model}_beeswarms", model=m, dpi=150, bbox_inches="tight")


@figure("exploratory/shap", "{model}_isotope_beeswarm")
def isotope_only_beeswarms():
    """Per model: SHAP beeswarm of the model with the isotope predictors only."""
    for m in MODELS:
        isotope_only = result(m, "isotope_only")
        with plt.rc_context({"font.size": 14}):
            np.random.seed(0)  # the beeswarm jitters points with numpy's global generator
            shap.plots.beeswarm(isotope_only["shap_values"], show=False)
            fig = plt.gcf()
            fig.suptitle(f"{m} (Isotope-only)  ($R^2={isotope_only['r2_test_mean']:.3f}$)", fontsize=14)
        save(fig, "{model}_isotope_beeswarm", model=m, dpi=150, bbox_inches="tight")


# Exploratory: skill by stage -----------------------------------------------------------


@figure("exploratory/shap", "r2_by_stage")
def r2_by_stage():
    """Test R² at each stage, one line per model: the gain from each predictor group."""
    colours = plt.cm.tab10(np.linspace(0, 0.9, len(MODELS)))
    fig, ax = plt.subplots(figsize=(9, 5))
    for m, colour in zip(MODELS, colours):
        stages = result(m, "staged")
        positions = [i for i, stage in enumerate(STAGE_NAMES) if stage in stages]
        means = np.array([stages[STAGE_NAMES[i]]["r2_test_mean"] for i in positions])
        spread = np.array([stages[STAGE_NAMES[i]]["r2_test_std"] for i in positions])
        ax.plot(positions, means, color=colour, marker="o", linewidth=1.8, label=m)
        ax.fill_between(positions, means - spread, means + spread, color=colour, alpha=0.15)
    ax.set_xticks(np.arange(len(STAGE_NAMES)))
    ax.set_xticklabels(STAGE_NAMES, fontsize=10)
    ax.set_ylabel("Mean test $R^2$", fontsize=12)
    ax.set_title("Test $R^2$ by stage (marginal gain per predictor group)", fontsize=13)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save(fig, "r2_by_stage", dpi=150, bbox_inches="tight")


@figure("exploratory/shap", "stage_r2_bars")
def stage_r2_bars():
    """Bars of test R² at each stage, one panel per model."""
    staged = {m: result(m, "staged") for m in MODELS}
    y_max = max(staged[m][s]["r2_test_mean"] for m in MODELS for s in STAGE_NAMES if s in staged[m]) * 1.08
    fig, axes = plt.subplots(1, len(MODELS), figsize=(2.2 * len(MODELS), 3.5), sharey=True)
    for ax, m in zip(axes, MODELS):
        stages = [s for s in STAGE_NAMES if s in staged[m]]
        ax.bar(
            range(len(stages)), [staged[m][s]["r2_test_mean"] for s in stages], color=[STAGE_COLORS[s] for s in stages],
            width=0.7, edgecolor="white", linewidth=0.5,
        )  # fmt: skip
        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels(stages, rotation=40, ha="right", fontsize=7)
        ax.set_title(m, fontsize=10)
        ax.set_ylim(0, y_max)
        ax.grid(True, alpha=0.3, axis="y")
        if ax is axes[0]:
            ax.set_ylabel("Test $R^2$", fontsize=10)
    fig.suptitle(f"Stage-by-stage $R^2$ ({' / '.join(STAGE_NAMES)})", fontsize=11)
    fig.tight_layout()
    save(fig, "stage_r2_bars", dpi=150, bbox_inches="tight")


@figure("exploratory/shap", "pe_scatter_by_stage")
def pe_scatter_by_stage():
    """Simulated PE against its out-of-sample reconstruction, rows = stages, columns = models, with a row of
    R² bars per model below."""
    staged = {m: result(m, "staged") for m in MODELS}
    n_rows = len(STAGE_NAMES)
    values = np.concatenate(
        [
            array
            for m in MODELS
            for s in staged[m]
            for array in (staged[m][s]["y_full"], staged[m][s]["prediction"])
        ]
    )
    low, high = float(np.percentile(values, 1)), float(np.percentile(values, 99))
    r2_max = max(staged[m][s]["r2_test_mean"] for m in MODELS for s in STAGE_NAMES if s in staged[m]) * 1.12

    fig = plt.figure(figsize=(3 * len(MODELS), 3 * n_rows + 2.2))
    grid = gridspec.GridSpec(
        n_rows + 1, len(MODELS), height_ratios=[3] * n_rows + [2], hspace=0.08, wspace=0.05
    )
    scatter_axes = np.array(
        [[fig.add_subplot(grid[r, c]) for c in range(len(MODELS))] for r in range(n_rows)]
    )
    bar_axes = [fig.add_subplot(grid[n_rows, c]) for c in range(len(MODELS))]
    first = scatter_axes[0, 0]
    for ax in scatter_axes.ravel():
        if ax is not first:
            ax.sharex(first)
            ax.sharey(first)

    for row, stage in enumerate(STAGE_NAMES):
        for column, m in enumerate(MODELS):
            ax = scatter_axes[row, column]
            if stage not in staged[m]:
                ax.set_visible(False)
                continue
            stage_result = staged[m][stage]
            ax.scatter(
                stage_result["y_full"], stage_result["prediction"], s=1, alpha=0.4, color="steelblue", linewidths=0,
                rasterized=True,
            )  # fmt: skip
            ax.plot([low, high], [low, high], color="k", linewidth=0.8, linestyle="--")
            ax.set_xlim(low, high)
            ax.set_ylim(low, high)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            ax.text(
                0.97, 0.04, f"$R^2={stage_result['r2_test_mean']:.2f}$", transform=ax.transAxes, fontsize=7,
                ha="right", va="bottom",
            )  # fmt: skip
            if row == 0:
                ax.set_title(m, fontsize=11, pad=4)
            if column == 0:
                ax.set_ylabel(stage, fontsize=10)
            # no tick labels on inner panels
            if row < n_rows - 1:
                plt.setp(ax.get_xticklabels(), visible=False)
            if column > 0:
                plt.setp(ax.get_yticklabels(), visible=False)

    for column, m in enumerate(MODELS):
        ax = bar_axes[column]
        stages = [s for s in STAGE_NAMES if s in staged[m]]
        ax.bar(
            range(len(stages)), [staged[m][s]["r2_test_mean"] for s in stages], color=[STAGE_COLORS[s] for s in stages],
            width=0.7, edgecolor="white", linewidth=0.5,
        )  # fmt: skip
        ax.set_ylim(0, r2_max)
        ax.set_xticks([])
        ax.grid(True, alpha=0.3, axis="y")
        ax.tick_params(labelsize=7)
        if column > 0:
            plt.setp(ax.get_yticklabels(), visible=False)
        else:
            ax.set_ylabel("$R^2$", fontsize=9)

    fig.supxlabel("Simulated PE (%)", fontsize=13, y=0.01)
    fig.supylabel("Reconstructed PE, held-out (%)", fontsize=13, x=0.01)
    fig.suptitle("Precipitation efficiency: simulated vs. reconstructed", fontsize=16, y=1.005)
    fig.text(
        0.5, -0.02,
        "Points are ensemble-mean out-of-sample predictions; $R^2$ labels are the mean "
        "single-model cross-validated $R^2$.",
        ha="center", fontsize=9,
    )  # fmt: skip
    save(fig, "pe_scatter_by_stage", dpi=150, bbox_inches="tight")


@figure("exploratory/shap", "spatial_residuals")
def spatial_residuals():
    """Map of the time-mean out-of-sample residual (actual minus predicted PE) of the full model."""
    maps = {}
    for m in MODELS:
        samples = load_samples(m, result_settings(m, "staged"))
        lat, lon = model_grid(m)
        staged = final(m)
        on_grid = np.full((samples.groups.max() + 1, len(lat), len(lon)), np.nan)
        cell = (
            np.searchsorted(lat, samples.where["lat"].values),
            np.searchsorted(lon, samples.where["lon"].values),
        )
        on_grid[samples.groups, *cell] = staged["y_full"] - staged["prediction"]
        maps[m] = (lat, lon, np.nanmean(on_grid, axis=0))
    limit = float(np.nanpercentile(np.abs(np.concatenate([v for _, _, v in maps.values()])), 98))

    n_cols = 4
    n_rows = (len(MODELS) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.5 * n_cols, 2.8 * n_rows), subplot_kw={"projection": ccrs.PlateCarree()},
        squeeze=False,
    )  # fmt: skip
    for index, m in enumerate(MODELS):
        row, column = divmod(index, n_cols)
        ax = axes[row, column]
        lat, lon, residual = maps[m]
        setup_map(ax, left_labels=column == 0, bottom_labels=row == n_rows - 1)
        mesh = ax.pcolormesh(
            lon, lat, residual, transform=ccrs.PlateCarree(), cmap="RdBu_r", vmin=-limit, vmax=limit
        )
        ax.set_title(m, fontsize=11)
    for index in range(len(MODELS), n_rows * n_cols):
        axes[divmod(index, n_cols)].set_visible(False)
    fig.subplots_adjust(right=0.88, hspace=0.15, wspace=0.1)
    colorbar_axes = fig.add_axes([0.90, 0.15, 0.02, 0.70])
    fig.colorbar(mesh, cax=colorbar_axes).set_label("Actual - Predicted PE (%)", fontsize=11)
    fig.suptitle("Full-model time-mean out-of-sample residuals (JFMA, CAESAR domain)", fontsize=13)
    save(fig, "spatial_residuals", dpi=150, bbox_inches="tight")


# Exploratory: predictors of the full model ---------------------------------------------


@figure("exploratory/shap", "intermodel_heatmap")
def intermodel_heatmap():
    """Each predictor's mean |SHAP| as a fraction of the model's total, models against predictors."""
    columns = list(dict.fromkeys(c for m in MODELS for c in final(m)["feature_names"]))
    fractions = np.zeros((len(MODELS), len(columns)))
    for i, m in enumerate(MODELS):
        staged = final(m)
        importance = np.abs(staged["shap_values"].values).mean(axis=0)
        total = importance.sum()
        for value, column in zip(importance / total if total > 0 else importance, staged["feature_names"]):
            fractions[i, columns.index(column)] = value
    fig, ax = plt.subplots(figsize=(12, 5))
    image = ax.imshow(fractions, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels(columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(MODELS)))
    ax.set_yticklabels(MODELS, fontsize=11)
    for i in range(len(MODELS)):
        for j in range(len(columns)):
            value = fractions[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 0.15 else "black",
            )
    fig.colorbar(image, ax=ax, label="Normalized mean |SHAP|", shrink=0.8)
    ax.set_title("Relative feature importance across models (full model)", fontsize=14)
    save(fig, "intermodel_heatmap", dpi=150, bbox_inches="tight")


@figure("exploratory/shap", *[f"mcao_dependence_stage_{i}" for i in range(1, len(STAGES) + 1)])
def mcao_dependence():
    """Per stage: SHAP value of MCAO against MCAO, one panel per model, coloured by low cloud where present."""
    n_cols = 4
    norm = mcolors.Normalize(vmin=0, vmax=100)
    colormap = shap.plots.colors.red_blue
    for stage_number, stage in enumerate(STAGE_NAMES, start=1):
        panels = []  # (model, MCAO, SHAP of MCAO, low cloud or None); None values where the model lacks the stage
        for m in MODELS:
            stages = result(m, "staged")
            if stage not in stages:
                panels.append((m, None, None, None))
                continue
            stage_result = stages[stage]
            predictors = stage_result["X_full"]
            names = stage_result["feature_names"]
            cloud = None
            if "low_cloud" in names and np.any(np.isfinite(predictors["low_cloud"].values)):
                cloud = predictors["low_cloud"].values
            panels.append(
                (
                    m,
                    predictors["mcao"].values,
                    stage_result["shap_values"].values[:, names.index("mcao")],
                    cloud,
                )
            )
        x_low, x_high = np.percentile(np.concatenate([p[1] for p in panels if p[1] is not None]), [0, 100])
        y_low, y_high = np.percentile(np.concatenate([p[2] for p in panels if p[2] is not None]), [0, 100])

        n_rows = (len(panels) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(4.5 * n_cols, 4 * n_rows), squeeze=False, sharex=True, sharey=True
        )
        axes = axes.flatten()
        coloured = None
        for index, (m, mcao, mcao_shap, cloud) in enumerate(panels):
            ax = axes[index]
            ax.set_xlim(x_low, x_high)
            ax.set_ylim(y_low, y_high)
            if index >= (n_rows - 1) * n_cols:
                ax.set_xlabel("MCAO (K)", fontsize=12)
            if index % n_cols == 0:
                ax.set_ylabel("SHAP value for MCAO", fontsize=12)
            if mcao is None:
                ax.set_title(m, fontsize=16)
                ax.text(
                    0.5, 0.5, "not available", transform=ax.transAxes, ha="center", va="center", color="gray",
                    fontsize=11,
                )  # fmt: skip
                ax.grid(True, alpha=0.3)
                continue
            if cloud is not None:
                points = ax.scatter(
                    mcao,
                    mcao_shap,
                    c=cloud,
                    cmap=colormap,
                    norm=norm,
                    s=4,
                    alpha=0.6,
                    linewidths=0,
                    rasterized=True,
                )
                coloured = coloured or points
            else:
                ax.scatter(mcao, mcao_shap, color="gray", s=4, alpha=0.4, linewidths=0, rasterized=True)
            ax.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
            ax.grid(True, alpha=0.3)
            ax.set_title(m, fontsize=16)
            ax.set_title(f"(n={len(mcao):,})", fontsize=10, loc="right", color="gray")
        for ax in axes[len(panels) :]:
            ax.set_visible(False)
        if coloured is not None:
            colorbar = fig.colorbar(
                coloured, cax=fig.add_axes([0.92, 0.15, 0.02, 0.70]), orientation="vertical"
            )
            colorbar.set_label("Low cloud fraction (%)", fontsize=12)
            colorbar.ax.tick_params(labelsize=10)
        fig.suptitle(
            f"SHAP dependence in stage {stage_number}: MCAO (colored by low cloud fraction)",
            fontsize=16,
            y=0.98,
        )
        plt.subplots_adjust(bottom=0.15, hspace=0.3, wspace=0.2)
        save(fig, f"mcao_dependence_stage_{stage_number}", dpi=150, bbox_inches="tight")


@cache
def _feature_statistics() -> pd.DataFrame:
    """Per model and predictor of the full model: mean |SHAP| and direction (sign of the rank correlation
    between the predictor and its SHAP values; 0 if there are 10 or fewer finite samples)."""
    rows = []
    for m in MODELS:
        staged = final(m)
        values = staged["shap_values"].values
        importance = np.abs(values).mean(axis=0)
        for i, column in enumerate(staged["feature_names"]):
            x, s = staged["X_full"][column].values, values[:, i]
            finite = np.isfinite(x) & np.isfinite(s)
            direction = 0
            if finite.sum() > 10:
                correlation = spearmanr(x[finite], s[finite]).statistic
                direction = int(np.sign(correlation)) if correlation != 0 else 0
            rows.append(
                {
                    "model": m,
                    "feature": column,
                    "group": GROUP_OF[column],
                    "mean_abs_shap": float(importance[i]),
                    "direction": direction,
                }
            )
    return pd.DataFrame(rows)


@figure("exploratory/shap", "within_group_importance")
def within_group_importance():
    """Mean |SHAP| of each predictor, one panel per predictor group, one bar per model."""
    statistics = _feature_statistics()
    groups = list(PREDICTOR_GROUPS)
    colours = plt.cm.tab10(np.linspace(0, 0.9, len(MODELS)))
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 5))
    for ax, group in zip(axes, groups):
        in_group = statistics[statistics["group"] == group]
        columns = PREDICTOR_GROUPS[group]
        width = 0.8 / len(MODELS)
        x = np.arange(len(columns))
        for k, (m, colour) in enumerate(zip(MODELS, colours)):
            model_rows = in_group[in_group["model"] == m].set_index("feature")
            heights = [model_rows.loc[c, "mean_abs_shap"] if c in model_rows.index else 0.0 for c in columns]
            ax.bar(
                x + (k - len(MODELS) / 2 + 0.5) * width, heights, width=width * 0.9, color=colour,
                label=m if group == groups[0] else None,
            )  # fmt: skip
        ax.set_xticks(x)
        ax.set_xticklabels(columns, rotation=30, ha="right", fontsize=9)
        ax.set_title(GROUP_LABELS[group], fontsize=12, color=style.GROUP_COLORS[group])
        ax.set_ylabel("Mean |SHAP|" if group == groups[0] else "")
        ax.grid(True, alpha=0.3, axis="y")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", fontsize=9, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Within-group feature importance (full-model SHAP)", fontsize=14)
    fig.tight_layout()
    save(fig, "within_group_importance", dpi=150, bbox_inches="tight")


@figure("exploratory/shap", "direction_heatmap")
def direction_heatmap():
    """Direction of each predictor's SHAP effect per model (green +, red -); bold where models disagree."""
    statistics = _feature_statistics()
    groups = list(PREDICTOR_GROUPS)
    columns = [c for g in groups for c in PREDICTOR_GROUPS[g]]
    directions = np.zeros((len(columns), len(MODELS)))
    for j, m in enumerate(MODELS):
        model_rows = statistics[statistics["model"] == m].set_index("feature")
        for i, column in enumerate(columns):
            if column in model_rows.index:
                directions[i, j] = model_rows.loc[column, "direction"]
    fig, ax = plt.subplots(figsize=(9, 7))
    colormap = mcolors.LinearSegmentedColormap.from_list("dir", ["tab:red", "lightgray", "tab:green"])
    ax.imshow(directions, cmap=colormap, aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_yticks(np.arange(len(columns)))
    ax.set_yticklabels(columns, fontsize=9)
    for i in range(len(columns)):
        row = directions[i, :]
        consistent = len(set(row[row != 0])) <= 1
        for j in range(len(MODELS)):
            value = directions[i, j]
            symbol = "+" if value > 0 else ("-" if value < 0 else "?")
            ax.text(
                j, i, symbol, ha="center", va="center", fontsize=11, fontweight="normal" if consistent else "bold",
                color="black",
            )  # fmt: skip
    boundary = 0
    for group in groups[:-1]:
        boundary += len(PREDICTOR_GROUPS[group])
        ax.axhline(boundary - 0.5, color="black", linewidth=1.5)
    boundary = 0
    for group in groups:
        n = len(PREDICTOR_GROUPS[group])
        middle = boundary + n / 2 - 0.5
        ax.annotate(
            GROUP_LABELS[group], xy=(1.01, 1 - middle / (len(columns) - 1)), xycoords=("axes fraction", "axes fraction"),
            fontsize=9, color=style.GROUP_COLORS[group], va="center", annotation_clip=False,
        )  # fmt: skip
        boundary += n
    ax.set_title(
        "SHAP direction per feature x model (full model)\nbold = inconsistent across models", fontsize=12
    )
    fig.tight_layout()
    save(fig, "direction_heatmap", dpi=150, bbox_inches="tight")
