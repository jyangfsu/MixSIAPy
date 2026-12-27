"""Figure 2: calculate agreement and plot the retained pairs from compact draws."""
from __future__ import annotations

from pathlib import Path
import re

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
DRAWS = np.load(HERE / "data" / "benchmark.npz", allow_pickle=False)
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
UNITS = [
    "alligator_01", "alligator_02", "alligator_03", "alligator_04",
    "alligator_05", "alligator_06", "alligator_07", "alligator_08",
    "alligator_length_ind", "cladocera", "geese", "isopod",
    "killerwhale_uninformative", "lake", "mantis", "palmyra", "snail",
    "stormpetrel", "wolves",
]

BENCHMARK_ORDER = [
    "alligator_01", "alligator_02", "alligator_03", "alligator_04",
    "alligator_05", "alligator_06", "alligator_07", "alligator_08",
    "alligator_length_ind", "cladocera", "geese", "isopod",
    "killerwhale_informative", "killerwhale_uninformative", "lake",
    "mantis", "palmyra", "snail", "stormpetrel", "wolves",
]

DISPLAY = {
    "alligator_01": "Alligator01", "alligator_02": "Alligator02",
    "alligator_03": "Alligator03", "alligator_04": "Alligator04",
    "alligator_05": "Alligator05", "alligator_06": "Alligator06",
    "alligator_07": "Alligator07", "alligator_08": "Alligator08",
    "alligator_length_ind": "Alligator_length_ind",
    "cladocera": "Cladocera", "geese": "Geese", "isopod": "Isopod",
    "killerwhale_uninformative": "Killerwhale_uninformative", "lake": "Lake",
    "mantis": "Mantis", "palmyra": "Palmyra", "snail": "Snail",
    "stormpetrel": "Stormpetrel", "wolves": "Wolves",
    "killerwhale_informative": "Killerwhale_informative",
}
INCONCLUSIVE_UNIT = "killerwhale_informative"


# -----------------------------------------------------------------------------
# Visual system
# -----------------------------------------------------------------------------
R_COLOR = "#77658F"
PY_COLOR = "#3D8986"
INK = "#000000"
MUTED = "#000000"
GRID = "#DDE5E7"
PALE_PURPLE = "#EEEAF2"
PALE_TEAL = "#E3F0EE"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7.0,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.72,
    "axes.edgecolor": INK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
})


# -----------------------------------------------------------------------------
# Posterior loading
# -----------------------------------------------------------------------------
def records(key):
    return list(zip(DRAWS[key+"_names"], DRAWS[key+"_r"], DRAWS[key+"_p"]))


def global_draws(unit):
    return records(unit)


def factor_draws(unit, factor=1):
    assert factor == 1
    return records(unit + "_f")


def scalar_draws(unit, kind):
    assert (unit, kind) in (("mantis", "residual"), ("isopod", "random"))
    return records(unit + "_s")


def first_level(records):
    if not records:
        return []
    first = records[0][0].split("\n", 1)[0]
    return [
        (label.split("\n", 1)[-1], r, py)
        for label, r, py in records
        if label.split("\n", 1)[0] == first
    ]


# -----------------------------------------------------------------------------
# Agreement calculations
# -----------------------------------------------------------------------------
def agreement_table(units: list[str]) -> pd.DataFrame:
    rows = []
    for unit in units:
        for source, r, py in global_draws(unit):
            r_mean, py_mean = np.mean(r), np.mean(py)
            r_sd, py_sd = np.std(r, ddof=1), np.std(py, ddof=1)
            pooled = np.sqrt((r_sd ** 2 + py_sd ** 2) / 2)
            r_interval = np.quantile(r, [0.025, 0.975])
            py_interval = np.quantile(py, [0.025, 0.975])
            intersection = max(
                0,
                min(r_interval[1], py_interval[1])
                - max(r_interval[0], py_interval[0]),
            )
            denominator = min(np.diff(r_interval)[0], np.diff(py_interval)[0])
            rows.append({
                "unit": unit,
                "source": source,
                "r_mean": r_mean,
                "python_mean": py_mean,
                "absolute_difference": abs(r_mean - py_mean),
                "standardized_difference": abs(r_mean - py_mean) / pooled,
                "interval_overlap": intersection / denominator,
            })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Plotting helpers
# -----------------------------------------------------------------------------
def clean_label(label: str) -> str:
    return {
        "Marine Mammals": "Marine\nmammals",
        "Random-effect SD": "Site SD",
        "Residual: d13C": r"$\delta^{13}$C",
        "Residual: d15N": r"$\delta^{15}$N",
        "Enteromorpha": "Entero-\nmorpha",
        "U.lactuca": "U. lactuca",
    }.get(label, label)


def density(values: np.ndarray, grid: np.ndarray, pooled_sd: float) -> np.ndarray:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 3 or np.ptp(values) == 0:
        return np.zeros_like(grid)
    bandwidth = max(pooled_sd * len(values) ** (-1 / 5), np.finfo(float).eps)
    return gaussian_kde(values, bw_method=bandwidth / np.std(values, ddof=1))(grid)


def split_violin(ax, records, ylim=None, ylabel=None, rotation=24):
    for position, (label, r, py) in enumerate(records):
        low = min(np.quantile(r, 0.005), np.quantile(py, 0.005))
        high = max(np.quantile(r, 0.995), np.quantile(py, 0.995))
        pad = max((high - low) * 0.08, 1e-5)
        grid = np.linspace(low - pad, high + pad, 220)
        pooled_sd = np.sqrt((np.var(r, ddof=1) + np.var(py, ddof=1)) / 2)
        r_density = density(r, grid, pooled_sd)
        py_density = density(py, grid, pooled_sd)
        scale = max(r_density.max(), py_density.max(), 1e-12)
        r_density = r_density / scale * 0.32
        py_density = py_density / scale * 0.32
        ax.fill_betweenx(grid, position - r_density, position,
                         color=R_COLOR, alpha=0.58, lw=0)
        ax.fill_betweenx(grid, position, position + py_density,
                         color=PY_COLOR, alpha=0.58, lw=0)
        ax.plot(position - r_density, grid, color=R_COLOR, alpha=0.72, lw=0.45)
        ax.plot(position + py_density, grid, color=PY_COLOR, alpha=0.72, lw=0.45)
        for values, offset, color in (
            (r, -0.045, R_COLOR), (py, 0.045, PY_COLOR)
        ):
            q = np.quantile(values, [0.025, 0.25, 0.5, 0.75, 0.975])
            ax.plot([position + offset] * 2, [q[0], q[4]], color=color, lw=0.75)
            ax.plot([position + offset] * 2, [q[1], q[3]], color=color, lw=2.0)
            ax.scatter(position + offset, q[2], s=9, color="white",
                       edgecolor=color, linewidth=0.65, zorder=4)
    ax.set_xticks(range(len(records)), [clean_label(record[0]) for record in records])
    plt.setp(ax.get_xticklabels(), rotation=rotation, ha="right",
             rotation_mode="anchor")
    if ylim is not None:
        ax.set_ylim(*ylim)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.50, zorder=0)


def panel_title(ax, letter: str, heading: str, context: str | None = None):
    ax.set_title(f"({letter})  {heading}", loc="left", fontweight="bold", pad=7)
    if context:
        ax.text(0.985, 0.975, context, transform=ax.transAxes,
                ha="right", va="top", fontsize=6.15, color=MUTED)


def side_category(fig, axes, text: str):
    box = axes[0].get_position()
    y0 = min(ax.get_position().y0 for ax in axes)
    y1 = max(ax.get_position().y1 for ax in axes)
    x_rule = box.x0 - 0.073
    fig.add_artist(mpl.lines.Line2D(
        [x_rule, x_rule], [y0, y1], transform=fig.transFigure,
        color=INK, lw=0.75,
    ))
    fig.text(x_rule - 0.017, (y0 + y1) / 2, text, rotation=90,
             ha="center", va="center", fontsize=6.25,
             fontweight="bold", color=INK)


def metric_panel(
    ax, summary, metric, color, xlabel, threshold, xlim,
    inconclusive_unit: str | None = None,
):
    y = np.arange(len(summary))
    values = summary[metric].to_numpy(float)
    finite = np.isfinite(values)
    ax.hlines(y[finite], xlim[0], values[finite], color=GRID, lw=0.85, zorder=1)
    ax.scatter(values[finite], y[finite], s=22, color=color, edgecolor="white",
               linewidth=0.4, zorder=2)
    ax.axvline(threshold, color=color, ls=(0, (3, 2)), lw=0.85, alpha=0.85)
    ax.set(xlim=xlim, yticks=y,
           yticklabels=[DISPLAY.get(x, x) for x in summary.index], xlabel=xlabel)
    ax.grid(axis="x", color=GRID, lw=0.48, zorder=0)
    ax.tick_params(axis="y", labelsize=5.65, colors=MUTED, pad=2)
    if inconclusive_unit in summary.index:
        position = int(summary.index.get_loc(inconclusive_unit))
        marker_x = xlim[0] + 0.025 * (xlim[1] - xlim[0])
        ax.scatter(
            marker_x, position, marker="x", s=20, color=INK,
            linewidth=0.85, zorder=3,
        )
        ax.text(
            marker_x + 0.025 * (xlim[1] - xlim[0]), position,
            "inconclusive", ha="left", va="center",
            fontsize=5.4, color=INK,
        )


def length_prediction(ax):
    x = DRAWS["length"]
    for q, color, label, line_style, zorder in (
        (DRAWS["length_p"], PY_COLOR, "MixSIAPy–PyMC", "-", 2),
        (DRAWS["length_r"], R_COLOR, "MixSIAR–JAGS", "--", 3),
    ):
        ax.fill_between(x, q[0], q[2], color=color, alpha=0.10, lw=0, zorder=1)
        ax.plot(x, q[1], color=color, lw=1.15, ls=line_style,
                label=label, zorder=zorder)
    ax.set(xlabel="Length", ylabel="Freshwater proportion", ylim=(0, 1))
    ax.grid(color=GRID, lw=0.50)
    ax.legend(fontsize=5.4, loc="lower left", handlelength=1.6)


# -----------------------------------------------------------------------------
# Figure assembly and export
# -----------------------------------------------------------------------------
def main():
    comparable = UNITS
    overall = agreement_table(comparable)
    summary = overall.groupby("unit").agg(
        smd=("standardized_difference", "max"),
        overlap=("interval_overlap", "min"),
    ).sort_values("smd", ascending=True)
    inconclusive_row = pd.DataFrame(
        {"smd": [np.nan], "overlap": [np.nan]},
        index=pd.Index([INCONCLUSIVE_UNIT], name="unit"),
    )
    summary_plot = pd.concat([summary, inconclusive_row]).reindex(
        list(reversed(BENCHMARK_ORDER))
    )

    # Reduced row spacing and a moderately raised legend are retained in v8.
    # All typographic elements are rendered in pure black.
    # changes. The full page remains within a two-column journal width.
    fig = plt.figure(figsize=(7.20, 8.65))
    grid = fig.add_gridspec(
        4, 3,
        height_ratios=[1.42, 1.0, 1.0, 1.0],
        left=0.145, right=0.985, bottom=0.105, top=0.975,
        hspace=0.46, wspace=0.56,
    )
    axes = [[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(4)]

    # (a) Global source proportions.
    ax = axes[0][0]
    x_grid = np.linspace(0, 1, 400)
    ax.fill_between(x_grid, np.clip(x_grid - 0.01, 0, 1),
                    np.clip(x_grid + 0.01, 0, 1), color=PALE_TEAL, lw=0)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
    ax.scatter(overall.r_mean, overall.python_mean, s=19, color=INK, alpha=0.78,
               edgecolor="white", linewidth=0.4)
    r = float(np.corrcoef(overall.r_mean, overall.python_mean)[0, 1])
    ax.text(0.05, 0.95, rf"$r$ = {r:.4f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.65))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="MixSIAR posterior mean",
           ylabel="MixSIAPy posterior mean")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color=GRID, lw=0.50)
    panel_title(ax, "a", "Global source proportions")

    # (b, c) Model-level summaries.
    metric_panel(axes[0][1], summary_plot, "smd", R_COLOR,
                 "Maximum standardized mean difference", 0.10, (0, 0.14),
                 inconclusive_unit=INCONCLUSIVE_UNIT)
    axes[0][1].axvspan(0, 0.10, color=PALE_PURPLE, alpha=0.42, zorder=-1)
    panel_title(axes[0][1], "b", "Posterior location")

    metric_panel(axes[0][2], summary_plot, "overlap", PY_COLOR,
                 "Minimum 95% interval overlap", 0.90, (0.84, 1.005),
                 inconclusive_unit=INCONCLUSIVE_UNIT)
    axes[0][2].axvspan(0.90, 1.005, color=PALE_TEAL, alpha=0.48, zorder=-1)
    axes[0][2].tick_params(axis="y", left=False, labelleft=False)
    panel_title(axes[0][2], "c", "Posterior uncertainty")

    # (d–f) Source-data representations.
    source_panels = [
        ("Summary sources", "Alligator01", global_draws("alligator_01")),
        ("Raw sources", "Palmyra", global_draws("palmyra")),
        ("Stratified sources", "Mantis", first_level(factor_draws("mantis", 1))),
    ]
    for column, (heading, context, records) in enumerate(source_panels):
        split_violin(axes[1][column], records, (0, 1),
                     "Source proportion" if column == 0 else None,
                     rotation=22 if column < 2 else 25)
        panel_title(axes[1][column], chr(ord("d") + column), heading, context)

    # (g–i) Effect structures.
    split_violin(axes[2][0], first_level(factor_draws("stormpetrel", 1)),
                 (0, 1), "Source proportion", rotation=22)
    panel_title(axes[2][0], "g", "Fixed effect", "Storm petrel")

    length_prediction(axes[2][1])
    panel_title(axes[2][1], "h", "Continuous effect", "Alligator05")

    split_violin(axes[2][2], scalar_draws("isopod", "random"),
                 None, "Random-effect SD", rotation=15)
    panel_title(axes[2][2], "i", "Random effect", "Isopod")

    # (j–l) Error structures.
    split_violin(axes[3][0], scalar_draws("mantis", "residual"),
                 (0, 1), "Residual multiplier", rotation=22)
    panel_title(axes[3][0], "j", "Process × residual", "Mantis")

    split_violin(axes[3][1], first_level(factor_draws("geese", 1)),
                 (0, 1), "Source proportion", rotation=28)
    panel_title(axes[3][1], "k", "Residual only", "Geese")

    split_violin(axes[3][2], first_level(factor_draws("cladocera", 1)),
                 (0, 1), "Source proportion", rotation=30)
    panel_title(axes[3][2], "l", "Process only", "Cladocera")

    for row in axes:
        for panel in row:
            panel.spines[["top", "right"]].set_visible(False)

    side_category(fig, axes[0], "AGREEMENT")
    side_category(fig, axes[1], "SOURCE DATA")
    side_category(fig, axes[2], "EFFECT STRUCTURE")
    side_category(fig, axes[3], "ERROR MODEL")

    handles = [
        mpl.patches.Patch(facecolor=R_COLOR, alpha=0.65, label="MixSIAR–JAGS"),
        mpl.patches.Patch(facecolor=PY_COLOR, alpha=0.65, label="MixSIAPy–PyMC"),
    ]
    fig.legend(handles=handles, ncol=2, loc="lower center",
               bbox_to_anchor=(0.54, 0.028), columnspacing=1.8,
               handlelength=1.5)

    stem = OUT / "Figure2"
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight")
    plt.close(fig)

    overall.to_csv(OUT / "Figure2_points.csv",
                   index=False)
    summary_export = summary_plot.iloc[::-1].reset_index()
    summary_export["status"] = np.where(
        summary_export["unit"].eq(INCONCLUSIVE_UNIT),
        "inconclusive",
        "included",
    )
    summary_export.to_csv(
        OUT / "Figure2_summary.csv",
        index=False,
    )
    print(stem)


if __name__ == "__main__":
    main()
