"""Create a posterior-ridgeline version of the crop-water figure.

Each crop species contains three ridgelines for shallow, middle, and deep
soil-water sources. Ridges show the full posterior density reconstructed from
the saved 8000 posterior draws. A point and horizontal line beneath each ridge
show the posterior median and 95% credible interval, respectively.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import sys


# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
DATA_DIR = HERE.parent / "mixsiapy" / "data"
RESULTS = HERE / "outputs" / "crop_water_extended"
POSTERIOR = RESULTS / "posterior.nc"
GRID_FILE = HERE / "data" / "supported_prediction_grid.csv"
OUT = RESULTS / "figures" if "--refit" in sys.argv else HERE / "outputs"
BASE = OUT / "Figure4"


# -----------------------------------------------------------------------------
# Visual system
# -----------------------------------------------------------------------------
SPECIES_ORDER = ["Barley", "Bean", "Linseed", "OSR", "Pea", "Wheat"]
SPECIES_LABEL = {
    "Barley": "Barley",
    "Bean": "Faba bean",
    "Linseed": "Linseed",
    "OSR": "Oilseed rape",
    "Pea": "Pea",
    "Wheat": "Wheat",
}
SOURCE_ORDER = [
    "Shallow (0-10 cm)",
    "Middle (15-30 cm)",
    "Deep (50-75 cm)",
]
SOURCE_LABEL = {
    "Shallow (0-10 cm)": "Shallow",
    "Middle (15-30 cm)": "Middle",
    "Deep (50-75 cm)": "Deep",
}
SOURCE_COLOR = {
    "Shallow (0-10 cm)": "#D97952",
    "Middle (15-30 cm)": "#2F8585",
    "Deep (50-75 cm)": "#315C7C",
}
SOURCE_OFFSET = {
    "Shallow (0-10 cm)": -0.25,
    "Middle (15-30 cm)": 0.0,
    "Deep (50-75 cm)": 0.25,
}
BLACK = "#000000"
GRID = "#DCE3E6"
ZERO = "#66737A"

ANALYSES = [
    "mixture_composition_at_species_median_biomass",
    "mixture_q90_minus_q10_biomass",
    "mixture_minus_monoculture_at_shared_biomass",
]
TITLES = [
    "(a)  Predicted uptake in mixtures",
    "(b)  Association with biomass",
    "(c)  Mixture–monoculture contrast",
]
XLABELS = [
    "Predicted water-source proportion",
    "Change from 10th to 90th biomass percentile",
    "Difference in source proportion",
]
XLIMS = [(0.0, 1.0), (-0.8, 0.8), (-1.0, 1.0)]
XTICKS = [
    np.linspace(0.0, 1.0, 6),
    [-0.8, -0.4, 0.0, 0.4, 0.8],
    [-1.0, -0.5, 0.0, 0.5, 1.0],
]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "text.hinting": "none",
    "svg.hashsalt": "MixSIAPy-Fig4-type",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7.0,
    "axes.titlesize": 8.19,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.75,
    "axes.edgecolor": BLACK,
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


# -----------------------------------------------------------------------------
# Reconstruct the formula design matrix used by the fitted model
# -----------------------------------------------------------------------------
training = pd.read_csv(DATA_DIR / "crop_water_consumer.csv")
definition = pd.read_csv(GRID_FILE).set_index("species")
if "--refit" in sys.argv:
    import xarray as xr
    posterior = xr.open_dataset(POSTERIOR, group="posterior")
else:
    posterior = np.load(HERE / "data" / "crop.npz", allow_pickle=False)

species_levels = sorted(training["species"].astype(str).unique())
diversity_levels = sorted(training["diversity"].astype(str).unique())
biomass_center = float(training["biomass"].mean())
biomass_scale = float(training["biomass"].std(ddof=1))
regression_columns = [str(value) for value in np.asarray(posterior["regression_term"])]
source_names = [str(value) for value in np.asarray(posterior["source"])]


def design_row(species: str, biomass: float, diversity: str) -> np.ndarray:
    """Construct one row using the fitted reference levels and scaling."""
    encoded: dict[str, float] = {}
    for level in species_levels[1:]:
        encoded[f"species_{level}"] = float(species == level)
    encoded["biomass"] = (float(biomass) - biomass_center) / biomass_scale
    for level in diversity_levels[1:]:
        encoded[f"diversity_{level}"] = float(diversity == level)

    values: dict[str, float] = dict(encoded)
    for species_level in species_levels[1:]:
        species_key = f"species_{species_level}"
        values[f"{species_key}:biomass"] = encoded[species_key] * encoded["biomass"]
        for diversity_level in diversity_levels[1:]:
            diversity_key = f"diversity_{diversity_level}"
            values[f"{species_key}:{diversity_key}"] = (
                encoded[species_key] * encoded[diversity_key]
            )
    if set(values) != set(regression_columns) or len(regression_columns) != len(values):
        raise ValueError("The saved posterior terms do not match the species/biomass/diversity design.")
    return np.array([values[column] for column in regression_columns])


prediction_rows: list[dict[str, object]] = []
for species in SPECIES_ORDER:
    item = definition.loc[species]
    settings = [
        ("reference", float(item.reference_biomass), "mixture"),
        ("biomass_low", float(item.mixture_q10), "mixture"),
        ("biomass_high", float(item.mixture_q90), "mixture"),
        ("diversity_mono", float(item.shared_support_midpoint), "monoculture"),
        ("diversity_mix", float(item.shared_support_midpoint), "mixture"),
    ]
    for setting, biomass, diversity in settings:
        prediction_rows.append({
            "species": species,
            "setting": setting,
            "biomass": biomass,
            "diversity": diversity,
        })

design = np.vstack([
    design_row(str(row["species"]), float(row["biomass"]), str(row["diversity"]))
    for row in prediction_rows
])

# ILR prediction and inverse ILR transformation, matching MixSIAPy.
ilr_global = np.asarray(posterior["ilr_global"])
ilr_beta = np.asarray(posterior["ilr_beta"])
ilr = ilr_global[:, :, None, :] + np.einsum("cdri,pr->cdpi", ilr_beta, design)

k_sources = len(source_names)
basis = np.zeros((k_sources, k_sources - 1))
for column in range(k_sources - 1):
    r = column + 1
    basis[:r, column] = 1.0 / np.sqrt(r * (r + 1))
    basis[r, column] = -r / np.sqrt(r * (r + 1))

logits = np.einsum("cdpi,si->cdps", ilr, basis)
logits = logits - logits.max(axis=-1, keepdims=True)
exp_logits = np.exp(logits)
predictions = exp_logits / exp_logits.sum(axis=-1, keepdims=True)

row_lookup = {
    (str(row["species"]), str(row["setting"])): index
    for index, row in enumerate(prediction_rows)
}
source_lookup = {source: index for index, source in enumerate(source_names)}


def posterior_draws(analysis: str, species: str, source: str) -> np.ndarray:
    """Return the 8000 draws for one panel/species/source combination."""
    source_index = source_lookup[source]
    if analysis == ANALYSES[0]:
        values = predictions[:, :, row_lookup[(species, "reference")], source_index]
    elif analysis == ANALYSES[1]:
        high = predictions[:, :, row_lookup[(species, "biomass_high")], source_index]
        low = predictions[:, :, row_lookup[(species, "biomass_low")], source_index]
        values = high - low
    else:
        mixture = predictions[:, :, row_lookup[(species, "diversity_mix")], source_index]
        monoculture = predictions[:, :, row_lookup[(species, "diversity_mono")], source_index]
        values = mixture - monoculture
    return np.asarray(values, dtype=float).reshape(-1)


def density_curve(values: np.ndarray, grid: np.ndarray, bounded: bool) -> np.ndarray:
    """Evaluate a KDE; reflect proportions at 0 and 1 to reduce edge bias."""
    finite = values[np.isfinite(values)]
    if bounded:
        kde_values = np.concatenate([finite, -finite, 2.0 - finite])
    else:
        kde_values = finite
    if np.std(kde_values) < 1e-10:
        density = np.exp(-0.5 * ((grid - np.mean(finite)) / 0.005) ** 2)
    else:
        density = gaussian_kde(kde_values, bw_method="scott")(grid)
    maximum = float(np.max(density))
    return density / maximum if maximum > 0 else density


def paired_source_contrasts(draws_by_source: dict[str, np.ndarray]) -> list[dict[str, object]]:
    """Compare source proportions using paired posterior differences."""
    pairwise: list[dict[str, object]] = []
    for first_index, first in enumerate(SOURCE_ORDER):
        for second in SOURCE_ORDER[first_index + 1:]:
            difference = draws_by_source[first] - draws_by_source[second]
            lower, median, upper = np.quantile(difference, [0.025, 0.5, 0.975])
            resolved = bool((lower > 0.0) or (upper < 0.0))
            probability_greater = float(np.mean(difference > 0.0))
            probability_less = float(np.mean(difference < 0.0))
            smaller_tail_count = int(min(np.sum(difference > 0.0), np.sum(difference < 0.0)))
            empirical_tail_probability = min(1.0, 2.0 * min(probability_greater, probability_less))
            tail_resolution = 2.0 / difference.size
            # A zero empirical count does not establish zero posterior probability.
            # Use the attainable two-sided resolution for display/classification and
            # retain the raw empirical value in a separate output column.
            tail_probability = max(empirical_tail_probability, tail_resolution)
            pairwise.append({
                "source_1": first,
                "source_2": second,
                "difference_q2.5": lower,
                "difference_median": median,
                "difference_q97.5": upper,
                "credible_difference": resolved,
                "posterior_probability_source_1_greater": probability_greater,
                "two_sided_posterior_tail_probability": tail_probability,
                "two_sided_posterior_tail_probability_raw": empirical_tail_probability,
                "smaller_tail_draw_count": smaller_tail_count,
                "two_sided_empirical_resolution": tail_resolution,
            })
    return pairwise


def posterior_evidence_label(tail_probability: float) -> str:
    """Map a two-sided posterior tail probability to a compact evidence label."""
    if tail_probability <= 0.001:
        return "***"
    if tail_probability <= 0.01:
        return "**"
    if tail_probability <= 0.05:
        return "*"
    return "ns"


def draw_pairwise_bracket(
    ax: plt.Axes,
    x_position: float,
    y_start: float,
    y_end: float,
    label: str,
) -> None:
    """Draw a right-side vertical comparison bracket in axis/data coordinates."""
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    cap = 0.012
    ax.plot(
        [x_position - cap, x_position, x_position, x_position - cap],
        [y_start, y_start, y_end, y_end],
        color=BLACK,
        linewidth=0.72,
        transform=transform,
        clip_on=False,
        zorder=7,
    )
    # Rotated asterisks sit high above the font baseline. Offset their ink
    # separately to leave the same clearance as the rotated "ns" labels.
    label_gap = .043 if label.startswith("*") else .028
    ax.text(
        x_position + label_gap,
        (y_start + y_end) / 2.0,
        label,
        transform=transform,
        ha="center",
        va="center",
        fontsize=6.5,
        rotation=90,
        color=BLACK,
        clip_on=False,
    )


# -----------------------------------------------------------------------------
# Draw ridgelines and interval summaries
# -----------------------------------------------------------------------------
# Preserve the manuscript panel bounds, scaling the canvas, not the font sizes.
page_w, page_h = 513.454484, 300.738809
fig, axes = plt.subplots(1, 3, figsize=(6.97, 6.97*page_h/page_w), sharey=False)
ridge_height = 0.17
density_records: list[dict[str, object]] = []
summary_records: list[dict[str, object]] = []
pairwise_records: list[dict[str, object]] = []

for panel_index, (ax, analysis, title, xlabel, xlim, ticks) in enumerate(
    zip(axes, ANALYSES, TITLES, XLABELS, XLIMS, XTICKS)
):
    grid = np.linspace(xlim[0], xlim[1], 420)
    for species_index, species in enumerate(SPECIES_ORDER):
        draws_by_source = {
            source: posterior_draws(analysis, species, source)
            for source in SOURCE_ORDER
        }
        if panel_index == 0:
            pairwise = paired_source_contrasts(draws_by_source)
            for record in pairwise:
                pairwise_records.append({
                    "analysis": analysis,
                    "species": species,
                    **record,
                })
        for source in SOURCE_ORDER:
            values = draws_by_source[source]
            lower, median, upper = np.quantile(values, [0.025, 0.5, 0.975])
            density = density_curve(values, grid, bounded=(panel_index == 0))
            baseline = species_index + SOURCE_OFFSET[source]

            # Suppress negligible tails so each ridge has a clear visual foot.
            visible = density >= 0.008
            visible_x = grid[visible]
            visible_density = density[visible]
            ridge_y = baseline - ridge_height * visible_density

            ax.fill_between(
                visible_x,
                baseline,
                ridge_y,
                color=SOURCE_COLOR[source],
                alpha=0.78,
                linewidth=0,
                zorder=2,
            )
            ax.plot(
                visible_x,
                ridge_y,
                color=SOURCE_COLOR[source],
                linewidth=0.75,
                zorder=3,
            )

            # Keep the original interval-and-median summary beneath the ridge.
            summary_y = baseline + 0.028
            resolved = (lower > 0.0) or (upper < 0.0)
            facecolor = BLACK if panel_index == 0 or resolved else "white"
            ax.plot(
                [lower, upper],
                [summary_y, summary_y],
                color=BLACK,
                linewidth=1.05,
                solid_capstyle="round",
                zorder=4,
            )
            ax.scatter(
                [median],
                [summary_y],
                s=15,
                marker="o",
                facecolor=facecolor,
                edgecolor=BLACK,
                linewidth=0.75,
                zorder=5,
            )

            summary_records.append({
                "analysis": analysis,
                "species": species,
                "source": source,
                "q2.5": lower,
                "median": median,
                "q97.5": upper,
                "probability_positive": float(np.mean(values > 0.0)),
            })
            density_records.extend({
                "analysis": analysis,
                "species": species,
                "source": source,
                "x": x_value,
                "normalized_density": density_value,
            } for x_value, density_value in zip(grid, density))

        if panel_index == 0:
            contrast_lookup = {
                (record["source_1"], record["source_2"]): record
                for record in pairwise
            }
            bracket_specs = [
                (SOURCE_ORDER[0], SOURCE_ORDER[1], 1.018),
                (SOURCE_ORDER[1], SOURCE_ORDER[2], 1.078),
                (SOURCE_ORDER[0], SOURCE_ORDER[2], 1.138),
            ]
            for first, second, x_position in bracket_specs:
                record = contrast_lookup[(first, second)]
                draw_pairwise_bracket(
                    ax,
                    x_position,
                    species_index + SOURCE_OFFSET[first],
                    species_index + SOURCE_OFFSET[second],
                    posterior_evidence_label(
                        float(record["two_sided_posterior_tail_probability"])
                    ),
                )

    ax.set_title(title, loc="left", fontweight="bold", y=1.045, pad=0)
    ax.set_xlabel(xlabel)
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_yticks(np.arange(len(SPECIES_ORDER)))
    ax.set_yticklabels([SPECIES_LABEL[item] for item in SPECIES_ORDER],
                       rotation=90, va="center")
    ax.set_ylim(len(SPECIES_ORDER) - 0.48, -0.53)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.62)
    ax.tick_params(axis="both", width=0.75, length=3.0, colors=BLACK)
    if panel_index == 0:
        ax.set_ylabel("Crop species")
    else:
        ax.axvline(
            0.0,
            color=ZERO,
            linewidth=0.80,
            linestyle=(0, (3, 2)),
            zorder=1,
        )


# -----------------------------------------------------------------------------
# Legends and export
# -----------------------------------------------------------------------------
source_handles = [
    Patch(
        facecolor=SOURCE_COLOR[source],
        edgecolor=SOURCE_COLOR[source],
        alpha=0.78,
        label=SOURCE_LABEL[source],
    )
    for source in SOURCE_ORDER
]
status_handles = [
    Line2D(
        [0], [0], marker="o", linestyle="none", markersize=4.5,
        markerfacecolor=BLACK, markeredgecolor=BLACK,
        label="95% CrI excludes zero in (b, c)",
    ),
    Line2D(
        [0], [0], marker="o", linestyle="none", markersize=4.5,
        markerfacecolor="white", markeredgecolor=BLACK,
        label="95% CrI includes zero in (b, c)",
    ),
]
fig.legend(
    handles=source_handles + status_handles,
    loc="lower center",
    bbox_to_anchor=(.493, .018),
    ncol=5,
    handlelength=1.45,
    handletextpad=0.45,
    columnspacing=1.05,
)
for ax, x in zip(axes, [31.512484, 206.515501, 369.906357]):
    ax.set_position([x/page_w, 1-254.293609/page_h, 131.622128/page_w, 230.6016/page_h])

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(summary_records).to_csv(
    OUT / "Figure4_summary.csv", index=False
)
pd.DataFrame(density_records).to_csv(
    OUT / "Figure4_density_source_data.csv", index=False
)
pd.DataFrame(pairwise_records).to_csv(
    OUT / "Figure4_panel_a_pairwise_source_contrasts.csv", index=False
)
fig.savefig(BASE.with_suffix(".svg"), metadata={"Date": None})
fig.savefig(BASE.with_suffix(".pdf"), metadata={"CreationDate": None})
fig.savefig(BASE.with_suffix(".png"), dpi=600)
plt.close(fig)
posterior.close()
print(BASE)
