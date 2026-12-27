"""Create the final four-panel computational-performance figure.

Panels (a) and (b) use Table A1 benchmark names, circular endpoints, and
winner-colored connectors.
Panel (c) summarizes each CPU backend with one horizontal boxplot and shows
all model-specific repeats. Panel (d) uses square glyphs for CPU/GPU scaling.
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
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Paths and data
# -----------------------------------------------------------------------------
SCRIPT = Path(__file__).resolve()
DATA = SCRIPT.parent / "data"
OUT = SCRIPT.parent / "outputs"
OUT.mkdir(exist_ok=True)
BASE = OUT / "Figure3"
NORMAL_FILE = DATA / "normal_fits.csv"
MATCHED_FILE = DATA / "matched_convergence.csv"
CPU_FILE = DATA / "cpu_backends.csv"
GPU_FILE = DATA / "gpu_scaling.csv"


# -----------------------------------------------------------------------------
# Labels and palette
# -----------------------------------------------------------------------------
BENCHMARKS = [
    "alligator_01", "alligator_02", "alligator_03", "alligator_04",
    "alligator_05", "alligator_06", "alligator_07", "alligator_08",
    "alligator_length_ind", "cladocera", "geese", "isopod",
    "killerwhale_informative", "killerwhale_uninformative", "lake",
    "mantis", "palmyra", "snail", "stormpetrel", "wolves",
]
TABLE_LABEL = {
    "alligator_01": "Alligator01", "alligator_02": "Alligator02",
    "alligator_03": "Alligator03", "alligator_04": "Alligator04",
    "alligator_05": "Alligator05", "alligator_06": "Alligator06",
    "alligator_07": "Alligator07", "alligator_08": "Alligator08",
    "alligator_length_ind": "Alligator_length_ind",
    "cladocera": "Cladocera", "geese": "Geese", "isopod": "Isopod",
    "killerwhale_informative": "Killerwhale_informative",
    "killerwhale_uninformative": "Killerwhale_uninformative",
    "lake": "Lake", "mantis": "Mantis", "palmyra": "Palmyra",
    "snail": "Snail", "stormpetrel": "Stormpetrel", "wolves": "Wolves",
}

MODELS = ["snail", "lake", "geese", "wolves", "cladocera"]
D_MODEL_ORDER = ["snail", "lake", "wolves", "geese", "cladocera"]
MODEL_LABEL = {
    "snail": "Snail", "lake": "Lake", "geese": "Geese",
    "wolves": "Wolves", "cladocera": "Cladocera",
}
BACKENDS = ["pymc", "nutpie", "numpyro", "blackjax"]
BACKEND_LABEL = {
    "pymc": "PyMC", "nutpie": "Nutpie",
    "numpyro": "NumPyro", "blackjax": "BlackJAX",
}
CHAINS = [4, 8, 16, 32, 64]

R_COLOR = "#77658F"
PY_COLOR = "#2D8582"
CPU_COLOR = "#B64D23"
GPU_COLOR = "#145F8C"
MODEL_COLOR = {
    "snail": "#4C78A8",
    "lake": "#72B7B2",
    "geese": "#E5B84A",
    "wolves": "#E17C44",
    "cladocera": "#A06AA1",
}
BLACK = "#000000"
GRID = "#DCE3E6"
ROW_SHADE = "#F6F7F7"

S = 6.97 * 72 / 517.330118
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "text.hinting": "none",
    "svg.hashsalt": "MixSIAPy-Fig3-type",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.cal": "Arial",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7.0,
    "axes.titlesize": 8.19,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "xtick.major.size": 3.5*S,
    "ytick.major.size": 3.5*S,
    "ytick.major.pad": 2.1,
    "axes.linewidth": 0.70,
    "axes.edgecolor": BLACK,
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "xtick.major.width": 0.70,
    "ytick.major.width": 0.70,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


# -----------------------------------------------------------------------------
# Preparation
# -----------------------------------------------------------------------------
normal = pd.read_csv(NORMAL_FILE)
matched = pd.read_csv(MATCHED_FILE)
cpu = pd.read_csv(CPU_FILE)
gpu = pd.read_csv(GPU_FILE)

matched_long = pd.concat([
    matched[["benchmark", "r_seconds"]].rename(
        columns={"benchmark": "unit", "r_seconds": "elapsed_seconds"}
    ).assign(engine="r"),
    matched[["benchmark", "python_seconds"]].rename(
        columns={"benchmark": "unit", "python_seconds": "elapsed_seconds"}
    ).assign(engine="python"),
], ignore_index=True)

cpu["backend"] = cpu["method"].str.replace("_cpu", "", regex=False)
cpu["diagnostics_met"] = (
    (cpu["worst_rhat"] <= 1.05)
    & (cpu["lowest_bulk_ess"] >= 100)
    & (cpu["lowest_tail_ess"] >= 100)
    & (cpu["total_divergences"] == 0)
)


def three_values(q25: float, median: float, q75: float) -> np.ndarray:
    return np.array([2 * q25 - median, median, 2 * q75 - median], dtype=float)


gpu["advantage"] = np.maximum(
    gpu["median_speedup"], 1.0 / gpu["median_speedup"]
)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def style_axis(ax: plt.Axes, grid_axis: str | None = "x") -> None:
    ax.set_axisbelow(True)
    if grid_axis is None:
        ax.grid(False)
    else:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.58)
    ax.tick_params(axis="both", color=BLACK, labelcolor=BLACK)
    ax.spines["left"].set_color(BLACK)
    ax.spines["bottom"].set_color(BLACK)


def paired_panel(
    ax: plt.Axes,
    frame: pd.DataFrame,
    status_column: str | None = None,
    retain_inconclusive: bool = False,
) -> None:
    """Draw paired runtimes with circular endpoints."""
    wide = frame.pivot(index="unit", columns="engine", values="elapsed_seconds")
    y_values = np.arange(len(BENCHMARKS), dtype=float)
    offset = 0.085

    for yi, unit in enumerate(BENCHMARKS):
        if unit not in wide.index or not {"r", "python"}.issubset(wide.columns):
            continue
        r_time = wide.loc[unit, "r"]
        py_time = wide.loc[unit, "python"]
        if pd.isna(r_time) or pd.isna(py_time):
            continue
        winner_color = R_COLOR if r_time < py_time else PY_COLOR
        ax.plot(
            [r_time, py_time],
            [yi - offset, yi + offset],
            color=winner_color,
            alpha=0.62,
            linewidth=1.0,
            zorder=1,
        )

    for engine, color, dy in (
        ("r", R_COLOR, -offset),
        ("python", PY_COLOR, offset),
    ):
        part = frame[frame["engine"] == engine].set_index("unit")
        for yi, unit in enumerate(BENCHMARKS):
            if unit not in part.index:
                continue
            row = part.loc[unit]
            value = row["elapsed_seconds"]
            if pd.isna(value):
                continue
            passed = True
            if status_column is not None:
                passed = row[status_column] == "CONVERGED"
            ax.scatter(
                float(value),
                yi + dy,
                marker="o",
                s=18,
                facecolor=color if passed else "white",
                edgecolor=color,
                linewidth=0.85,
                zorder=3,
            )

    if retain_inconclusive:
        yi = BENCHMARKS.index("killerwhale_informative")
        xmin, _ = ax.get_xlim()
        ax.text(
            xmin * 1.10,
            yi,
            "× inconclusive",
            fontsize=6.0,
            color=BLACK,
            ha="left",
            va="center",
        )

    ax.set_yticks(y_values, [TABLE_LABEL[unit] for unit in BENCHMARKS])
    ax.tick_params(axis='y', labelsize=6.4)
    ax.set_ylim(len(BENCHMARKS) - 0.35, -0.65)


def advantage_area(speedup: float | np.ndarray) -> float | np.ndarray:
    values = np.asarray(speedup, dtype=float)
    advantage = np.maximum(values, 1.0 / values)
    # Reciprocal ratios have equal areas; a small base area keeps near-ties visible.
    area = 8.0 + 45.0 * np.log2(advantage)
    return float(area) if np.ndim(speedup) == 0 else area


# -----------------------------------------------------------------------------
# Layout
# -----------------------------------------------------------------------------
fig = plt.figure(figsize=(7.25, 7.05))
grid = fig.add_gridspec(
    2,
    2,
    height_ratios=[1.38, 1.0],
    left=0.205,
    right=0.985,
    bottom=0.17,
    top=0.955,
    wspace=0.52,
    hspace=0.50,
)
ax_a = fig.add_subplot(grid[0, 0])
ax_b = fig.add_subplot(grid[0, 1])
ax_c = fig.add_subplot(grid[1, 0])
ax_d = fig.add_subplot(grid[1, 1])


# -----------------------------------------------------------------------------
# (a) Fixed-output comparison
# -----------------------------------------------------------------------------
ax_a.set_xscale("log")
paired_panel(ax_a, normal, status_column="convergence_status")
ax_a.set_xlabel("Normal-schedule wall time (s)")
ax_a.set_title(
    "(a)  Fixed-output comparison", loc="left", fontweight="bold", y=1.07, pad=0
)
ax_a.text(
    0,
    1.012,
    "20 analyses; 3000 retained draws per implementation",
    transform=ax_a.transAxes,
    fontsize=5.97,
    color=BLACK,
    va="bottom",
)
style_axis(ax_a)


# -----------------------------------------------------------------------------
# (b) Matched-convergence comparison
# -----------------------------------------------------------------------------
ax_b.set_xscale("log")
ax_b.set_xlim(40, 60000)
paired_panel(ax_b, matched_long, retain_inconclusive=True)
ax_b.set_xlabel("Wall time to acceptable posterior (s)")
ax_b.set_title(
    "(b)  Matched-convergence comparison",
    loc="left",
    fontweight="bold",
    y=1.07,
    pad=0,
)
ax_b.text(
    0,
    1.012,
    "19 acceptable pairs; one inconclusive analysis retained on axis",
    transform=ax_b.transAxes,
    fontsize=5.97,
    color=BLACK,
    va="bottom",
)
style_axis(ax_b)

top_handles = [
    Line2D(
        [0], [0], marker="o", linestyle="none",
        markerfacecolor=R_COLOR, markeredgecolor=R_COLOR,
        markersize=4.5, label="MixSIAR–JAGS",
    ),
    Line2D(
        [0], [0], marker="o", linestyle="none",
        markerfacecolor=PY_COLOR, markeredgecolor=PY_COLOR,
        markersize=4.5, label="MixSIAPy–PyMC",
    ),
    Line2D(
        [0], [0], marker="o", linestyle="none",
        markerfacecolor="white", markeredgecolor=BLACK,
        markersize=4.5, label="Diagnostics not met",
    ),
]
top_legend_axis = fig.add_axes([0.205, 0.492, 0.78, 0.030])
top_legend_axis.set_axis_off()
top_legend_axis.legend(
    handles=top_handles,
    ncol=3,
    loc="center",
    handletextpad=0.35,
    columnspacing=0.9,
)


# -----------------------------------------------------------------------------
# (c) CPU backend execution time
# -----------------------------------------------------------------------------
backend_y = {
    backend: len(BACKENDS) - 1 - index for index, backend in enumerate(BACKENDS)
}
model_offsets = dict(zip(MODELS, np.linspace(-0.20, 0.20, len(MODELS))))

for index, backend in enumerate(BACKENDS):
    if index % 2 == 0:
        y = backend_y[backend]
        ax_c.axhspan(y - 0.40, y + 0.40, color=ROW_SHADE, zorder=0)

backend_values: dict[str, np.ndarray] = {}
for backend in BACKENDS:
    pooled: list[float] = []
    for model in MODELS:
        row = cpu[(cpu["backend"] == backend) & (cpu["model"] == model)]
        record = row.iloc[0]
        pooled.extend(
            three_values(
                float(record["q25_execution_seconds"]),
                float(record["median_execution_seconds"]),
                float(record["q75_execution_seconds"]),
            )
        )
    backend_values[backend] = np.asarray(pooled, dtype=float)

ax_c.boxplot(
    [backend_values[backend] for backend in BACKENDS],
    positions=[backend_y[backend] for backend in BACKENDS],
    vert=False,
    widths=0.22,
    whis=(0, 100),
    showfliers=False,
    showcaps=False,
    patch_artist=True,
    boxprops={"facecolor": "none", "edgecolor": BLACK, "linewidth": 0.90},
    medianprops={"color": BLACK, "linewidth": 1.35},
    whiskerprops={"color": BLACK, "linewidth": 0.80},
    zorder=2,
)

repeat_jitter = np.array([-0.017, 0.0, 0.017])
for backend in BACKENDS:
    for model in MODELS:
        row = cpu[(cpu["backend"] == backend) & (cpu["model"] == model)]
        record = row.iloc[0]
        values = three_values(
            float(record["q25_execution_seconds"]),
            float(record["median_execution_seconds"]),
            float(record["q75_execution_seconds"]),
        )
        passed = bool(record["diagnostics_met"])
        y = backend_y[backend] + model_offsets[model] + repeat_jitter
        ax_c.scatter(
            values,
            y,
            marker="o",
            s=14,
            facecolor=MODEL_COLOR[model] if passed else "white",
            edgecolor=MODEL_COLOR[model],
            linewidth=0.70,
            zorder=5,
        )

ax_c.set_xscale("log")
ax_c.set_xlim(8, 2700)
ax_c.set_ylim(-0.54, len(BACKENDS) - 0.46)
ax_c.set_yticks(
    [backend_y[backend] for backend in BACKENDS],
    [BACKEND_LABEL[backend] for backend in BACKENDS],
)
ax_c.set_xlabel("Sampler execution time (s)")
ax_c.set_title(
    "(c)  CPU backend execution time", loc="left", fontweight="bold", y=1.12, pad=0
)
ax_c.text(
    0,
    1.012,
    "Boxplots summarize 15 runs; circles identify five models",
    transform=ax_c.transAxes,
    fontsize=5.97,
    color=BLACK,
    va="bottom",
)
style_axis(ax_c)

model_handles = [
    Line2D(
        [0], [0], marker="o", linestyle="none",
        markerfacecolor=MODEL_COLOR[model], markeredgecolor=MODEL_COLOR[model],
        markersize=4.3, label=MODEL_LABEL[model],
    )
    for model in MODELS
]
model_handles.append(
    Line2D(
        [0], [0], marker="o", linestyle="none",
        markerfacecolor="white", markeredgecolor=BLACK,
        markersize=4.3, label="Diagnostics not met",
    )
)
ax_c.legend(
    handles=model_handles,
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.50, -0.22),
    handletextpad=0.30,
    columnspacing=0.65,
)


# -----------------------------------------------------------------------------
# (d) GPU scaling
# -----------------------------------------------------------------------------
d_x = {chain: index for index, chain in enumerate(CHAINS)}
d_y = {
    model: len(D_MODEL_ORDER) - 1 - index
    for index, model in enumerate(D_MODEL_ORDER)
}

assert len(gpu) == 25 and (gpu.repeats == 3).all()
assert set(zip(gpu.model, gpu.chains)) == {(m, n) for m in D_MODEL_ORDER for n in CHAINS}
assert np.all(gpu.median_speedup > 0)
cell_border = "#A0AAAF"
square_edge = "#526067"
assert gpu.median_speedup.between(.05, 4).all()
def speed_scale(ratio):
    x = np.log2(np.maximum(np.asarray(ratio, dtype=float), 1.e-20))
    return .5 + .5*x/np.where(x < 0, np.log2(20), 2.)

def inverse_scale(t):
    x = 2.*np.asarray(t) - 1.
    return np.exp2(x*np.where(x < 0, np.log2(20), 2.))

speed_norm = mpl.colors.FuncNorm((speed_scale, inverse_scale), vmin=.05, vmax=4.)
speed_map = mpl.colors.LinearSegmentedColormap.from_list(
    'cpu_gpu', [(0., CPU_COLOR), (.24, '#E38449'), (.39, '#F6B57C'),
                (.47, '#FAD9B8'), (.5, '#F8F8F6'), (.56, '#B2D8E9'),
                (.75, '#559DC0'), (1., GPU_COLOR)], N=257)
for j in range(1,5):
    ax_d.axhline(j-.5, color=cell_border, lw=.47, zorder=0)
    ax_d.axvline(j-.5, color=cell_border, lw=.47, zorder=0)

for row in gpu.itertuples(index=False):
    if row.model not in d_y or row.chains not in d_x:
        continue
    x = d_x[int(row.chains)]
    y = d_y[str(row.model)]
    color = speed_map(speed_norm(row.median_speedup))
    ax_d.scatter(
        x,
        y,
        marker="s",
        s=advantage_area(float(row.median_speedup)),
        color=color,
        edgecolor=square_edge,
        linewidth=0.37,
        zorder=3,
    )

ax_d.set_xticks(range(len(CHAINS)), [str(chain) for chain in CHAINS])
ax_d.set_yticks(
    [d_y[model] for model in D_MODEL_ORDER],
    [MODEL_LABEL[model] for model in D_MODEL_ORDER],
)
ax_d.set_xlim(-0.5, len(CHAINS) - 0.5)
ax_d.set_ylim(-0.5, len(D_MODEL_ORDER) - 0.5)
ax_d.set_xlabel("Number of parallel chains")
ax_d.set_title("(d)  GPU scaling", loc="left", fontweight="bold", y=1.12, pad=0)
ax_d.text(
    0,
    1.012,
    "Larger, darker squares indicate a greater speed advantage",
    transform=ax_d.transAxes,
    fontsize=5.97,
    color=BLACK,
    va="bottom",
)
# Use the same left and bottom axes and outward ticks as in panels (a)–(c).
style_axis(ax_d, grid_axis=None)

# The neutral point is equal execution time. Tick labels report CPU/GPU ratios,
# with a log scale on each side of the midpoint (different observed ranges).
pos = ax_d.get_position()
bar_ax = fig.add_axes([pos.x0 + .02*pos.width, pos.y0 - .280*pos.height,
                       .96*pos.width, .046*pos.height])
bar = fig.colorbar(mpl.cm.ScalarMappable(norm=speed_norm, cmap=speed_map),
                   cax=bar_ax, orientation='horizontal')
bar.solids.set_rasterized(False)
bar.outline.set_edgecolor('#79858A')
bar.outline.set_linewidth(.36)
ticks = [.05, .1, .25, .5, 1., 1.5, 2., 3., 4.]
bar.set_ticks(ticks, labels=[f'{t:g}' for t in ticks])
bar_ax.minorticks_off()
bar_ax.tick_params(axis='x', which='major', labelsize=5.9, pad=1.6,
                   length=1.9, width=.48)
bar_ax.axvline(1., color='#48545A', linewidth=.55)
bar_ax.set_xlabel('GPU speed-up (CPU time / GPU time)', fontsize=6.4, labelpad=2)
for xx, align, title in [(0., 'left', 'CPU faster'), (1., 'right', 'GPU faster')]:
    bar_ax.text(xx, 1.29, title, transform=bar_ax.transAxes, ha=align, va='bottom',
                fontsize=6.15, color=BLACK)

# -----------------------------------------------------------------------------
# Export
# -----------------------------------------------------------------------------
# The original also used a tight bounding box. Freeze that box before changing
# type so the font metrics never rescale the panels or move the data.
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

width, height = 517.330118, 483.314537
fw, fh = fig.get_size_inches()*72
ox = .205*fw - 84.842219
oy = .045*fh - 26.107769
for ax in fig.axes:
    pos = ax.get_position()
    ax.set_position([(pos.x0*fw-ox)/width, 1-((1-pos.y0)*fh-oy)/height,
                     pos.width*fw/width, pos.height*fh/height])
fig.set_size_inches(6.97, S*height/72)
# Preserve original printed sizes for non-text elements.
for obj in fig.findobj():
    if isinstance(obj, PathCollection):
        obj.set_sizes(obj.get_sizes()*S**2)
        obj.set_linewidths(np.asarray(obj.get_linewidths())*S)
    if isinstance(obj, Line2D):
        obj.set_linewidth(obj.get_linewidth()*S)
        if obj.get_marker() in ('s','o'):
            obj.set_markersize(obj.get_markersize()*S)
            obj.set_markeredgewidth(obj.get_markeredgewidth()*S)
    if isinstance(obj, Patch):
        obj.set_linewidth(obj.get_linewidth()*S)

fig.set_dpi(180)
fig.canvas.draw()
for row, marker in zip(gpu.itertuples(index=False), ax_d.collections[:25], strict=True):
    np.testing.assert_allclose(marker.get_offsets()[0], [d_x[row.chains], d_y[row.model]])
    np.testing.assert_allclose(marker.get_facecolors()[0, :3],
                               speed_map(speed_norm(row.median_speedup))[:3])
    np.testing.assert_allclose(marker.get_sizes(), [S**2 * advantage_area(row.median_speedup)])
np.testing.assert_allclose(speed_norm([.05,1.,4.]), [0.,.5,1.])
np.testing.assert_allclose(speed_norm.inverse(speed_norm(ticks)), ticks)
np.testing.assert_allclose(advantage_area(.5), advantage_area(2.))
fig.savefig(BASE.with_suffix(".svg"), metadata={"Date": None})
fig.savefig(BASE.with_suffix(".pdf"), metadata={"CreationDate": None})
fig.savefig(BASE.with_suffix(".png"), dpi=600)
plt.close(fig)
print(BASE)
