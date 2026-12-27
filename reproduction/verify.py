"""Check the study summaries without fitting. See reproduction/README.md."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "outputs"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table_c1():
    """Join by crop, planting condition and layer; never compare sorted values."""
    tab = pd.read_csv(DATA / "C1_refits.csv").set_index("key", verify_integrity=True)
    fig = pd.read_csv(DATA / "C1_source.csv")
    species = {"Barley": "Ba", "Faba bean": "Be", "Linseed": "Li",
               "Oilseed rape": "OS", "Pea": "Pe", "Wheat": "Wh"}
    planting = {"Single plant": "s", "Monoculture": "1",
                "2-species mixture": "2", "3-species mixture": "3"}
    layer = {"Shallow": "source1", "Middle": "source2", "Deep": "source3"}
    group = fig.crop.map(species) + "_" + fig.treatment.map(planting)
    keys = group + "." + fig.layer.map(layer)
    require(len(tab) == len(fig) == 72 and set(keys) == set(tab.index), "C1 group/source keys")
    aligned = tab.loc[keys].reset_index()
    require(aligned.group.equals(group) and aligned.layer.equals(fig.layer)
            and (aligned.n == fig.n).all() and fig.n.sum() == 3 * 195, "C1 group labels or counts")
    np.testing.assert_allclose(aligned.paper_mean, fig.original_MixSIAR_mean, atol=1e-10, rtol=0)
    np.testing.assert_allclose(aligned.stock_mean, fig.MixSIAPy_mean, atol=1e-10, rtol=0)
    np.testing.assert_allclose(100 * (aligned.stock_mean - aligned.paper_mean), fig.difference_pp)
    rows = []
    for first, second in [("stock", "paper"), ("R", "paper"), ("stock", "R"),
                          ("combined", "paper"), ("means", "paper"), ("deep75", "paper"),
                          ("matched", "paper"), ("matched", "R")]:
        x, y = [tab.pivot(index="group", columns="layer", values=name + "_mean")
                for name in (first, second)]
        for frame in (x, y):
            require(frame.shape == (24, 3) and frame.notna().all().all(), "Incomplete composition")
            np.testing.assert_allclose(frame.sum(axis=1), 1, atol=1e-8)
        delta = 100 * (x - y).abs().to_numpy()
        rows.append(dict(first=first, second=second, mean_pp=delta.mean(), max_pp=delta.max(),
                         below_5pp=int((delta < 5).sum()),
                         same_layer=int((x.idxmax(axis=1) == y.idxmax(axis=1)).sum())))
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.mean_pp, [1.82, 1.73, .16, 4.61, 4.24, 1.85, 1.68, .14], atol=.005)
    np.testing.assert_allclose(table.max_pp, [6.67, 6.45, .63, 19.93, 19.92, 6.59, 6.18, .77], atol=.005)
    np.testing.assert_array_equal(table.same_layer, [23, 23, 24, 23, 21, 23, 23, 24])
    require(table.below_5pp.iloc[0] == 71, "C1 differences below 5 percentage points")
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "Table_C1.csv", index=False)
    print("Table C1: 72 named estimates; 8 comparisons saved to", OUT / "Table_C1.csv")


def figure2():
    df = pd.read_csv(OUT / "Figure2_points.csv")
    require(len(df) == 57 and df.unit.nunique() == 19, "Figure 2: expected 57 sources in 19 fits")
    np.testing.assert_allclose([df.r_mean.corr(df.python_mean), df.absolute_difference.median(),
                                df.absolute_difference.mean(), df.standardized_difference.median(),
                                df.interval_overlap.min()],
                               [.9997, .0017, .0035, .0291, .9485], atol=.00005, rtol=0)
    require((df.absolute_difference <= .01).sum() == 50, "Figure 2a differences")
    require((df.groupby("unit").standardized_difference.max() < .10).sum() == 17, "Figure 2b")
    print("Figure 2: 57 source proportions in 19 configurations.")


def figure3():
    a = pd.read_csv(DATA / "normal_fits.csv").pivot(index="unit", columns="engine")
    require(len(a) == 20 and (a.elapsed_seconds.python < a.elapsed_seconds.r).sum() == 15,
            "Figure 3a timings")
    require((a.convergence_status == "CONVERGED").all(axis=1).sum() == 13, "Initial diagnostics")
    b = pd.read_csv(DATA / "matched_convergence.csv").set_index("benchmark", verify_integrity=True)
    faster = b.python_seconds < b.r_seconds
    require(set(b.index) == set(a.index) - {"killerwhale_informative"} and faster.sum() == 13
            and not faster.loc["wolves"] and faster[faster].index.str.startswith("alligator").sum() == 8,
            "Figure 3b: selected fits")
    np.testing.assert_allclose([a.elapsed_seconds.r.snail, b.r_seconds.snail, b.python_seconds.snail],
                               [93, 273, 56], atol=.5)
    cpu = pd.read_csv(DATA / "cpu_backends.csv")
    require(len(cpu) == 20 and cpu.n.eq(3).all() and not cpu.duplicated(["backend","model"]).any(),
            "Figure 3c: 20 backend/model combinations, three runs each")
    median = cpu.median_execution_seconds
    times = pd.concat([2*cpu.q25_execution_seconds - median, median, 2*cpu.q75_execution_seconds - median],
                      axis=1)
    pooled = times.groupby(cpu.backend).apply(lambda x: np.median(x.to_numpy()))
    np.testing.assert_allclose(pooled[["pymc", "nutpie", "numpyro", "blackjax"]],
                               [456, 56, 106, 99], atol=.5, rtol=0)
    paired = pd.read_csv(DATA / "gpu_paired_runs.csv")
    require(len(paired) == 75 and not paired.duplicated(["model", "chains", "repeat"]).any(),
            "Figure 3d: 75 paired runs")
    ratio = paired.execution_seconds_cpu / paired.execution_seconds_gpu
    np.testing.assert_allclose(ratio, paired.gpu_time_speedup)
    med = ratio.groupby([paired.model, paired.chains]).median().sort_index()
    reported = pd.read_csv(DATA / "gpu_scaling.csv").set_index(["model","chains"]).median_speedup.sort_index()
    require(len(med) == 25 and med.index.equals(reported.index), "Figure 3d scaling grid")
    np.testing.assert_allclose(med, reported)
    require(med[med > 1].reset_index().groupby("model").chains.min().to_dict()
            == {"geese": 32, "wolves": 64, "cladocera": 16}, "GPU crossover")
    print("Figure 3: 15/20 fixed-output; 13/19 selected; 60 CPU and 75 paired CPU/GPU timings.")


def figure4():
    meta = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))
    cfg = meta["schedule"]
    require(cfg == {"chains": 4, "draws": 2000, "tune": 3000, "thin": 1}
            and meta["n_plants"] == 176 and meta["n_sources"] == 3, "Figure 4 fit metadata")
    n = cfg["chains"] * cfg["draws"]
    tail = pd.read_csv(OUT / "Figure4_panel_a_pairwise_source_contrasts.csv")
    cnt = tail.smaller_tail_draw_count
    require(len(cnt) == 18 and (cnt == 0).sum() == 7, "Figure 4a tail counts")
    np.testing.assert_allclose(2 * cnt / n, tail.two_sided_posterior_tail_probability_raw)
    np.testing.assert_allclose(2 * cnt.clip(lower=1) / n, tail.two_sided_posterior_tail_probability)
    barley = tail[(tail.species == "Barley") & tail.source_1.str.startswith("Shallow")
                  & tail.source_2.str.startswith("Middle")]
    require(barley.smaller_tail_draw_count.item() == 188, "Barley shallow vs middle")
    est = pd.read_csv(OUT / "Figure4_summary.csv")
    require(len(est) == 54 and not est.duplicated(["species", "source", "analysis"]).any(),
            "Figure 4: expected 54 estimates")
    est["layer"] = est.source.str.split().str[0]
    biomass = est[est.analysis == "mixture_q90_minus_q10_biomass"].set_index(["species", "layer"])
    planting = est[est.analysis == "mixture_minus_monoculture_at_shared_biomass"].set_index(["species","layer"])
    ci = ["q2.5", "q97.5"]
    np.testing.assert_allclose(biomass.loc["Linseed"].loc[["Shallow","Middle"], "median"], [-.20,.20], atol=.005)
    np.testing.assert_allclose(biomass.loc["Linseed"].loc[["Shallow","Middle"], ci],
                               [[-.40,-.004],[.003,.40]], atol=.005)
    np.testing.assert_allclose(planting.loc[("OSR", "Middle"), ci].astype(float), [-.22,.77], atol=.005)
    require((biomass[ci].prod(axis=1) > 0).sum() == 2 and (planting[ci].prod(axis=1) <= 0).sum() == 18,
            "Figure 4b/c intervals")
    print("Figure 4: 54 summaries and 18 paired contrasts; 7 empty tails.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--table-only", action="store_true", help="Regenerate Table C1 from the two C1 CSVs.")
    if not parser.parse_args().table_only:
        if not all((OUT / name).exists() for name in ("Figure2_points.csv", "Figure4_summary.csv",
                   "Figure4_panel_a_pairwise_source_contrasts.csv")):
            parser.error("Run figure2.py and figure4.py first, or pass --table-only.")
        figure2()
        figure3()
        figure4()
    table_c1()
