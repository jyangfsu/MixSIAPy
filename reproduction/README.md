# Reproduce the MixSIAPy Technical Note · Appendix D

**To reproduce the figures and tables, use the archived results below.** To estimate new posteriors or measure runtime on another computer, see [new fits](#new-fits). Run commands from the repository root, not from an installed wheel. The software baseline was MixSIAPy 0.1.0 (`fad7a583d1de`); that earlier snapshot does not include this companion directory.

## Redraw from the archive

In an isolated Python environment, install the [plotting dependencies](requirements-plot.txt). These commands require neither PyMC nor JAGS:

```sh
python -m pip install -r reproduction/requirements-plot.txt
python reproduction/figure1a.py --repo .
python reproduction/figure2.py
python reproduction/figure3.py
python reproduction/figure4.py
python reproduction/verify.py
```

For Figure C1, use R with `grid`, `ragg` and Cairo support. Table C1 can be generated independently with Python:

```sh
Rscript --vanilla reproduction/figure_C1.R
python reproduction/verify.py --table-only
```

Outputs go to `reproduction/outputs/`. The five figures have stems `Figure1`, `Figure2`, `Figure3`, `Figure4` and `Figure_C1` (PNG, PDF and SVG). Full verification reads the Figure 2 and 4 result tables, checks the archived timings and writes `Table_C1.csv`. It does not require the R plot. Font rendering may vary across platforms.

## Table D1 · Files by figure

Script paths start at `reproduction/` and archived inputs at `reproduction/data/`, as in the [User Manual](../mixsiapy/docs/MixSIAPy%20User%20Manual.pdf). Links also identify the screenshot and package data used by the final scripts.

| Item | Script | Data and reference files | What is reproduced |
| --- | --- | --- | --- |
| Figure 1 | [figure1a.py](figure1a.py) | [interface.png](data/interface.png) · [folder_icon.png](data/folder_icon.png) · [Figure1.png](data/Figure1.png) | Both panels. The script draws the tree and icons as vectors and embeds the saved interface screenshot. The icon file and complete figure are references only. |
| Figure 2 | [figure2.py](figure2.py) | [benchmark.npz](data/benchmark.npz) | Posterior agreement across 19 retained configurations, including 57 matched global source proportions. |
| Figure 3a–b | [figure3.py](figure3.py) | [normal_fits.csv](data/normal_fits.csv) · [matched_convergence.csv](data/matched_convergence.csv) | Initial schedules for 20 pairs and selected fits for 19. Earlier unsuccessful runs are excluded from selected times. |
| Figure 3c–d | [figure3.py](figure3.py) · [verify.py](verify.py) | [cpu_backends.csv](data/cpu_backends.csv) · [gpu_paired_runs.csv](data/gpu_paired_runs.csv) · [gpu_scaling.csv](data/gpu_scaling.csv) | CPU repeats reconstructed from medians and interpolated quartiles. The plot reads scaling summaries; verification checks them against 75 paired timings. |
| Figure 4 | [figure4.py](figure4.py) · [fit_crop.py](fit_crop.py) for new fits only | [crop.npz](data/crop.npz) · [supported_prediction_grid.csv](data/supported_prediction_grid.csv) · [metadata.json](data/metadata.json) · [crop_water_consumer.csv](../mixsiapy/data/crop_water_consumer.csv) | Conditional predictions, biomass associations and planting contrasts. The observation table supplies predictor coding and scaling; metadata is checked separately. |
| Figure C1 | [figure_C1.R](figure_C1.R) | [C1_source.csv](data/C1_source.csv) | Published versus reconstructed uptake in 24 groups. Panel (c) reports reconstruction minus published mean in percentage points. |
| Table C1 | [verify.py](verify.py) | [C1_source.csv](data/C1_source.csv) · [C1_refits.csv](data/C1_refits.csv) | Eight comparisons, each matched by species, planting condition and soil layer across 72 cells. |

For sampling schedules, diagnostic thresholds and the Wolves sensitivity check, see [benchmarks](../benchmarks/README.md). The files here contain compact extracts and summaries, not every raw chain.

## New fits

Follow [D.1: computing environments](environments.md). Do not replace files in `reproduction/data/` with results from new runs.

**Figures 2 and 3.** The [benchmark guide](../benchmarks/README.md) links the 20 model definitions, R and Python runners, diagnostic rules, CPU tests and GPU scaling commands. The packaged `normal` preset is not the study schedule.

**Figure 4.** The [observation](../mixsiapy/data/crop_water_consumer.csv), [source](../mixsiapy/data/crop_water_sources.csv) and [discrimination](../mixsiapy/data/crop_water_discrimination.csv) files define the 176-plant analysis. To refit rather than redraw:

```sh
python -m pip install -e ".[bayes,test]" xarray h5netcdf
python reproduction/fit_crop.py
python reproduction/figure4.py --refit
```

The model uses native PyMC, four chains, 3000 warm-up iterations and 2000 retained draws per chain, target acceptance 0.99 and process × residual error. The short package example and `fit_crop.py --smoke` are only workflow checks. The full fit writes `reproduction/outputs/crop_water_extended/posterior.nc`; `--refit` saves new plots in its `figures/` subdirectory.

Predictions set the planting-composition deviation to zero. They are not population averages. With 8000 draws, the smallest positive two-sided tail estimate is 0.00025. Zero counts are retained; the display floor is for symbols only.

**Appendix C.** The [reconstruction guide](appendix_c/README.md) keeps all 195 plants and all four planting conditions separate. It distinguishes the published draws from an independent R refit and the 176-plant regression. Original study: [Schmutz and Schöb (2023)](https://doi.org/10.1111/1365-2745.14088); [data and posteriors](https://doi.org/10.5281/zenodo.7505603).

## Check the formula interface

With the modelling and test extras installed, run the [model test](../tests/test_model.py) and [independent coding checks](check_design.py):

```sh
python -m pytest -q tests/test_model.py -k generalized_compositional_regression
python reproduction/check_design.py
```

These checks compare 14 applicable design matrices, 13 sets of predictions and the crop model’s 17 columns, including both interactions. Mantis uses the same factor for source stratification; only its design matrix is compared. The checks do not run new chains or test recovery of unknown coefficients. See [validation scope](../mixsiapy/docs/VALIDATION.md).
