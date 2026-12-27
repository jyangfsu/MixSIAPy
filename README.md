---
title: MixSIAPy
emoji: 🌊
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: gpl-3.0
fullWidth: true
header: mini
suggested_hardware: cpu-upgrade
short_description: Bayesian stable-isotope mixing models in Python
---

# MixSIAPy

MixSIAPy estimates source contributions to mixtures from stable isotope data. It supports familiar MixSIAR model structures and estimates how source proportions vary with multiple predictors and their interactions in a single Bayesian model. Python scripts, the local graphical interface and the [hosted application](https://huggingface.co/spaces/jyang-research/MixSIAPy) share the same PyMC model. Running MixSIAPy does not require R or JAGS.

**Version 0.1.0 · research preview.** Start with the [User Manual](mixsiapy/docs/MixSIAPy%20User%20Manual.pdf) for an analysis or the [Appendix D guide](reproduction/README.md) for the Technical Note. The latter lists scripts, input files and verification commands for Figures 1–4, Figure C1 and Table C1. Redrawing them does not require MCMC.

## Run a first analysis

From the repository root, use an isolated Python environment (3.11 or 3.12 recommended). Install the package and build the Wolves model before starting a short test run:

```sh
python -m pip install -e ".[bayes,gui,test]"
python -m mixsiapy.examples.wolves --build-only
python -m mixsiapy.examples.wolves --run test
```

The [Wolves example](mixsiapy/examples/wolves.py) writes results under `outputs/wolves/` unless `--output` specifies another directory. The test schedule checks the workflow; it is too short for scientific inference. Inspect convergence, effective sample sizes and sampler warnings before interpreting any fit. For data loading alone, `python -m pip install -e .` suffices.

### Graphical applications

Run `mixsiapy-gui` for a local browser interface. Computation stays on the local computer. The hosted application needs no local installation, but resources and storage are limited. Allow a sleeping Space to start and download results before leaving the session. The export includes the configuration and an editable `reproduce_analysis.py`.

For the optional portable Windows build, extract the full desktop release archive and open `MixSIAPy.exe`. Keep the controller window open. The desktop build uses native PyMC on the CPU; other inference backends require a Python installation.

### Scripts and Spyder

Select the Python environment containing MixSIAPy and locate installed files through the package. This works both for an editable checkout and for a wheel:

```python
from mixsiapy import get_resource_path, load_mix_data, load_source_data, load_discr_data, run_model

data = get_resource_path("data")
mix = load_mix_data(
    data / "wolves_consumer.csv", ["d13C", "d15N"],
    factors=["Region", "Pack"], fac_random=[True, True], fac_nested=[False, True],
)
source = load_source_data(data / "wolves_sources.csv", "Region", False, "means", mix)
discr = load_discr_data(data / "wolves_discrimination.csv", mix)
fit = run_model("test", mix, source, discr, random_seed=42, target_accept=0.95)
```

In Spyder, open the file returned by `get_resource_path("examples", "wolves.py")` to inspect the fitted objects in Variable Explorer. See the [examples](mixsiapy/examples/) for other model structures.

## Choose a model and sampler

- Supply raw or summarised sources, optionally stratified by one factor. Concentration dependence, informative Dirichlet priors and three error structures are supported.
- For conventional covariates, specify fixed, random or nested factors and an optional continuous effect. For multiple predictors and two-way interactions, use a composition formula such as `species * biomass + species * diversity`. In the [crop example](mixsiapy/examples/crop_water_uptake.py), planting composition is a separate random effect.
- Native PyMC is the default. Nutpie provides a compiled CPU option. NumPyro and BlackJAX support compatible [JAX devices](mixsiapy/docs/GPU_INFERENCE.md). See [installation extras](pyproject.toml) and [study environments](reproduction/environments.md).

## Evidence and reproducibility

The Technical Note compares 20 configurations on 11 datasets. Nineteen were retained for posterior comparison. The [validation summary](mixsiapy/docs/VALIDATION.md) distinguishes these paired fits from separate tests of formula coding and prediction.

Run `python -m pytest -q` from the checkout for package tests. For the paper, [redraw the archived results](reproduction/README.md), [run new benchmarks](benchmarks/README.md) or [reconstruct the published crop analysis](reproduction/appendix_c/README.md). These companion directories are part of the source repository, not the installed wheel.

## Attribution and licence

See the [Technical Note preprint](https://doi.org/10.5194/egusphere-2026-6173) and the [contribution guidelines](CONTRIBUTING.md). Crop observations and reference posteriors come from [Schmutz and Schöb (2023)](https://doi.org/10.1111/1365-2745.14088), [Zenodo](https://doi.org/10.5281/zenodo.7505603).

MixSIAPy is an independent Python implementation, not an official release by the MixSIAR authors. The code is distributed under the [GNU GPL v3](LICENSE). The [reference R code](mixsiapy/reference_r/) retains its original authorship and licence.
