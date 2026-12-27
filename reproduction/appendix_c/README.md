# Reconstruct crop water uptake · Appendix C

The 20 benchmarks compare shared models. Appendix C instead asks how closely the water uptake estimates in Figure 3 of [Schmutz and Schöb (2023)](https://doi.org/10.1111/1365-2745.14088) can be recovered. The [plant](../../mixsiapy/data/crop_water_plant.csv) and [soil](../../mixsiapy/data/crop_water_soil.csv) tables supply 195 xylem and 64 soil observations. All four planting conditions remain separate. The 176-plant biomass regression in Figure 4 is a different analysis.

## Reproduce the archived comparison

From the repository root, run:

```sh
Rscript --vanilla reproduction/figure_C1.R
python reproduction/verify.py --table-only
```

[Figure C1](../figure_C1.R) compares the archived posterior means and SDs with the primary reconstruction in [C1_source.csv](../data/C1_source.csv). The independent R refit is used only in [Table C1](../verify.py), alongside the sensitivity variants in [C1_refits.csv](../data/C1_refits.csv). The table matches 24 groups × three layers by name.

To [check the original posterior draws](check_archive.R), obtain `MixSIAR_posteriors.csv` from [Zenodo](https://doi.org/10.5281/zenodo.7505603). The original file is not redistributed. Substitute its local path below:

```sh
Rscript --vanilla reproduction/appendix_c/check_archive.R "/path/to/MixSIAR_posteriors.csv"
```

## Optional refits

Use the [separate environments](../environments.md). The first four [R commands](fit_R.R) prepare inputs without sampling. The next three run independent JAGS chains. The [Python fits](match.py) use the prepared inputs; the [extractor](extract.py) summarises their posteriors.

```text
Rscript --vanilla reproduction/appendix_c/fit_R.R raw resid inputs 1
Rscript --vanilla reproduction/appendix_c/fit_R.R raw both inputs 1
Rscript --vanilla reproduction/appendix_c/fit_R.R means resid inputs 1
Rscript --vanilla reproduction/appendix_c/fit_R.R deep75 resid inputs 1
Rscript --vanilla reproduction/appendix_c/fit_R.R raw resid long 1
Rscript --vanilla reproduction/appendix_c/fit_R.R raw resid long 2
Rscript --vanilla reproduction/appendix_c/fit_R.R raw resid long 3
python reproduction/appendix_c/match.py stock
python reproduction/appendix_c/match.py matched
python reproduction/appendix_c/match.py both
python reproduction/appendix_c/match.py means
python reproduction/appendix_c/match.py deep75
python reproduction/appendix_c/extract.py stock matched both means deep75
```

Outputs go under `reproduction/appendix_c/outputs/`. Each JAGS run is a separate chain (300000 iterations, 200000 burn-in, thinning 100). Match the 72 fixed-factor labels by key and average the three equally long chain means. Inspect convergence before interpretation. Each NumPyro fit has four chains, 3000 warm-up and 2000 retained draws per chain. The primary reconstruction uses unmodified MixSIAPy with raw sources and residual-only error. Sensitivities change one feature: aligned source-scale prior (matched), process × residual (both), summary sources (means), or the deep layer restricted to 75 cm (deep75). The scale-prior adjustment and the PyMC 5.20.1 likelihood-export workaround are local to their respective runs. Original source and error settings were not fully documented; this is a reconstruction, not an exact replay.

The model uses a 24-level species-by-diversity factor and a 29-level planting-composition random effect. Each comparative cell is the mean source proportion without adding the planting-composition deviation. Newly fitted draws are not substituted automatically into the archived comparison.
