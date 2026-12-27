# What the comparisons establish

## Shared models · Technical Note, Sections 3.1 and 4.1

MixSIAR and MixSIAPy fitted 20 matched configurations from 11 datasets. These span raw and summarised sources, source stratification, concentration dependence, priors, covariates, hierarchical effects and three error structures. Nine configurations use the same Alligator data. The 20 rows are not independent datasets.

Eighteen pairs met the strict criteria. Wolves was retained after a separate sensitivity check of one divergence in 20,000 retained MixSIAPy draws. The informative-prior killer-whale pair remained inconclusive. Figure 2 therefore compares 19 pairs, with 57 matched global source proportions. The standardised difference scales mean discrepancies by posterior spread; it is not a Monte Carlo error test. Interval overlap divides the intersection by the shorter interval, so complete containment can give one despite unequal widths.

## Formula coding · User Manual, Section 6.9

Fourteen configurations had fixed predictors. Their design matrices matched after aligning predictor coding and names. The other six had only a baseline or random effects. Predictions were compared at fixed parameter values for 13 configurations; Mantis was checked only at the matrix level because its fixed factor also defines source strata.

In the 176-plant regression, five species indicators, biomass, planting diversity and two sets of five interactions give 17 columns. Three sources imply two ILR coordinates and a 17 × 2 coefficient matrix. Checks cover all 2992 design entries, predictions at fixed parameter values and construction of the joint PyMC model. These are implementation checks, not independent posterior fits of the interaction model in MixSIAR or tests of coefficient recovery.

## Scope and limits

The separate 195-plant reconstruction in Appendix C compares estimates with archived results from Schmutz and Schöb (2023). It is neither a 21st benchmark nor the biomass regression. Runtime comparisons in Figure 3 apply only to the tested schedules and hardware. No comparison establishes parity for every possible model.

For commands, see `reproduction/README.md` and `benchmarks/README.md` in the source checkout, or Appendix D of the [User Manual](MixSIAPy%20User%20Manual.pdf).
