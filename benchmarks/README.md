# Refit the benchmarks · Technical Note, Sections 3.1–3.2

For the published figures, use the [Appendix D redraw scripts](../reproduction/README.md). The commands here generate new fits and timings. Run them from the repository root with the relevant [study environment](../reproduction/environments.md). Full runs can take many hours.

## Paired benchmark · Figures 2 and 3a–b

The [configuration list](numerical_configs.py) defines 20 paired configurations from 11 datasets. The [driver](run_numerical_agreement.py) sends the same data and corresponding statistical settings to the [R runner](numerical_runner_r.R) and [Python runner](numerical_runner_python.py). Install the local package with `python -m pip install -e ".[bayes]"` and provide R, MixSIAR, posterior, jsonlite, rjags and JAGS. If `Rscript` is not on PATH, set `MIXSIAPY_RSCRIPT` to the executable path.

```sh
python benchmarks/run_numerical_agreement.py --smoke --units snail --output-root outputs/snail-smoke
```

A smoke run checks execution, not convergence. For the initial schedules only, or to continue with independently fitted longer schedules as needed, use:

```sh
python benchmarks/run_numerical_agreement.py --rounds normal
python benchmarks/run_numerical_agreement.py
```

The default output root is `benchmarks/numerical_agreement_v2/`. Completed runs are reused. Inspect each run’s `metadata.json` and logs; successful execution alone is not a diagnostic pass.

| Initial schedule | Chains | Per chain | Retained in total |
| --- | ---: | --- | ---: |
| MixSIAR, normal | 3 | 100,000 iterations, 50,000 burn-in, thinning by 50 | 3000 |
| MixSIAPy, benchmark reference | 3 | 5000 warm-up, 1000 draws, no thinning, native PyMC on CPU, target acceptance 0.99 | 3000 |

The driver’s `normal` round overrides the packaged MixSIAPy `normal` preset (5000 retained draws per chain). Figure 3a compares the wall time of the initial schedules, not time per iteration. Figure 3b uses only the earliest acceptable fit for each implementation, excluding earlier failed attempts.

The criteria are rank-normalised split R-hat ≤ 1.05 and bulk and tail ESS ≥ 100 for the comparison parameters. Python fits also require zero divergences, no maximum-tree-depth hits and minimum BFMI > 0.30. For the additional non-centred fits used in this study:

```sh
python benchmarks/numerical_runner_python.py alligator_length_ind --preset long --round-name ncp_long --noncentered --chains 4 --tune 10000 --draws 5000 --target-accept 0.995 --max-treedepth 15 --seed 20260814 --output-root benchmarks/numerical_recovery_20260904
python benchmarks/numerical_runner_python.py wolves --preset long --round-name ncp_long --noncentered --chains 4 --tune 10000 --draws 5000 --target-accept 0.995 --max-treedepth 15 --seed 20260814 --output-root benchmarks/numerical_recovery_20260904
python benchmarks/summarize_additional_speedups.py
```

The [strict summary](summarize_additional_speedups.py) reads these default directories. The [archived selection](../reproduction/data/matched_convergence.csv) includes Wolves after a sensitivity check specific to one divergence in 20,000 draws. That exception does not carry over to new fits. The informative-prior killer-whale pair was inconclusive. MixSIAPy was faster in 15/20 initial comparisons, 13/19 selected comparisons and 13/18 under strict diagnostics.

## Backend and device experiments · Figure 3c–d

Use Linux or WSL2 for the [performance runner](performance_runner.py). The CPU experiment requires the four backends; the scaling experiment additionally requires a compatible GPU and GPU-enabled JAX.

```sh
python benchmarks/run_performance_benchmarks.py --experiment python_cpu
python benchmarks/run_gpu_chain_scaling.py
```

- [CPU backends](run_performance_benchmarks.py): five models × four backends × three repeats. Each fit uses three chains, 5000 warm-up iterations and 1000 retained draws per chain, with target acceptance 0.95. Interpret sampler execution times alongside diagnostics.
- [NumPyro scaling](run_gpu_chain_scaling.py): the same models, 4, 8, 16, 32 or 64 vectorised chains, three repeats per device, 500 warm-up iterations and 500 retained draws per chain, target acceptance 0.95. A CPU/GPU time ratio above one favours the GPU.

Report hardware, versions, compilation and diagnostic outcomes with new timings. The archived plots are not updated automatically by any of these commands.
