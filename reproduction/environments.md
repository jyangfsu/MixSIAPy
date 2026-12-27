# D.1 · Computing environments

These are the environments reported for the study, not interchangeable lockfiles.
See [pyproject.toml](../pyproject.toml) for the public package dependencies.
Record the OS, CPU/GPU, library versions, sampler, and chain count for new measurements.

| Use | Environment |
| --- | --- |
| Paired benchmarks and extended crop fit | Windows 10 Pro, Python 3.13.9, PyMC 5.28.3, ArviZ 0.23.4. Paired R runs: R 4.4.1, MixSIAR 3.1.12, rjags 4.17, JAGS. |
| Backend and device tests | Ubuntu 18.04 under WSL2, Python 3.11.13, PyMC 5.20.1, Nutpie 0.13.4, JAX and jaxlib 0.4.38, NumPyro 0.17.0, BlackJAX 1.2.5. |
| Appendix C | R 4.4.1 / MixSIAR 3.1.12 and separate CPU NumPyro fits (PyMC 5.20.1, NumPyro 0.17.0, JAX 0.4.38, 64-bit). |

Performance hardware: Intel Core i7-14650HX, 96 GB RAM, NVIDIA GeForce RTX 4060 Laptop (8 GB). A compatible GPU runtime is needed only for new GPU benchmarks. Local speedups need not match.

## Set up only what the task requires

- **Archived figures and tables:** [Python plotting requirements](requirements-plot.txt) for Figures 1–4 and verification. Figure C1 uses R 4.4 with `grid`, `ragg` and Cairo. If necessary run `Rscript -e "install.packages('ragg', repos='https://cloud.r-project.org')"`. Arial gives the closest typography. No sampler or GPU is required.
- **New fits:** use separate environments for native PyMC and JAX. Install `.[bayes]` for native PyMC or `.[all-backends]` for the four-backend comparison. Include `xarray` and `h5netcdf` for NetCDF. The performance runner uses the Unix `resource` module. GPU measurements require a GPU-enabled JAX installation.
- **R:** paired benchmarks need MixSIAR, JAGS, rjags, posterior and jsonlite. The paired Python driver reads `MIXSIAPY_RSCRIPT` if set. Direct `Rscript` commands require the executable on PATH or its full path.

The [Appendix D commands](README.md) use paths relative to the repository root. Generated outputs are not part of the package or the archived inputs.
