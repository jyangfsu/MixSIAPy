"""Fit the extended crop-water model with species-specific diversity effects."""
from argparse import ArgumentParser
from pathlib import Path
import json
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import arviz as az
import numpy as np
import pymc as pm

from mixsiapy import load_discr_data, load_mix_data, load_source_data, run_model


parser = ArgumentParser()
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

DATA = ROOT / "mixsiapy" / "data"
OUT = ROOT / "reproduction" / "outputs" / (
    "crop_water_extended_smoke" if args.smoke else "crop_water_extended"
)
OUT.mkdir(parents=True, exist_ok=True)

formula = "species * biomass + species * diversity"
mix = load_mix_data(
    DATA / "crop_water_consumer.csv",
    ["delta2H", "delta18O"],
    factors=["spcomp"],
    fac_random=[True],
    fac_nested=[False],
    cont_effects=None,
    composition_formula=formula,
)
source = load_source_data(
    DATA / "crop_water_sources.csv", None, False, "raw", mix
)
discr = load_discr_data(DATA / "crop_water_discrimination.csv", mix)

schedule = (
    {"draws": 50, "tune": 50, "chains": 2, "thin": 1}
    if args.smoke
    else {"draws": 2000, "tune": 3000, "chains": 4, "thin": 1}
)
if (OUT / "posterior.nc").exists():
    raise FileExistsError("Move the previous fit before rerunning.")
started = time.time()
fit = run_model(
    schedule,
    mix,
    source,
    discr,
    process_err=True,
    resid_err=True,
    alpha_prior=[1, 1, 1],
    random_seed=20260817,
    cores=1,
    target_accept=0.99,
    backend="pymc",
    device="cpu",
)
fit.to_netcdf(OUT / "posterior.nc")

variables = [
    variable
    for variable in ("p_global", "ilr_beta", "fac1_sig", "resid_prop")
    if variable in fit.posterior
]
summary = az.summary(fit, var_names=variables, hdi_prob=0.95).reset_index()
summary.rename(columns={"index": "parameter"}).to_csv(OUT / "summary.csv", index=False)

diagnostics = {
    "python": platform.python_version(),
    "pymc": pm.__version__,
    "arviz": az.__version__,
    "n_plants": int(mix["N"]),
    "n_sources": int(source["n_sources"]),
    "formula": formula,
    "random_effect": "spcomp",
    "schedule": schedule,
    "max_rhat": float(summary["r_hat"].max()),
    "min_ess_bulk": float(summary["ess_bulk"].min()),
    "min_ess_tail": float(summary["ess_tail"].min()),
    "divergences": int(fit.sample_stats["diverging"].sum()),
    "sampling_seconds": float(fit.attrs.get("sampling_seconds", np.nan)),
    "wall_seconds": time.time() - started,
}
(OUT / "metadata.json").write_text(
    json.dumps(diagnostics, indent=2), encoding="utf-8"
)
(OUT / "DONE").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
print(json.dumps(diagnostics, indent=2))
