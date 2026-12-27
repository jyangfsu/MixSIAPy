"""Regression checks for the Technical Note's repository-only workflows."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
REPRO = ROOT / "reproduction"
pytestmark = pytest.mark.skipif(not REPRO.is_dir(), reason="requires the full repository")


def test_diagnostic_boundary_in_reclassification(tmp_path):
    driver = shutil.copy(BENCH / "reclassify_convergence.py", tmp_path)
    base = tmp_path / "numerical_agreement_v2" / "snail" / "normal"
    for engine in ("r", "python"):
        folder = base / engine
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(json.dumps(dict(
            unit="snail", max_rhat=1.05, min_ess_bulk=100, min_ess_tail=100,
            divergences=0, treedepth_hits=0, min_bfmi=0.31,
        )), encoding="utf-8")
    subprocess.run([sys.executable, driver], check=True, cwd=tmp_path)
    for engine in ("r", "python"):
        assert (base / engine / "CONVERGED").exists()


def test_benchmark_reports_failed_child(tmp_path):
    # The Python interpreter rejects the R script without running an R fit.
    run = subprocess.run([
        sys.executable, BENCH / "run_numerical_agreement.py", "--smoke",
        "--units", "snail", "--engines", "r", "--output-root", tmp_path,
    ], env=dict(os.environ, MIXSIAPY_RSCRIPT=sys.executable), cwd=tmp_path)
    assert (tmp_path / "snail/smoke/r/stderr.log").stat().st_size > 0
    assert run.returncode != 0


def test_appendix_c_compares_named_cells(tmp_path):
    # Swapping labels preserves the sorted means but changes the scientific comparison.
    verifier = shutil.copy(REPRO / "verify.py", tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    for name in ("C1_source.csv", "C1_refits.csv"):
        shutil.copy(REPRO / "data" / name, data)
    cmd = [sys.executable, verifier, "--table-only"]
    subprocess.run(cmd, cwd=tmp_path, check=True)
    with (tmp_path / "outputs/Table_C1.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8 and int(rows[0]["same_layer"]) == 23
    src = data / "C1_source.csv"
    with src.open(encoding="utf-8") as stream:
        cells = list(csv.DictReader(stream))
    for i in range(3):
        cells[i]["treatment"], cells[i+3]["treatment"] = cells[i+3]["treatment"], cells[i]["treatment"]
    with src.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=cells[0])
        writer.writeheader()
        writer.writerows(cells)
    assert subprocess.run(cmd, cwd=tmp_path).returncode != 0


@pytest.mark.parametrize("divergences,accepted", [(1, False), (0, True)])
def test_new_wolves_fit_requires_its_own_diagnostics(tmp_path, divergences, accepted):
    bench = tmp_path / "benchmarks"
    bench.mkdir()
    script = shutil.copy(BENCH / "summarize_additional_speedups.py", bench)
    for path in [bench / "numerical_agreement_v2/wolves/normal/r",
                 bench / "numerical_recovery_20260904/wolves/ncp_long/python"]:
        path.mkdir(parents=True)
        (path / "metadata.json").write_text(json.dumps(dict(
            max_rhat=1.01, min_ess_bulk=110, min_ess_tail=115, elapsed_seconds=20,
            min_bfmi=0.5, treedepth_hits=0, divergences=divergences,
        )), encoding="utf-8")
    subprocess.run([sys.executable, script], check=True, cwd=tmp_path)
    result = bench / "performance_benchmark/all_accepted_r_python_speedups.csv"
    with result.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == int(accepted)
    if accepted:
        assert rows[0]["python_acceptance_basis"] == "standard diagnostics"
