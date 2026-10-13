"""Run the in-silico identifiability study (ID-2) and write its summary.

The study refits thousands of synthetic curves (``elyzer.insilico``), so it runs once here and
the figure, table and macro scripts read its summary:

* report/results/ID2_summary.csv     bias, RMSE, coverage and mean half-width per part, design,
                                     protocol and quantity
* report/results/ID2_truth.csv       the Part B truth and its contributions at 1 A/cm²
* report/results/ID2_replicates.csv.gz  every replicate (not committed; regenerated here)

The random numbers depend only on fixed seeds, so the output is reproducible.

Usage::

    python scripts/run_insilico.py [--workers N] [--quick]
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from elyzer import cell_model, datasets, insilico

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
D9 = ROOT / "data" / "digitized" / "D9"
OUT = ROOT / "report" / "results"


def load_truth() -> tuple[insilico.Truth, pd.DataFrame]:
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    truth = insilico.two_electrode_truth(datasets.load_d9_kinetics(D9), datasets.load_d9_exchange_current(D9),
                                         datasets.load_d9_hfr(D9, with_4A=True), pol, eis)
    return truth, cell_model.d1_fit_data(pol, eis)


def write_truth(truth: insilico.Truth, suffix: str = "") -> None:
    """The parameters of the Part B truth and its contributions at I_TARGET and 60 °C."""
    terms = truth.terms(insilico.CURVE, insilico.I_TARGET)
    row = {k: v for k, v in asdict(truth).items() if k not in ("cathode", "r_ohm", "T_C")}
    row.update({f"cathode_{k}": v for k, v in asdict(truth.cathode).items() if k in ("log10_i0_ref", "ea_kj", "alpha")})
    row.update({f"R_ohm_{t}": r for t, r in truth.r_ohm})
    row["T_cell_60_C"] = dict(truth.T_C)[insilico.CURVE]
    row["cathode_i0_60C"] = float(10 ** truth.cathode.log10_i0(truth.temperature(insilico.CURVE)))
    row.update({f"eta_{k}_1A_60C": float(v[0]) for k, v in terms.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(OUT / f"ID2_truth{suffix}.csv", index=False, float_format="%.8g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: all cores)")
    parser.add_argument("--quick", action="store_true", help="20 replicates per case, for a test run")
    parser.add_argument("--truth-only", action="store_true", help="write only ID2_truth.csv")
    args = parser.parse_args()
    truth, d1 = load_truth()
    suffix = "_quick" if args.quick else ""
    write_truth(truth, suffix)
    if args.truth_only:
        return
    n_a, n_b = (20, 20) if args.quick else (400, 200)
    t0 = time.perf_counter()
    reps = insilico.run(truth, d1, n_a, n_b, workers=args.workers)
    print(f"{len(reps)} estimates in {time.perf_counter() - t0:.0f} s")
    reps.to_csv(OUT / f"ID2_replicates{suffix}.csv.gz", index=False, float_format="%.8g")
    insilico.summarise(reps).to_csv(OUT / f"ID2_summary{suffix}.csv", index=False, float_format="%.6g")
    print(f"wrote report/results/ID2_summary{suffix}.csv")


if __name__ == "__main__":
    main()
