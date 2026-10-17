"""Run the uncertainty budget of the voltage-loss decomposition (ID-4, WE-14, WE-15) and write its results.

Every model form, data variant and temperature of D1 is fitted, and the reference fits are checked with
a residual bootstrap and profile likelihoods of the contributions (``elyzer.decomposition``), so the
computation runs once here and the figure, table and macro scripts read its output:

* report/results/ID4_forms.csv   value, delta-method, bootstrap and profile intervals of every
                                 contribution per form, data variant, temperature and current density
* report/results/ID4_budget.csv  the budget per temperature, current density and contribution

The bootstrap draws from fixed seeds, so the output is reproducible.

Usage::

    python scripts/run_budget.py [--workers N]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from elyzer import decomposition

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "report" / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: all cores)")
    args = parser.parse_args()
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    t0 = time.perf_counter()
    forms = decomposition.run(pol, eis, workers=args.workers)
    print(f"{len(forms)} rows in {time.perf_counter() - t0:.0f} s")
    OUT.mkdir(parents=True, exist_ok=True)
    forms.to_csv(OUT / "ID4_forms.csv", index=False, float_format="%.8g")
    n_hfr = eis.groupby("T_set_C").size()
    decomposition.budget(forms, n_hfr).to_csv(OUT / "ID4_budget.csv", index=False, float_format="%.8g")
    print("wrote report/results/ID4_forms.csv and ID4_budget.csv")


if __name__ == "__main__":
    main()
