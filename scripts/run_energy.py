"""Run the uncertainty budget of the model-based thermoneutral current density (WE-17) and write its results.

Every HFR-constrained model form, data variant and temperature of D1 is fitted, and the current density at which
the model reaches the thermoneutral voltage (dry and water-saturated product gases) is evaluated with the delta
method; the reference fits are checked with a residual bootstrap and profile likelihoods (``elyzer.energy``). The
computation runs once here and the figure, table and macro scripts read its output:

* report/results/WE17_thermoneutral_forms.csv   value and intervals per form, data variant and temperature
* report/results/WE17_thermoneutral_budget.csv  the budget per temperature and control volume

The bootstrap draws from fixed seeds, so the output is reproducible.

Usage::

    python scripts/run_energy.py [--workers N]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from elyzer import energy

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
    forms = energy.run_thermoneutral(pol, eis, workers=args.workers)
    print(f"{len(forms)} rows in {time.perf_counter() - t0:.0f} s")
    OUT.mkdir(parents=True, exist_ok=True)
    forms.to_csv(OUT / "WE17_thermoneutral_forms.csv", index=False, float_format="%.8g")
    n_hfr = eis.groupby("T_set_C").size()
    energy.thermoneutral_budget(forms, n_hfr).to_csv(OUT / "WE17_thermoneutral_budget.csv", index=False,
                                                     float_format="%.8g")
    print("wrote report/results/WE17_thermoneutral_forms.csv and WE17_thermoneutral_budget.csv")


if __name__ == "__main__":
    main()
