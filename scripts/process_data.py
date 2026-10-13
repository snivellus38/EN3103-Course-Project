"""Convert raw datasets into the per-cell schema in ``data/processed/``.

Usage::

    python scripts/process_data.py
"""

from __future__ import annotations

from pathlib import Path

from elyzer import datasets

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def process_d1() -> None:
    pol = datasets.load_d1_polarization(RAW / "D1")
    eis = datasets.load_d1_impedance(RAW / "D1")
    pol.to_csv(PROCESSED / "D1_polarization.csv", index=False, float_format="%.8g")
    eis.to_csv(PROCESSED / "D1_impedance.csv", index=False, float_format="%.8g")
    print(f"D1 polarization: {len(pol)} points in {pol['condition'].nunique()} conditions")
    for cond, g in pol.groupby("condition"):
        print(f"  {cond}: i = {g.i_A_cm2.min():.3f}-{g.i_A_cm2.max():.3f} A/cm2, "
              f"V_cell = {g.V_cell_V.min():.4f}-{g.V_cell_V.max():.4f} V, "
              f"T = {g.T_C.mean():.1f} degC")
    print(f"D1 impedance: {len(eis)} points")
    for cond, g in eis.groupby("condition"):
        print(f"  {cond}: HFR = {g.HFR_ohm_cm2.mean():.4f} ohm cm2 "
              f"(range {g.HFR_ohm_cm2.min():.4f}-{g.HFR_ohm_cm2.max():.4f}), "
              f"R_pol = {g.R_pol_ohm_cm2.max():.4f} -> {g.R_pol_ohm_cm2.min():.4f} ohm cm2")
    noise = datasets.d1_point_noise(RAW / "D1")
    noise.to_csv(PROCESSED / "D1_point_noise.csv", index=False, float_format="%.8g")
    print(f"D1 point noise: {len(noise)} points, standard error of a point "
          f"{1e3 * noise.se_V.min():.2f}-{1e3 * noise.se_V.max():.2f} mV per cell")


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    process_d1()


if __name__ == "__main__":
    main()
