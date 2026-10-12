"""Write every number quoted in the report text to report/results/results_macros.tex.

The text uses these macros (e.g. ``\\SI{\\ErevStdLiquid}{\\volt}``) instead of typed
numbers, so the report updates whenever the analysis changes.

Usage::

    python scripts/make_macros.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from elyzer import thermo
from elyzer.constants import FARADAY, celsius_to_kelvin

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "results" / "results_macros.tex"
PROCESSED = ROOT / "data" / "processed"
WORDS = {40: "Forty", 50: "Fifty", 60: "Sixty"}


def thermo_values() -> dict[str, str]:
    T0, T80, T_soec = 298.15, 353.15, 1073.15
    t_b = thermo.shomate_boiling_point()
    T = np.linspace(298.15, 373.15, 301)
    exact = thermo.reversible_voltage_standard(T)
    nernst_diff = thermo.reversible_voltage(T80, 30.0, 1.0) - thermo.reversible_voltage_standard(T80)
    nernst_bal = thermo.reversible_voltage(T80, 30.0, 30.0) - thermo.reversible_voltage_standard(T80)
    wet = thermo.reversible_voltage_cell(T80) - thermo.reversible_voltage_standard(T80)
    return {
        "ErevStdLiquid": f"{thermo.reversible_voltage_standard(T0):.3f}",
        "EtnStdLiquid": f"{thermo.thermoneutral_voltage(T0):.3f}",
        "ErevStdSteam": f"{thermo.reversible_voltage_standard(T0, 'gas'):.3f}",
        "EtnStdSteam": f"{thermo.thermoneutral_voltage(T0, 'gas'):.3f}",
        "DeltaHStdLiquid": f"{thermo.reaction_enthalpy(T0) / 1e3:.2f}",
        "DeltaGStdLiquid": f"{thermo.reaction_gibbs(T0) / 1e3:.2f}",
        "DeltaSStdLiquid": f"{thermo.reaction_entropy(T0):.1f}",
        "DeltaHStdSteam": f"{thermo.reaction_enthalpy(T0, 'gas') / 1e3:.2f}",
        "DeltaGStdSteam": f"{thermo.reaction_gibbs(T0, 'gas') / 1e3:.2f}",
        "DeltaCpStdLiquid": f"{(thermo.heat_capacity('H2', T0) + 0.5 * thermo.heat_capacity('O2', T0) - thermo.heat_capacity('H2O(l)', T0)):.1f}",
        "ErevSlopeStd": f"{1e3 * thermo.reversible_voltage_slope(T0):.3f}",
        "TwoF": f"{2 * FARADAY:.1f}",
        "ErevEightyC": f"{thermo.reversible_voltage_standard(T80):.3f}",
        "EtnEightyC": f"{thermo.thermoneutral_voltage(T80):.3f}",
        "TdSnFRef": f"{thermo.reversible_heat_voltage(T0):.3f}",
        "TdSnFEightyC": f"{thermo.reversible_heat_voltage(T80):.3f}",
        "PsatEightyC": f"{thermo.saturation_pressure(T80):.3f}",
        "WetGasShiftEightyC": f"{1e3 * wet:.1f}",
        "ErevCellEightyC": f"{thermo.reversible_voltage_cell(T80):.3f}",
        "NernstDiffThirtyBar": f"{1e3 * nernst_diff:.1f}",
        "NernstBalThirtyBar": f"{1e3 * nernst_bal:.1f}",
        "RTnFEightyC": f"{1e3 * thermo.R_GAS * T80 / thermo.NF:.2f}",
        "ErevSOEC": f"{thermo.reversible_voltage_standard(T_soec, 'gas'):.3f}",
        "EtnSOEC": f"{thermo.thermoneutral_voltage(T_soec, 'gas'):.3f}",
        "TboilIAPWS": f"{thermo.saturation_temperature(1.0):.2f}",
        "TboilShomate": f"{t_b:.2f}",
        "HvapBoil": f"{thermo.vaporisation_enthalpy(t_b) / 1e3:.1f}",
        "EtnJumpBoil": f"{thermo.vaporisation_enthalpy(t_b) / thermo.NF:.3f}",
        "nVapEightyC": f"{thermo.vapour_carried(T80):.2f}",
        "EtnSatEightyC": f"{thermo.thermoneutral_voltage_saturated(T80):.3f}",
        "EtnSatEightyCThirtyBar": f"{thermo.thermoneutral_voltage_saturated(T80, 30.0, 30.0):.3f}",
        "LeRoyMaxErr": f"{1e3 * np.max(np.abs(thermo.reversible_voltage_leroy(T) - exact)):.2f}",
        "LinearGHMaxErr": f"{1e3 * np.max(np.abs(thermo.reversible_voltage_linear(T) - exact)):.1f}",
        "LinearNineMaxErr": f"{1e3 * np.max(np.abs(thermo.reversible_voltage_linear(T, 0.9e-3) - exact)):.1f}",
        # pressure effect on liquid water (Poynting term) from 1 to 30 bar at 80 °C:
        # V_m Δp/(nF) with V_m = M/ρ, ρ(80 °C) = 971.8 kg/m^3
        "PoyntingThirtyBar": f"{1e3 * (18.01528e-3 / 971.8) * 29e5 / thermo.NF:.2f}",
    }


def d1_values() -> dict[str, str]:
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    summary = thermo.regime_summary(pol)
    summary["T_set_C"] = summary["condition"].map(pol.groupby("condition")["T_set_C"].first())
    out = {}
    for _, s in summary.iterrows():
        w = WORDS[int(s["T_set_C"])]
        g = pol[pol["condition"] == s["condition"]]
        top = g.loc[g["i_A_cm2"].idxmax()]
        out[f"DOneHFR{w}"] = f"{eis.loc[eis['condition'] == s['condition'], 'HFR_ohm_cm2'].mean():.3f}"
        out[f"DOneVcellMax{w}"] = f"{top['V_cell_V']:.3f}"
        out[f"DOneErev{w}"] = f"{s['E_rev_V']:.3f}"
        out[f"DOneEtn{w}"] = f"{s['E_tn_V']:.3f}"
        out[f"DOneEtnSat{w}"] = f"{s['E_tn_sat_V']:.3f}"
        out[f"DOneItn{w}"] = f"{s['i_tn_A_cm2']:.3f}"
        out[f"DOneItnSat{w}"] = f"{s['i_tn_sat_A_cm2']:.3f}"
        out[f"DOneTcell{w}"] = f"{s['T_C']:.1f}"
    out["DOneNpoints"] = f"{len(pol)}"
    out["DOneImaxAcm"] = f"{pol['i_A_cm2'].max():.2f}"
    out["DOneIminAcm"] = f"{pol['i_A_cm2'].min():.3f}"
    return out


def main() -> None:
    values = {**thermo_values(), **d1_values()}
    lines = ["% Auto-generated by scripts/make_macros.py. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in values.items()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(values)} macros to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
