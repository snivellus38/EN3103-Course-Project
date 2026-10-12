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

from elyzer import ohmic, thermo
from elyzer.constants import FARADAY, R_GAS, celsius_to_kelvin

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


MEMBRANE_WORDS = {"NR212": "NRTwoOneTwo", "N115": "NOneOneFive", "N117": "NOneOneSeven"}


def ohmic_values() -> dict[str, str]:
    """DR-12, DR-13, WE-08 and WE-10."""
    kj = R_GAS / 1e3  # E_a/R in K -> kJ/mol
    out = {
        "SpringerEa": f"{ohmic.SPRINGER_EA_R * kj:.2f}",
        "SigmaRefTwentyTwoEighty": f"{ohmic.springer_conductivity(22.0, 353.15):.3f}",
        "SigmaRefFourteenThirty": f"{ohmic.springer_conductivity(14.0, 303.0):.4f}",
        "LambdaVapour": f"{ohmic.LAMBDA_VAPOUR:.0f}",
        "LambdaLiquid": f"{ohmic.LAMBDA_LIQUID:.0f}",
        "EaLitMin": f"{min(ohmic.ACTIVATION_ENERGY_KJ.values()):.1f}",
        "EaLitMax": f"{max(ohmic.ACTIVATION_ENERGY_KJ.values()):.0f}",
        # DR-13 numerical checks: ionomer fraction 0.3 (catalyst layer), gas fraction 0.3
        "BruggemanThirty": f"{ohmic.bruggeman_conductivity(1.0, 0.3):.3f}",
        "BruggemanSeventy": f"{ohmic.bruggeman_conductivity(1.0, 0.7):.3f}",
        "MaxwellThirty": f"{ohmic.maxwell_conductivity(1.0, 0.3):.3f}",
    }
    # WE-08: membranes at 2 A/cm², liquid-equilibrated (λ = 22)
    i = 2.0
    eta = {}
    for mem, word in MEMBRANE_WORDS.items():
        L = ohmic.NAFION_THICKNESS_UM[mem]
        out[f"Thick{word}"] = f"{L:g}"
        for t_c, t_word in ((60.0, "Sixty"), (80.0, "Eighty")):
            r = ohmic.membrane_asr(L, ohmic.LAMBDA_LIQUID, celsius_to_kelvin(t_c))
            eta[mem, t_c] = ohmic.ohmic_overpotential(i, r)
            out[f"Asr{word}{t_word}"] = f"{r:.4f}"
            out[f"EtaOhm{word}{t_word}"] = f"{1e3 * eta[mem, t_c]:.0f}"
    for t_c, t_word in ((60.0, "Sixty"), (80.0, "Eighty")):
        out[f"EtaOhmSaving{t_word}"] = f"{1e3 * (eta['N117', t_c] - eta['NR212', t_c]):.0f}"
        out[f"OhmicHeatNOneOneSeven{t_word}"] = f"{i * eta['N117', t_c]:.2f}"
    dry_wet = ohmic.springer_conductivity(ohmic.LAMBDA_LIQUID, 333.15) / ohmic.springer_conductivity(
        ohmic.LAMBDA_VAPOUR, 333.15)
    out["DryWetAsrRatio"] = f"{dry_wet:.2f}"
    out["CrossoverRatio"] = f"{ohmic.NAFION_THICKNESS_UM['N117'] / ohmic.NAFION_THICKNESS_UM['NR212']:.1f}"

    # WE-10: D1 HFR
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    T, hfr = celsius_to_kelvin(eis["T_C"].to_numpy()), eis["HFR_ohm_cm2"].to_numpy()
    res = ohmic.analyse_hfr(T, hfr)
    fit = res.springer
    r_mem = fit.value("r_mem_ref")
    spread = eis.groupby("T_set_C")["HFR_ohm_cm2"].agg(lambda s: (s.max() - s.min()) / s.mean())
    out["DOneNimpedance"] = f"{len(eis)}"
    out["DOneHFRSpreadMax"] = f"{100 * spread.max():.1f}"
    bounds = {}
    for t_set, g in eis.groupby("T_set_C"):
        w = WORDS[int(t_set)]
        Tm, hm = celsius_to_kelvin(g["T_C"].mean()), g["HFR_ohm_cm2"].mean()
        for lam in (ohmic.LAMBDA_VAPOUR, ohmic.LAMBDA_LIQUID):
            bounds[w, lam] = ohmic.equivalent_thickness(hm, lam, Tm)
        out[f"MemShare{w}"] = f"{100 * fit.membrane_asr(Tm) / hm:.0f}"
        out[f"NominalAsrWet{w}"] = f"{ohmic.membrane_asr(127.0, ohmic.LAMBDA_LIQUID, Tm):.3f}"
        out[f"NominalAsrDry{w}"] = f"{ohmic.membrane_asr(127.0, ohmic.LAMBDA_VAPOUR, Tm):.3f}"
    for lam, lam_word in ((ohmic.LAMBDA_VAPOUR, "Fourteen"), (ohmic.LAMBDA_LIQUID, "TwentyTwo")):
        out[f"LallMin{lam_word}"] = f"{min(v for (w, l), v in bounds.items() if l == lam):.0f}"
        out[f"LallMax{lam_word}"] = f"{max(v for (w, l), v in bounds.items() if l == lam):.0f}"
    out["SplitRmem"] = f"{r_mem:.3f}"
    out["SplitRmemU"] = f"{fit.half_width('r_mem_ref'):.3f}"
    out["SplitRx"] = f"{fit.value('r_rest'):.3f}"
    out["SplitRxU"] = f"{fit.half_width('r_rest'):.3f}"
    out["SplitRms"] = f"{1e3 * fit.rms:.2f}"
    out["SplitCorr"] = f"{fit.correlation()[0, 1]:.3f}"
    out["SplitDof"] = f"{fit.dof}"
    for name, word in (("Meier & Eigenberger 2004", "Low"), ("Weber & Newman 2004", "High")):
        f = ohmic.fit_hfr_temperature(T, hfr, ohmic.activation_temperature(ohmic.ACTIVATION_ENERGY_KJ[name]))
        out[f"SplitRxEa{word}"] = f"{f.value('r_rest'):.3f}"
    for column, word in (("T_an_in_C", "Inlet"), ("T_an_out_C", "Outlet")):
        f = ohmic.fit_hfr_temperature(celsius_to_kelvin(eis[column].to_numpy()), hfr)
        out[f"SplitRxT{word}"] = f"{f.value('r_rest'):.3f}"
    free = res.free
    corr = np.abs(free.correlation()[np.triu_indices(3, 1)])
    out["FreeEa"] = f"{free.ea_r * kj:.1f}"
    out["FreeEaSE"] = f"{free.stderr('ea_r') * kj:.1f}"
    out["FreeRx"] = f"{free.value('r_rest'):.3f}"
    out["FreeRxSE"] = f"{free.stderr('r_rest'):.3f}"
    out["FreeCorrMin"] = f"{np.floor(corr.min() * 1e4) / 1e4:.4f}"
    lo, hi = res.ea_r_interval
    out["ProfileEaLow"] = f"{lo * kj:.1f}"
    out["ProfileEaHigh"] = f"{hi * kj:.1f}"
    out["EaZeroRest"] = f"{res.ea_r_zero_rest * kj:.1f}"
    adm_lo, adm_hi = res.admissible()
    f_hi = ohmic.fit_hfr_temperature(T, hfr, adm_hi)
    f_lo = ohmic.fit_hfr_temperature(T, hfr, adm_lo)
    out["AdmissibleRxMax"] = f"{f_hi.value('r_rest'):.3f}"
    for lam, lam_word in ((ohmic.LAMBDA_VAPOUR, "Fourteen"), (ohmic.LAMBDA_LIQUID, "TwentyTwo")):
        out[f"Leq{lam_word}"] = f"{ohmic.equivalent_thickness(r_mem, lam, ohmic.SPRINGER_T_REF):.0f}"
        out[f"LeqMin{lam_word}"] = f"{ohmic.equivalent_thickness(f_hi.value('r_mem_ref'), lam, ohmic.SPRINGER_T_REF):.0f}"
        out[f"LeqMax{lam_word}"] = f"{ohmic.equivalent_thickness(f_lo.value('r_mem_ref'), lam, ohmic.SPRINGER_T_REF):.0f}"
    for L, word in ((127.0, "Nominal"), (ohmic.NAFION_THICKNESS_UM["N117"], "NOneOneSeven")):
        out[f"LambdaFor{word}"] = f"{ohmic.implied_water_content(r_mem, L, ohmic.SPRINGER_T_REF):.1f}"
        out[f"LambdaFor{word}Min"] = f"{ohmic.implied_water_content(f_lo.value('r_mem_ref'), L, ohmic.SPRINGER_T_REF):.1f}"
        out[f"LambdaFor{word}Max"] = f"{ohmic.implied_water_content(f_hi.value('r_mem_ref'), L, ohmic.SPRINGER_T_REF):.1f}"
    return out


def main() -> None:
    values = {**thermo_values(), **d1_values(), **ohmic_values()}
    lines = ["% Auto-generated by scripts/make_macros.py. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in values.items()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(values)} macros to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
