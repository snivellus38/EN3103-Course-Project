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

from elyzer import (benchmarks, cell_model, datasets, decomposition, efficiency, energy, fitting, ground_truth,
                    heat_balance, identifiability, impedance, insilico, kinetics, mass_transport, ohmic, pressure, thermo)
from elyzer.constants import FARADAY, M_H2, R_GAS, celsius_to_kelvin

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
        "EtnSlopeStd": f"{1e3 * (thermo.heat_capacity('H2', T0) + 0.5 * thermo.heat_capacity('O2', T0) - thermo.heat_capacity('H2O(l)', T0)) / thermo.NF:.2f}",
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
        # WE-01: steam against liquid water at 25 °C; WE-04: the solid oxide cell at 800 °C, 1.1 V and 1 A/cm²
        "EtnLiquidSteamDiff": f"{thermo.thermoneutral_voltage(T0) - thermo.thermoneutral_voltage(T0, 'gas'):.3f}",
        "ErevLiquidSteamDiff": f"{thermo.reversible_voltage_standard(T0) - thermo.reversible_voltage_standard(T0, 'gas'):.3f}",
        "HvapStd": f"{thermo.vaporisation_enthalpy(T0) / 1e3:.1f}",
        "SoecWindow": f"{thermo.reversible_heat_voltage(T_soec, 'gas'):.3f}",
        "SoecHeatOneOne": f"{float(thermo.heat_flux(1.1, 1.0, thermo.thermoneutral_voltage(T_soec, 'gas'))):.2f}",
        "SoecHeatAbsorbed": f"{-float(thermo.heat_flux(1.1, 1.0, thermo.thermoneutral_voltage(T_soec, 'gas'))):.2f}",
        "JanafDevMax": f"{janaf_deviation_max():.2f}",
    }


def janaf_deviation_max() -> float:
    """Largest deviation of the Shomate voltages from the NIST-JANAF formation data of table T-02, mV."""
    from make_tables import JANAF  # the reference values of T-02 (scripts/ is on the path when run as a script)

    worst = 0.0
    for _, water, T, dfh, dfg in JANAF:
        worst = max(worst, abs(1e3 * (thermo.reversible_voltage_standard(T, water) + dfg / thermo.NF)),
                    abs(1e3 * (thermo.thermoneutral_voltage(T, water) + dfh / thermo.NF)))
    return worst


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


D9 = ROOT / "data" / "digitized" / "D9"
TAFEL_I_MAX = 0.21  # A/cm², upper end of the D1 Tafel fits (scripts/make_figures.py)


def sci(x: float, digits: int = 2) -> str:
    """Number for siunitx in e-notation, e.g. 5.7e-8."""
    return f"{x:.{digits - 1}e}".replace("e-0", "e-").replace("e+0", "e")


def kinetics_values() -> dict[str, str]:
    """DR-08 to DR-11, WE-05 and WE-06."""
    T80 = 353.15
    out = {
        "TafelSlopeHalfTwentyFive": f"{1e3 * kinetics.tafel_slope(0.5, 298.15):.0f}",
        "TafelSlopeOneHalfTwentyFive": f"{1e3 * kinetics.mechanism_tafel_slope(1, 298.15):.0f}",
        "TafelSlopeTwoTwentyFive": f"{1e3 * kinetics.mechanism_tafel_slope(2, 298.15, chemical=True):.0f}",
        "TafelSlopeHalfEighty": f"{1e3 * kinetics.tafel_slope(0.5, T80):.0f}",
        "RTFEighty": f"{1e3 * kinetics.thermal_voltage(T80):.2f}",
        "RTSixtyKJ": f"{R_GAS * 333.15 / 1e3:.1f}",
        "TafelSlopeRiseThirtyEightyPct": f"{100 * (T80 / 303.15 - 1):.1f}",
    }
    # D9 reanalysis
    kin = datasets.load_d9_kinetics(D9)
    pub = datasets.load_d9_exchange_current(D9)
    lines = pd.read_csv(D9 / "D9_fig11_tafel_lines.csv")
    t = kinetics.d9_half_cell_kinetics(kin)
    oer_pub = pub[pub["electrode"] == "anode"].sort_values("T_K")
    her_pub = pub[pub["electrode"] == "cathode"].sort_values("T_K")
    r80 = t[t["T_C"] == 80.0].iloc[0]
    out.update({
        "DNineBoerMin": f"{1e3 * t['b_oer_V_dec'].min():.1f}",
        "DNineBoerMax": f"{1e3 * t['b_oer_V_dec'].max():.1f}",
        "DNineBoerEighty": f"{1e3 * r80['b_oer_V_dec']:.1f}",
        "DNineBoerEightyU": f"{1e3 * r80['b_oer_hw']:.1f}",
        "DNineBlineMin": f"{1e3 * lines['b_V_dec'].min():.1f}",
        "DNineBlineMax": f"{1e3 * lines['b_V_dec'].max():.1f}",
        "DNineBdiffPctMax": f"{100 * np.max(t['b_oer_V_dec'].to_numpy() / lines.sort_values('T_C')['b_V_dec'].to_numpy() - 1):.1f}",
        "DNineIoerEighty": sci(r80["i0_oer_A_cm2"]),
        "DNineIoerPubEighty": sci(float(oer_pub["i0_A_cm2"].iloc[-1])),
        "DNineIoerPubThirty": sci(float(oer_pub["i0_A_cm2"].iloc[0])),
        "DNineIoerRatioMin": f"{(t['i0_oer_A_cm2'] / oer_pub['i0_A_cm2'].to_numpy()).min():.2f}",
        "DNineIoerRatioMax": f"{(t['i0_oer_A_cm2'] / oer_pub['i0_A_cm2'].to_numpy()).max():.2f}",
        "DNineIherEighty": f"{r80['i0_her_A_cm2']:.3f}",
        "DNineIherThirty": f"{t['i0_her_A_cm2'].iloc[0]:.3f}",
        "DNineIherReproPct": f"{100 * np.max(np.abs(t['i0_her_A_cm2'].to_numpy() / her_pub['i0_A_cm2'].to_numpy() - 1)):.2f}",
        "DNineAlphaThirty": f"{kinetics.transfer_coefficient(t['b_oer_V_dec'].iloc[0], 303.15):.2f}",
        "DNineAlphaEighty": f"{kinetics.transfer_coefficient(r80['b_oer_V_dec'], T80):.2f}",
        "DNineBcellEighty": f"{1e3 * r80['b_cell_V_dec']:.1f}",
        "DNineIcellEighty": sci(r80["i0_cell_A_cm2"]),
        "DNineSplitDbMin": f"{1e3 * (t['b_cell_V_dec'] - t['b_oer_V_dec']).min():.1f}",
        "DNineSplitDbMax": f"{1e3 * (t['b_cell_V_dec'] - t['b_oer_V_dec']).max():.1f}",
        "DNineSplitRatioMin": f"{(t['i0_cell_A_cm2'] / t['i0_oer_A_cm2']).min():.0f}",
        "DNineSplitRatioMax": f"{(t['i0_cell_A_cm2'] / t['i0_oer_A_cm2']).max():.0f}",
        "DNineHerTenthMin": f"{1e3 * t['eta_her_at_max_V'].min():.1f}",
        "DNineHerTenthMax": f"{1e3 * t['eta_her_at_max_V'].max():.1f}",
    })
    fits = {
        "EaOer": kinetics.fit_arrhenius(oer_pub["T_K"], oer_pub["i0_A_cm2"], oer_pub["i0_err_A_cm2"]),
        "EaOerRe": kinetics.fit_arrhenius(t["T_K"], t["i0_oer_A_cm2"]),
        "EaHer": kinetics.fit_arrhenius(her_pub["T_K"], her_pub["i0_A_cm2"]),
        "EaHerW": kinetics.fit_arrhenius(her_pub["T_K"], her_pub["i0_A_cm2"], her_pub["i0_err_A_cm2"]),
    }
    for key, fit in fits.items():
        out[f"DNine{key}"] = f"{fit.ea / 1e3:.1f}"
        out[f"DNine{key}U"] = f"{fit.ea_hw / 1e3:.1f}"
    out["DNineIinfOer"] = f"{1e3 * fits['EaOer'].i0_infinite_T:.1f}"
    out["DNineIinfHerW"] = f"{fits['EaHerW'].i0_infinite_T:.1f}"

    # D1: HFR-free overpotential and Tafel fits
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    pts = kinetics.d1_kinetic_overpotential(pol, eis)
    main = kinetics.tafel_table(pts, "T_set_C", TAFEL_I_MAX).set_index("T_set_C")
    out["DOneTafelImax"] = f"{TAFEL_I_MAX:.2f}"
    out["DOneTafelN"] = f"{int(main['n'].iloc[0])}"
    out["DOneTafelRmsMax"] = f"{1e3 * main['rms_V'].max():.1f}"
    for t_set, word in WORDS.items():
        r = main.loc[t_set]
        out[f"DOneB{word}"] = f"{1e3 * r['b_V_dec']:.0f}"
        out[f"DOneB{word}U"] = f"{1e3 * r['b_hw_V_dec']:.0f}"
        out[f"DOneIo{word}"] = sci(r["i0_A_cm2"])
        out[f"DOneIo{word}U"] = f"{r['log10_i0_hw']:.1f}"
        g = pts[pts["T_set_C"] == t_set].sort_values("i_A_cm2")
        out[f"DOneEtaTenth{word}"] = f"{1e3 * np.interp(0.1, g['i_A_cm2'], g['eta_V']):.0f}"
        # what the Tafel line misses at the highest current density
        top = g.iloc[-1]
        tafel_top = kinetics.overpotential_tafel(top["i_A_cm2"], r["i0_A_cm2"], r["b_V_dec"])
        out[f"DOneTafelExcess{word}"] = f"{1e3 * (top['eta_V'] - tafel_top):.0f}"
    for i_max, word in ((0.1, "Low"), (0.3, "High")):
        r = kinetics.tafel_table(pts, "T_set_C", i_max).set_index("T_set_C").loc[60]
        out[f"DOneBSixty{word}"] = f"{1e3 * r['b_V_dec']:.0f}"
        out[f"DOneIoSixty{word}"] = sci(r["i0_A_cm2"])
        out[f"DOneTafelN{word}"] = f"{int(r['n'])}"

    # WE-05: approximations at 80 °C with the D9 parameters
    for name, (i0, aa, ac) in we05_parameters(t).items():
        for i, iw in ((0.1, "Tenth"), (1.0, "One"), (2.0, "Two")):
            exact = kinetics.overpotential_bv(i, i0, aa, ac, T80)
            tafel = kinetics.overpotential_tafel(i, i0, kinetics.tafel_slope(aa, T80))
            out[f"WEFive{name}Bv{iw}"] = f"{1e3 * exact:.1f}"
            out[f"WEFive{name}Tafel{iw}"] = f"{1e3 * tafel:.1f}"
            if name == "Her":
                out[f"WEFiveHerLin{iw}"] = f"{1e3 * kinetics.overpotential_linear(i, i0, aa + ac, T80):.1f}"
    out["WEFiveOerAlphaA"] = f"{we05_parameters(t)['Oer'][1]:.2f}"
    return out


def we05_parameters(t: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    """(i0, alpha_a, alpha_c) at 80 °C: the D9 OER from its Tafel fit (alpha_c = 0.5 assumed; it
    does not matter at these current densities) and the D9 HER with alpha_a = alpha_c = 0.5."""
    r80 = t[t["T_C"] == 80.0].iloc[0]
    return {"Oer": (float(r80["i0_oer_A_cm2"]), float(kinetics.transfer_coefficient(r80["b_oer_V_dec"], 353.15)), 0.5),
            "Her": (float(r80["i0_her_A_cm2"]), 0.5, 0.5)}


def d9_values() -> dict[str, str]:
    """Validation of the D9 extraction (data/digitized/D9/LOG.md)."""
    pol = datasets.load_d9_polarization(D9)
    residual = pol["V_cell_V"] - (pol["U_anode_V"] - pol["U_cathode_V"])
    anode_4A = pd.read_csv(D9 / "D9_fig10b_hfr_anode_4A.csv")
    t = kinetics.d9_half_cell_kinetics(datasets.load_d9_kinetics(D9))
    i0_oer = float(t.loc[t["T_C"] == 80.0, "i0_oer_A_cm2"].iloc[0])
    return {
        "DNineImin": f"{pol['i_A_cm2'].min():.3f}",
        "DNineImax": f"{pol['i_A_cm2'].max():.0f}",
        "DNineOerLogLow": f"{np.log10(pol['i_A_cm2'].min() / i0_oer):.1f}",
        "DNineOerLogHigh": f"{np.log10(pol['i_A_cm2'].max() / i0_oer):.1f}",
        "DNineSteps": f"{len(pol)}",
        "DNineIdentityMaxMV": f"{1e3 * residual.abs().max():.2f}",
        "DNineHfrAnodeMean": f"{anode_4A['y'].mean():.2f}",
    }


def _range(out: dict[str, str], key: str, values, fmt: str) -> None:
    out[f"{key}Min"] = format(min(values), fmt)
    out[f"{key}Max"] = format(max(values), fmt)


def mass_transport_values() -> dict[str, str]:
    """DR-14 and WE-11: the D1 and D9 remainders after the Tafel extrapolation."""
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    out: dict[str, str] = {"MtTafelImaxNine": f"{mass_transport.D9_TAFEL_RANGE[1]:.1f}"}
    rems = mass_transport.d1_remainders(pol, eis)
    slopes, prefactors, i_cs, line_share = [], [], [], []
    at = {k: [] for k in ("Half", "One", "Two", "HalfU", "OneU", "TwoU")}
    for t_set, rem in rems.items():
        w = WORDS[t_set]
        fits = mass_transport.compare_forms(rem)
        table = mass_transport.selection_table(fits).set_index("form")
        for form, fw in (("linear", "Lin"), ("saturating", "Sat")):
            out[f"DOneMtW{fw}{w}"] = f"{table.loc[form, 'w_aicc']:.2f}"
            out[f"DOneMtWbic{fw}{w}"] = f"{table.loc[form, 'w_bic']:.2f}"
        # measured remainder at 0.5 and 1 A/cm² (interpolated) and at the last point (2 A/cm²)
        for i, iw in ((0.5, "Half"), (1.0, "One"), (rem.i[-1], "Two")):
            out[f"DOneMt{iw}{w}"] = f"{1e3 * rem.value_at(i):.0f}"
            out[f"DOneMt{iw}{w}U"] = f"{1e3 * rem.prediction_uncertainty(i):.0f}"
            at[iw].append(1e3 * rem.value_at(i))
            at[f"{iw}U"].append(1e3 * rem.prediction_uncertainty(i))
        s2 = rem.line.rms**2 * (rem.line.dof + 2) / rem.line.dof
        line_share.append(rem.line_uncertainty(rem.i[-1]) ** 2 / (s2 + rem.line_uncertainty(rem.i[-1]) ** 2))
        slopes.append(1e3 * fits["linear"].s)
        prefactors.append(1e3 * fits["saturating"].prefactor)
        i_cs.append(fits["saturating"].characteristic_current)
        out[f"DOneMtRmsLin{w}"] = f"{1e3 * fits['linear'].rms:.1f}"
        out[f"DOneMtRmsSat{w}"] = f"{1e3 * fits['saturating'].rms:.1f}"
    for key, values in at.items():
        _range(out, f"DOneMt{key}", values, ".0f")
    _range(out, "DOneMtSlope", slopes, ".0f")
    _range(out, "DOneMtCsat", prefactors, ".0f")
    _range(out, "DOneMtIc", i_cs, ".1f")
    out["DOneMtLineSharePct"] = f"{100 * min(line_share):.0f}"
    out["DOneMtNfit"] = f"{int(rems[60].above.sum())}"
    # sensitivity to the Tafel range and to the HFR treatment
    for i_max, word in ((0.1, "Low"), (0.3, "High")):
        alt = mass_transport.d1_remainders(pol, eis, i_max)
        _range(out, f"DOneMtTwo{word}", [1e3 * r.values[-1] for r in alt.values()], ".0f")
    interp = mass_transport.d1_remainders(pol, eis, hfr="interpolated")
    out["DOneMtHfrInterpMax"] = f"{max(abs(1e3 * (interp[t].values[-1] - rems[t].values[-1])) for t in rems):.1f}"
    # prefactors of the mechanisms at 60 °C (DR-14)
    T60 = celsius_to_kelvin(pol.loc[pol["T_set_C"] == 60, "T_C"].mean())
    b60 = kinetics.tafel_table(kinetics.d1_kinetic_overpotential(pol, eis), "T_set_C",
                               mass_transport.D1_TAFEL_MAX).set_index("T_set_C").loc[60, "b_V_dec"]
    vt = R_GAS * T60 / FARADAY
    out["MtRTFourF"] = f"{1e3 * vt / 4:.1f}"
    out["MtRTTwoF"] = f"{1e3 * vt / 2:.1f}"
    out["MtCoverageSixty"] = f"{1e3 * b60 / np.log(10):.0f}"
    out["MtDepletionSixty"] = f"{1e3 * (vt / 2 + b60 / np.log(10)):.0f}"
    out["MtSsSlopeSixty"] = f"{1e3 * np.log(10) * vt / 4:.1f}"

    # D9: the cell and its half-cells
    over = mass_transport.d9_overpotentials(datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True))
    t9 = kinetics.d9_half_cell_kinetics(datasets.load_d9_kinetics(D9)).set_index("T_C")
    keys = ("Bcell", "CellTwo", "CellFour", "CellFourU", "AnodeFour", "CathFour", "EtaCFour", "HerBvFour",
            "WsatLow", "CsatLow")
    acc: dict[str, list[float]] = {k: [] for k in keys}
    for T_C, rems9 in mass_transport.d9_remainders(over).items():
        cell = rems9["cell"]
        acc["Bcell"].append(1e3 * cell.line.b)
        acc["CellTwo"].append(1e3 * cell.value_at(2.0))
        acc["CellFour"].append(1e3 * cell.values[-1])
        acc["CellFourU"].append(1e3 * cell.prediction_uncertainty(cell.i[-1]))
        acc["AnodeFour"].append(1e3 * rems9["anode"].values[-1])
        acc["CathFour"].append(1e3 * mass_transport.cathode_share(rems9)[-1])
        acc["EtaCFour"].append(1e3 * over.loc[over["T_C"] == T_C, "eta_cathode_V"].iloc[-1])
        acc["HerBvFour"].append(1e3 * kinetics.overpotential_bv(4.0, t9.loc[T_C, "i0_her_A_cm2"], 0.5, 0.5,
                                                                 celsius_to_kelvin(T_C)))
        fits = mass_transport.compare_forms(cell)
        table = mass_transport.selection_table(fits).set_index("form")
        if T_C < 75:
            acc["WsatLow"].append(table.loc["saturating", "w_aicc"])
            acc["CsatLow"].append(1e3 * fits["saturating"].prefactor)
        else:
            for form, fw in (("linear", "Lin"), ("pole", "Pole"), ("saturating", "Sat")):
                out[f"DNineMtW{fw}Eighty"] = f"{table.loc[form, 'w_aicc']:.2f}"
            out["DNineMtIcPoleEighty"] = f"{fits['pole'].characteristic_current:.0f}"
    for key, fmt in (("Bcell", ".1f"), ("CellTwo", ".0f"), ("CellFour", ".0f"), ("CellFourU", ".0f"),
                     ("AnodeFour", ".0f"), ("CathFour", ".0f"), ("EtaCFour", ".0f"), ("HerBvFour", ".0f"),
                     ("CsatLow", ".0f")):
        _range(out, f"DNineMt{key}", acc[key], fmt)
    out["DNineMtWsatLowMin"] = f"{np.floor(100 * min(acc['WsatLow'])) / 100:.2f}"
    # agreement of the 4 A/cm² resistances (Fig. 10) with the trend of Fig. 7
    h7 = datasets.load_d9_hfr(D9)
    h4 = datasets.load_d9_hfr(D9, with_4A=True)
    dev = []
    for T_C, g in h7.groupby("T_C"):
        g = g.sort_values("i_A_cm2")
        last, prev = g.iloc[-1], g.iloc[-2]
        for col in ("HFR_cathode_ohm_cm2", "HFR_anode_ohm_cm2"):
            extrap = last[col] + (last[col] - prev[col]) / (last["i_A_cm2"] - prev["i_A_cm2"]) * (4.0 - last["i_A_cm2"])
            measured = h4[(h4["T_C"] == T_C) & (h4["i_A_cm2"] == 4.0)][col].item()
            dev.append(abs(measured - extrap))
    out["DNineHfrFourDevMax"] = f"{1e3 * max(dev):.1f}"
    out["DNineHfrSumDevMax"] = f"{1e3 * np.max(np.abs(h7['HFR_ohm_cm2'] - h7['HFR_anode_ohm_cm2'] - h7['HFR_cathode_ohm_cm2'])):.3f}"
    return out


def _gamma(value: float) -> str:
    """Collinearity index in math mode."""
    if not np.isfinite(value):
        return r"\infty"
    if value < 100:
        return f"{value:.0f}" if value >= 10 else f"{value:.1f}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}" if value >= 1e4 else f"{value:.0f}"


def identifiability_values() -> dict[str, str]:
    """ID-1 (DR-17): collinearity indices of table T-04."""
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    table = identifiability.id1_table(pol, eis, datasets.load_d9_kinetics(D9)).set_index("case")
    words = {"two_tafel": "TwoTafel", "tafel": "Tafel", "ohmic_mt": "OhmicMt", "her_linear": "HerLinear",
             "tafel_supersaturation": "TafelSs", "hfr_split": "HfrSplit"}
    out = {"IdIstarMilli": f"{1e3 * identifiability.ID1_ISTAR:g}"}
    for case, w in words.items():
        out[f"IdGamma{w}"] = _gamma(table.loc[case, "gamma"])
        if np.isfinite(table.loc[case, "gamma_sep"]):
            out[f"IdGamma{w}Sep"] = _gamma(table.loc[case, "gamma_sep"])
    # decades between the D1 Tafel range and log10 i0 at 60 °C
    pts = kinetics.d1_kinetic_overpotential(pol, eis)
    g = pts[(pts["T_set_C"] == 60) & (pts["i_A_cm2"] <= mass_transport.D1_TAFEL_MAX)]
    fit = kinetics.fit_tafel(g["i_A_cm2"], g["eta_V"])
    out["DOneTafelDecadesSixty"] = f"{np.log10(g['i_A_cm2']).mean() - fit.log10_i0:.1f}"
    return out


R_OHM_GRID = np.linspace(0.0, 0.3, 121)  # Ω cm², profile grid of R_Ω (report §4.7, F-12)


def decomposition_values() -> dict[str, str]:
    """Module E, slice 3a: the fitting protocols on D1 (ID-3 for the ohmic resistance)."""
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    data = cell_model.d1_fit_data(pol, eis)
    hfr = data.groupby("curve")["HFR_ohm_cm2"].mean()
    per_curve, glob = fitting.protocol_fits(data)
    out: dict[str, str] = {"DecTref": f"{cell_model.T_REF_GLOBAL - 273.15:.0f}"}
    acc: dict[str, list[float]] = {}

    def add(key, value):
        acc.setdefault(key, []).append(value)

    for c, w in WORDS.items():
        r1a, r1b, r2a, r2b = (per_curve[k][c] for k in ("1a", "1b", "2a", "2b"))
        out[f"DecOneaR{w}"] = f"{r1a.value('R_ohm'):.3f}"
        out[f"DecOneaR{w}U"] = f"{r1a.half_width('R_ohm'):.3f}"
        out[f"DecOnebR{w}"] = f"{r1b.value('R_ohm'):.3f}"
        out[f"DecOnebR{w}U"] = f"{r1b.half_width('R_ohm'):.3f}"
        prof = fitting.profile(r1b, fitting.curve_data(data, c), "R_ohm", grid=R_OHM_GRID)
        out[f"DecOnebProfLow{w}"] = f"{prof.interval[0]:.3f}"
        out[f"DecOnebProfHigh{w}"] = f"{prof.interval[1]:.3f}"
        add("OneaRU", r1a.half_width("R_ohm"))
        add("OneaBias", 1e3 * (r1a.value("R_ohm") - hfr[c]))
        add("OneaBiasPct", 100 * (r1a.value("R_ohm") / hfr[c] - 1))
        add("OnebBias", 1e3 * (hfr[c] - r1b.value("R_ohm")))
        add("OneaRms", 1e3 * r1a.rms)
        add("OnebRms", 1e3 * r1b.rms)
        add("OnebDaicc", r1a.criteria.aicc - r1b.criteria.aicc)
        add("OnebB", 1e3 * r1b.value("b"))
        add("OneaGamma", r1a.collinearity())
        add("OnebGamma", r1b.collinearity())
        add("OnebMtTop", 1e3 * r1b.contributions(fitting.curve_data(data, c))["transport_V"].iloc[-1])
        add("TwoaB", 1e3 * r2a.value("b"))
        add("TwoaRmt", 1e3 * r2a.value("R_mt"))
        add("TwoaRms", 1e3 * r2a.rms)
        add("TwobB", 1e3 * r2b.value("b"))
        add("TwobRms", 1e3 * r2b.rms)
        add("TwobCorr", r2b.max_correlation())
        add("TwobLogIoU", r2b.half_width("log10_i0"))
        add("TwobGamma", r2b.collinearity())
        add("ThreedBias", 1e3 * (glob["3d"].value(f"R_ohm[{c}]") - hfr[c]))
    fmt = {"OneaRU": ".3f", "OneaBias": ".0f", "OneaBiasPct": ".0f", "OnebBias": ".0f", "OneaRms": ".1f",
           "OnebRms": ".1f", "OnebDaicc": ".0f", "OnebB": ".0f", "OneaGamma": ".0f", "OnebGamma": ".0f",
           "OnebMtTop": ".0f", "TwoaB": ".0f", "TwoaRmt": ".0f", "TwoaRms": ".1f", "TwobB": ".0f", "TwobRms": ".1f",
           "TwobLogIoU": ".1f", "TwobGamma": ".0f", "ThreedBias": ".0f"}
    for key, f in fmt.items():
        _range(out, f"Dec{key}", acc[key], f)
    out["DecTwobCorrMin"] = f"{np.floor(1e4 * min(acc['TwobCorr'])) / 1e4:.4f}"
    # global fits (protocol 3)
    g3a, g3b, g3c, g3d, g3e = (glob[k] for k in ("3a", "3b", "3c", "3d", "3e"))
    out["DecThreeaB"] = f"{1e3 * g3a.value('b'):.0f}"
    out["DecThreeaBU"] = f"{1e3 * g3a.half_width('b'):.0f}"
    out["DecThreeaEa"] = f"{g3a.value('Ea_kJ'):.0f}"
    out["DecThreeaEaU"] = f"{g3a.half_width('Ea_kJ'):.0f}"
    out["DecThreeaRmt"] = f"{1e3 * g3a.value('R_mt'):.0f}"
    out["DecThreeaRmtU"] = f"{1e3 * g3a.half_width('R_mt'):.0f}"
    out["DecThreeaRms"] = f"{1e3 * g3a.rms:.1f}"
    out["DecThreebAlpha"] = f"{g3b.value('alpha'):.2f}"
    out["DecThreebAlphaU"] = f"{g3b.half_width('alpha'):.2f}"
    out["DecThreebEa"] = f"{g3b.value('Ea_kJ'):.0f}"
    out["DecThreebEaU"] = f"{g3b.half_width('Ea_kJ'):.0f}"
    out["DecThreebRms"] = f"{1e3 * g3b.rms:.1f}"
    out["DecThreeDaicc"] = f"{g3b.criteria.aicc - g3a.criteria.aicc:.1f}"
    out["DecThreecEa"] = f"{g3c.value('Ea_kJ'):.0f}"
    out["DecThreecEaU"] = f"{g3c.half_width('Ea_kJ'):.0f}"
    out["DecThreecCorr"] = f"{np.floor(1e4 * g3c.max_correlation()) / 1e4:.4f}"
    out["DecThreecRms"] = f"{1e3 * g3c.rms:.1f}"
    out["DecThreedRms"] = f"{1e3 * g3d.rms:.1f}"
    out["DecThreeeRU"] = f"{max(g3e.half_width(f'R_ohm[{c}]') for c in WORDS):.3f}"
    out["DecThreeeRms"] = f"{1e3 * g3e.rms:.1f}"
    return out


RESULTS = ROOT / "report" / "results"


def _pct(x: float) -> str:
    return f"{100 * x:.0f}"


def insilico_values() -> dict[str, str]:
    """ID-2 (slice 3b): settings and results of the in-silico study (scripts/run_insilico.py) and the
    scatter of the D1 points from the raw time series."""
    noise = pd.read_csv(PROCESSED / "D1_point_noise.csv")
    s = pd.read_csv(RESULTS / "ID2_summary.csv")
    truth = pd.read_csv(RESULTS / "ID2_truth.csv").iloc[0]
    out = {"DOneNoiseMin": f"{1e3 * noise['se_V'].min():.2f}", "DOneNoiseMax": f"{1e3 * noise['se_V'].max():.2f}",
           "DOneNoiseMean": f"{1e3 * noise['se_V'].mean():.2f}",
           "DOneNoiseCurrentPct": f"{100 * noise['se_I_rel'].median():.2f}"}
    bench = insilico.BENCH
    out.update({"IdTwoSigmaV": f"{1e3 * bench.sigma_V:g}", "IdTwoCurrentPct": f"{100 * bench.current_rel:g}",
                "IdTwoTK": f"{bench.T_K:g}", "IdTwoHfrPct": f"{100 * bench.hfr_rel:g}",
                "IdTwoTarget": f"{insilico.I_TARGET:g}", "IdTwoExtraStarts": f"{insilico.FIT_STARTS - 1}"})
    a, b = s[s["part"] == "A"], s[s["part"] == "B"]
    out["IdTwoNA"] = f"{int(a['n'].iloc[0])}"
    out["IdTwoNB"] = f"{int(b['n'].iloc[0])}"
    lo, hi = insilico.coverage_interval(round(0.95 * int(a["n"].iloc[0])), int(a["n"].iloc[0]))
    out["IdTwoWilsonA"] = f"{100 * (hi - lo) / 2:.0f}"
    # the truth (Part B) and its contributions at 1 A/cm² and 60 °C
    out.update({"IdTwoBa": f"{1e3 * truth['b_a']:.1f}", "IdTwoEaA": f"{truth['ea_a_kj']:.0f}",
                "IdTwoIzeroCathode": f"{truth['cathode_i0_60C']:.2f}", "IdTwoEaCathode": f"{truth['cathode_ea_kj']:.1f}",
                "IdTwoRanode": f"{1e3 * truth['r_anode']:.0f}", "IdTwoRmt": f"{1e3 * truth['s_mt']:.0f}",
                "IdTwoIc": f"{1 / truth['q_mt']:.1f}", "IdTwoRohm": f"{truth['R_ohm_60']:.3f}",
                "IdTwoEtaAn": f"{1e3 * truth['eta_anode_1A_60C']:.0f}",
                "IdTwoEtaCat": f"{1e3 * truth['eta_cathode_1A_60C']:.0f}",
                "IdTwoEtaMt": f"{1e3 * truth['eta_transport_1A_60C']:.0f}"})
    # Part A: calibration
    good = a[a["row"].isin(["1a", "2a", "2b", "3a", "3c"])]
    out["IdTwoCalMin"], out["IdTwoCalMax"] = _pct(good["coverage"].min()), _pct(good["coverage"].max())
    one_b = a[a["row"] == "1b"].set_index("quantity")
    out["IdTwoCalOnebMax"] = _pct(max(one_b.loc["R_ohm", "coverage"], one_b.loc["eta_transport", "coverage"]))
    out["IdTwoCalOnebBound"] = _pct(one_b.loc["R_ohm", "undefined"])
    out["IdTwoCalOnebKin"] = _pct(one_b.loc["eta_kinetic", "coverage"])

    # Part B
    def x(design, row, quantity, column, noise="bench"):
        return float(b[(b["design"] == design) & (b["noise"] == noise) & (b["row"] == row)
                       & (b["quantity"] == quantity)][column].iloc[0])

    full = ("1a", "1b", "2a", "2b", "3a", "3c")
    bench_designs = ("i1", "i2", "i4", "n10", "n38")
    out["IdTwoOneaRBias"] = f"{1e3 * x('i2', '1a', 'R_ohm', 'bias'):.0f}"
    out["IdTwoOneaRHw"] = f"{1e3 * x('i2', '1a', 'R_ohm', 'half_width'):.0f}"
    _range(out, "IdTwoOneaRBias", [1e3 * x(d, "1a", "R_ohm", "bias") for d in bench_designs], ".0f")
    out["IdTwoOnebRHwTwo"] = f"{1e3 * x('i2', '1b', 'R_ohm', 'half_width'):.0f}"
    out["IdTwoOnebRRmseTwo"] = f"{1e3 * x('i2', '1b', 'R_ohm', 'rmse'):.0f}"
    out["IdTwoOnebRHwFour"] = f"{1e3 * x('i4', '1b', 'R_ohm', 'half_width'):.0f}"
    out["IdTwoOnebRRmseFour"] = f"{1e3 * x('i4', '1b', 'R_ohm', 'rmse'):.0f}"
    out["IdTwoOnebRCovFour"] = _pct(x("i4", "1b", "R_ohm", "coverage"))
    out["IdTwoHfrRmse"] = f"{1e3 * x('i2', '2a', 'R_ohm', 'rmse'):.1f}"
    act = [1e3 * x(d, r, "eta_act", "bias") for d in bench_designs for r in full]
    out["IdTwoActBiasMin"], out["IdTwoActBiasMax"] = f"{-max(act):.0f}", f"{-min(act):.0f}"  # magnitudes
    out["IdTwoActCovMax"] = _pct(max(x(d, r, "eta_act", "coverage") for d in bench_designs for r in full))
    sat_mt = [1e3 * x(d, r, "eta_mt", "bias") for d in bench_designs for r in ("2b", "3c")]
    _range(out, "IdTwoSatMtBias", sat_mt, ".0f")
    sat_an = [1e3 * x(d, r, "eta_anode", "bias") for d in bench_designs for r in ("2b", "3c")]
    out["IdTwoSatAnBiasMin"], out["IdTwoSatAnBiasMax"] = f"{-max(sat_an):.0f}", f"{-min(sat_an):.0f}"
    lin_mt = [1e3 * x(d, r, "eta_mt", "bias") for d in ("i2",) for r in ("2a", "3a")]
    _range(out, "IdTwoLinMtBias", lin_mt, ".0f")
    for d, word in (("i1", "One"), ("i2", "Two"), ("i4", "Four")):
        out[f"IdTwoLinActBias{word}"] = f"{-1e3 * x(d, '2a', 'eta_act', 'bias'):.0f}"
    for d, word in (("n10", "Ten"), ("i2", "Nineteen"), ("n38", "ThirtyEight")):
        out[f"IdTwoTwobAnCov{word}"] = _pct(x(d, "2b", "eta_anode", "coverage"))
        out[f"IdTwoTwobAnHw{word}"] = f"{1e3 * x(d, '2b', 'eta_anode', 'half_width'):.0f}"
        out[f"IdTwoTwobAnRmse{word}"] = f"{1e3 * x(d, '2b', 'eta_anode', 'rmse'):.0f}"
    h = [x(d, "H", q, "coverage") for d in bench_designs for q in ("eta_anode", "eta_act", "eta_mt")]
    out["IdTwoHCovMin"], out["IdTwoHCovMax"] = _pct(min(h)), _pct(max(h))
    hv = [x(d, "H", q, "coverage", "voltage") for d in ("i2", "i4") for q in ("eta_anode", "eta_act", "eta_mt")]
    out["IdTwoHVCovMin"], out["IdTwoHVCovMax"] = _pct(min(hv)), _pct(max(hv))
    out["IdTwoHActCovFour"] = _pct(x("i4", "H", "eta_act", "coverage"))
    h_rmse = [1e3 * x(d, "H", q, "rmse") for d in bench_designs for q in ("eta_anode", "eta_act", "eta_mt")]
    _range(out, "IdTwoHRmse", h_rmse, ".0f")
    t3 = [abs(1e3 * (x(d, k3, q, "bias") - x(d, k2, q, "bias"))) for d in bench_designs
          for k2, k3 in (("2a", "3a"), ("2b", "3c")) for q in ("eta_anode", "eta_act", "eta_mt")]
    out["IdTwoThreeDiffMax"] = f"{max(t3):.0f}"
    return out


def ground_truth_values() -> dict[str, str]:
    """ID-3 (slice 3c): the D1 protocols on the D9 cell against its HFR and half-cells, and the
    cell-to-cell spread of D2."""
    pol9, hfr9 = datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True)
    data = cell_model.d9_fit_data(pol9, hfr9)
    over = mass_transport.d9_overpotentials(pol9, hfr9)
    fits = ground_truth.d9_protocols(data)
    profs = ground_truth.d9_ohmic_profiles(fits, data)
    rng = ground_truth.d9_hfr_range(data)
    ref = ground_truth.d9_anode_reference(over)
    temps = sorted(fits["1a"])
    out: dict[str, str] = {"DNineGtHfrVarMax": f"{100 * ((rng['max'] - rng['min']) / rng['mean']).max():.0f}"}
    inside = [t for t in temps if profs[("1a", t)].interval[0] <= rng.loc[t, "max"]]
    above = [t for t in temps if t not in inside]
    out["DNineGtOneaInMaxT"] = f"{max(inside)}"
    out["DNineGtOneaAboveMinT"] = f"{min(above)}"
    out["DNineGtOneaExcessMax"] = f"{1e3 * max(fits['1a'][t].value('R_ohm') - rng.loc[t, 'max'] for t in above):.0f}"
    bound = [t for t in temps if fits["1b"][t].at_bound[fits["1b"][t].names.index("R_ohm")]]
    out["DNineGtOnebBoundN"] = f"{len(bound)}"
    out["DNineGtOnebBoundMaxT"] = f"{max(bound)}"
    out["DNineGtOnebHighMax"] = f"{max(profs[('1b', t)].interval[1] for t in bound):.3f}"
    free = [t for t in temps if t not in bound]
    t_free = free[0]
    out["DNineGtOnebFreeT"] = f"{t_free}"
    out["DNineGtOnebFree"] = f"{fits['1b'][t_free].value('R_ohm'):.3f}"
    out["DNineGtOnebFreeHigh"] = f"{profs[('1b', t_free)].interval[1]:.3f}"
    out["DNineGtHfrMinFree"] = f"{rng.loc[t_free, 'min']:.3f}"
    out["DNineGtOnebExcludedN"] = f"{sum(profs[('1b', t)].interval[1] < rng.loc[t, 'min'] for t in temps)}"
    b_anode = 1e3 * ref["b_anode"]
    _range(out, "DNineGtBanode", b_anode, ".1f")
    out["DNineGtBanodeUMax"] = f"{1e3 * ref['b_anode_hw'].max():.1f}"
    for k, word in (("1a", "Onea"), ("2a", "Twoa"), ("2b", "Twob")):
        b = [1e3 * fits[k][t].value("b") for t in temps]
        excess = [bb - b_anode.loc[float(t)] for bb, t in zip(b, temps)]
        _range(out, f"DNineGtB{word}", b, ".0f")
        _range(out, f"DNineGtExcess{word}", excess, ".0f")
    two_b_excluded = sum(1e3 * (fits["2b"][t].value("b") - fits["2b"][t].half_width("b")) > b_anode.loc[float(t)]
                         + 1e3 * ref.loc[float(t), "b_anode_hw"] for t in temps)
    out["DNineGtTwobExcludedN"] = f"{two_b_excluded}"
    glob = ground_truth.d9_global(data)
    out["DNineGtEaThreea"] = f"{glob['3a'].value('Ea_kJ'):.0f}"
    out["DNineGtEaThreeaU"] = f"{glob['3a'].half_width('Ea_kJ'):.0f}"
    out["DNineGtEaThreeb"] = f"{glob['3b'].value('Ea_kJ'):.0f}"
    out["DNineGtEaThreebU"] = f"{glob['3b'].half_width('Ea_kJ'):.0f}"
    out["DNineGtBThreea"] = f"{1e3 * glob['3a'].value('b'):.0f}"
    out["DNineGtDaicc"] = f"{glob['3b'].criteria.aicc - glob['3a'].criteria.aicc:.0f}"
    split = ground_truth.d9_split(over)
    for i, word in ((1.0, "One"), (4.0, "Four")):
        s = split[split["i_A_cm2"] == i]
        _range(out, f"DNineGtCath{word}", 1e3 * s["eta_cathode_V"], ".0f")
        _range(out, f"DNineGtCath{word}Pct", 100 * s["cathode_share"], ".0f")

    # D2: go/no-go and spread
    checks = pd.read_csv(PROCESSED / "D2_checks.csv")
    usable = checks[checks["ladder"]]
    dev = usable.filter(like="V_dev").abs().max(axis=1)
    out.update({"DTwoNfiles": f"{len(checks)}", "DTwoNladder": f"{len(usable)}",
                "DTwoNusable": f"{int(checks['usable'].sum())}",
                "DTwoInitialUsable": f"{int(checks.loc[checks['cycle'] == 'Initial', 'usable'].sum())}",
                "DTwoSteadyTolMV": f"{1e3 * datasets.D2_STEADY_TOL_V:g}",
                "DTwoNsteps": f"{len(datasets.D2_LADDER_A)}",
                "DTwoIdevMax": f"{1e3 * usable['I_dev_max_A'].max():.0f}",
                "DTwoDevInitialMax": f"{1e3 * dev[usable['cycle'] == 'Initial'].max():.1f}",
                "DTwoDevMax": f"{1e3 * dev.max():.1f}", "DTwoTassumed": f"{cell_model.D2_T_ASSUMED - 273.15:.0f}"})
    sweeps = pd.read_csv(PROCESSED / "D2_sweeps.csv")
    f2 = ground_truth.d2_protocols(cell_model.d2_fit_data(sweeps))
    _range(out, "DTwoB", [1e3 * r.value("b") for r in f2["1a"].values()], ".0f")
    _range(out, "DTwoR", [1e3 * r.value("R_ohm") for r in f2["1a"].values()], ".0f")
    _range(out, "DTwoRms", [1e3 * r.rms for r in f2["1a"].values()], ".1f")
    for name, word in (("b", "B"), ("R_ohm", "R")):
        h = ground_truth.d2_spread(f2["1a"], name)
        out[f"DTwoSd{word}"] = f"{1e3 * h.sd:.1f}"
        out[f"DTwoSe{word}"] = f"{1e3 * h.rms_se:.1f}"
        out[f"DTwoRatio{word}"] = f"{h.ratio:.0f}" if h.ratio >= 10 else f"{h.ratio:.1f}"
        out[f"DTwoQ{word}"] = f"{h.q:.0f}"
    authors = pd.read_csv(PROCESSED / "D2_author_fits.csv")
    cmp_ = ground_truth.d2_author_comparison(f2["1a"], authors)
    out["DTwoAuthRPct"] = f"{100 * (cmp_['R_ohm'] / cmp_['R_mem'] - 1).abs().max():.1f}"
    out["DTwoAuthRmsPct"] = f"{100 * (cmp_['rms_V'] / cmp_['RMSE_V'] - 1).abs().max():.2f}"
    at_bound = (authors["I_lim"] > 99.9) | (authors["I_lim"] < 3.05 + 1e-6)
    out["DTwoAuthIlimBound"] = f"{int(at_bound.sum())}"
    out["DTwoAuthFits"] = f"{len(authors)}"
    out["DTwoOnebBoundN"] = f"{sum(r.at_bound.any() for r in f2['1b'].values())}"
    return out


CONTRIBUTION_WORDS = {"E_rev": "Erev", "ohmic": "Ohm", "act": "Act", "mt": "Mt", "act_mt": "ActMt",
                      "anode": "Anode", "cathode": "Cathode", "V_cell": "Cell"}
CURRENT_WORDS = {0.5: "Half", 1.0: "One", 2.0: "Two", 4.0: "Four"}
D9_WORDS = {30.0: "Thirty", 80.0: "Eighty"}


def _mv_pair(out: dict, key: str, value: float, U: float) -> None:
    """Value and expanded uncertainty in mV, with one decimal when U is below 1 mV."""
    digits = 1 if 1e3 * U < 1 else 0
    out[key] = f"{1e3 * value:.{digits}f}"
    out[f"{key}U"] = f"{1e3 * U:.{digits}f}"


def budget_values() -> dict[str, str]:
    """ID-4, WE-14 and WE-15 (slice 3d): the decomposition of D1 with its budget, the D9 breakdown and the
    temperature effects."""
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    data = cell_model.d1_fit_data(pol, eis)
    forms = pd.read_csv(RESULTS / "ID4_forms.csv")
    b = pd.read_csv(RESULTS / "ID4_budget.csv")
    bi = b.set_index(["curve", "i_A_cm2", "contribution"])
    out: dict[str, str] = {"DecBootN": f"{decomposition.N_BOOT}"}
    for (c, i, k), x in bi.iterrows():
        _mv_pair(out, f"Bud{CONTRIBUTION_WORDS[k]}{CURRENT_WORDS[i]}{WORDS[c]}", x["value"], x["U"])
    for c in (40, 60):
        for k in ("act", "mt"):
            x = bi.loc[(c, 2.0, k)]
            out[f"Bud{CONTRIBUTION_WORDS[k]}LowTwo{WORDS[c]}"] = f"{1e3 * x['low_form']:.0f}"
            out[f"Bud{CONTRIBUTION_WORDS[k]}HighTwo{WORDS[c]}"] = f"{1e3 * x['high_form']:.0f}"
    split = b[b["contribution"].isin(["act", "mt"])]
    share = split["u_model"] ** 2 / split["u_c"] ** 2
    out["BudModelShareMin"], out["BudModelShareMax"] = _pct(share.min()), _pct(share.max())
    _range(out, "BudActMtU", 1e3 * b.loc[b["contribution"] == "act_mt", "U"], ".0f")
    _range(out, "BudActU", 1e3 * b.loc[b["contribution"] == "act", "U"], ".0f")
    out["BudUTempMax"] = f"{1e3 * split['u_temperature'].max():.0f}"
    out["BudUHfrMax"] = f"{1e3 * split['u_hfr_treatment'].max():.0f}"
    out["BudUParamMax"] = f"{1e3 * split['u_param'].max():.0f}"
    # agreement of the three parameter-interval methods
    ref = forms[(forms["variant"] == "reference") & forms["contribution"].isin(["act", "mt", "act_mt"])]
    ratios = []
    for lo, hi in (("boot_low", "boot_high"), ("prof_low", "prof_high")):
        ratios += list(np.maximum(ref["value"] - ref[lo], ref[hi] - ref["value"]) / ref["hw_cov"])
    out["BudMethRatioMin"], out["BudMethRatioMax"] = f"{min(ratios):.2f}", f"{max(ratios):.2f}"
    for forms_, word in ((("2a", "2c"), "TwoaTwoc"), (("2b",), "Twob")):
        sub = ref[ref["form"].isin(forms_)]
        dev = [np.abs(np.maximum(sub["value"] - sub[lo], sub[hi] - sub["value"]) / sub["hw_cov"] - 1).max()
               for lo, hi in (("boot_low", "boot_high"), ("prof_low", "prof_high"))]
        out[f"BudMethDev{word}"] = f"{100 * max(dev):.0f}"
    # closure against the measured voltage (linear extrapolation beyond the last point) and the midpoints
    wide = b.pivot_table(index=["curve", "i_A_cm2"], columns="contribution", values="value")
    closure, mid = [], []
    for (c, i), row in wide.iterrows():
        g = data[data["curve"] == c].sort_values("i_A_cm2")
        x, v = g["i_A_cm2"].to_numpy(), g["V_cell_V"].to_numpy()
        v_i = np.interp(i, x, v) if i <= x[-1] else v[-1] + (v[-1] - v[-2]) / (x[-1] - x[-2]) * (i - x[-1])
        closure.append(abs(row["E_rev"] + row["ohmic"] + row["act_mt"] - v_i))
        mid.append(abs(row["act"] + row["mt"] - row["act_mt"]))
    out["BudClosureMax"] = f"{1e3 * max(closure):.1f}"
    out["BudMidSumMax"] = f"{1e3 * max(mid):.0f}"
    loss = wide["ohmic"] + wide["act_mt"]
    for i, word in ((0.5, "Half"), (2.0, "Two")):
        for k in ("ohmic", "act", "mt"):
            s = (wide[k] / loss).xs(i, level="i_A_cm2")
            _range(out, f"BudShare{CONTRIBUTION_WORDS[k]}{word}", 100 * s, ".0f")
    # the three forms: residuals, and the two-electrode form against D9
    cathode = cell_model.d9_cathode(datasets.load_d9_exchange_current(D9))
    k9 = kinetics.d9_half_cell_kinetics(datasets.load_d9_kinetics(D9))
    rms = {f: [] for f in decomposition.FORMS}
    d_i0, b_a, r_lin = [], [], []
    for c in (40, 50, 60):
        g = fitting.curve_data(data, c)
        for f, model in decomposition.FORMS.items():
            r = fitting.fit(model, g)
            rms[f].append(1e3 * r.rms)
            if f == "2c":
                T = float(g["T_K"].mean())
                d_i0.append(abs(r.value("log10_i0_c") - float(cathode.log10_i0(T))))
                b_a.append(1e3 * r.value("b"))
                r_lin.append(1e3 * r.value("R_mt"))
    for f, word in (("2a", "Twoa"), ("2b", "Twob"), ("2c", "Twoc")):
        _range(out, f"BudRms{word}", rms[f], ".2f" if f == "2c" else ".1f")
    out["BudTwocIzeroDevMax"] = f"{max(d_i0):.2f}"
    _range(out, "BudTwocBa", b_a, ".0f")
    _range(out, "BudTwocRlin", r_lin, ".0f")
    _range(out, "BudBanodeDNine", 1e3 * k9["b_oer_V_dec"], ".0f")
    # D9 breakdown
    br = decomposition.d9_breakdown(datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True))
    w9 = br.pivot_table(index=["T_C", "i_A_cm2"], columns="contribution", values="value")
    share9 = w9["cathode"] / (w9["ohmic"] + w9["anode"] + w9["cathode"])
    for i in (1.0, 4.0):
        _range(out, f"BudDNineCathShare{CURRENT_WORDS[i]}", 100 * share9.xs(i, level="i_A_cm2"), ".0f")
    closure9 = (w9[["E_rev", "ohmic", "anode", "cathode"]].sum(axis=1) - w9["V_cell"]).abs().max()
    out["BudDNineClosureMax"] = f"{1e3 * closure9:.2f}"
    # temperature effects (WE-15)
    d1 = decomposition.temperature_effect(forms, eis.groupby("T_set_C").size())
    for _, x in d1.iterrows():
        _mv_pair(out, f"Te{CONTRIBUTION_WORDS[x['contribution']]}{CURRENT_WORDS[x['i_A_cm2']]}", x["value"], x["U"])
    for i in decomposition.CURRENTS:
        x = d1[d1["i_A_cm2"] == i].set_index("contribution")
        out[f"TeCell{CURRENT_WORDS[i]}"] = f"{1e3 * (x.loc['E_rev', 'value'] + x.loc['ohmic', 'value'] + x.loc['act_mt', 'value']):.0f}"
    for k in ("act", "mt"):
        x = d1[d1["contribution"] == k]
        _range(out, f"Te{CONTRIBUTION_WORDS[k]}", 1e3 * x["value"], ".0f")
        _range(out, f"Te{CONTRIBUTION_WORDS[k]}U", 1e3 * x["U"], ".0f")
    d9 = decomposition.d9_temperature_effect(br)
    for k in ("anode", "cathode"):
        _range(out, f"TeDNine{CONTRIBUTION_WORDS[k]}", 1e3 * d9.loc[d9["contribution"] == k, "value"], ".0f")
    for _, x in d9.iterrows():
        key = f"TeDNine{CONTRIBUTION_WORDS[x['contribution']]}{CURRENT_WORDS[x['i_A_cm2']]}"
        out[key] = f"{1e3 * x['value']:.0f}"
        out[f"{key}U"] = f"{1e3 * x['U']:.0f}"
    return out


def efficiency_values() -> dict[str, str]:
    """DR-15, DR-16 and the inputs of Module F (Faradaic bound, electricity prices)."""
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    partial = []
    for _, g in pol.groupby("condition"):
        T = celsius_to_kelvin(g["T_C"].mean())
        partial += list(thermo.saturated_partial_pressures(T, g["p_cat_bar"].mean(), g["p_an_bar"].mean()))
    out = {
        "SecPerVolt": f"{efficiency.SEC_PER_VOLT:.2f}",
        "SecOneEight": f"{efficiency.specific_consumption(1.8):.2f}",
        "SecNmThreePerVolt": f"{efficiency.SEC_NM3_PER_VOLT:.3f}",
        "SecNmThreeOneEight": f"{efficiency.specific_consumption_nm3(1.8):.2f}",
        "MolarVolumeNormal": f"{1e3 * efficiency.MOLAR_VOLUME_NORMAL:.3f}",
        "WaterPerHtwo": f"{efficiency.WATER_PER_H2:.2f}",
        "HhvKwhKg": f"{efficiency.HHV_KWH_KG:.2f}",
        "HhvMJkg": f"{3.6 * efficiency.HHV_KWH_KG:.1f}",
        "LhvKwhKg": f"{efficiency.LHV_KWH_KG:.2f}",
        "FaradayMgAh": f"{1e6 * 3600 * efficiency.hydrogen_rate(1.0) * M_H2:.1f}",
        "EffHhvOneEight": f"{100 * efficiency.energy_efficiency(1.8):.1f}",
        "EffLhvOneEight": f"{100 * efficiency.energy_efficiency(1.8, basis='LHV'):.1f}",
        "VoltLhvSeventy": f"{efficiency.E_LHV / 0.70:.3f}",
        "PermeationThickness": f"{efficiency.PERMEATION_BOUND_THICKNESS_UM:.0f}",
        "PermeationZero": f"{1e3 * efficiency.H2_PERMEATION_NO_CURRENT:.2f}",
        "PermeationBound": f"{1e3 * efficiency.H2_PERMEATION_BOUND:.1f}",
        "CrossoverBoundDOne": f"{1e3 * efficiency.crossover_bound(datasets.D1_MODEL_MEMBRANE_UM):.1f}",
        "DOnePartialMin": f"{min(partial):.2f}",
        "DOnePartialMax": f"{max(partial):.2f}",
        "PriceSolar": f"{efficiency.PRICES['solar'].value:.2f}",
        "PriceGrid": f"{efficiency.PRICES['grid'].value:.2f}",
        # WE-08 against the measurement of Bernt et al. (2020): permeation of Nafion 212 and 117 at 80 °C
        "PermeationZeroNTwoOneTwo": f"{1e3 * efficiency.H2_PERMEATION_NO_CURRENT_N212:.2f}",
        "PermeationThicknessNTwoOneTwo": f"{efficiency.PERMEATION_THICKNESS_N212_UM:.0f}",
        "PermeationRatioBernt": f"{efficiency.H2_PERMEATION_NO_CURRENT_N212 / efficiency.H2_PERMEATION_NO_CURRENT:.1f}",
        "PermeationThicknessRatioBernt": f"{efficiency.PERMEATION_BOUND_THICKNESS_UM / efficiency.PERMEATION_THICKNESS_N212_UM:.1f}",
    }
    # WE-08 in ledger terms: the ohmic saving of NR212 against Nafion 117 at 2 A/cm² and 60 °C
    saving = 1e-3 * float(ohmic_saving_sixty())
    out["WeEightSavingKwh"] = f"{efficiency.SEC_PER_VOLT * saving:.1f}"
    out["WeEightSavingSolar"] = f"{efficiency.SEC_PER_VOLT * saving * efficiency.PRICES['solar'].value:.1f}"
    out["WeEightSavingGrid"] = f"{efficiency.SEC_PER_VOLT * saving * efficiency.PRICES['grid'].value:.1f}"
    return out


def ohmic_saving_sixty() -> float:
    """WE-08: ohmic overpotential of Nafion 117 minus that of NR212 at 2 A/cm² and 60 °C, mV (as ohmic_values)."""
    T = celsius_to_kelvin(60.0)
    eta = {k: ohmic.ohmic_overpotential(2.0, ohmic.membrane_asr(ohmic.NAFION_THICKNESS_UM[k], ohmic.LAMBDA_LIQUID, T))
           for k in ("N117", "NR212")}
    return 1e3 * (eta["N117"] - eta["NR212"])


def synthesis_values() -> dict[str, str]:
    """ID-5 (T-07) and the Discussion: the largest uncertainties that the measurements of this study reach."""
    budget = pd.read_csv(ROOT / "report" / "results" / "ID4_budget.csv")
    out = {"SynErevUMax": f"{1e3 * budget.loc[budget['contribution'] == 'E_rev', 'U'].max():.1f}",
           "SynOhmUMax": f"{1e3 * budget.loc[budget['contribution'] == 'ohmic', 'U'].max():.0f}"}
    act = budget[(budget["i_A_cm2"] == 2.0) & (budget["contribution"] == "act")]
    _range(out, "BudActRangeTwo", 1e3 * (act["high_form"] - act["low_form"]), ".0f")
    br = decomposition.d9_breakdown(datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True))
    out["DNineSplitUMax"] = f"{1e3 * br.loc[br['contribution'].isin(['anode', 'cathode']), 'U'].max():.0f}"
    return out


CURRENT_NAMES = {0.5: "Half", 1.0: "One", 2.0: "Two"}


def energy_values() -> dict[str, str]:
    """WE-17: thermoneutral current densities with their budget, performance at the WE-14 operating points, the
    heat partition, the D1 stack and the 1 MW stack (reads report/results/WE17_*.csv and ID4_budget.csv)."""
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    budget = pd.read_csv(ROOT / "report" / "results" / "ID4_budget.csv")
    itn = pd.read_csv(ROOT / "report" / "results" / "WE17_thermoneutral_budget.csv").set_index(["curve", "contribution"])
    summary = thermo.regime_summary(pol)
    summary["curve"] = summary["condition"].map(pol.groupby("condition")["T_set_C"].first())
    summary = summary.set_index("curve")
    out: dict[str, str] = {}
    dev, dev_sat, ratio = [], [], []
    for t, w in WORDS.items():
        for name, key, column in (("i_tn", "Itn", "i_tn_A_cm2"), ("i_tn_sat", "ItnSat", "i_tn_sat_A_cm2")):
            r = itn.loc[(t, name)]
            out[f"{key}Model{w}"] = f"{r['value']:.3f}"
            out[f"{key}Model{w}U"] = f"{r['U']:.3f}"
            (dev if name == "i_tn" else dev_sat).append(abs(r["value"] - summary.loc[t, column]))
        ratio.append(itn.loc[(t, "i_tn_sat"), "value"] / itn.loc[(t, "i_tn"), "value"])
    out["ItnDevMax"] = f"{1e3 * max(dev):.1f}"
    out["ItnSatDevMax"] = f"{1e3 * max(dev_sat):.1f}"
    _range(out, "ItnRatio", ratio, ".1f")
    out["ItnUMax"] = f"{max(itn.xs('i_tn', level='contribution')['U']):.3f}"
    out["ItnSatUMax"] = f"{max(itn.xs('i_tn_sat', level='contribution')['U']):.3f}"
    forms = pd.read_csv(ROOT / "report" / "results" / "WE17_thermoneutral_forms.csv")
    ref = forms[forms["variant"] == "reference"]
    ratios = []
    for lo, hi in (("boot_low", "boot_high"), ("prof_low", "prof_high")):
        ratios += list(np.maximum(ref["value"] - ref[lo], ref[hi] - ref["value"]) / ref["hw_cov"])
    out["ItnMethRatioMin"], out["ItnMethRatioMax"] = f"{min(ratios):.2f}", f"{max(ratios):.2f}"

    perf = energy.performance_at(budget, pol, eis).set_index(["curve", "i_A_cm2"])
    for (t, i), r in perf.iterrows():
        tag = f"{CURRENT_NAMES[i]}{WORDS[t]}"
        out[f"Sec{tag}"], out[f"Sec{tag}U"] = f"{r['SEC_kWh_kg']:.1f}", f"{r['U_SEC_kWh_kg']:.1f}"
        out[f"EffHhv{tag}"], out[f"EffHhv{tag}U"] = f"{100 * r['eff_HHV']:.1f}", f"{100 * r['U_eff_HHV']:.1f}"
        out[f"EffLhv{tag}"], out[f"EffLhv{tag}U"] = f"{100 * r['eff_LHV']:.1f}", f"{100 * r['U_eff_LHV']:.1f}"
        out[f"EffEx{tag}"], out[f"EffEx{tag}U"] = f"{100 * r['eff_exergy']:.1f}", f"{100 * r['U_eff_exergy']:.1f}"
        out[f"Q{tag}"], out[f"QSat{tag}"] = f"{r['q_W_cm2']:.2f}", f"{r['q_sat_W_cm2']:.2f}"
        out[f"Vop{tag}"] = f"{1e3 * r['V']:.0f}"
    for i in (0.5, 1.0, 2.0):
        eta_min = float(efficiency.faradaic_efficiency(i, energy.crossover_bound()))
        out[f"EtaFMin{CURRENT_NAMES[i]}"] = f"{100 * eta_min:.1f}"
        out[f"FaradaicSecMax{CURRENT_NAMES[i]}"] = f"{100 * (1 / eta_min - 1):.1f}"
    i_low = pol["i_A_cm2"].min()
    out["EtaFMinLowest"] = f"{100 * float(efficiency.faradaic_efficiency(i_low, energy.crossover_bound())):.0f}"
    sec_two = [perf.loc[(t, 2.0), "SEC_kWh_kg"] for t in WORDS]
    out["SecTwoRise"] = f"{sec_two[0] - sec_two[2]:.1f}"

    # heat partition at 2 A/cm² and 60 °C, from the decomposition (the measured points give the same within mV)
    b = budget.set_index(["curve", "i_A_cm2", "contribution"])
    op = perf.loc[(60, 2.0)]
    i = 2.0
    out["HeatOhmTwoSixty"] = f"{i * b.loc[(60, i, 'ohmic'), 'value']:.2f}"
    out["HeatRestTwoSixty"] = f"{i * b.loc[(60, i, 'act_mt'), 'value']:.2f}"
    out["HeatRevTwoSixty"] = f"{i * (op['E_tn'] - op['E_rev']):.2f}"
    out["HeatLatentTwoSixty"] = f"{i * (op['E_tn_sat'] - op['E_tn']):.2f}"
    out["HeatFracTwoSixty"] = f"{100 * (1 - op['E_tn'] / op['V']):.0f}"
    out["HeatSatFracTwoSixty"] = f"{100 * (1 - op['E_tn_sat'] / op['V']):.0f}"
    out["HeatOhmShareTwoSixty"] = f"{100 * b.loc[(60, i, 'ohmic'), 'value'] / (op['V'] - op['E_rev']):.0f}"
    out["EtnOpTwoSixty"] = f"{op['E_tn']:.4f}"
    out["EtnSatOpTwoSixty"] = f"{op['E_tn_sat']:.4f}"
    out["VopVoltTwoSixty"] = f"{op['V']:.4f}"
    out["EtaFMidTwo"] = f"{100 * op['eta_F']:.2f}"
    # the ten-cell D1 stack at that point
    area = datasets.D1_N_CELLS * datasets.D1_AREA_CM2
    out["StackPowerTwoSixty"] = f"{area * i * op['V']:.0f}"
    out["StackHtwoTwoSixty"] = f"{3600e3 * float(efficiency.hydrogen_rate(area * i, op['eta_F'])) * M_H2:.1f}"
    out["StackHeatTwoSixty"] = f"{area * i * (op['V'] - op['E_tn']):.0f}"
    out["StackHeatSatTwoSixty"] = f"{area * i * (op['V'] - op['E_tn_sat']):.0f}"

    s = energy.scale_up(budget, pol, eis).set_index("i_A_cm2")
    for i, r in s.iterrows():
        tag = CURRENT_NAMES[i]
        out[f"ScaleArea{tag}"] = f"{r['area_m2']:.1f}"
        out[f"ScaleHtwo{tag}"] = f"{r['h2_kg_h']:.1f}"
        out[f"ScaleHtwo{tag}U"] = f"{energy.K95 * r['u_h2_kg_h']:.1f}"
        out[f"ScaleNmThree{tag}"] = f"{r['h2_Nm3_h']:.0f}"
        out[f"ScaleWater{tag}"] = f"{r['water_kg_h']:.0f}"
        out[f"ScaleHeat{tag}"] = f"{1e-3 * r['heat_W']:.0f}"
        out[f"ScaleHeatSat{tag}"] = f"{1e-3 * r['heat_sat_W']:.0f}"
        out[f"ScaleCoolant{tag}"] = f"{r['coolant_kg_s']:.1f}"
        out[f"ScaleHeatSatFrac{tag}"] = f"{100 * r['heat_sat_fraction']:.0f}"
        out[f"ScaleSec{tag}"] = f"{r['sec_kWh_kg']:.1f}"
    out["ScaleAreaRatio"] = f"{s.loc[1.0, 'area_m2'] / s.loc[2.0, 'area_m2']:.2f}"
    out["ScaleHtwoGainPct"] = f"{100 * (s.loc[1.0, 'h2_kg_h'] / s.loc[2.0, 'h2_kg_h'] - 1):.0f}"
    out["ScaleCoolantRatio"] = f"{s.loc[1.0, 'coolant_kg_s'] / s.loc[2.0, 'coolant_kg_s']:.2f}"
    # loss ledger (WE-18)
    ledger = energy.loss_ledger(budget, pol, eis).set_index(["curve", "i_A_cm2", "contribution"])
    words = {"E_rev": "Erev", "ohmic": "Ohm", "act_mt": "ActMt", "act": "Act", "mt": "Mt", "faradaic": "Faradaic",
             "total": "Total"}
    for i in (0.5, 2.0):
        for name, w in words.items():
            r = ledger.loc[(60, i, name)]
            tag = f"{w}{CURRENT_NAMES[i]}"
            out[f"Led{tag}Kwh"] = f"{r['kWh_kg']:.2f}"
            out[f"Led{tag}Points"] = f"{r['points']:.1f}"
            out[f"Led{tag}Solar"] = f"{r['INR_kg_solar']:.1f}"
            out[f"Led{tag}Grid"] = f"{r['INR_kg_grid']:.1f}"
            out[f"Led{tag}GridU"] = f"{r['U_INR_kg_grid']:.1f}"
    for i in (0.5, 2.0):
        losses = ledger.loc[[(60, i, k) for k in ("ohmic", "act_mt", "faradaic")]]
        out[f"LedLoss{CURRENT_NAMES[i]}Solar"] = f"{losses['INR_kg_solar'].sum():.1f}"
        out[f"LedLoss{CURRENT_NAMES[i]}Grid"] = f"{losses['INR_kg_grid'].sum():.1f}"
        eta_min = float(efficiency.faradaic_efficiency(i, energy.crossover_bound()))
        out[f"LedFaradaicPointsMax{CURRENT_NAMES[i]}"] = f"{100 * (1 - eta_min):.1f}"
    ohm_pts = [ledger.loc[(60, i, "ohmic"), "points"] for i in decomposition.CURRENTS]
    _range(out, "LedOhmPoints", ohm_pts, ".1f")
    out["LedActMtOhmRatioHalf"] = f"{ledger.loc[(60, 0.5, 'act_mt'), 'mV'] / ledger.loc[(60, 0.5, 'ohmic'), 'mV']:.1f}"
    for label, price in efficiency.PRICES.items():
        out[f"CostPerTenMv{label.capitalize()}"] = f"{10e-3 * efficiency.SEC_PER_VOLT * price.value:.2f}"
    rel = ledger.xs("act_mt", level="contribution")
    out["LedActMtRelUMax"] = f"{100 * (rel['U_mV'] / rel['mV']).max():.1f}"
    out["EnergyKNinetyFive"] = f"{energy.K95:.2f}"
    out["ScalePowerMW"] = f"{energy.SCALE_POWER_W / 1e6:g}"
    out["ScaleDeltaT"] = f"{energy.COOLANT_DELTA_T:g}"
    out["WaterCpSixty"] = f"{1e-3 * float(efficiency.water_heat_capacity(s.loc[2.0, 'T_K'])):.2f}"
    return out


D7 = ROOT / "data" / "digitized" / "D7"
RAW_D1 = ROOT / "data" / "raw" / "D1"
PRESSURE_WORDS = {3.0: "Three", 5.0: "Five", 30.0: "Thirty"}
STAGE_WORDS = {1: "One", 2: "Two", 3: "Three"}


def secondary_values() -> dict[str, str]:
    """M5: WE-24a (DC-AC consistency), WE-12 (cathode pressure, D7), WE-25 (compression), WE-20 (DOE targets and the
    voltage budget) and WE-26 (measured heat balance)."""
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    out: dict[str, str] = {}
    # WE-24a
    kin = kinetics.d1_kinetic_overpotential(pol, eis)
    b = kinetics.tafel_table(kin, "T_set_C", TAFEL_I_MAX).set_index("T_set_C")["b_V_dec"].to_dict()
    fits = impedance.form_fits(pol, eis)
    pts = impedance.dcac_points(pol, eis, b, fits)
    top = pts.loc[pts.groupby("T_set_C")["i_A_cm2"].idxmax()]
    low = pts.loc[pts.groupby("T_set_C")["i_A_cm2"].idxmin()]
    out["DcacN"] = f"{len(pts)}"
    _range(out, "DcacClosure", list(pts["closure_q"]) + list(pts["closure_s"]), ".2f")
    _range(out, "DcacClosureQ", pts["closure_q"], ".2f")
    _range(out, "DcacClosureS", pts["closure_s"], ".2f")
    _range(out, "DcacRpolTop", 1e3 * top["R_pol_ohm_cm2"], ".0f")
    _range(out, "DcacRpolLow", 1e3 * low["R_pol_ohm_cm2"], ".0f")
    _range(out, "DcacRtafelLow", 1e3 * low["R_tafel_ohm_cm2"], ".0f")
    _range(out, "DcacExcessLow", 1e3 * low["excess_ohm_cm2"], ".0f")
    _range(out, "DcacExcessTop", 1e3 * top["excess_ohm_cm2"], ".0f")
    _range(out, "DcacTwoaTop", top["R_pol_2a_ohm_cm2"] / top["R_pol_ohm_cm2"], ".2f")
    for form in ("2a", "2b", "2c"):
        _range(out, f"DcacTwo{form[1]}Ratio", pts[f"R_pol_{form}_ohm_cm2"] / pts["R_pol_ohm_cm2"], ".2f")
    shares = impedance.increment_shares(pol, eis).set_index("T_set_C")
    for c, word in WORDS.items():
        out[f"DcacShare{word}"] = f"{100 * shares.loc[c, 'share_dc']:.1f}"
    _range(out, "DcacShareAc", 100 * shares["share_ac"], ".1f")
    _range(out, "DcacEtaLow", 1e3 * shares["eta_low_V"], ".0f")
    _range(out, "DcacIncrement", 1e3 * (shares["dV_V"] - shares["ohmic_dc_V"]), ".0f")
    out["DcacILow"] = f"{impedance.I_LOW:.1f}"
    out["ZuoHfrShare"] = f"{100 * impedance.ZUO_HFR_SHARE:.1f}"
    out["ZuoCtShare"] = f"{100 * impedance.ZUO_CT_SHARE:.1f}"
    # the worked point of Appendix D: the last impedance point at 60 °C
    w = top[top["T_set_C"] == 60].iloc[0]
    out.update({"DcacTopISixty": f"{w['i_A_cm2']:.2f}", "DcacTopHfrSixty": f"{1e3 * w['HFR_ohm_cm2']:.1f}",
                "DcacTopRpolSixty": f"{1e3 * w['R_pol_ohm_cm2']:.1f}",
                "DcacTopSlopeSixty": f"{1e3 * w['dVdi_q_ohm_cm2']:.1f}",
                "DcacTopClosureSixty": f"{w['closure_q']:.3f}", "DcacTopTafelSixty": f"{1e3 * w['R_tafel_ohm_cm2']:.1f}",
                "DcacTopExcessSixty": f"{1e3 * w['excess_ohm_cm2']:.1f}",
                "DcacTopTwoaSixty": f"{1e3 * w['R_pol_2a_ohm_cm2']:.1f}",
                "DcacTopTwobSixty": f"{1e3 * w['R_pol_2b_ohm_cm2']:.1f}",
                "DcacTopTwocSixty": f"{1e3 * w['R_pol_2c_ohm_cm2']:.1f}"})
    s60 = shares.loc[60]
    out.update({"DcacRiseSixty": f"{1e3 * s60['dV_V']:.1f}", "DcacOhmRiseSixty": f"{1e3 * s60['ohmic_dc_V']:.1f}",
                "DcacIEndSixty": f"{s60['i_end_A_cm2']:.3f}"})
    # WE-12
    d7_pol, d7_hfr = datasets.load_d7(D7)
    eff = pressure.pressure_effect(d7_pol, d7_hfr)
    T60 = celsius_to_kelvin(datasets.D7_PRESSURE_SERIES_T_C)
    out["PressOnsetCurrent"] = f"{pressure.I_ONSET:.2f}"
    out["PressTopCurrent"] = f"{max(pressure.COMPARE_CURRENTS):.2f}"
    first = d7_pol.sort_values("i_A_cm2").groupby("p_cat_bar").first()
    for p, word in {1.0: "One", 3.0: "Three", 5.0: "Five"}.items():
        out[f"PressOnsetV{word}"] = f"{first.loc[p, 'V_cell_V']:.3f}"
    for p, word in ((3.0, "Three"), (5.0, "Five")):
        g = eff[eff["p_cat_bar"] == p].set_index("i_A_cm2")
        out[f"PressNernst{word}"] = f"{1e3 * pressure.nernst_shift(T60, p):.1f}"
        out[f"PressNernstGauge{word}"] = f"{1e3 * pressure.nernst_shift(T60, p + pressure.P_ATM, 1 + pressure.P_ATM):.1f}"
        out[f"PressOnsetDv{word}"] = f"{1e3 * g.loc[pressure.I_ONSET, 'dV_V']:.1f}"
        out[f"PressOnsetRest{word}"] = f"{1e3 * g.loc[pressure.I_ONSET, 'd_rest_V']:.1f}"
        top_i = max(pressure.COMPARE_CURRENTS)
        out[f"PressDvTop{word}"] = f"{1e3 * g.loc[top_i, 'dV_V']:.1f}"
        out[f"PressOhmTop{word}"] = f"{1e3 * g.loc[top_i, 'd_ohmic_V']:.1f}"
        out[f"PressRestTop{word}"] = f"{1e3 * g.loc[top_i, 'd_rest_V']:.1f}"
        out[f"PressRestSix{word}"] = f"{1e3 * g.loc[0.6, 'd_rest_V']:.1f}"
        # the same as decreases (positive numbers), for sentences that say "fell by"
        out[f"PressDvDropTop{word}"] = f"{-1e3 * g.loc[top_i, 'dV_V']:.1f}"
        out[f"PressOhmDropTop{word}"] = f"{-1e3 * g.loc[top_i, 'd_ohmic_V']:.1f}"
        out[f"PressRestDropTop{word}"] = f"{-1e3 * g.loc[top_i, 'd_rest_V']:.1f}"
        out[f"PressRestDropSix{word}"] = f"{-1e3 * g.loc[0.6, 'd_rest_V']:.1f}"
    above = eff[eff["i_A_cm2"] > pressure.I_ONSET]
    _range(out, "PressHfrChange", 1e3 * above["dHFR_ohm_cm2"], ".1f")
    _range(out, "PressHfrDrop", -1e3 * above["dHFR_ohm_cm2"], ".1f")
    out["PressInterpMax"] = f"{1e3 * np.max(np.abs(above['dV_V'] - above['dV_linear_V'])):.1f}"
    out["PressDupScatter"] = f"{1e3 * pressure.duplicate_scatter(d7_pol[d7_pol['p_cat_bar'] == 1.0]):.1f}"
    out["PressPsatSixty"] = f"{thermo.saturation_pressure(T60):.3f}"
    out["PressRTnFSixty"] = f"{1e3 * R_GAS * T60 / (2 * FARADAY):.2f}"
    # D1 against the same stack type in the tests of Zuo et al. (60 °C, 1 bar; HFR at 1 A/cm²)
    _, d7_hfr_t = datasets.load_d7(D7, "temperature")
    hfr_at = lambda h, i: float(np.interp(i, h["i_A_cm2"], h["HFR_ohm_cm2"]))  # noqa: E731
    zuo60 = d7_hfr[d7_hfr["p_cat_bar"] == 1.0]
    out["ZuoHfrOneSixty"] = f"{hfr_at(zuo60, 1.0):.3f}"
    out["ZuoHfrOneForty"] = f"{hfr_at(d7_hfr_t[d7_hfr_t['T_C'] == 40.0], 1.0):.3f}"
    i_cmp = max(pressure.COMPARE_CURRENTS)
    g60 = pol[pol["T_set_C"] == 60].sort_values("i_A_cm2")
    v_d1 = float(np.interp(i_cmp, g60["i_A_cm2"], g60["V_cell_V"]))
    v_zuo = pressure.voltage_at(d7_pol[d7_pol["p_cat_bar"] == 1.0], i_cmp)
    hfr_d1 = float(eis.loc[eis["T_set_C"] == 60, "HFR_ohm_cm2"].mean())
    d_ohm = i_cmp * (hfr_d1 - hfr_at(zuo60, i_cmp))
    out["CmpVDOne"] = f"{v_d1:.3f}"
    out["CmpVZuo"] = f"{v_zuo:.3f}"
    out["CmpDv"] = f"{1e3 * (v_d1 - v_zuo):.0f}"
    out["CmpDohm"] = f"{1e3 * d_ohm:.0f}"
    out["CmpDrest"] = f"{1e3 * (v_d1 - v_zuo - d_ohm):.0f}"
    out["CmpHfrRatioMin"] = f"{min(float(eis.loc[eis['T_set_C'] == 40, 'HFR_ohm_cm2'].mean()) / hfr_at(d7_hfr_t[d7_hfr_t['T_C'] == 40.0], 1.0), hfr_d1 / hfr_at(zuo60, 1.0)):.2f}"
    out["CmpHfrRatioMax"] = f"{max(float(eis.loc[eis['T_set_C'] == 40, 'HFR_ohm_cm2'].mean()) / hfr_at(d7_hfr_t[d7_hfr_t['T_C'] == 40.0], 1.0), hfr_d1 / hfr_at(zuo60, 1.0)):.2f}"
    out["PressVcellTopOne"] = f"{pressure.voltage_at(d7_pol[d7_pol['p_cat_bar'] == 1.0], max(pressure.COMPARE_CURRENTS)):.4f}"
    out["PressVcellTopFive"] = f"{pressure.voltage_at(d7_pol[d7_pol['p_cat_bar'] == 5.0], max(pressure.COMPARE_CURRENTS)):.4f}"
    # WE-25
    comp = pressure.compression_table(T60).set_index("p2_bar")
    out["CompGammaSixty"] = f"{pressure.heat_capacity_ratio_h2(T60):.3f}"
    for p2, word in ((5.0, "Five"), (30.0, "Thirty")):
        r = comp.loc[p2]
        out[f"CompIso{word}"] = f"{1e3 * r['iso_V']:.1f}"
        out[f"CompIsoJ{word}"] = f"{pressure.isothermal_work(T60, 1.0, p2):.0f}"
        out[f"CompOneStageJ{word}"] = f"{pressure.isentropic_work(T60, 1.0, p2, 1):.0f}"
        out[f"CompIsoKwh{word}"] = f"{r['iso_kWh_kg']:.2f}"
        out[f"CompSat{word}"] = f"{1e3 * r['nernst_sat_V']:.1f}"
        for n, nword in STAGE_WORDS.items():
            out[f"Comp{nword}Stage{word}"] = f"{1e3 * r[f'isentropic_{n}_V']:.1f}"
            out[f"Comp{nword}StagePct{word}"] = f"{100 * (r[f'isentropic_{n}_ratio'] - 1):.0f}"
    # WE-20
    targets = {"Status": benchmarks.DOE_TARGETS[0], "Target": benchmarks.DOE_TARGETS[1],
               "Ultimate": benchmarks.DOE_TARGETS[2]}
    bud = benchmarks.voltage_budget(pol, eis, fits=fits).set_index("name")
    out["BenchCrossoverPct"] = f"{100 * benchmarks.DOE_CROSSOVER_LOSS:.1f}"
    for word, tgt in targets.items():
        r = bud.loc[tgt.name]
        out[f"Bench{word}I"] = f"{tgt.i_A_cm2:.1f}"
        out[f"Bench{word}V"] = f"{tgt.V:.1f}"
        out[f"Bench{word}Sec"] = f"{tgt.sec_kWh_kg:.0f}"
        out[f"Bench{word}Lhv"] = f"{tgt.lhv_pct:.0f}"
        out[f"Bench{word}Veq"] = f"{r['V_eq']:.3f}"
        out[f"Bench{word}VeqX"] = f"{r['V_eq_crossover']:.3f}"
        out[f"Bench{word}Allowed"] = f"{1e3 * r['allowed_V']:.0f}"
        out[f"Bench{word}Ohm"] = f"{1e3 * r['ohmic_V']:.0f}"
        out[f"Bench{word}RestMin"] = f"{1e3 * r['rest_min_V']:.0f}"
        out[f"Bench{word}RestMax"] = f"{1e3 * r['rest_max_V']:.0f}"
        out[f"Bench{word}VdMin"] = f"{r['V_D1_min']:.3f}"
        out[f"Bench{word}VdMax"] = f"{r['V_D1_max']:.3f}"
        if r["HFR_needed_max"] > 0:  # the ultimate target cannot be met by the HFR at all
            out[f"Bench{word}HfrMin"] = f"{r['HFR_needed_min']:.3f}"
            out[f"Bench{word}HfrMax"] = f"{r['HFR_needed_max']:.3f}"
            out[f"Bench{word}HfrCutMin"] = f"{100 * (1 - r['HFR_needed_max'] / r['HFR_ohm_cm2']):.0f}"
            out[f"Bench{word}HfrCutMax"] = f"{100 * (1 - r['HFR_needed_min'] / r['HFR_ohm_cm2']):.0f}"
    out["BenchErevSixty"] = f"{bud['E_rev_V'].iloc[0]:.3f}"
    gap = benchmarks.gap_to_status(pol)
    for c, word in WORDS.items():
        out[f"BenchGap{word}"] = f"{1e3 * gap[c]:.0f}"
    # WE-26
    bal = heat_balance.balance(datasets.d1_step_ends(RAW_D1))
    frac = heat_balance.incremental_fraction(bal)
    end = heat_balance.end_state(bal).set_index("T_set_C")
    for control, word in (("dry", "Dry"), ("saturated", "Sat")):
        f = frac[frac["control"] == control].set_index("T_set_C")
        _range(out, f"HeatFrac{word}", f["slope"], ".2f")
        for c, cword in WORDS.items():
            out[f"HeatFrac{word}{cword}"] = f"{f.loc[c, 'slope']:.2f}"
            out[f"HeatFrac{word}{cword}U"] = f"{f.loc[c, 'slope_hw']:.2f}"
    dry = frac[frac["control"] == "dry"]
    _range(out, "HeatIntercept", -dry["intercept_W"], ".0f")
    _range(out, "HeatRate", end["dTout_dt_K_min"], ".2f")
    _range(out, "HeatDtDry", end["dT_dry_K"], ".1f")
    _range(out, "HeatDtSat", end["dT_sat_K"], ".1f")
    _range(out, "HeatDtLatent", end["dT_latent_K"], ".2f")
    _range(out, "HeatMcp", end["mcp_W_K"], ".0f")
    _range(out, "HeatOutIn", end["T_out_minus_in_K"], ".2f")
    out["HeatDtLatentSixty"] = f"{end.loc[60, 'dT_latent_K']:.2f}"
    out["HeatLatentSixtyW"] = f"{end.loc[60, 'Q_latent_W']:.0f}"
    out["HeatPredSixtyW"] = f"{end.loc[60, 'Q_pred_W']:.0f}"
    out["HeatIMin"] = f"{heat_balance.I_MIN_SLOPE:.1f}"
    out["HeatRunMinutes"] = f"{bal.groupby('T_set_C')['t_end_s'].max().max() / 60:.0f}"
    first60 = bal[bal["T_set_C"] == 60].sort_values("i_A_cm2")
    out["HeatInletDriftSixty"] = f"{first60['T_an_in_C'].iloc[0] - first60['T_an_in_C'].min():.1f}"
    out["HeatWaterDensitySixty"] = f"{thermo.water_density(T60, 1.0):.1f}"
    return out


def main() -> None:
    values = {**thermo_values(), **d1_values(), **ohmic_values(), **kinetics_values(), **d9_values(),
              **mass_transport_values(), **identifiability_values(), **decomposition_values(),
              **insilico_values(), **ground_truth_values(), **budget_values(), **efficiency_values(),
              **energy_values(), **synthesis_values(), **secondary_values()}
    lines = ["% Auto-generated by scripts/make_macros.py. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in values.items()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(values)} macros to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
