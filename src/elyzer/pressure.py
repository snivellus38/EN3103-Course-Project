"""Effect of the cathode pressure on the cell voltage (WE-12) and electrochemical versus mechanical compression of
hydrogen (WE-25; DR-19).

WE-12 uses the pressure series of dataset D7 (Zuo et al. 2025): the stack type of D1 at 60 °C with the cathode at 1,
3 and 5 bar (absolute) and the anode at atmospheric pressure. Between a pressure p and the reference of 1 bar the
change of the cell voltage at a current density i splits as

    ΔV(i) = ΔE_rev + i ΔHFR(i) + Δη_rest(i),

where ΔE_rev is the change of the Nernst term with water-saturated product gases (only the hydrogen partial pressure
p_c - p_sat changes), i ΔHFR the change of the ohmic loss from the measured HFR, and Δη_rest the change of the
HFR-free overpotential, activation and transport together, which these data do not separate (ID-1).

WE-25 compares the Nernst term of a pressure ratio with the work of compressing hydrogen mechanically (DR-19). The
reversible isothermal work R T ln(p2/p1) per mole equals nF times the Nernst term of dry gas, and isentropic
compression in N equal stages with intercooling to the inlet temperature needs

    W_N = N γ/(γ - 1) R T1 [(p2/p1)^((γ - 1)/(N γ)) - 1]

per mole of an ideal gas of constant heat-capacity ratio γ, which falls towards the isothermal work as N grows.
Units: V, A/cm², Ω cm², bar, K, J/mol.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import thermo
from .constants import FARADAY, M_H2, N_ELECTRONS, R_GAS, celsius_to_kelvin
from .efficiency import KWH

NF = N_ELECTRONS * FARADAY
P_REFERENCE = 1.0  # bar, the reference of the pressure series (test 1)
I_ONSET = 0.04  # A/cm², near the onset; inside the first two points of every curve of Fig. 8a
COMPARE_CURRENTS = (I_ONSET, 0.6, 1.0, 1.5, 1.96)  # A/cm²: the onset, the impedance currents, the last common point
P_ATM = 1.01325  # bar, for the gauge reading of the pressures (sensitivity only)
COMPRESSION_CASES = ((1.0, 5.0), (1.0, 30.0))  # bar: the pressures of WE-12 and of WE-03
STAGES = (1, 2, 3)


def nernst_shift(T, p_cathode, p_reference=P_REFERENCE, saturated: bool = True):
    """Change of the reversible voltage when the cathode pressure rises from ``p_reference`` to ``p_cathode`` at
    constant anode pressure, V. With saturated gases only the hydrogen partial pressure p_c - p_sat changes, so the
    anode pressure cancels."""
    p_anode = P_REFERENCE  # cancels in the difference
    return float(thermo.reversible_voltage_cell(T, p_cathode, p_anode, saturated=saturated)
                 - thermo.reversible_voltage_cell(T, p_reference, p_anode, saturated=saturated))


def voltage_at(curve: pd.DataFrame, i: float, method: str = "log") -> float:
    """Cell voltage of a measured curve at i, by linear interpolation in log10(i) (``"log"``, exact for a Tafel line)
    or in i (``"linear"``)."""
    g = curve.sort_values("i_A_cm2")
    x, V = g["i_A_cm2"].to_numpy(), g["V_cell_V"].to_numpy()
    if not x[0] <= i <= x[-1]:
        raise ValueError(f"{i} A/cm² lies outside the measured range {x[0]:.4f}-{x[-1]:.4f}")
    if method == "log":
        return float(np.interp(np.log10(i), np.log10(x), V))
    if method == "linear":
        return float(np.interp(i, x, V))
    raise ValueError(f"method must be 'log' or 'linear', not {method!r}")


def pressure_effect(pol: pd.DataFrame, hfr: pd.DataFrame, currents=COMPARE_CURRENTS,
                    p_reference: float = P_REFERENCE) -> pd.DataFrame:
    """ΔV and its parts for every pressure of the series against the reference, at ``currents``.

    The voltage is interpolated in log10(i) (the linear interpolation gives the sensitivity ``dV_linear_V``); the HFR
    is interpolated linearly in current between the impedance points and held at the end values beyond them (below
    0.6 A/cm² i ΔHFR is then below 0.1 mV). The temperature of the series is that of its tests (``T_C``)."""
    rows = []
    ref, ref_hfr = pol[pol["p_cat_bar"] == p_reference], hfr[hfr["p_cat_bar"] == p_reference]
    for p, g in pol[pol["p_cat_bar"] != p_reference].groupby("p_cat_bar"):
        h = hfr[hfr["p_cat_bar"] == p]
        T = celsius_to_kelvin(float(g["T_C"].iloc[0]))
        d_e = nernst_shift(T, p, p_reference)
        for i in currents:
            d_v = voltage_at(g, i) - voltage_at(ref, i)
            d_v_lin = voltage_at(g, i, "linear") - voltage_at(ref, i, "linear")
            d_hfr = float(np.interp(i, h["i_A_cm2"], h["HFR_ohm_cm2"])
                          - np.interp(i, ref_hfr["i_A_cm2"], ref_hfr["HFR_ohm_cm2"]))
            rows.append({"p_cat_bar": p, "i_A_cm2": i, "T_K": T, "dV_V": d_v, "dV_linear_V": d_v_lin,
                         "dE_rev_V": d_e, "dHFR_ohm_cm2": d_hfr, "d_ohmic_V": i * d_hfr,
                         "d_rest_V": d_v - d_e - i * d_hfr})
    return pd.DataFrame(rows)


def duplicate_scatter(curve: pd.DataFrame, max_gap: float = 0.005) -> float:
    """Difference between two points of a curve that lie within ``max_gap`` A/cm² of each other, after the slope of
    the curve between their neighbours is removed, V (NaN if the curve has no such pair)."""
    g = curve.sort_values("i_A_cm2").reset_index(drop=True)
    i, V = g["i_A_cm2"].to_numpy(), g["V_cell_V"].to_numpy()
    k = np.flatnonzero(np.diff(i) < max_gap)
    if not k.size:
        return float("nan")
    k = int(k[0])
    slope = (V[k + 2] - V[k - 1]) / (i[k + 2] - i[k - 1])
    return float(abs(V[k + 1] - V[k] - slope * (i[k + 1] - i[k])))


# --------------------------------------------------------------------------
# WE-25: electrochemical versus mechanical compression (DR-19)
# --------------------------------------------------------------------------


def heat_capacity_ratio_h2(T) -> float:
    """γ = c_p/c_v = c_p/(c_p - R) of hydrogen as an ideal gas at T (NIST Shomate data)."""
    cp = float(thermo.heat_capacity("H2", T))
    return cp / (cp - R_GAS)


def isothermal_work(T, p1, p2) -> float:
    """Reversible isothermal compression work of an ideal gas from p1 to p2, J/mol."""
    return float(R_GAS * T * np.log(p2 / p1))


def isentropic_work(T, p1, p2, stages: int = 1, gamma: float | None = None) -> float:
    """Isentropic compression work of an ideal gas from p1 to p2 in ``stages`` equal pressure ratios with
    intercooling to the inlet temperature T, J/mol (γ of hydrogen at T if not given)."""
    g = heat_capacity_ratio_h2(T) if gamma is None else gamma
    k = (g - 1.0) / g
    return float(stages / k * R_GAS * T * ((p2 / p1) ** (k / stages) - 1.0))


def equivalent_voltage(work_J_mol: float) -> float:
    """Work per mole of hydrogen as a cell voltage, W/(nF), V."""
    return work_J_mol / NF


def specific_work(work_J_mol: float) -> float:
    """Work per mole of hydrogen per kilogram of hydrogen, kWh/kg."""
    return work_J_mol / M_H2 / KWH


def compression_table(T, cases=COMPRESSION_CASES, stages=STAGES) -> pd.DataFrame:
    """For each pressure ratio: the Nernst terms (dry and saturated gases), the isothermal work and the isentropic
    work in 1, 2 and 3 stages, as equivalent voltages (V) and specific work (kWh/kg)."""
    rows = []
    for p1, p2 in cases:
        w_iso = isothermal_work(T, p1, p2)
        row = {"p1_bar": p1, "p2_bar": p2, "T_K": T, "gamma": heat_capacity_ratio_h2(T),
               "nernst_dry_V": nernst_shift(T, p2, p1, saturated=False),
               "nernst_sat_V": nernst_shift(T, p2, p1, saturated=True),
               "iso_V": equivalent_voltage(w_iso), "iso_kWh_kg": specific_work(w_iso)}
        for n in stages:
            w = isentropic_work(T, p1, p2, n)
            row[f"isentropic_{n}_V"] = equivalent_voltage(w)
            row[f"isentropic_{n}_kWh_kg"] = specific_work(w)
            row[f"isentropic_{n}_ratio"] = w / w_iso
        rows.append(row)
    return pd.DataFrame(rows)
