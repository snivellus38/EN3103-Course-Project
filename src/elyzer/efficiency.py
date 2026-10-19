"""Efficiency, energy, heat and cost (Module F; derivations DR-15, DR-16; WE-17, WE-18).

* Faraday's law (DR-15): the hydrogen production rate ṅ = η_F I/(nF) of a cell, the specific
  electricity consumption SEC = nF V/(M_H2 η_F) = 26.59 V/η_F kWh/kg, volumes at normal conditions
  (0 °C, 1.01325 bar, ideal gas), the stoichiometric water demand, and the balances of a stack:
  its active area for a given power, its heat duty and the coolant flow that removes it.
* Efficiencies (DR-16): the voltage efficiencies E_HHV/V and E_LHV/V with the standard heating
  values of hydrogen (25 °C); the energy efficiencies η_F E_HHV/V and η_F E_LHV/V; the Faradaic
  efficiency η_F = 1 - i_x/i; and the exergy (second-law) efficiency η_F E_rev/V. Per mole of
  hydrogen delivered, the electrical work is nF V/η_F, and V/η_F = E_rev + Σ η_k + V (1 - η_F)/η_F:
  each term's share of it, in percentage points, is additive, and the share of E_rev is the exergy
  efficiency.
* The loss ledger (WE-18): every contribution in mV, kWh/kg, efficiency points, W/cm² and ₹/kg.

Units: V, A, A/cm², W, kg, mol, K; prices in ₹/kWh. Scalar input returns a float.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import thermo
from .constants import FARADAY, M_H2, M_H2O, N_ELECTRONS, R_GAS, T_REF

NF = N_ELECTRONS * FARADAY  # C/mol of H2
KWH = 3.6e6  # J
SEC_PER_VOLT = NF / M_H2 / KWH  # kWh/(kg V), 26.590
T_NORMAL = 273.15  # K
P_NORMAL = 101325.0  # Pa
MOLAR_VOLUME_NORMAL = R_GAS * T_NORMAL / P_NORMAL  # m³/mol, ideal gas (22.414 L/mol)
SEC_NM3_PER_VOLT = NF / MOLAR_VOLUME_NORMAL / KWH  # kWh/(Nm³ V), 2.392
WATER_PER_H2 = M_H2O / M_H2  # kg of water split per kg of hydrogen (8.94)
E_HHV = float(thermo.thermoneutral_voltage(T_REF, "liquid"))  # V, higher heating value per nF (1.481 V)
E_LHV = float(thermo.thermoneutral_voltage(T_REF, "gas"))  # V, lower heating value per nF (1.253 V)
HHV_KWH_KG = SEC_PER_VOLT * E_HHV  # kWh/kg (39.4)
LHV_KWH_KG = SEC_PER_VOLT * E_LHV  # kWh/kg (33.3)

# Gas permeation through Nafion 117 (dry thickness 178 µm) measured during operation by Bernt et
# al. (2020, J. Electrochem. Soc. 167, 124502) at 80 °C: at 1 bar H2 partial pressure the H2
# permeation reaches 3.3 mA/cm² at 5 A/cm², ≈15 times the value at 0 A/cm² (0.31 mA cm⁻² bar⁻¹).
# The same authors note that at equal partial pressures the O2 permeation, expressed as the
# current density of the hydrogen it consumes, is very similar to that of H2.
H2_PERMEATION_BOUND = 3.3e-3  # A/cm²
H2_PERMEATION_NO_CURRENT = 0.31e-3  # A/cm² per bar of H2
PERMEATION_BOUND_THICKNESS_UM = 178.0
# the same measurement for Nafion 212 (dry thickness 51 µm): 1.10 mA cm⁻² bar⁻¹ without current
H2_PERMEATION_NO_CURRENT_N212 = 1.10e-3  # A/cm² per bar of H2
PERMEATION_THICKNESS_N212_UM = 51.0


@dataclass(frozen=True)
class Price:
    value: float  # ₹/kWh
    description: str
    source: str  # bibliography key


# Electricity prices of the loss ledger: a tariff of new solar power and an industrial grid tariff
PRICES = {
    "solar": Price(2.48, "tariff of 450 MW of ISTS-connected solar PV (SECI Tranche XVI), adopted by "
                         "CERC on 31 January 2025 (Petition 346/AT/2024)", "CERC2025"),
    "grid": Price(7.69, "energy charge of HT-II industries above 150 kVA, Option 2 (no time-of-day "
                        "tariff), Assam, FY 2026-27 (AERC tariff order of 6 March 2026)", "AERC2026"),
}


def _out(value):
    return float(value) if np.ndim(value) == 0 else np.asarray(value)


def _f(x):
    return np.asarray(x, dtype=float)


# --------------------------------------------------------------------------
# Faraday's law and specific consumption (DR-15)
# --------------------------------------------------------------------------


def hydrogen_rate(current, eta_F=1.0):
    """ṅ_H2 = η_F I/(nF), mol/s, for a current I in A through one cell (or I summed over the cells)."""
    return _out(_f(eta_F) * _f(current) / NF)


def specific_consumption(V, eta_F=1.0):
    """Specific electricity consumption nF V/(M_H2 η_F), kWh per kg of hydrogen, at cell voltage V."""
    return _out(SEC_PER_VOLT * _f(V) / _f(eta_F))


def specific_consumption_nm3(V, eta_F=1.0):
    """Specific electricity consumption nF V/(V_m η_F), kWh per normal cubic metre of hydrogen."""
    return _out(SEC_NM3_PER_VOLT * _f(V) / _f(eta_F))


def normal_volume(moles):
    """Volume at normal conditions (0 °C, 1.01325 bar) of an ideal gas, m³."""
    return _out(_f(moles) * MOLAR_VOLUME_NORMAL)


# --------------------------------------------------------------------------
# Efficiencies (DR-16)
# --------------------------------------------------------------------------


def voltage_efficiency(V, basis: str = "HHV"):
    """E_HHV/V or E_LHV/V with the standard heating values of hydrogen."""
    e = {"HHV": E_HHV, "LHV": E_LHV}[basis]
    return _out(e / _f(V))


def energy_efficiency(V, eta_F=1.0, basis: str = "HHV"):
    """Heating value of the hydrogen delivered over the electrical energy, η_F E_basis/V
    (= heating value/SEC)."""
    return _out(_f(eta_F) * voltage_efficiency(V, basis))


def exergy_efficiency(V, e_rev, eta_F=1.0):
    """Second-law efficiency η_F E_rev/V: the minimum electrical work at the operating temperature
    and pressures (DR-01) over the actual work, per mole of hydrogen delivered."""
    return _out(_f(eta_F) * _f(e_rev) / _f(V))


def faradaic_efficiency(i, i_x):
    """η_F = 1 - i_x/i, with i_x the current density equivalent to the hydrogen lost: the H2
    permeation current density plus that of the H2 consumed by permeating O2."""
    return _out(1.0 - _f(i_x) / _f(i))


def crossover_bound(thickness_um):
    """Upper bound of i_x for a Nafion membrane of the given dry thickness near 1 bar of each gas,
    A/cm²: the H2 bound of Bernt et al. (2020) scaled with the inverse thickness, counted twice
    (H2 and O2)."""
    return _out(2 * H2_PERMEATION_BOUND * PERMEATION_BOUND_THICKNESS_UM / _f(thickness_um))


def faradaic_bound(i, i_x_max):
    """Faradaic efficiency and its standard uncertainty when i_x is only known to lie in
    [0, i_x_max] (rectangular distribution, GUM 4.3.7): 1 - i_x_max/(2i) and i_x_max/(2√3 i)."""
    i = _f(i)
    return _out(1.0 - _f(i_x_max) / (2 * i)), _out(_f(i_x_max) / (2 * np.sqrt(3.0) * i))


def faradaic_voltage(V, eta_F):
    """Voltage equivalent of the Faradaic loss, V (1 - η_F)/η_F: the extra cell voltage that would
    cost the same electrical energy per mole of hydrogen delivered."""
    return _out(_f(V) * (1.0 - _f(eta_F)) / _f(eta_F))


def efficiency_points(eta_k, V, eta_F=1.0):
    """Share of the electrical energy per mole of hydrogen delivered that a voltage term η_k takes,
    100 η_k η_F/V, in percentage points (the term may also be E_rev or the Faradaic voltage)."""
    return _out(100.0 * _f(eta_k) * _f(eta_F) / _f(V))


# --------------------------------------------------------------------------
# Heat and scale (DR-02, DR-07, DR-15)
# --------------------------------------------------------------------------


def heat_duty(V, current, e_tn):
    """Heat released by the cells, I (V - E_tn), W (negative: absorbed), for I in A summed over
    the cells of a stack."""
    return _out(_f(current) * (_f(V) - _f(e_tn)))


def water_heat_capacity(T):
    """Specific isobaric heat capacity of liquid water, J/(kg K) (NIST Shomate data, thermo)."""
    return _out(thermo.heat_capacity("H2O(l)", T) / M_H2O)


def coolant_flow(heat_W, delta_T, T):
    """Mass flow of liquid water that removes ``heat_W`` with a temperature rise ``delta_T``, kg/s."""
    return _out(_f(heat_W) / (water_heat_capacity(T) * delta_T))


@dataclass(frozen=True)
class Stack:
    """A stack that consumes ``power_W`` with every cell at one operating point."""

    power_W: float
    i_A_cm2: float
    V_cell: float
    eta_F: float
    area_m2: float  # active area summed over the cells
    h2_kg_h: float
    h2_Nm3_h: float
    water_kg_h: float  # stoichiometric
    heat_W: float  # dry product gases, I (V - E_tn)
    heat_sat_W: float  # product gases saturated with vapour, I (V - E_tn,sat): the coolant duty
    coolant_kg_s: float  # removes heat_sat_W with the temperature rise delta_T
    delta_T: float
    sec_kWh_kg: float


def scale_to_power(power_W: float, i_A_cm2: float, V_cell: float, T_K: float, e_tn: float,
                   e_tn_sat: float, eta_F: float = 1.0, delta_T: float = 5.0) -> Stack:
    """The active area that consumes ``power_W`` at the operating point (i, V) of a cell, with its
    hydrogen output, water demand, heat duty for both control volumes, the coolant flow for the
    saturated case and the specific consumption. The cell number only divides the active area and
    the current between the cells; it changes none of these totals."""
    area_cm2 = power_W / (V_cell * i_A_cm2)
    current = i_A_cm2 * area_cm2  # A, summed over the cells
    n = float(hydrogen_rate(current, eta_F))
    heat_sat = float(heat_duty(V_cell, current, e_tn_sat))
    return Stack(power_W, i_A_cm2, V_cell, eta_F, area_cm2 * 1e-4, 3600 * n * M_H2,
                 3600 * float(normal_volume(n)), 3600 * n * M_H2 * WATER_PER_H2,
                 float(heat_duty(V_cell, current, e_tn)), heat_sat,
                 float(coolant_flow(heat_sat, delta_T, T_K)), delta_T,
                 float(specific_consumption(V_cell, eta_F)))


# --------------------------------------------------------------------------
# Loss ledger (WE-18)
# --------------------------------------------------------------------------


def ledger(contributions: dict, V: float, i: float, eta_F: float = 1.0, prices: dict | None = None,
           heat: dict | None = None) -> pd.DataFrame:
    """Every term of V/η_F in mV, kWh/kg, efficiency points, W/cm² and ₹/kg.

    ``contributions`` maps a name to (value, U) in V, U being the expanded uncertainty; the values
    are E_rev, the overpotentials and the Faradaic voltage (faradaic_voltage), which together add up
    to V/η_F. ``heat`` maps a name to (value, U) of the voltage whose product with i is its heat
    flux, where that differs from the contribution: for E_rev, -TΔS/(nF), the reversible heat; for
    the Faradaic voltage, zero, since its energy leaves with the lost hydrogen. Prices default to
    PRICES. Every column is proportional to a voltage, so the uncertainties scale with the same
    factors.
    """
    prices = PRICES if prices is None else prices
    heat = {} if heat is None else heat
    rows = []
    for name, (value, U) in contributions.items():
        h, U_h = heat.get(name, (value, U))
        row = {"contribution": name, "mV": 1e3 * value, "U_mV": 1e3 * U,
               "kWh_kg": SEC_PER_VOLT * value, "U_kWh_kg": SEC_PER_VOLT * U,
               "points": float(efficiency_points(value, V, eta_F)),
               "U_points": float(efficiency_points(U, V, eta_F)),
               "W_cm2": h * i, "U_W_cm2": U_h * i}
        for label, price in prices.items():
            p = price.value if isinstance(price, Price) else float(price)
            row[f"INR_kg_{label}"] = SEC_PER_VOLT * value * p
            row[f"U_INR_kg_{label}"] = SEC_PER_VOLT * U * p
        rows.append(row)
    return pd.DataFrame(rows)
