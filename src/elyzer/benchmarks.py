"""Benchmarks as equivalent cell voltages, and the voltage budget of a target (WE-20; report §4.9).

The U.S. Department of Energy states technical targets for PEM electrolysis stacks (Hydrogen and Fuel Cell
Technologies Office, "Technical Targets for Proton Exchange Membrane Electrolysis", web page read on 2026-10-20):

    ============  ======================  ===============================
    level         performance             electrical efficiency
    ============  ======================  ===============================
    2022 status   2.0 A/cm² at 1.9 V      51 kWh/kg (65 % of the LHV)
    2026 target   3.0 A/cm² at 1.8 V      48 kWh/kg (69 %)
    ultimate      3.0 A/cm² at 1.6 V      43 kWh/kg (77 %)
    ============  ======================  ===============================

with efficiencies on the LHV basis that allow a loss of 2.5 % to hydrogen crossover; the page states no temperature
or pressure. A specific consumption corresponds to the cell voltage V = η_F SEC / c_SEC (DR-15). At a target (i, V)
the overpotential allowed is V - E_rev, and with the HFR-free overpotential of D1 extrapolated by the model forms of
WE-14, the HFR that would meet the target is HFR* = (V - E_rev - η_rest(i)) / i.
Units: A/cm², V, Ω cm², kWh/kg.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .decomposition import FORMS, contribution, evaluation_point
from .efficiency import LHV_KWH_KG, SEC_PER_VOLT
from .fitting import derived
from .impedance import form_fits

DOE_CROSSOVER_LOSS = 0.025  # efficiency loss to hydrogen crossover allowed in the DOE targets


@dataclass(frozen=True)
class Target:
    name: str
    i_A_cm2: float
    V: float
    sec_kWh_kg: float
    lhv_pct: float


DOE_TARGETS = (
    Target("2022 status", 2.0, 1.9, 51.0, 65.0),
    Target("2026 target", 3.0, 1.8, 48.0, 69.0),
    Target("Ultimate", 3.0, 1.6, 43.0, 77.0),
)
BUDGET_CURVE = 60  # °C, the D1 temperature closest to the operation the targets imply


def equivalent_voltage(sec_kWh_kg: float, eta_F: float = 1.0) -> float:
    """Cell voltage that consumes ``sec_kWh_kg`` per kilogram of hydrogen at the Faradaic efficiency η_F, V."""
    return eta_F * sec_kWh_kg / SEC_PER_VOLT


def lhv_efficiency(sec_kWh_kg: float) -> float:
    """Energy efficiency on the LHV basis of a specific consumption."""
    return LHV_KWH_KG / sec_kWh_kg


def rest_overpotential(result, data: pd.DataFrame, curve, i: float) -> tuple[float, float, int]:
    """HFR-free overpotential (activation and transport) of a fitted form at i, with its standard uncertainty and
    degrees of freedom by the delta method; beyond the measured range the form is extrapolated, with the cell
    temperature and E_rev of the last point."""
    return derived(result, contribution(result, "act_mt", evaluation_point(data, curve, i)))


def voltage_budget(pol: pd.DataFrame, eis: pd.DataFrame, curve: int = BUDGET_CURVE, fits: tuple | None = None,
                   targets=DOE_TARGETS) -> pd.DataFrame:
    """Each target against the D1 stack at ``curve`` °C: E_rev, the overpotential allowed, the ohmic loss with the
    measured HFR, the HFR-free overpotential of each form (value and 95 % half-width) and their range, the D1 voltage
    at the target current density, and the HFR that would meet the target with the HFR-free overpotential of D1."""
    from scipy.stats import t as student_t

    data, fit = fits if fits is not None else form_fits(pol, eis)
    hfr = float(eis.loc[eis["T_set_C"] == curve, "HFR_ohm_cm2"].mean())
    rows = []
    for tgt in targets:
        at = evaluation_point(data, curve, tgt.i_A_cm2)
        e_rev = float(at["E_rev_V"][0])
        row = {"name": tgt.name, "i_A_cm2": tgt.i_A_cm2, "V_target": tgt.V, "sec_kWh_kg": tgt.sec_kWh_kg,
               "lhv_pct": tgt.lhv_pct, "V_eq": equivalent_voltage(tgt.sec_kWh_kg),
               "V_eq_crossover": equivalent_voltage(tgt.sec_kWh_kg, 1.0 - DOE_CROSSOVER_LOSS),
               "lhv_from_sec_pct": 100.0 * lhv_efficiency(tgt.sec_kWh_kg), "E_rev_V": e_rev,
               "allowed_V": tgt.V - e_rev, "HFR_ohm_cm2": hfr, "ohmic_V": tgt.i_A_cm2 * hfr,
               "extrapolated": bool(tgt.i_A_cm2 > 1.01 * data.loc[data["curve"] == curve, "i_A_cm2"].max())}
        values = []
        for form in FORMS:
            value, u, dof = rest_overpotential(fit[(form, curve)], data, curve, tgt.i_A_cm2)
            row[f"rest_{form}_V"] = value
            row[f"rest_{form}_hw_V"] = float(student_t.ppf(0.975, dof)) * u
            values.append(value)
        row["rest_min_V"], row["rest_max_V"] = min(values), max(values)
        row["V_D1_min"] = e_rev + row["ohmic_V"] + row["rest_min_V"]
        row["V_D1_max"] = e_rev + row["ohmic_V"] + row["rest_max_V"]
        # the HFR that meets the target: largest with the smallest η_rest, smallest with the largest
        row["HFR_needed_max"] = (row["allowed_V"] - row["rest_min_V"]) / tgt.i_A_cm2
        row["HFR_needed_min"] = (row["allowed_V"] - row["rest_max_V"]) / tgt.i_A_cm2
        rows.append(row)
    return pd.DataFrame(rows)


def gap_to_status(pol: pd.DataFrame, target: Target = DOE_TARGETS[0]) -> pd.Series:
    """Measured D1 cell voltage at the current density of ``target`` minus its voltage, per nominal temperature, V
    (linear interpolation; the curves end at 1.98-2.00 A/cm², so 2 A/cm² is reached by a short extrapolation with the
    slope of the last two points)."""
    out = {}
    for c, g in pol.groupby("T_set_C"):
        g = g.sort_values("i_A_cm2")
        i, V = g["i_A_cm2"].to_numpy(), g["V_cell_V"].to_numpy()
        x = target.i_A_cm2
        v = float(np.interp(x, i, V)) if x <= i[-1] else float(V[-1] + (x - i[-1]) * (V[-1] - V[-2]) / (i[-1] - i[-2]))
        out[int(c)] = v - target.V
    return pd.Series(out, name="gap_V")
