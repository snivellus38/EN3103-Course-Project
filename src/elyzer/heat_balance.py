"""Measured heat balance of the D1 stack from its water temperatures (WE-26; report §4.9).

The anode water enters at T_in with the volume flow Q and leaves at T_out; it takes up

    Q_w = ṁ [h(T_out) - h(T_in)],    ṁ = ρ(T_in) Q,

with the density and enthalpy of liquid water from IAPWS-IF97 region 1. The heat that the stack releases follows
from its measured voltage and the thermoneutral voltage of a control volume (DR-02, DR-06),

    Q_pred = N I (V - E_tn)        (dry product gases),
    Q_pred,sat = N I (V - E_tn,sat)  (product gases saturated with vapour).

If the stack were at steady state and its other heat flows (to the surroundings, with the cathode stream) did not
change with current, every additional watt released would appear in the water: the slope of Q_w against Q_pred over
the current steps would be 1 for the right control volume. The slope over the steps at i >= 0.4 A/cm², after the
start of a run has settled, measures the fraction of the additional heat that the water carries at the end of a
30 s step; the rate at which the outlet temperature still rises tells whether the stack had reached steady state.
Units: W, K, A/cm², V.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from . import thermo
from .constants import celsius_to_kelvin
from .datasets import D1_N_CELLS

I_MIN_SLOPE = 0.4  # A/cm², lowest current density of the slope fits (the start of each run has settled)
LEVEL = 0.95


def water_heat_uptake(steps: pd.DataFrame) -> pd.DataFrame:
    """Mass flow and heat uptake of the anode water at every step (columns of ``datasets.d1_step_ends``)."""
    out = steps.copy()
    T_in, T_out = celsius_to_kelvin(out["T_an_in_C"].to_numpy()), celsius_to_kelvin(out["T_an_out_C"].to_numpy())
    p = out["p_an_bar"].to_numpy()
    out["m_dot_kg_s"] = thermo.water_density(T_in, p) * out["flow_an_L_min"].to_numpy() * 1e-3 / 60.0
    out["Q_w_W"] = out["m_dot_kg_s"] * (thermo.water_enthalpy(T_out, p) - thermo.water_enthalpy(T_in, p))
    out["mcp_W_K"] = out["m_dot_kg_s"] * thermo.water_heat_capacity_if97(0.5 * (T_in + T_out), p)
    return out


def predicted_heat(steps: pd.DataFrame) -> pd.DataFrame:
    """Heat released by the stack for dry and for saturated product gases, at the cell temperature (mean of the
    anode inlet and outlet), with the pressures of the step."""
    out = steps.copy()
    T = celsius_to_kelvin(out["T_C"].to_numpy())
    power = D1_N_CELLS * out["I_A"].to_numpy()
    out["E_tn_V"] = thermo.thermoneutral_voltage(T)
    out["E_tn_sat_V"] = thermo.thermoneutral_voltage_saturated(T, out["p_cat_bar"].to_numpy(), out["p_an_bar"].to_numpy())
    out["Q_pred_W"] = power * (out["V_cell_V"].to_numpy() - out["E_tn_V"].to_numpy())
    out["Q_pred_sat_W"] = power * (out["V_cell_V"].to_numpy() - out["E_tn_sat_V"].to_numpy())
    out["Q_latent_W"] = out["Q_pred_W"] - out["Q_pred_sat_W"]
    return out


def balance(steps: pd.DataFrame) -> pd.DataFrame:
    """Every step with the heat uptake of the water and the predicted heat release."""
    return predicted_heat(water_heat_uptake(steps))


def incremental_fraction(bal: pd.DataFrame, i_min: float = I_MIN_SLOPE) -> pd.DataFrame:
    """Slope of Q_w against the predicted heat (dry and saturated) by least squares over the steps at i >= i_min,
    with its 95 % interval, per nominal temperature; also the predicted heat range covered by the fit."""
    rows = []
    for c, g in bal[bal["i_A_cm2"] >= i_min].groupby("T_set_C"):
        for control, column in (("dry", "Q_pred_W"), ("saturated", "Q_pred_sat_W")):
            x, y = g[column].to_numpy(), g["Q_w_W"].to_numpy()
            X = np.column_stack([x, np.ones_like(x)])
            coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
            dof = len(x) - 2
            s2 = float(np.sum((y - X @ coef) ** 2)) / dof
            se = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0]))
            rows.append({"T_set_C": int(c), "control": control, "n": len(x), "slope": float(coef[0]),
                         "slope_hw": float(student_t.ppf(0.5 + LEVEL / 2, dof)) * se, "intercept_W": float(coef[1]),
                         "rms_W": float(np.sqrt(s2)), "Q_pred_min_W": float(x.min()), "Q_pred_max_W": float(x.max())})
    return pd.DataFrame(rows)


def end_state(bal: pd.DataFrame) -> pd.DataFrame:
    """At the last step of every run: the outlet heating rate (K/min), the heat released for both control volumes,
    the latent heat of the vapour, and the temperature rise of the anode water that each heat would cause at steady
    state, ΔT = Q/(ṁ c_p), with the difference between the control volumes."""
    rows = []
    for c, g in bal.groupby("T_set_C"):
        r = g.loc[g["i_A_cm2"].idxmax()]
        rows.append({"T_set_C": int(c), "i_A_cm2": float(r["i_A_cm2"]), "dTout_dt_K_min": 60.0 * float(r["dTout_dt_K_s"]),
                     "Q_pred_W": float(r["Q_pred_W"]), "Q_pred_sat_W": float(r["Q_pred_sat_W"]),
                     "Q_latent_W": float(r["Q_latent_W"]), "mcp_W_K": float(r["mcp_W_K"]),
                     "dT_dry_K": float(r["Q_pred_W"] / r["mcp_W_K"]), "dT_sat_K": float(r["Q_pred_sat_W"] / r["mcp_W_K"]),
                     "dT_latent_K": float(r["Q_latent_W"] / r["mcp_W_K"]),
                     "T_out_minus_in_K": float(r["T_an_out_C"] - r["T_an_in_C"])})
    return pd.DataFrame(rows)
