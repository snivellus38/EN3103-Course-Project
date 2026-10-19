"""Energy, efficiency and heat of the D1 stack (Module F applied; WE-17, WE-18; report §3.6, §4.1, §4.8).

* Measured performance (WE-17): at every measured point the specific electricity consumption, the energy
  efficiencies on the HHV and LHV basis and the exergy efficiency, with the Faradaic efficiency bounded from gas
  permeation (``efficiency.faradaic_bound``), and the heat flux split into the ohmic heat i²R_HF, the heat of the
  HFR-free overpotential and the reversible heat absorbed, for dry and for water-saturated product gases. These use
  the measured voltage and HFR only.
* Thermoneutral current density (WE-17): the current density at which each HFR-constrained model form of the
  decomposition (``decomposition.FORMS``) reaches E_tn or E_tn,sat, with the budget of ``decomposition.budget``:
  parameter (delta method, residual bootstrap, profile likelihood), model form and data components.
* Scale-up (WE-17): a stack of given power at a D1 operating point (``efficiency.scale_to_power``).

Units: V, A/cm², W/cm², K, bar.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import decomposition, efficiency, thermo
from .cell_model import d1_fit_data, point
from .datasets import D1_AREA_CM2, D1_MODEL_MEMBRANE_UM, D1_N_CELLS
from .fitting import bootstrap, curve_data, derived, fit, profile_derived

CONTROL_VOLUMES = {"i_tn": "dry", "i_tn_sat": "saturated"}  # contribution name -> product gases
I_BRACKET = (1e-3, 2.0)  # A/cm², where the thermoneutral crossings are sought
ROOT_TOL = 1e-12  # A/cm²
SCALE_POWER_W = 1e6
SCALE_CURRENTS = (1.0, 2.0)  # A/cm²
SCALE_CURVE = 60
COOLANT_DELTA_T = 5.0  # K, temperature rise of the coolant water across the stack (design choice)


def crossover_bound() -> float:
    """Bound of the lost current density i_x of D1, A/cm² (``efficiency.crossover_bound`` for the membrane of the data
    authors' model)."""
    return float(efficiency.crossover_bound(D1_MODEL_MEMBRANE_UM))


def curve_pressures(pol: pd.DataFrame) -> dict:
    """Mean cathode and anode pressure (bar) of each nominal temperature."""
    g = pol.groupby("T_set_C")[["p_cat_bar", "p_an_bar"]].mean()
    return {int(c): (float(r["p_cat_bar"]), float(r["p_an_bar"])) for c, r in g.iterrows()}


def thermoneutral_voltage(T_K, control: str, pressures: tuple[float, float]):
    """E_tn for dry product gases or E_tn,sat for gases saturated with vapour at the cell pressures."""
    if control == "dry":
        return thermo.thermoneutral_voltage(T_K)
    return thermo.thermoneutral_voltage_saturated(T_K, *pressures)


# --------------------------------------------------------------------------
# Measured performance and heat partition
# --------------------------------------------------------------------------


def measured_performance(pol: pd.DataFrame, eis: pd.DataFrame) -> pd.DataFrame:
    """Energy, efficiency and heat at every D1 point, from the measured voltage and the mean HFR.

    The Faradaic efficiency is the midpoint of its bound with its standard uncertainty u_eta_F; the uncertainty of
    the consumption and the efficiencies follows from it (the voltage is measured). The edges of the bound are given
    as well: the columns ``*_V`` hold the values for η_F = 1 (the cell voltage alone) and ``*_bound`` those for
    η_F = 1 - i_x,max/i. Heat fluxes in W/cm² (positive: released) and the stack quantities of the ten-cell D1 stack
    (25 cm² cells)."""
    data = d1_fit_data(pol, eis)
    pressures = curve_pressures(pol)
    i, V, T = data["i_A_cm2"].to_numpy(), data["V_cell_V"].to_numpy(), data["T_K"].to_numpy()
    e_rev, hfr = data["E_rev_V"].to_numpy(), data["HFR_ohm_cm2"].to_numpy()
    e_tn = thermo.thermoneutral_voltage(T)
    e_tn_sat = np.array([float(thermoneutral_voltage(t, "saturated", pressures[int(c)]))
                         for t, c in zip(T, data["curve"])])
    eta_F, u_eta_F = efficiency.faradaic_bound(i, crossover_bound())
    sec = efficiency.specific_consumption(V, eta_F)
    stack_current = i * D1_AREA_CM2
    out = pd.DataFrame({
        "T_set_C": data["curve"], "i_A_cm2": i, "V_cell_V": V, "T_K": T, "E_rev_V": e_rev, "E_tn_V": e_tn,
        "E_tn_sat_V": e_tn_sat, "HFR_ohm_cm2": hfr, "eta_F": eta_F, "u_eta_F": u_eta_F,
        "SEC_kWh_kg": sec, "u_SEC_kWh_kg": sec * u_eta_F / eta_F,
        "eff_HHV": efficiency.energy_efficiency(V, eta_F), "eff_LHV": efficiency.energy_efficiency(V, eta_F, "LHV"),
        "eff_exergy": efficiency.exergy_efficiency(V, e_rev, eta_F),
        "q_ohmic_W_cm2": i * i * hfr, "q_rest_W_cm2": i * (V - e_rev - i * hfr), "q_reversible_W_cm2": -i * (e_tn - e_rev),
        "q_W_cm2": i * (V - e_tn), "q_latent_W_cm2": -i * (e_tn_sat - e_tn), "q_sat_W_cm2": i * (V - e_tn_sat),
        "stack_power_W": D1_N_CELLS * stack_current * V,
        "stack_h2_g_h": 3600e3 * D1_N_CELLS * efficiency.hydrogen_rate(stack_current, eta_F) * efficiency.M_H2,
        "stack_heat_W": D1_N_CELLS * efficiency.heat_duty(V, stack_current, e_tn),
        "stack_heat_sat_W": D1_N_CELLS * efficiency.heat_duty(V, stack_current, e_tn_sat),
    })
    for key in ("eff_HHV", "eff_LHV", "eff_exergy"):
        out[f"u_{key}"] = out[key] * u_eta_F / eta_F
    eta_min = efficiency.faradaic_efficiency(i, crossover_bound())
    out["eta_F_bound"] = eta_min
    out["SEC_V_kWh_kg"] = efficiency.specific_consumption(V)
    out["SEC_bound_kWh_kg"] = efficiency.specific_consumption(V, eta_min)
    for basis in ("HHV", "LHV"):
        out[f"eff_{basis}_V"] = efficiency.energy_efficiency(V, 1.0, basis)
        out[f"eff_{basis}_bound"] = efficiency.energy_efficiency(V, eta_min, basis)
    out["eff_exergy_V"] = efficiency.exergy_efficiency(V, e_rev)
    out["eff_exergy_bound"] = efficiency.exergy_efficiency(V, e_rev, eta_min)
    return out


# --------------------------------------------------------------------------
# Model-based thermoneutral current density with its budget
# --------------------------------------------------------------------------


def thermoneutral_function(result, data: pd.DataFrame, curve, control: str, pressures: tuple[float, float]):
    """i_tn(θ): the current density at which the fitted model reaches the thermoneutral voltage, with the cell
    temperature and E_rev interpolated in current along the curve and its (mean) HFR."""
    g = curve_data(data, curve).sort_values("i_A_cm2")
    i_pts, T_pts, e_pts = g["i_A_cm2"].to_numpy(), g["T_K"].to_numpy(), g["E_rev_V"].to_numpy()
    hfr = float(g["HFR_ohm_cm2"].mean())

    def gap(i, theta):
        T = float(np.interp(i, i_pts, T_pts))
        at = point(curve, i, T, float(np.interp(i, i_pts, e_pts)), hfr)
        return float(result.model.predict(theta, at, result.curves)[0] - thermoneutral_voltage(T, control, pressures))

    def i_tn(theta):
        return brentq(gap, *I_BRACKET, args=(theta,), xtol=ROOT_TOL, rtol=4 * np.finfo(float).eps)

    return i_tn


def thermoneutral_rows(form: str, data: pd.DataFrame, curve, pressures: tuple[float, float], with_checks: bool = True,
                       n_boot: int = decomposition.N_BOOT, seed: int = decomposition.SEED) -> list[dict]:
    """Fit one form to one curve and give i_tn and i_tn,sat with the delta-method interval and, if ``with_checks``,
    the residual-bootstrap and profile-likelihood intervals, in the layout of ``decomposition.form_results``."""
    d = curve_data(data, curve)
    r = fit(decomposition.FORMS[form], d)
    funcs = {name: thermoneutral_function(r, data, curve, control, pressures) for name, control in CONTROL_VOLUMES.items()}
    boot = bootstrap(r, d, funcs, n_boot=n_boot, seed=seed) if with_checks else None
    rows = []
    for name, func in funcs.items():
        value, u, dof = derived(r, func)
        row = {"form": form, "curve": curve, "i_A_cm2": 0.0, "contribution": name, "value": value, "u_cov": u,
               "dof": dof, "hw_cov": decomposition._t(dof) * u}
        if with_checks:
            q = np.asarray(boot[name])
            lo, hi = np.percentile(q[np.isfinite(q)], [100 * (1 - decomposition.LEVEL) / 2,
                                                       100 * (1 + decomposition.LEVEL) / 2])
            prof = profile_derived(r, d, func, level=decomposition.LEVEL)
            row.update({"boot_low": lo, "boot_high": hi, "prof_low": prof.interval[0], "prof_high": prof.interval[1]})
        rows.append(row)
    return rows


def _task(args):
    form, variant, curve, pol, eis = args
    if variant == "hfr_plus_se":
        data = d1_fit_data(pol, eis)
        data["HFR_ohm_cm2"] = data["HFR_ohm_cm2"] + data["curve"].map(decomposition._hfr_se(eis))
    else:
        data = decomposition._data_variant(pol, eis, variant)
    rows = thermoneutral_rows(form, data, curve, curve_pressures(pol)[curve], with_checks=variant == "reference")
    return [{**row, "variant": variant} for row in rows]


def run_thermoneutral(pol: pd.DataFrame, eis: pd.DataFrame, workers: int | None = None) -> pd.DataFrame:
    """i_tn and i_tn,sat for every form, data variant and temperature of D1 (checks only for the reference)."""
    curves = sorted(int(c) for c in pol["T_set_C"].unique())
    tasks = [(form, variant, c, pol, eis) for form in decomposition.FORMS for variant in decomposition.VARIANTS
             for c in curves]
    if workers == 1:
        results = [_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_task, tasks))
    return pd.DataFrame([row for rows in results for row in rows])


def thermoneutral_budget(results: pd.DataFrame, n_hfr: pd.Series) -> pd.DataFrame:
    """The budget of ``decomposition.budget`` for the thermoneutral current densities."""
    return decomposition.budget(results, n_hfr).drop(columns="i_A_cm2")


# --------------------------------------------------------------------------
# Scale-up
# --------------------------------------------------------------------------


def operating_point(budget: pd.DataFrame, pol: pd.DataFrame, eis: pd.DataFrame, curve, i: float) -> dict:
    """A D1 operating point from the decomposition budget: the cell voltage E_rev + η_ohm + (η_act + η_mt), using the
    budget of the sum of activation and transport, whose parts are anticorrelated; its standard uncertainty with
    the three budgets combined as if independent (an upper bound, since the temperature variants move E_rev and the
    fitted overpotentials in opposite directions); the cell temperature; both thermoneutral voltages; and the
    Faradaic efficiency with its standard uncertainty."""
    b = budget.set_index(["curve", "i_A_cm2", "contribution"])
    parts = [b.loc[(curve, i, name)] for name in ("E_rev", "ohmic", "act_mt")]
    at = decomposition.evaluation_point(d1_fit_data(pol, eis), curve, i)
    T = float(at["T_K"][0])
    pressures = curve_pressures(pol)[curve]
    eta_F, u_eta_F = efficiency.faradaic_bound(i, crossover_bound())
    return {"curve": curve, "i_A_cm2": i, "V": float(sum(p["value"] for p in parts)),
            "u_V": float(np.sqrt(sum(p["u_c"] ** 2 for p in parts))), "T_K": T,
            "E_rev": float(parts[0]["value"]), "E_tn": float(thermoneutral_voltage(T, "dry", pressures)),
            "E_tn_sat": float(thermoneutral_voltage(T, "saturated", pressures)), "eta_F": eta_F, "u_eta_F": u_eta_F}


K95 = 1.96  # coverage factor of the combined Type B components (infinite degrees of freedom, as in the budget)


def performance_at(budget: pd.DataFrame, pol: pd.DataFrame, eis: pd.DataFrame,
                   currents=decomposition.CURRENTS) -> pd.DataFrame:
    """Specific consumption, efficiencies and heat fluxes at the operating points of the decomposition, with expanded
    uncertainties (K95) from the cell voltage and the Faradaic efficiency (relative components in quadrature; the
    heat fluxes depend on the voltage only)."""
    curves = sorted(int(c) for c in budget["curve"].unique())
    rows = []
    for c in curves:
        for i in currents:
            op = operating_point(budget, pol, eis, c, i)
            V, u_V, eta_F, u_eta = op["V"], op["u_V"], op["eta_F"], op["u_eta_F"]
            rel = float(np.hypot(u_V / V, u_eta / eta_F))
            row = {**op, "SEC_kWh_kg": float(efficiency.specific_consumption(V, eta_F)),
                   "eff_HHV": float(efficiency.energy_efficiency(V, eta_F)),
                   "eff_LHV": float(efficiency.energy_efficiency(V, eta_F, "LHV")),
                   "eff_exergy": float(efficiency.exergy_efficiency(V, op["E_rev"], eta_F)),
                   "q_W_cm2": i * (V - op["E_tn"]), "q_sat_W_cm2": i * (V - op["E_tn_sat"])}
            for key in ("SEC_kWh_kg", "eff_HHV", "eff_LHV", "eff_exergy"):
                row[f"U_{key}"] = K95 * row[key] * rel
            row["U_V"] = K95 * u_V
            row["eta_F_min"] = float(efficiency.faradaic_efficiency(i, crossover_bound()))  # lower edge of the bound
            row["U_q_W_cm2"] = row["U_q_sat_W_cm2"] = K95 * i * u_V
            rows.append(row)
    return pd.DataFrame(rows)


def scale_up(budget: pd.DataFrame, pol: pd.DataFrame, eis: pd.DataFrame, power_W: float = SCALE_POWER_W,
             currents=SCALE_CURRENTS, curve=SCALE_CURVE, delta_T: float = COOLANT_DELTA_T) -> pd.DataFrame:
    """A stack of ``power_W`` at D1 operating points (``efficiency.scale_to_power``), with standard uncertainties
    from the cell voltage and the Faradaic efficiency: relative u of the consumption and the hydrogen output
    sqrt((u_V/V)² + (u_ηF/η_F)²), of the area u_V/V, and of the heat duty P E_tn u_V/V² (the products leave the
    cell, so η_F does not enter)."""
    rows = []
    for i in currents:
        op = operating_point(budget, pol, eis, curve, i)
        V, u_V = op["V"], op["u_V"]
        s = efficiency.scale_to_power(power_W, i, V, op["T_K"], op["E_tn"], op["E_tn_sat"], op["eta_F"], delta_T)
        rel = float(np.hypot(u_V / V, op["u_eta_F"] / op["eta_F"]))
        row = {**op, **s.__dict__}
        row.update({"u_area_m2": s.area_m2 * u_V / V, "u_h2_kg_h": s.h2_kg_h * rel, "u_sec_kWh_kg": s.sec_kWh_kg * rel,
                     "u_heat_W": power_W * op["E_tn"] * u_V / V**2, "u_heat_sat_W": power_W * op["E_tn_sat"] * u_V / V**2,
                     "heat_fraction": s.heat_W / power_W, "heat_sat_fraction": s.heat_sat_W / power_W,
                     "eff_HHV": float(efficiency.energy_efficiency(V, op["eta_F"]))})
        row["u_eff_HHV"] = row["eff_HHV"] * rel
        row["u_coolant_kg_s"] = s.coolant_kg_s * row["u_heat_sat_W"] / s.heat_sat_W
        rows.append(row)
    return pd.DataFrame(rows)
