"""Voltage-loss decomposition with an uncertainty budget (Module E; ID-4, WE-14, WE-15; report §3.4-3.5,
§4.5-4.7).

The cell voltage at a current density i*,

    V = E_rev + η_ohm + η_act + η_mt,

is split by the HFR-constrained model forms that describe the D1 curves (``FORMS``): one Tafel term with a linear
(2a) or saturating (2b) transport term, and an anode Tafel term with a hydrogen evolution term of free exchange
current density and a linear term (2c). η_act is the whole kinetic overpotential (anode and, in 2c, cathode); η_mt is
the transport term, "mass transport and unassigned" (WE-11), which may be negative when the other terms over-explain
the curve. Each contribution gets a value and a 95 % interval from three sources (ID-4):

* parameter: the delta method with the covariance of each fit (DR-18), checked against residual-bootstrap
  percentiles and the profile likelihood of the contribution itself; the component is the largest of the three;
* model form: the value is the midpoint of the forms and the component a rectangular distribution over their range
  (JCGM 100:2008, 4.3.7), because the data do not determine the split;
* data: the cell-temperature definition (anode inlet or outlet instead of their mean) and the treatment of the HFR
  (interpolated in current instead of averaged), as rectangular distributions of half-width the largest change, and
  the standard error of the mean HFR, through its sensitivity coefficient.

The components are combined in quadrature with the Welch-Satterthwaite effective degrees of freedom. D9 adds a
decomposition measured with its half-cells (``d9_breakdown``). Units: V, A/cm², Ω cm².
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .cell_model import Cathode, CellModel, Ohmic, Tafel, Transport, d1_fit_data, point
from .fitting import FitResult, bootstrap, curve_data, derived, fit, profile_derived
from .identifiability import expanded_uncertainty
from .mass_transport import d9_overpotentials

LEVEL = 0.95
CURRENTS = (0.5, 1.0, 2.0)  # A/cm², the current densities of WE-14
FORMS = {
    "2a": CellModel((Tafel(), Ohmic("hfr"), Transport("linear")), "one Tafel term, linear transport"),
    "2b": CellModel((Tafel(), Ohmic("hfr"), Transport("saturating")), "one Tafel term, saturating transport"),
    "2c": CellModel((Tafel(), Cathode(mode="free"), Ohmic("hfr"), Transport("linear")),
                    "anode Tafel term, hydrogen evolution term, linear term"),
}
CONTRIBUTIONS = ("E_rev", "ohmic", "act", "mt", "act_mt")
N_BOOT = 1000
SEED = 20261014
INFINITE_DOF = 1e12  # degrees of freedom of a rectangular (Type B) component


def _t(dof) -> float:
    return float(student_t.ppf(0.5 + LEVEL / 2, dof))


def evaluation_point(data: pd.DataFrame, curve, i_star: float) -> dict:
    """The point at which contributions are evaluated: i* with the cell temperature and reversible voltage
    interpolated in current along the curve and the curve's (mean) HFR."""
    g = curve_data(data, curve).sort_values("i_A_cm2")
    i = g["i_A_cm2"].to_numpy()
    return point(curve, i_star, np.interp(i_star, i, g["T_K"]), np.interp(i_star, i, g["E_rev_V"]),
                 np.interp(i_star, i, g["HFR_ohm_cm2"]))


def contribution(result: FitResult, name: str, at: dict):
    """A function of the parameters giving one contribution at the evaluation point ``at``."""
    model, curves = result.model, result.curves

    def kinetic(theta):
        return model.term(theta, at, curves, "kinetic")[0] + model.term(theta, at, curves, "cathode")[0]

    def transport(theta):
        return model.term(theta, at, curves, "transport")[0]

    if name == "act":
        return kinetic
    if name == "mt":
        return transport
    if name == "act_mt":
        return lambda theta: kinetic(theta) + transport(theta)
    raise ValueError(name)


# --------------------------------------------------------------------------
# One form at one temperature: values and parameter intervals
# --------------------------------------------------------------------------


def form_results(form: str, data: pd.DataFrame, curve, with_checks: bool = True, n_boot: int = N_BOOT,
                 seed: int = SEED) -> list[dict]:
    """Fit one form to one curve and evaluate every contribution at CURRENTS, with the delta-method interval and,
    if ``with_checks``, the residual-bootstrap percentile interval and the profile-likelihood interval."""
    d = curve_data(data, curve)
    r = fit(FORMS[form], d)
    points = {i: evaluation_point(data, curve, i) for i in CURRENTS}
    funcs = {(name, i): contribution(r, name, at) for i, at in points.items() for name in ("act", "mt", "act_mt")}
    boot = bootstrap(r, d, funcs, n_boot=n_boot, seed=seed) if with_checks else None
    rows = []
    for i, at in points.items():
        e_rev, hfr = float(at["E_rev_V"][0]), float(at["HFR_ohm_cm2"][0])
        rows.append({"form": form, "curve": curve, "i_A_cm2": i, "contribution": "E_rev", "value": e_rev})
        rows.append({"form": form, "curve": curve, "i_A_cm2": i, "contribution": "ohmic", "value": i * hfr})
        for name in ("act", "mt", "act_mt"):
            value, u, dof = derived(r, funcs[(name, i)])
            row = {"form": form, "curve": curve, "i_A_cm2": i, "contribution": name, "value": value, "u_cov": u,
                   "dof": dof, "hw_cov": _t(dof) * u}
            if with_checks:
                q = np.asarray(boot[(name, i)])
                lo, hi = np.percentile(q[np.isfinite(q)], [100 * (1 - LEVEL) / 2, 100 * (1 + LEVEL) / 2])
                prof = profile_derived(r, d, funcs[(name, i)], level=LEVEL)
                row.update({"boot_low": lo, "boot_high": hi, "prof_low": prof.interval[0], "prof_high": prof.interval[1]})
            rows.append(row)
    return rows


def _data_variant(pol: pd.DataFrame, eis: pd.DataFrame, variant: str) -> pd.DataFrame:
    """D1 fit data for the reference analysis and its alternatives: the anode inlet or outlet temperature instead of
    their mean, or the HFR interpolated in current instead of averaged."""
    if variant == "reference":
        return d1_fit_data(pol, eis)
    if variant == "hfr_interpolated":
        return d1_fit_data(pol, eis, hfr="interpolated")
    column = {"T_inlet": "T_an_in_C", "T_outlet": "T_an_out_C"}[variant]
    return d1_fit_data(pol.assign(T_C=pol[column]), eis)


VARIANTS = ("reference", "T_inlet", "T_outlet", "hfr_interpolated", "hfr_plus_se")


def _hfr_se(eis: pd.DataFrame) -> pd.Series:
    """Standard error of the mean HFR of each nominal temperature (scatter over the impedance points)."""
    g = eis.groupby("T_set_C")["HFR_ohm_cm2"]
    return g.std(ddof=1) / np.sqrt(g.count())


def _task(args):
    form, variant, curve, pol, eis, with_checks = args
    if variant == "hfr_plus_se":
        data = d1_fit_data(pol, eis)
        se = _hfr_se(eis)
        data["HFR_ohm_cm2"] = data["HFR_ohm_cm2"] + data["curve"].map(se)
    else:
        data = _data_variant(pol, eis, variant)
    return [{**row, "variant": variant} for row in form_results(form, data, curve, with_checks and variant == "reference")]


def run(pol: pd.DataFrame, eis: pd.DataFrame, workers: int | None = None) -> pd.DataFrame:
    """Every form, data variant and temperature of D1 (the bootstrap and profiles only for the reference analysis)."""
    curves = sorted(int(c) for c in pol["T_set_C"].unique())
    tasks = [(form, variant, c, pol, eis, True) for form in FORMS for variant in VARIANTS for c in curves]
    if workers == 1:
        results = [_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_task, tasks))
    return pd.DataFrame([row for rows in results for row in rows])


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    value: float
    u_param: float
    dof_param: float
    u_model: float
    u_temperature: float
    u_hfr_treatment: float
    u_hfr_scatter: float
    dof_hfr: float
    U: float  # expanded uncertainty (95 %)
    dof_eff: float
    low_form: float  # smallest value over the forms
    high_form: float  # largest value over the forms

    @property
    def u_c(self) -> float:
        return float(np.sqrt(self.u_param**2 + self.u_model**2 + self.u_temperature**2 + self.u_hfr_treatment**2
                             + self.u_hfr_scatter**2))


def _parameter_u(row: pd.Series) -> float:
    """The largest standard uncertainty implied by the covariance, bootstrap and profile intervals (the half-width of
    each divided by the t quantile)."""
    t = _t(row["dof"])
    widths = [row["hw_cov"]]
    for lo, hi in (("boot_low", "boot_high"), ("prof_low", "prof_high")):
        if lo in row and np.isfinite(row[lo]) and np.isfinite(row[hi]):
            widths.append(max(row["value"] - row[lo], row[hi] - row["value"]))
    return float(max(widths) / t)


def budget(results: pd.DataFrame, n_hfr: pd.Series) -> pd.DataFrame:
    """The uncertainty budget of every contribution at every temperature and current density.

    ``results`` is the output of ``run`` (or rows of the same layout for another quantity of the fits, such as the
    thermoneutral current density of ``energy``); ``n_hfr`` the number of impedance points per temperature (degrees
    of freedom n - 1 of the HFR scatter). Quantities with a delta-method interval (column ``hw_cov``) get a parameter
    component; the others (E_rev, the ohmic loss) are fixed by the data."""
    rows = []
    ref = results[results["variant"] == "reference"]
    for (curve, i, name), g in ref.groupby(["curve", "i_A_cm2", "contribution"]):
        values = g.set_index("form")["value"]
        value = 0.5 * (values.min() + values.max())
        u_model = (values.max() - values.min()) / np.sqrt(12.0)
        if "hw_cov" in g and g["hw_cov"].notna().all():
            per_form = g.set_index("form").apply(_parameter_u, axis=1)
            u_param = float(per_form.max())
            dof_param = float(g.set_index("form").loc[per_form.idxmax(), "dof"])
        else:
            u_param, dof_param = 0.0, INFINITE_DOF
        delta = {}
        for variant in VARIANTS[1:]:
            alt = results[(results["variant"] == variant) & (results["curve"] == curve) & (results["i_A_cm2"] == i)
                          & (results["contribution"] == name)].set_index("form")["value"]
            delta[variant] = (alt - values).abs().max()
        u_temperature = max(delta["T_inlet"], delta["T_outlet"]) / np.sqrt(3.0)
        u_hfr_treatment = delta["hfr_interpolated"] / np.sqrt(3.0)
        u_hfr_scatter = delta["hfr_plus_se"]  # one standard error of the HFR, propagated
        dof_hfr = float(n_hfr[curve] - 1)
        u = [u_param, u_model, u_temperature, u_hfr_treatment, u_hfr_scatter]
        dof = [dof_param, INFINITE_DOF, INFINITE_DOF, INFINITE_DOF, dof_hfr]
        keep = [k for k, x in enumerate(u) if x > 0]
        U, _, dof_eff = expanded_uncertainty([u[k] for k in keep], [dof[k] for k in keep], LEVEL) if keep else (0.0, 0.0, INFINITE_DOF)
        b = Budget(float(value), u_param, dof_param, float(u_model), float(u_temperature), float(u_hfr_treatment),
                   float(u_hfr_scatter), dof_hfr, float(U), float(dof_eff), float(values.min()), float(values.max()))
        rows.append({"curve": curve, "i_A_cm2": i, "contribution": name, **b.__dict__, "u_c": b.u_c})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Temperature effect (WE-15)
# --------------------------------------------------------------------------


def temperature_effect(results: pd.DataFrame, n_hfr: pd.Series, low=40, high=60) -> pd.DataFrame:
    """Change of every contribution from ``low`` to ``high`` (°C) with the budget of ``budget`` applied to the
    difference: within each form the difference of the two fits, whose parameter components are independent; the
    midpoint and range of the forms; the data variants applied at both temperatures alike; and the HFR standard
    errors of the two temperatures, which are independent."""
    rows = []
    ref = results[results["variant"] == "reference"]

    def values(variant, curve, i, name):
        g = results[(results["variant"] == variant) & (results["curve"] == curve) & (results["i_A_cm2"] == i)
                    & (results["contribution"] == name)]
        return g.set_index("form")

    for (i, name), _ in ref.groupby(["i_A_cm2", "contribution"]):
        lo, hi = values("reference", low, i, name), values("reference", high, i, name)
        diff = hi["value"] - lo["value"]
        value = 0.5 * (diff.min() + diff.max())
        u_model = (diff.max() - diff.min()) / np.sqrt(12.0)
        if name in ("act", "mt", "act_mt"):
            u_lo, u_hi = lo.apply(_parameter_u, axis=1), hi.apply(_parameter_u, axis=1)
            per_form = np.sqrt(u_lo**2 + u_hi**2)
            form = per_form.idxmax()
            u_param = float(per_form[form])
            dof_param = float(u_param**4 / (u_lo[form] ** 4 / lo.loc[form, "dof"] + u_hi[form] ** 4 / hi.loc[form, "dof"]))
        else:
            u_param, dof_param = 0.0, INFINITE_DOF
        delta = {}
        for variant in ("T_inlet", "T_outlet", "hfr_interpolated"):
            alt = values(variant, high, i, name)["value"] - values(variant, low, i, name)["value"]
            delta[variant] = (alt - diff).abs().max()
        u_temperature = max(delta["T_inlet"], delta["T_outlet"]) / np.sqrt(3.0)
        u_hfr_treatment = delta["hfr_interpolated"] / np.sqrt(3.0)
        s_lo = (values("hfr_plus_se", low, i, name)["value"] - lo["value"]).abs().max()
        s_hi = (values("hfr_plus_se", high, i, name)["value"] - hi["value"]).abs().max()
        u_hfr_scatter = float(np.hypot(s_lo, s_hi))
        dof_hfr = float(min(n_hfr[low], n_hfr[high]) - 1)
        u = [u_param, u_model, u_temperature, u_hfr_treatment, u_hfr_scatter]
        dof = [dof_param, INFINITE_DOF, INFINITE_DOF, INFINITE_DOF, dof_hfr]
        keep = [k for k, x in enumerate(u) if x > 0]
        U, uc, dof_eff = expanded_uncertainty([u[k] for k in keep], [dof[k] for k in keep], LEVEL)
        rows.append({"low": low, "high": high, "i_A_cm2": i, "contribution": name, "value": float(value),
                     "u_param": u_param, "u_model": float(u_model), "u_temperature": float(u_temperature),
                     "u_hfr_treatment": float(u_hfr_treatment), "u_hfr_scatter": u_hfr_scatter, "u_c": uc, "U": U,
                     "dof_eff": dof_eff, "low_form": float(diff.min()), "high_form": float(diff.max())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# D9: the decomposition measured with half-cells
# --------------------------------------------------------------------------

D9_CURRENTS = (0.5, 1.0, 2.0, 4.0)


def d9_breakdown(pol: pd.DataFrame, hfr: pd.DataFrame, currents=D9_CURRENTS) -> pd.DataFrame:
    """The decomposition of the D9 cell measured with its half-cells (WE-14, WE-15): the reversible voltage, the
    ohmic drop i(R_A + R_C) and the HFR-free overpotentials of the anode and the cathode
    (``mass_transport.d9_overpotentials``), interpolated in current, and the measured cell voltage, which they add
    up to because V = U_A-RE - U_C-RE. Expanded uncertainties are twice the published standard deviations of the
    duplicated measurements (of U_A-RE, U_C-RE, V and, for the ohmic drop, of the cell HFR); the reversible voltage,
    computed from the inlet temperature, gets none."""
    over = d9_overpotentials(pol, hfr)
    rows = []
    for T_C, g in over.groupby("T_C"):
        g = g.sort_values("i_A_cm2")
        p = pol[pol["T_C"] == T_C].sort_values("i_A_cm2")
        h = hfr[(hfr["T_C"] == T_C) & hfr["HFR_err_ohm_cm2"].notna()].sort_values("i_A_cm2")

        def at(frame, x, column):
            return float(np.interp(x, frame["i_A_cm2"], frame[column]))

        for i_star in currents:
            e_rev = at(g, i_star, "E_rev_V")
            r = at(g, i_star, "R_anode_ohm_cm2") + at(g, i_star, "R_cathode_ohm_cm2")
            anode, cathode = at(g, i_star, "eta_anode_V"), at(g, i_star, "eta_cathode_V")
            parts = {"E_rev": (e_rev, 0.0), "ohmic": (i_star * r, 2 * i_star * at(h, i_star, "HFR_err_ohm_cm2")),
                     "anode": (anode, 2 * at(p, i_star, "U_anode_err_V")),
                     "cathode": (cathode, 2 * at(p, i_star, "U_cathode_err_V"))}
            parts["V_cell"] = (at(p, i_star, "V_cell_V"), 2 * at(p, i_star, "V_cell_err_V"))
            for name, (value, U) in parts.items():
                rows.append({"T_C": T_C, "i_A_cm2": i_star, "contribution": name, "value": value, "U": U})
    return pd.DataFrame(rows)


def d9_temperature_effect(breakdown: pd.DataFrame, low=30.0, high=80.0) -> pd.DataFrame:
    """Change of every measured D9 contribution from ``low`` to ``high`` (°C), with the expanded uncertainties of the
    two temperatures combined in quadrature (independent measurements)."""
    b = breakdown.set_index(["T_C", "i_A_cm2", "contribution"])
    rows = []
    for (i, name), _ in breakdown.groupby(["i_A_cm2", "contribution"]):
        lo, hi = b.loc[(low, i, name)], b.loc[(high, i, name)]
        rows.append({"low": low, "high": high, "i_A_cm2": i, "contribution": name, "value": hi["value"] - lo["value"],
                     "U": float(np.hypot(lo["U"], hi["U"]))})
    return pd.DataFrame(rows)
