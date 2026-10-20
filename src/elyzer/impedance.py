"""DC-AC consistency of the D1 decomposition (WE-24a; report §4.9, DR-12).

At steady state the low-frequency limit of the impedance equals the local slope of the polarization curve, so that

    R_HF + R_pol = dV/di ,

where R_pol = R_LF - R_HF is the polarization resistance (the ``Rbf`` column of D1). Three consequences are checked:

* closure: the impedance points of D1 against the slope of the polarization curve at the same current density
  (``dcac_points``);
* the polarization resistance against what the HFR-free part of the voltage predicts: b/(ln 10 i) for a Tafel line,
  and the derivative of the HFR-free overpotential of each fitted model form (``form_polarization_resistance``);
* integration: because R_pol = dη/di, integrating the resistances from a lower current density i_l gives only the
  overpotential accumulated above i_l (``increment_shares``). This is how impedance-based breakdowns such as that of
  Zuo et al. (2025) for the same stack type allot the overpotential, so their shares can be compared with those of the
  decomposition.

Units: A/cm², V, Ω cm².
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cell_model import d1_fit_data
from .decomposition import FORMS, contribution, evaluation_point
from .fitting import FitResult, curve_data, fit

LN10 = float(np.log(10.0))
I_LOW = 0.2  # A/cm², lowest current density of the impedance breakdown of Zuo et al. (2025)
# Zuo et al. (2025), doi:10.1016/j.apenergy.2025.125543, section 4.1: integrated from 0.2 to 2 A/cm² at 40 °C and a
# cathode pressure of 3 bar, the HFR "contributes 79.4% to the overall overpotential losses" of the stack, and the
# charge-transfer resistance 16.4 %.
ZUO_HFR_SHARE = 0.794
ZUO_CT_SHARE = 0.164


def local_slope(i, V, x: float, method: str = "quadratic") -> float:
    """Slope dV/di of a measured curve at x: from the parabola through the three points nearest to x
    (``"quadratic"``), or from the secant between the two points that bracket x (``"secant"``; the last two points
    beyond the ends)."""
    i, V = np.asarray(i, dtype=float), np.asarray(V, dtype=float)
    order = np.argsort(i)
    i, V = i[order], V[order]
    if method == "quadratic":
        k = np.sort(np.argsort(np.abs(i - x))[:3])
        c = np.polyfit(i[k], V[k], 2)
        return float(2.0 * c[0] * x + c[1])
    if method == "secant":
        j = int(np.clip(np.searchsorted(i, x), 1, len(i) - 1))
        return float((V[j] - V[j - 1]) / (i[j] - i[j - 1]))
    raise ValueError(f"method must be 'quadratic' or 'secant', not {method!r}")


def form_fits(pol: pd.DataFrame, eis: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The D1 fit data and the reference fits of the three HFR-constrained forms of WE-14 at every temperature."""
    data = d1_fit_data(pol, eis)
    fits = {(form, int(c)): fit(model, curve_data(data, int(c)))
            for form, model in FORMS.items() for c in sorted(data["curve"].unique())}
    return data, fits


def form_polarization_resistance(result: FitResult, data: pd.DataFrame, curve, i: float, h: float = 1e-4) -> float:
    """Polarization resistance that a fitted form predicts at i: the derivative of its HFR-free overpotential (all
    kinetic and transport terms), d(η_act + η_mt)/di, by central differences along the curve."""
    def eta(x):
        return float(contribution(result, "act_mt", evaluation_point(data, curve, x))(result.values))

    return (eta(i + h) - eta(i - h)) / (2.0 * h)


def dcac_points(pol: pd.DataFrame, eis: pd.DataFrame, tafel_b: dict, fits: tuple | None = None) -> pd.DataFrame:
    """Every D1 impedance point against the polarization curve of its temperature.

    ``tafel_b`` maps the nominal temperature to the Tafel slope of WE-06 (V/dec); ``fits`` is the output of
    ``form_fits`` (computed if not given). Columns: the measured HFR and R_pol, the slope of the polarization curve by
    both methods of ``local_slope``, the closure ratio (HFR + R_pol)/(dV/di) for each, the Tafel resistance
    b/(ln 10 i), the excess R_pol - b/(ln 10 i), and the polarization resistance of each form.
    """
    data, form_fit = fits if fits is not None else form_fits(pol, eis)
    rows = []
    for _, e in eis.sort_values(["T_set_C", "i_A_cm2"]).iterrows():
        c = int(e["T_set_C"])
        g = pol[pol["T_set_C"] == c]
        x, hfr, r_pol = float(e["i_A_cm2"]), float(e["HFR_ohm_cm2"]), float(e["R_pol_ohm_cm2"])
        row = {"T_set_C": c, "i_A_cm2": x, "HFR_ohm_cm2": hfr, "R_pol_ohm_cm2": r_pol}
        for method, key in (("quadratic", "q"), ("secant", "s")):
            slope = local_slope(g["i_A_cm2"], g["V_cell_V"], x, method)
            row[f"dVdi_{key}_ohm_cm2"] = slope
            row[f"closure_{key}"] = (hfr + r_pol) / slope
        row["R_tafel_ohm_cm2"] = tafel_b[c] / (LN10 * x)
        row["excess_ohm_cm2"] = r_pol - row["R_tafel_ohm_cm2"]
        for form in FORMS:
            row[f"R_pol_{form}_ohm_cm2"] = form_polarization_resistance(form_fit[(form, c)], data, c, x)
        rows.append(row)
    return pd.DataFrame(rows)


def increment_shares(pol: pd.DataFrame, eis: pd.DataFrame, i_low: float = I_LOW) -> pd.DataFrame:
    """How the overpotential accumulated between i_low and the last point of each curve divides, as an impedance
    breakdown that integrates its resistances from i_low obtains it.

    DC route: the voltage rises by V(i_end) - V(i_low), of which the mean HFR accounts for HFR (i_end - i_low).
    AC route: the trapezoidal integrals of the measured HFR and R_pol over the impedance points, as in Eq. (10) of
    Zuo et al. (2025). Also returned: the HFR-free overpotential and the ohmic loss already present at i_low, which
    both routes leave out (V(i_low) - E_rev(i_low) - i_low HFR and i_low HFR).
    """
    from .kinetics import d1_kinetic_overpotential

    kin = d1_kinetic_overpotential(pol, eis)
    rows = []
    for c, g in pol.groupby("T_set_C"):
        g = g.sort_values("i_A_cm2")
        e = eis[eis["T_set_C"] == c].sort_values("i_A_cm2")
        k = kin[kin["T_set_C"] == c].sort_values("i_A_cm2")
        i, V = g["i_A_cm2"].to_numpy(), g["V_cell_V"].to_numpy()
        hfr = float(e["HFR_ohm_cm2"].mean())
        i_end = float(i[-1])
        dv = float(V[-1] - np.interp(i_low, i, V))
        ohm_dc = hfr * (i_end - i_low)
        ie = e["i_A_cm2"].to_numpy()
        ohm_ac = float(np.trapezoid(e["HFR_ohm_cm2"].to_numpy(), ie))
        pol_ac = float(np.trapezoid(e["R_pol_ohm_cm2"].to_numpy(), ie))
        rows.append({"T_set_C": int(c), "i_low_A_cm2": i_low, "i_end_A_cm2": i_end, "i_eis_low_A_cm2": float(ie[0]),
                     "i_eis_end_A_cm2": float(ie[-1]), "HFR_ohm_cm2": hfr, "dV_V": dv, "ohmic_dc_V": ohm_dc,
                     "share_dc": ohm_dc / dv, "ohmic_ac_V": ohm_ac, "pol_ac_V": pol_ac,
                     "share_ac": ohm_ac / (ohm_ac + pol_ac),
                     "eta_low_V": float(np.interp(i_low, k["i_A_cm2"], k["eta_V"])), "ohmic_low_V": i_low * hfr})
    return pd.DataFrame(rows)
