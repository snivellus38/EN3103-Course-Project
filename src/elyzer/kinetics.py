"""Activation overpotential (Module B; derivations DR-08 to DR-11).

* Butler-Volmer equation (DR-08) and its Tafel, linear and asinh approximations (DR-09).
* Tafel slopes of multistep mechanisms (DR-10).
* Arrhenius dependence of the exchange current density and the Tafel slope (DR-11).
* Fits of a Tafel line, of the linear low-overpotential region and of an Arrhenius law, and the
  kinetic analysis of the D1 and D9 data (WE-06).

Conventions: the transfer coefficients include the number of electrons (IUPAC), so that
i = i0 [exp(α_a F η/RT) - exp(-α_c F η/RT)], with α_a + α_c = 1 for a single-step one-electron
reaction. Overpotentials in V (positive for oxidation), current densities and exchange current
densities in A/cm² of geometric area, temperatures in K, Tafel slopes in V per decade,
activation energies in J/mol. Scalar input returns a float.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import t as student_t

from . import thermo
from .constants import FARADAY, R_GAS, celsius_to_kelvin

LN10 = np.log(10.0)


def _out(value):
    return float(value) if np.ndim(value) == 0 else np.asarray(value)


def thermal_voltage(T):
    """RT/F, V."""
    return _out(R_GAS * np.asarray(T, dtype=float) / FARADAY)


# --------------------------------------------------------------------------
# Rate equations (DR-08, DR-09)
# --------------------------------------------------------------------------


def butler_volmer(eta, i0, alpha_a, alpha_c, T):
    """Net current density i = i0 [exp(α_a F η/RT) - exp(-α_c F η/RT)] (DR-08)."""
    f = 1.0 / thermal_voltage(T)
    eta = np.asarray(eta, dtype=float)
    return _out(i0 * (np.exp(alpha_a * f * eta) - np.exp(-alpha_c * f * eta)))


def overpotential_bv(i, i0, alpha_a, alpha_c, T):
    """Overpotential that drives the current density i in the Butler-Volmer equation (exact).

    The current rises monotonically with η, so the root is found by bisection on a bracket
    widened from the Tafel estimates of both branches.
    """
    i, i0 = np.broadcast_arrays(np.asarray(i, dtype=float), np.asarray(i0, dtype=float))
    alpha_a, alpha_c, T = (np.broadcast_to(np.asarray(v, dtype=float), i.shape)
                           for v in (alpha_a, alpha_c, T))
    vt = R_GAS * T / FARADAY
    span = vt * (np.abs(np.arcsinh(i / (2 * i0))) + 1.0) / np.minimum(alpha_a, alpha_c)
    lo, hi = -span, span
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        above = butler_volmer(mid, i0, alpha_a, alpha_c, T) > i
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return _out(0.5 * (lo + hi))


def overpotential_tafel(i, i0, b):
    """Tafel approximation η = b log10(i/i0) of the anodic branch (DR-09)."""
    return _out(b * np.log10(np.asarray(i, dtype=float) / i0))


def overpotential_asinh(i, i0, alpha, T):
    """η = (RT/αF) asinh(i/2i0), exact for α_a = α_c = α (DR-09)."""
    return _out(thermal_voltage(T) / alpha * np.arcsinh(np.asarray(i, dtype=float) / (2 * i0)))


def charge_transfer_resistance(i0, alpha_sum, T):
    """R_ct = RT/[(α_a + α_c) F i0], the slope of the Butler-Volmer equation at η = 0, Ω cm²."""
    return _out(thermal_voltage(T) / (alpha_sum * np.asarray(i0, dtype=float)))


def overpotential_linear(i, i0, alpha_sum, T):
    """Linear (micro-polarization) approximation η = R_ct i (DR-09)."""
    return _out(charge_transfer_resistance(i0, alpha_sum, T) * np.asarray(i, dtype=float))


def tafel_slope(alpha, T):
    """b = ln(10) RT/(αF), V/decade."""
    return _out(LN10 * thermal_voltage(T) / np.asarray(alpha, dtype=float))


def transfer_coefficient(b, T):
    """α = ln(10) RT/(bF) for a Tafel slope b in V/decade."""
    return _out(LN10 * thermal_voltage(T) / np.asarray(b, dtype=float))


def mechanism_tafel_slope(n_before, T, beta=0.5, chemical=False):
    """Tafel slope of a sequence of steps whose rate-determining step follows ``n_before``
    one-electron steps in quasi-equilibrium, at low coverage of intermediates (DR-10):
    b = ln(10) RT/[(n_before + β) F], or ln(10) RT/(n_before F) for a chemical step."""
    alpha = np.asarray(n_before, dtype=float) + (0.0 if chemical else beta)
    return tafel_slope(alpha, T)


def arrhenius(i0_ref, ea, T, T_ref):
    """i0(T) = i0_ref exp[-E_a/R (1/T - 1/T_ref)] (DR-11)."""
    T = np.asarray(T, dtype=float)
    return _out(i0_ref * np.exp(-ea / R_GAS * (1.0 / T - 1.0 / T_ref)))


# --------------------------------------------------------------------------
# Fits (WE-06)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LineFit:
    """Least-squares straight line y = a + b x with its covariance."""

    a: float
    b: float
    cov: np.ndarray  # covariance of (a, b)
    dof: int
    rms: float

    def t95(self) -> float:
        return float(student_t.ppf(0.975, self.dof))


def fit_line(x, y, sigma=None) -> LineFit:
    """Ordinary (or, with ``sigma``, weighted) least squares; the covariance is scaled by the
    residual variance in both cases."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    w = np.ones_like(x) if sigma is None else 1.0 / np.asarray(sigma, dtype=float)
    A = np.column_stack([np.ones_like(x), x]) * w[:, None]
    coef, *_ = np.linalg.lstsq(A, y * w, rcond=None)
    res = y - (coef[0] + coef[1] * x)
    dof = x.size - 2
    cov = (np.sum((res * w) ** 2) / dof) * np.linalg.inv(A.T @ A)
    return LineFit(float(coef[0]), float(coef[1]), cov, dof, float(np.sqrt(np.mean(res**2))))


@dataclass(frozen=True)
class TafelFit:
    """η = b (log10 i - log10 i0) fitted over a current-density range."""

    b: float  # V/decade
    log10_i0: float
    b_hw: float  # 95 % half-widths
    log10_i0_hw: float
    rms: float  # V
    n: int

    @property
    def i0(self) -> float:
        return 10.0**self.log10_i0


def fit_tafel(i, eta) -> TafelFit:
    """Tafel line through (log10 i, η); 95 % intervals from the t distribution, with the
    interval of log10 i0 = -a/b from the delta method."""
    line = fit_line(np.log10(i), eta)
    a, b = line.a, line.b
    grad = np.array([-1.0 / b, a / b**2])  # d(-a/b)/d(a, b)
    var_x0 = float(grad @ line.cov @ grad)
    t = line.t95()
    return TafelFit(b, -a / b, t * float(np.sqrt(line.cov[1, 1])), t * np.sqrt(var_x0), line.rms,
                    len(np.asarray(i)))


@dataclass(frozen=True)
class LinearKineticsFit:
    """η = c + s i near equilibrium; i0 = -(RT/F)/[(α_a + α_c) s] for a cathodic reaction."""

    i0: float
    i0_hw: float
    offset: float  # V
    rms: float


def fit_linear_kinetics(i, eta, T, alpha_sum=1.0) -> LinearKineticsFit:
    line = fit_line(i, eta)
    i0 = -thermal_voltage(T) / (alpha_sum * line.b)
    rel = line.t95() * np.sqrt(line.cov[1, 1]) / abs(line.b)
    return LinearKineticsFit(float(i0), float(abs(i0) * rel), line.a, line.rms)


@dataclass(frozen=True)
class ArrheniusFit:
    ea: float  # J/mol
    ea_hw: float  # 95 % half-width
    ln_i0_ref: float  # at T_ref
    T_ref: float
    dof: int

    def i0(self, T):
        return arrhenius(np.exp(self.ln_i0_ref), self.ea, T, self.T_ref)

    @property
    def i0_infinite_T(self) -> float:
        """Pre-exponential factor, i0 for T -> infinity."""
        return float(np.exp(self.ln_i0_ref + self.ea / (R_GAS * self.T_ref)))


def fit_arrhenius(T, i0, sigma=None, T_ref=353.15) -> ArrheniusFit:
    """Nonlinear (weighted, if ``sigma`` is given) least squares of i0(T) = i0_ref exp[-E_a/R
    (1/T - 1/T_ref)] on the exchange current densities themselves; the covariance is scaled by
    the residual variance."""
    T, i0 = np.asarray(T, dtype=float), np.asarray(i0, dtype=float)
    # constant weights are scaled to O(1) residuals; this does not change the estimate
    w = np.full_like(T, 1.0 / np.median(i0)) if sigma is None else 1.0 / np.asarray(sigma, dtype=float)
    u = 1.0 / T - 1.0 / T_ref
    start = fit_line(u, np.log(i0))  # ln i0 = a + b u with b = -E_a/R
    fit = least_squares(lambda p: (np.exp(p[0] - p[1] * u) - i0) * w, x0=[start.a, -start.b])
    dof = T.size - 2
    s2 = np.sum(fit.fun**2) / dof
    cov = s2 * np.linalg.inv(fit.jac.T @ fit.jac)
    t = float(student_t.ppf(0.975, dof))
    return ArrheniusFit(float(fit.x[1] * R_GAS), float(t * np.sqrt(cov[1, 1]) * R_GAS), float(fit.x[0]), T_ref, dof)


# --------------------------------------------------------------------------
# Kinetic analysis of the datasets (WE-06)
# --------------------------------------------------------------------------


def hfr_free_overpotential(V, i, hfr, e_rev):
    """V - i R_HF - E_rev: what remains after removing the reversible voltage and the ohmic
    loss (kinetics of both electrodes, catalyst-layer ionic losses, mass transport)."""
    return _out(np.asarray(V, dtype=float) - np.asarray(i, dtype=float) * hfr - e_rev)


def d1_kinetic_overpotential(pol: pd.DataFrame, eis: pd.DataFrame, hfr: str = "mean") -> pd.DataFrame:
    """HFR-free overpotential of every D1 point.

    ``hfr="mean"`` uses the mean HFR of each temperature, since it varies by at most 1.2 % with
    current (WE-10); ``hfr="interpolated"`` interpolates it linearly in current between the
    impedance points of each temperature and holds it constant beyond them (WE-11 sensitivity).
    """
    out = pol[["condition", "T_set_C", "T_C", "i_A_cm2", "V_cell_V"]].copy()
    T = celsius_to_kelvin(pol["T_C"].to_numpy())
    out["E_rev_V"] = thermo.reversible_voltage_cell(T, pol["p_cat_bar"].to_numpy(), pol["p_an_bar"].to_numpy())
    if hfr == "mean":
        out["HFR_ohm_cm2"] = pol["condition"].map(eis.groupby("condition")["HFR_ohm_cm2"].mean()).to_numpy()
    elif hfr == "interpolated":
        out["HFR_ohm_cm2"] = np.nan
        for cond, g in eis.groupby("condition"):
            g = g.sort_values("i_A_cm2")
            rows = out["condition"] == cond
            out.loc[rows, "HFR_ohm_cm2"] = np.interp(out.loc[rows, "i_A_cm2"], g["i_A_cm2"], g["HFR_ohm_cm2"])
    else:
        raise ValueError(f"hfr must be 'mean' or 'interpolated', not {hfr!r}")
    out["eta_V"] = hfr_free_overpotential(out["V_cell_V"], out["i_A_cm2"], out["HFR_ohm_cm2"], out["E_rev_V"])
    return out


def tafel_table(points: pd.DataFrame, by: str, i_max: float, i_min: float = 0.0) -> pd.DataFrame:
    """Tafel fit per group over i_min <= i <= i_max (columns ``i_A_cm2`` and ``eta_V``)."""
    rows = []
    for key, g in points.groupby(by):
        g = g[(g["i_A_cm2"] >= i_min) & (g["i_A_cm2"] <= i_max)]
        fit = fit_tafel(g["i_A_cm2"], g["eta_V"])
        rows.append({by: key, "T_K": celsius_to_kelvin(g["T_C"].mean()), "b_V_dec": fit.b,
                     "b_hw_V_dec": fit.b_hw, "i0_A_cm2": fit.i0, "log10_i0_hw": fit.log10_i0_hw,
                     "rms_V": fit.rms, "n": fit.n})
    return pd.DataFrame(rows)


def d9_half_cell_kinetics(kin: pd.DataFrame) -> pd.DataFrame:
    """Reanalysis of the D9 kinetic overpotentials per temperature: Tafel fit of the OER over
    0.01-0.1 A/cm² and linear fit of the HER with α_a + α_c = 1 (the authors' choices), and a
    Tafel fit of their sum, the full-cell kinetic overpotential, at the OER currents."""
    rows = []
    for T_C, g in kin.groupby("T_C"):
        T = celsius_to_kelvin(T_C)
        oer = g[g["electrode"] == "anode"].sort_values("i_A_cm2")
        her = g[g["electrode"] == "cathode"].sort_values("i_A_cm2")
        f_oer = fit_tafel(oer["i_A_cm2"], oer["eta_V"])
        f_her = fit_linear_kinetics(her["i_A_cm2"], her["eta_V"], T)
        cell = oer["eta_V"].to_numpy() - np.interp(oer["i_A_cm2"], her["i_A_cm2"], her["eta_V"])
        f_cell = fit_tafel(oer["i_A_cm2"], cell)
        rows.append({"T_C": T_C, "T_K": T,
                     "b_oer_V_dec": f_oer.b, "b_oer_hw": f_oer.b_hw, "i0_oer_A_cm2": f_oer.i0,
                     "log10_i0_oer_hw": f_oer.log10_i0_hw, "rms_oer_V": f_oer.rms,
                     "i0_her_A_cm2": f_her.i0, "i0_her_hw": f_her.i0_hw, "offset_her_V": f_her.offset,
                     "b_cell_V_dec": f_cell.b, "i0_cell_A_cm2": f_cell.i0,
                     "eta_her_at_max_V": -float(np.interp(oer["i_A_cm2"].max(), her["i_A_cm2"], her["eta_V"]))})
    return pd.DataFrame(rows)
