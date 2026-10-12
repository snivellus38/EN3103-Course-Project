"""Mass-transport overpotential (Module D; derivation DR-14) and the remainder analysis of WE-11.

* Concentration overpotentials from Fick's first law across a Nernst diffusion layer (DR-14):
  depletion of a reactant, accumulation of a dissolved product gas (supersaturation), and the
  kinetic penalty of an electrode area blocked by bubbles.
* The three shapes these mechanisms produce, each written with an initial slope s and a
  curvature q = 1/i_c: linear, s i; pole, -(s/q) ln(1 - q i), which diverges at the
  characteristic current density i_c; saturating, (s/q) ln(1 + q i). Both curved forms reduce to
  the linear one for q -> 0.
* The remainder of an HFR-free overpotential after the extrapolation of a low-current Tafel line,
  "mass transport and unassigned" (WE-11); least-squares fits of the three forms with the
  uncertainty of the Tafel line propagated; their comparison by information criteria; the D1 and
  D9 analyses.

Conventions as in ``kinetics``: current densities in A/cm², overpotentials in V, temperatures in
K, resistances in Ω cm². ``z`` is the number of electrons transferred per molecule of the
transported species (2 for H2O and H2, 4 for O2); transfer coefficients include the number of
electrons (IUPAC). Scalar input returns a float.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import t as student_t

from . import thermo
from .constants import FARADAY, celsius_to_kelvin
from .identifiability import InformationCriteria, akaike_weights, expanded_uncertainty, information_criteria
from .kinetics import LineFit, d1_kinetic_overpotential, fit_line, thermal_voltage


def _out(value):
    return float(value) if np.ndim(value) == 0 else np.asarray(value)


# --------------------------------------------------------------------------
# Concentration overpotentials (DR-14)
# --------------------------------------------------------------------------


def limiting_current(z, D, c, delta_um):
    """Characteristic current density zFDc/δ of transport across a Nernst diffusion layer, A/cm²
    (D in m²/s, c in mol/m³, δ in µm): the limiting current of a reactant, or the current at
    which a product doubles its concentration at the surface."""
    flux = np.asarray(D, dtype=float) * np.asarray(c, dtype=float) / (np.asarray(delta_um, dtype=float) * 1e-6)
    return _out(1e-4 * z * FARADAY * flux)


def depletion_overpotential(i, i_lim, T, z, alpha=None, order=1.0):
    """Concentration overpotential of a depleted reactant (DR-14),
    η = (RT/F)(1/z + γ/α) ln[i_L/(i_L - i)],
    with γ the reaction order of the exchange current density in the reactant and α the transfer
    coefficient of the Tafel kinetics; ``alpha=None`` gives the Nernstian part (RT/zF) ln[...]
    alone."""
    factor = 1.0 / z + (0.0 if alpha is None else order / alpha)
    i = np.asarray(i, dtype=float)
    return _out(factor * thermal_voltage(T) * np.log(i_lim / (i_lim - i)))


def supersaturation_overpotential(i, i_star, T, z, alpha=None, order=0.0):
    """Concentration overpotential of an accumulated dissolved product (DR-14),
    η = (RT/F)(1/z - γ_P/α) ln(1 + i/i*),
    with γ_P the reaction order of the exchange current density in the product. For the usual
    assumption γ_P = 0 (the default) it is the Nernstian shift (RT/zF) ln(1 + i/i*)."""
    factor = 1.0 / z - (0.0 if alpha is None else order / alpha)
    return _out(factor * thermal_voltage(T) * np.log1p(np.asarray(i, dtype=float) / i_star))


def coverage_overpotential(theta, T, alpha):
    """Extra overpotential of a Tafel electrode with the fraction θ_b of its area blocked by
    bubbles (DR-14): the free area carries i/(1 - θ_b), so η = (RT/αF) ln[1/(1 - θ_b)]."""
    return _out(-thermal_voltage(T) / alpha * np.log1p(-np.asarray(theta, dtype=float)))


# --------------------------------------------------------------------------
# Shape classes (DR-14) with initial slope s and curvature q = 1/i_c
# --------------------------------------------------------------------------

FORMS = ("linear", "pole", "saturating")
_SERIES = 1e-3  # |q i| below which the q-derivative is evaluated from its Taylor series


def form_value(form: str, i, s, q=0.0):
    """η of a shape class: linear s i; pole -(s/q) ln(1 - q i); saturating (s/q) ln(1 + q i).

    s is the initial slope dη/di at i = 0 (Ω cm²) and q = 1/i_c (cm²/A); for q = 0 both curved
    forms are the linear one. The pole form is defined for q i < 1.
    """
    if form not in FORMS:
        raise ValueError(f"unknown form {form!r}")
    i = np.asarray(i, dtype=float)
    if form == "linear":
        return _out(s * i)
    # s i h(q i) with h(x) = ln(1 + x)/x (saturating) or -ln(1 - x)/x (pole), h(0) = 1: no division
    # by q, so that the optimiser may probe q -> 0; s and q may be arrays (one value per point)
    x = np.asarray(q, dtype=float) * i
    sign = 1.0 if form == "saturating" else -1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(np.abs(x) < 1e-8, 1.0 - sign * x / 2.0, sign * np.log1p(sign * x) / x)
    return _out(s * i * h)


def form_q_derivative(form: str, i, q):
    """∂η/∂q of a curved form with s = 1; a Taylor series avoids the cancellation at small q i:
    pole i²[1/2 + 2x/3 + 3x²/4 + 4x³/5 + ...], saturating i²[-1/2 + 2x/3 - 3x²/4 + 4x³/5 - ...],
    x = q i."""
    i = np.asarray(i, dtype=float)
    x = q * i
    sign = 1.0 if form == "pole" else -1.0
    series = i**2 * (sign * 0.5 + 2.0 * x / 3.0 + sign * 0.75 * x**2 + 0.8 * x**3)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if form == "pole":
            exact = (x / (1.0 - x) + np.log1p(-x)) / q**2
        else:
            exact = (x / (1.0 + x) - np.log1p(x)) / q**2
    return _out(np.where(np.abs(x) < _SERIES, series, exact))


# --------------------------------------------------------------------------
# Remainder after a Tafel extrapolation and fits of the shape classes (WE-11)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Remainder:
    """r = η - (a + b log10 i): the HFR-free overpotential η minus the Tafel line fitted over
    i_min <= i <= i_max and extrapolated (WE-11), "mass transport and unassigned"."""

    i: np.ndarray  # A/cm², ascending
    eta: np.ndarray  # V
    line: LineFit  # η = a + b log10 i over the fitted range, with the covariance of (a, b)
    i_min: float
    i_max: float

    def tafel(self, i):
        return _out(self.line.a + self.line.b * np.log10(np.asarray(i, dtype=float)))

    @property
    def values(self) -> np.ndarray:
        return self.eta - self.tafel(self.i)

    @staticmethod
    def design(i) -> np.ndarray:
        i = np.atleast_1d(np.asarray(i, dtype=float))
        return np.column_stack([np.ones_like(i), np.log10(i)])

    def line_uncertainty(self, i):
        """Standard uncertainty of the extrapolated Tafel line at i, V (dof = n - 2)."""
        X = self.design(i)
        return _out(np.sqrt(np.einsum("ij,jk,ik->i", X, self.line.cov, X)).reshape(np.shape(i)))

    def prediction_uncertainty(self, i, level: float = 0.95):
        """Half-width of the prediction interval of the Tafel line at i,
        t(n - 2) s sqrt[1 + 1/n + (x - x̄)²/S_xx], x = log10 i, with s² the residual variance of the
        Tafel fit: the expanded uncertainty of the remainder of one measured point, whose own
        scatter is taken equal to that of the fitted points."""
        s2 = self.line.rms**2 * (self.line.dof + 2) / self.line.dof
        u = np.sqrt(s2 + np.asarray(self.line_uncertainty(i)) ** 2)
        return _out(student_t.ppf(0.5 + level / 2, self.line.dof) * u)

    def value_at(self, i):
        """Remainder at i, interpolated linearly between the measured points (clamped at the ends)."""
        return _out(np.interp(i, self.i, self.values))

    @property
    def in_fit(self) -> np.ndarray:
        return (self.i >= self.i_min) & (self.i <= self.i_max)

    @property
    def above(self) -> np.ndarray:
        """Points above the Tafel range, to which the shape classes are fitted."""
        return self.i > self.i_max


def remainder(i, eta, i_max: float, i_min: float = 0.0) -> Remainder:
    """Fit a Tafel line by ordinary least squares over i_min <= i <= i_max and form the remainder."""
    i, eta = np.asarray(i, dtype=float), np.asarray(eta, dtype=float)
    order = np.argsort(i)
    i, eta = i[order], eta[order]
    m = (i >= i_min) & (i <= i_max)
    return Remainder(i, eta, fit_line(np.log10(i[m]), eta[m]), float(i_min), float(i_max))


@dataclass(frozen=True)
class FormFit:
    """Least-squares fit of one shape class to the points of a remainder above its Tafel range.

    ``cov`` is the covariance of the free parameters from the scatter about the form,
    s² (JᵀJ)⁻¹ with s² = S/(n - p_free); ``cov_tafel`` is the covariance propagated from the
    Tafel line, G C_ab Gᵀ with G = -(JᵀJ)⁻¹JᵀX, because a change δ(a, b) of the line shifts every
    remainder by -X δ(a, b). A curved form whose curvature ends at its bound (q = 0) is the
    linear form; q is then not a free parameter, but it still counts in the information criteria.
    """

    form: str
    s: float  # initial slope, Ω cm²
    q: float  # curvature 1/i_c, cm²/A
    free: tuple[str, ...]
    cov: np.ndarray
    cov_tafel: np.ndarray
    n: int
    n_params: int
    ssr: float  # V²
    dof_tafel: int

    @property
    def at_bound(self) -> bool:
        return self.form != "linear" and "q" not in self.free

    @property
    def rms(self) -> float:
        return float(np.sqrt(self.ssr / self.n))

    @property
    def criteria(self) -> InformationCriteria:
        return information_criteria(self.ssr, self.n, self.n_params)

    @property
    def prefactor(self) -> float:
        """R_mt i_c = s/q, the prefactor of the logarithm, V (infinite for the linear form)."""
        return float(self.s / self.q) if self.q > 0 else float("inf")

    @property
    def characteristic_current(self) -> float:
        """i_c = 1/q, A/cm² (infinite for the linear form)."""
        return float(1.0 / self.q) if self.q > 0 else float("inf")

    def value(self, i):
        return form_value(self.form, i, self.s, self.q)

    def gradient(self, i) -> np.ndarray:
        """∂η/∂(free parameters) at the current densities i, shape (len(i), len(free))."""
        i = np.atleast_1d(np.asarray(i, dtype=float))
        columns = [np.atleast_1d(form_value(self.form, i, 1.0, self.q))]
        if "q" in self.free:
            columns.append(self.s * np.atleast_1d(form_q_derivative(self.form, i, self.q)))
        return np.column_stack(columns)

    def parameter_intervals(self, level: float = 0.95) -> dict[str, float]:
        """Half-widths of the free parameters, combining the scatter about the form and the Tafel
        line (Welch-Satterthwaite)."""
        dof_fit = self.n - len(self.free)
        return {name: expanded_uncertainty([np.sqrt(self.cov[k, k]), np.sqrt(self.cov_tafel[k, k])],
                                           [dof_fit, self.dof_tafel], level)[0]
                for k, name in enumerate(self.free)}

    def uncertainty(self, i, level: float = 0.95) -> pd.DataFrame:
        """Value of the form at i with the standard uncertainties from the fit and from the Tafel
        line and their combination (Welch-Satterthwaite) at the given level."""
        g = self.gradient(i)
        u_fit = np.sqrt(np.einsum("ij,jk,ik->i", g, self.cov, g))
        u_tafel = np.sqrt(np.einsum("ij,jk,ik->i", g, self.cov_tafel, g))
        dof_fit = self.n - len(self.free)
        combined = [expanded_uncertainty([a, b], [dof_fit, self.dof_tafel], level) for a, b in zip(u_fit, u_tafel)]
        return pd.DataFrame({"i_A_cm2": np.atleast_1d(i), "value_V": np.atleast_1d(self.value(i)),
                             "u_fit_V": u_fit, "u_tafel_V": u_tafel, "U_V": [c[0] for c in combined],
                             "dof_eff": [c[2] for c in combined]})


def fit_form(form: str, rem: Remainder) -> FormFit:
    """Fit a shape class to the remainder above the Tafel range (``Remainder.above``).

    The linear form is a straight line through the origin. The curved forms are fitted by bounded
    least squares (q >= 0; for the pole, q i < 1 at every fitted point) from several starting
    curvatures, and the best solution is kept.
    """
    mask = rem.above
    i, r = rem.i[mask], rem.values[mask]
    s_lin = float(np.dot(r, i) / np.dot(i, i))
    n_params = 1 if form == "linear" else 2
    s, q, free = s_lin, 0.0, ("s",)
    if form != "linear":
        q_max = 0.999 / i.max() if form == "pole" else np.inf
        scale = q_max if form == "pole" else 1.0 / i.max()
        best = None
        for start in (1e-6, 0.1, 0.5, 0.9) if form == "pole" else (1e-6, 0.3, 1.0, 3.0, 10.0):
            res = least_squares(
                lambda p: form_value(form, i, p[0], p[1]) - r, [s_lin, start * scale],
                jac=lambda p: np.column_stack([form_value(form, i, 1.0, p[1]),
                                               p[0] * form_q_derivative(form, i, p[1])]),
                bounds=([-np.inf, 0.0], [np.inf, q_max]), x_scale="jac", xtol=1e-15, ftol=1e-15, gtol=1e-15)
            if best is None or res.cost < best.cost:
                best = res
        if best.active_mask[1] != -1 and best.x[1] > 1e-9 * scale:  # else: q = 0, the linear form
            s, q = (float(v) for v in best.x)
            free = ("s",) if best.active_mask[1] == 1 else ("s", "q")  # q fixed at the pole bound
    fit = FormFit(form, s, q, free, np.zeros((len(free), len(free))), np.zeros((len(free), len(free))),
                  int(i.size), n_params, float(np.sum((form_value(form, i, s, q) - r) ** 2)), rem.line.dof)
    J = fit.gradient(i)
    jtj_inv = np.linalg.inv(J.T @ J)
    G = -jtj_inv @ J.T @ rem.design(i)
    cov = fit.ssr / (i.size - len(free)) * jtj_inv
    return FormFit(form, s, q, free, cov, G @ rem.line.cov @ G.T, fit.n, n_params, fit.ssr, rem.line.dof)


def compare_forms(rem: Remainder, forms=FORMS) -> dict[str, FormFit]:
    return {form: fit_form(form, rem) for form in forms}


def selection_table(fits: dict[str, FormFit]) -> pd.DataFrame:
    """AICc and BIC of each form with their differences to the best form and the weights."""
    rows = []
    for form, f in fits.items():
        c = f.criteria
        rows.append({"form": form, "n_params": f.n_params, "n": f.n, "s_ohm_cm2": f.s, "q_cm2_A": f.q,
                     "prefactor_V": f.prefactor, "i_c_A_cm2": f.characteristic_current, "at_bound": f.at_bound,
                     "rms_V": f.rms, "aicc": c.aicc, "bic": c.bic})
    df = pd.DataFrame(rows)
    for key in ("aicc", "bic"):
        df[f"d_{key}"] = df[key] - df[key].min()
        df[f"w_{key}"] = akaike_weights(df[key])
    return df


def best_form(fits: dict[str, FormFit]) -> FormFit:
    """The form with the smallest AICc."""
    return min(fits.values(), key=lambda f: f.criteria.aicc)


# --------------------------------------------------------------------------
# Datasets (WE-11)
# --------------------------------------------------------------------------

D1_TAFEL_MAX = 0.21  # A/cm², upper end of the D1 Tafel fits (WE-06)
D9_TAFEL_RANGE = (0.0095, 0.105)  # A/cm², the ten nominal steps from 0.01 to 0.1 A/cm² (authors' range)


def d1_remainders(pol: pd.DataFrame, eis: pd.DataFrame, i_max: float = D1_TAFEL_MAX,
                  hfr: str = "mean") -> dict[int, Remainder]:
    """Remainder of the D1 HFR-free overpotential after the Tafel line of WE-06, per nominal
    temperature (°C)."""
    pts = d1_kinetic_overpotential(pol, eis, hfr)
    return {int(t): remainder(g["i_A_cm2"], g["eta_V"], i_max) for t, g in pts.groupby("T_set_C")}


def d9_overpotentials(pol: pd.DataFrame, hfr: pd.DataFrame) -> pd.DataFrame:
    """HFR-free overpotentials of the D9 cell and of both half-cells at every current step.

    The half-cell resistances are interpolated linearly in current between their measured
    points (``datasets.load_d9_hfr(..., with_4A=True)``) and the cell resistance is their sum.
    E_rev is the reversible voltage for water-saturated gases at the cell inlet temperature and
    1 bar; the half-cell voltages are on the hydrogen scale of the cathode, so that the anode
    holds E_rev and, with V = U_A-RE - U_C-RE, eta_cell = eta_anode + eta_cathode.
    """
    frames = []
    for T_C, g in pol.groupby("T_C"):
        h = hfr[hfr["T_C"] == T_C].sort_values("i_A_cm2")
        i = g["i_A_cm2"].to_numpy()
        r_a = np.interp(i, h["i_A_cm2"], h["HFR_anode_ohm_cm2"])
        r_c = np.interp(i, h["i_A_cm2"], h["HFR_cathode_ohm_cm2"])
        e_rev = thermo.reversible_voltage_cell(celsius_to_kelvin(T_C), g["p_cat_bar"].to_numpy(),
                                               g["p_an_bar"].to_numpy())
        frames.append(pd.DataFrame({
            "T_C": T_C, "i_A_cm2": i, "E_rev_V": e_rev, "R_anode_ohm_cm2": r_a, "R_cathode_ohm_cm2": r_c,
            "eta_cell_V": g["V_cell_V"].to_numpy() - e_rev - i * (r_a + r_c),
            "eta_anode_V": g["U_anode_V"].to_numpy() - e_rev - i * r_a,
            "eta_cathode_V": -g["U_cathode_V"].to_numpy() - i * r_c,
        }))
    return pd.concat(frames, ignore_index=True)


def d9_remainders(over: pd.DataFrame, i_range=D9_TAFEL_RANGE) -> dict[float, dict[str, Remainder]]:
    """Remainders of the D9 cell and anode after their own Tafel lines over 0.01-0.1 A/cm², per
    temperature (°C). The cathode side is their difference (``cathode_share``)."""
    out = {}
    for T_C, g in over.groupby("T_C"):
        out[float(T_C)] = {key: remainder(g["i_A_cm2"], g[f"eta_{key}_V"], i_range[1], i_range[0])
                           for key in ("cell", "anode")}
    return out


def cathode_share(rems: dict[str, Remainder]) -> np.ndarray:
    """Cell remainder minus anode remainder: the cathode-side HFR-free loss minus the part of it
    that the difference of the two Tafel lines already describes."""
    return rems["cell"].values - rems["anode"].values
