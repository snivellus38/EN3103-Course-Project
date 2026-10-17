"""Identifiability and uncertainty analysis (plan.md section 4; derivations DR-17, DR-18).

* Profile likelihood: the threshold of a profile-likelihood interval (used by WE-10).
* Local structural identifiability (DR-17, ID-1): sensitivity matrix, its numerical rank and the
  collinearity index; the standard error of an extrapolated Tafel intercept; the table of
  identifiable parameter combinations of the voltage model (T-04).
* Model selection (WE-11): information criteria of least-squares fits and Akaike weights.
* Combination of standard uncertainties with the Welch-Satterthwaite formula.
* Homogeneity of estimates from several cells against their standard errors (Cochran's Q, ID-3).

The in-silico study (ID-2) is in ``insilico``, the ground-truth tests (ID-3) in ``ground_truth`` and
the uncertainty budget (ID-4) in ``decomposition``; parameter estimation, the delta method, the
profile likelihood and the bootstrap are in ``fitting``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2
from scipy.stats import f as fisher_f
from scipy.stats import t as student_t

# --------------------------------------------------------------------------
# Profile likelihood (DR-18)
# --------------------------------------------------------------------------


def profile_ssr_threshold(ssr_min: float, n_obs: int, n_params: int, level: float = 0.95) -> float:
    """Largest residual sum of squares inside the profile-likelihood interval of one parameter.

    For least squares with independent normal errors, a value θ_k belongs to the interval
    when the minimum of the residual sum of squares with θ_k fixed satisfies
    S(θ_k) <= S_min [1 + F(1, n - p; level)/(n - p)] (Bates & Watts 1988, ch. 6).
    """
    dof = n_obs - n_params
    return ssr_min * (1.0 + fisher_f.ppf(level, 1, dof) / dof)


# --------------------------------------------------------------------------
# Local structural identifiability (DR-17)
# --------------------------------------------------------------------------


def sensitivity_matrix(func, theta, x, step: float = 1e-6) -> np.ndarray:
    """Relative sensitivities S[k, j] = ∂y(x_k)/∂ln θ_j = θ_j ∂y(x_k)/∂θ_j, by central differences.

    ``func(x, theta)`` returns the model output at the points ``x``; all parameters must be
    positive. Relative sensitivities make the columns independent of the parameter units.
    """
    theta = np.asarray(theta, dtype=float)
    if np.any(theta <= 0):
        raise ValueError("relative sensitivities need positive parameters")
    columns = []
    for j in range(theta.size):
        up, down = theta.copy(), theta.copy()
        up[j] *= np.exp(step)
        down[j] *= np.exp(-step)
        columns.append((np.asarray(func(x, up), dtype=float) - np.asarray(func(x, down), dtype=float)) / (2 * step))
    return np.column_stack(columns)


def _normalised_singular_values(S) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    return np.linalg.svd(S / np.linalg.norm(S, axis=0), compute_uv=False)


def numerical_rank(S, rtol: float = 1e-7) -> int:
    """Number of linearly independent columns of S (after scaling each to unit length): the
    number of parameter combinations that the outputs determine locally."""
    sv = _normalised_singular_values(S)
    return int(np.sum(sv > rtol * sv[0]))


def collinearity_index(S, rtol: float = 1e-7) -> float:
    """Collinearity index γ = 1/sqrt(λ_min) of the column-normalised sensitivity matrix S̃, with
    λ_min the smallest eigenvalue of S̃ᵀS̃ (Brun et al. 2001); infinite for linearly dependent
    columns. A combined relative parameter change of unit length changes the normalised output
    by at least 1/γ."""
    sv = _normalised_singular_values(S)
    return float("inf") if sv[-1] <= rtol * sv[0] else float(1.0 / sv[-1])


def intercept_extrapolation_se(x, x0: float, slope: float, sigma: float) -> float:
    """Standard error of the abscissa x0 = -a/b at which a least-squares line a + b x reaches
    zero (DR-17): σ(x0) = (σ/|b|) sqrt[1/n + (x0 - x̄)²/S_xx], with S_xx = Σ(x_k - x̄)².

    For a Tafel line in x = log10 i, x0 = log10 i0, and the error grows in proportion to the
    number of decades between the fitted range and i0.
    """
    x = np.asarray(x, dtype=float)
    sxx = np.sum((x - x.mean()) ** 2)
    return float(sigma / abs(slope) * np.sqrt(1.0 / x.size + (x0 - x.mean()) ** 2 / sxx))


# --------------------------------------------------------------------------
# Model selection (WE-11)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class InformationCriteria:
    aic: float
    aicc: float
    bic: float


def information_criteria(ssr: float, n_obs: int, n_params: int) -> InformationCriteria:
    """AIC, small-sample corrected AIC and BIC of a least-squares fit with independent normal
    errors of unknown variance, up to a constant common to all models fitted to the same data:
    AIC = n ln(S/n) + 2K, AICc = AIC + 2K(K + 1)/(n - K - 1), BIC = n ln(S/n) + K ln n, where
    K = n_params + 1 counts the error variance (Akaike 1974; Hurvich & Tsai 1989; Schwarz 1978).
    """
    k = n_params + 1
    base = n_obs * np.log(ssr / n_obs)
    aic = base + 2 * k
    return InformationCriteria(float(aic), float(aic + 2 * k * (k + 1) / (n_obs - k - 1)),
                               float(base + k * np.log(n_obs)))


def akaike_weights(values) -> np.ndarray:
    """w_m = exp(-Δ_m/2)/Σ exp(-Δ_j/2), Δ_m = value_m - min (Burnham & Anderson); applied to BIC
    values, the same formula gives approximate posterior model probabilities."""
    delta = np.asarray(values, dtype=float) - np.min(values)
    w = np.exp(-delta / 2.0)
    return w / w.sum()


# --------------------------------------------------------------------------
# Combination of uncertainties (GUM)
# --------------------------------------------------------------------------


def expanded_uncertainty(u, dof, level: float = 0.95) -> tuple[float, float, float]:
    """Combine independent standard uncertainties u_k with degrees of freedom ν_k (JCGM 100:2008):
    u_c = sqrt(Σ u_k²), ν_eff = u_c⁴/Σ(u_k⁴/ν_k) (Welch-Satterthwaite), U = t(ν_eff) u_c.
    Returns (U, u_c, ν_eff)."""
    u = np.asarray(u, dtype=float)
    dof = np.asarray(dof, dtype=float)
    uc = float(np.sqrt(np.sum(u**2)))
    if uc == 0.0:
        return 0.0, 0.0, float("inf")
    nu = uc**4 / np.sum(u**4 / dof)
    return float(student_t.ppf(0.5 + level / 2.0, nu) * uc), uc, float(nu)


@dataclass(frozen=True)
class Homogeneity:
    """Spread of k estimates against their standard errors (ID-3)."""

    mean: float  # inverse-variance weighted mean
    sd: float  # sample standard deviation of the estimates
    rms_se: float  # root-mean-square standard error of a single estimate
    q: float  # Cochran's Q
    p: float  # P(χ²(k - 1) >= Q): the estimates differ by more than their errors if p is small

    @property
    def ratio(self) -> float:
        return self.sd / self.rms_se


def homogeneity(values, se) -> Homogeneity:
    """Cochran's test of whether k estimates with standard errors se_k scatter by no more than
    those errors: Q = Σ w_k (x_k - x̄_w)², w_k = 1/se_k², x̄_w = Σ w_k x_k/Σ w_k, which follows
    χ²(k - 1) when all estimates share one true value (Cochran 1954)."""
    x, s = np.asarray(values, dtype=float), np.asarray(se, dtype=float)
    w = 1.0 / s**2
    mean = float(np.sum(w * x) / np.sum(w))
    q = float(np.sum(w * (x - mean) ** 2))
    return Homogeneity(mean, float(np.std(x, ddof=1)), float(np.sqrt(np.mean(s**2))), q, float(chi2.sf(q, x.size - 1)))


# --------------------------------------------------------------------------
# Identifiable combinations of the voltage model (ID-1, table T-04)
# --------------------------------------------------------------------------

ID1_CASES = ("two_tafel", "tafel", "ohmic_mt", "her_linear", "tafel_supersaturation", "hfr_split")
ID1_ISTAR = 2e-3  # A/cm², illustrative characteristic current density of supersaturation


def id1_table(pol: pd.DataFrame, eis: pd.DataFrame, d9_kin: pd.DataFrame) -> pd.DataFrame:
    """Rank and collinearity index of the sensitivity matrix for the cases of ID-1 (DR-17).

    Each case is evaluated at the measurement points where its terms are fitted, with
    representative parameter values from the fits of WE-06, WE-10 and WE-11 (D1 at 60 °C, D9 at
    80 °C); "separated" repeats the evaluation with the extra information that a measurement
    supplies (half-cell data for the anode term; R_Ω from the HFR; a known activation energy).
    The supersaturation case uses the illustrative i* = ID1_ISTAR.
    """
    from . import kinetics, mass_transport, ohmic  # local imports: these modules import this one
    from .constants import celsius_to_kelvin

    pts = kinetics.d1_kinetic_overpotential(pol, eis)
    g60 = pts[pts["T_set_C"] == 60].sort_values("i_A_cm2")
    T60 = celsius_to_kelvin(float(g60["T_C"].mean()))
    i_all = g60["i_A_cm2"].to_numpy()
    i_tafel = i_all[i_all <= mass_transport.D1_TAFEL_MAX]
    i_high = i_all[i_all > mass_transport.D1_TAFEL_MAX]
    tafel60 = kinetics.tafel_table(pts, "T_set_C", mass_transport.D1_TAFEL_MAX).set_index("T_set_C").loc[60]
    b, i0 = float(tafel60["b_V_dec"]), float(tafel60["i0_A_cm2"])
    rem = mass_transport.d1_remainders(pol, eis)[60]
    sat = mass_transport.fit_form("saturating", rem)
    r_ohm = float(g60["HFR_ohm_cm2"].iloc[0])
    t9 = kinetics.d9_half_cell_kinetics(d9_kin).set_index("T_C").loc[80.0]
    b_a, i0_a, i0_her = float(t9["b_oer_V_dec"]), float(t9["i0_oer_A_cm2"]), float(t9["i0_her_A_cm2"])
    T80 = celsius_to_kelvin(80.0)
    her_points = d9_kin[(d9_kin["electrode"] == "cathode") & (d9_kin["T_C"] == 80.0)]["i_A_cm2"].to_numpy()
    T_eis, hfr = celsius_to_kelvin(eis["T_C"].to_numpy()), eis["HFR_ohm_cm2"].to_numpy()
    split = ohmic.fit_hfr_temperature(T_eis, hfr)
    b_c = float(kinetics.tafel_slope(0.5, T60))  # cathodic Tafel slope for α_c = 0.5
    c_ss = float(kinetics.thermal_voltage(T60) / 4)  # RT/(zF) for O2, z = 4

    def tafel2(x, p):
        return kinetics.overpotential_tafel(x, p[1], p[0]) + kinetics.overpotential_tafel(x, p[3], p[2])

    def ohmic_mt(x, p):
        return p[0] * x + mass_transport.form_value("saturating", x, p[1], p[2])

    def her(x, p):  # p = (R_Ω, i0, α_a, α_c)
        return p[0] * x + kinetics.overpotential_bv(x, p[1], p[2], p[3], T80)

    def tafel_ss(x, p):  # p = (b, i0, c, i*)
        return kinetics.overpotential_tafel(x, p[1], p[0]) + p[2] * np.log1p(x / p[3])

    def hfr_model(x, p):  # p = (R_m,303, R_x, E_a/R)
        return p[0] * ohmic.membrane_temperature_factor(x, p[2]) + p[1]

    cases = {
        # key: (function, points, parameters, function after separation, its parameters)
        "two_tafel": (tafel2, i_all, [b_a, i0_a, b_c, i0_her],
                      lambda x, p: kinetics.overpotential_tafel(x, p[1], p[0]), [b_a, i0_a]),
        "tafel": (lambda x, p: kinetics.overpotential_tafel(x, p[1], p[0]), i_tafel, [b, i0], None, None),
        "ohmic_mt": (ohmic_mt, i_high, [r_ohm, sat.s, sat.q],
                     lambda x, p: mass_transport.form_value("saturating", x, p[0], p[1]), [sat.s, sat.q]),
        "her_linear": (her, her_points, [r_ohm, i0_her, 0.5, 0.5],
                       lambda x, p: kinetics.overpotential_bv(x, p[0], p[1], p[2], T80), [i0_her, 0.5, 0.5]),
        "tafel_supersaturation": (tafel_ss, i_all, [b, i0, c_ss, ID1_ISTAR], None, None),
        "hfr_split": (hfr_model, T_eis, [split.value("r_mem_ref"), split.value("r_rest"), split.ea_r],
                      lambda x, p: p[0] * ohmic.membrane_temperature_factor(x, split.ea_r) + p[1],
                      [split.value("r_mem_ref"), split.value("r_rest")]),
    }
    rows = []
    for key, (func, x, theta, func_sep, theta_sep) in cases.items():
        S = sensitivity_matrix(func, theta, x)
        row = {"case": key, "n_points": len(x), "n_params": len(theta), "rank": numerical_rank(S),
               "gamma": collinearity_index(S), "n_params_sep": np.nan, "rank_sep": np.nan, "gamma_sep": np.nan}
        if func_sep is not None:
            S_sep = sensitivity_matrix(func_sep, theta_sep, x)
            row.update(n_params_sep=len(theta_sep), rank_sep=numerical_rank(S_sep),
                       gamma_sep=collinearity_index(S_sep))
        rows.append(row)
    return pd.DataFrame(rows)
