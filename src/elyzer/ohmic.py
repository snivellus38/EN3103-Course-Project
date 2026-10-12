"""Ohmic overpotential (Module C; derivations DR-12, DR-13).

* Area-specific resistance (ASR) of layers in series, R = Σ L_k/σ_k, and the ohmic
  overpotential η_ohm = i R (DR-12).
* Proton conductivity of Nafion from the correlation of Springer et al. (1991), a function
  of the water content λ (H2O per sulfonic acid group) and temperature (DR-13).
* Effective conductivity of a conducting phase with non-conducting inclusions: Maxwell's
  result and the Bruggeman relation (DR-13).
* Analysis of a measured high-frequency resistance (HFR): equivalent membrane thickness,
  and the split of HFR(T) into a temperature-activated membrane term and a
  temperature-independent remainder (WE-10).

Conventions: temperatures in K, conductivities in S/cm, thicknesses in µm (arguments named
``*_um``), area-specific resistances in Ω cm², current densities in A/cm². All functions accept
scalars or numpy arrays; scalar input returns a float.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import t as student_t

from .constants import R_GAS
from .identifiability import profile_ssr_threshold

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

# Springer et al. (1991): sigma = (0.005139 lambda - 0.00326) exp[1268 (1/303 - 1/T)] S/cm,
# fitted to Nafion 117 equilibrated with water vapour at 30 °C
SPRINGER_T_REF = 303.0  # K
SPRINGER_EA_R = 1268.0  # K, activation temperature E_a/R (E_a = 10.54 kJ/mol)

# water content of Nafion 117: saturated vapour at 30 °C (Springer isotherm at a = 1) and
# immersed in liquid water (Springer et al. 1991; Vetter & Schumacher 2019)
LAMBDA_VAPOUR = 14.0
LAMBDA_LIQUID = 22.0

# activation energies of proton conductivity in published Nafion parameterizations,
# kJ/mol (Vetter & Schumacher 2019, review table of protonic conductivities)
ACTIVATION_ENERGY_KJ = {
    "Meier & Eigenberger 2004": 9.894,
    "Springer et al. 1991": 10.54,
    "Weber & Newman 2004": 15.0,
}

# typical thickness at 23 °C and 50 % RH (Chemours: product page for N115 and N117,
# product bulletin P-11 for NR212)
NAFION_THICKNESS_UM = {"NR212": 50.8, "N115": 127.0, "N117": 183.0}


def _out(value):
    """Return a float for a 0-d result, an array otherwise."""
    return float(value) if np.ndim(value) == 0 else np.asarray(value)


def activation_temperature(ea_kj_mol):
    """E_a/R in K for an activation energy in kJ/mol."""
    return _out(1e3 * np.asarray(ea_kj_mol, dtype=float) / R_GAS)


# --------------------------------------------------------------------------
# Membrane conductivity (DR-13)
# --------------------------------------------------------------------------


def springer_conductivity(lam, T, ea_r=SPRINGER_EA_R):
    """Proton conductivity of Nafion, σ = (0.005139 λ - 0.00326) exp[E_a/R (1/303 - 1/T)], S/cm.

    The correlation was fitted to vapour-equilibrated Nafion 117 at 30 °C (λ ≤ 14); its use
    for liquid-equilibrated membranes (λ ≈ 22) is an extrapolation. As in the original, λ
    below 1 is replaced by 1.
    """
    lam = np.maximum(np.asarray(lam, dtype=float), 1.0)
    T = np.asarray(T, dtype=float)
    return _out((0.005139 * lam - 0.00326) * np.exp(ea_r * (1.0 / SPRINGER_T_REF - 1.0 / T)))


def membrane_temperature_factor(T, ea_r=SPRINGER_EA_R):
    """R_m(T)/R_m(303 K) = σ(303 K)/σ(T) = exp[E_a/R (1/T - 1/303)] at constant λ."""
    return _out(np.exp(ea_r * (1.0 / np.asarray(T, dtype=float) - 1.0 / SPRINGER_T_REF)))


def implied_water_content(asr, thickness_um, T, ea_r=SPRINGER_EA_R):
    """Water content λ at which a membrane of the given thickness has the ASR ``asr``."""
    sigma = 1e-4 * np.asarray(thickness_um, dtype=float) / np.asarray(asr, dtype=float)
    sigma_ref = sigma * membrane_temperature_factor(T, ea_r)
    return _out((sigma_ref + 0.00326) / 0.005139)


# --------------------------------------------------------------------------
# Area-specific resistance (DR-12)
# --------------------------------------------------------------------------


def layer_asr(thickness_um, sigma):
    """ASR of a uniform layer, L/σ, Ω cm² (thickness in µm, σ in S/cm)."""
    return _out(1e-4 * np.asarray(thickness_um, dtype=float) / np.asarray(sigma, dtype=float))


def membrane_asr(thickness_um, lam, T, ea_r=SPRINGER_EA_R):
    """ASR of a Nafion membrane from the Springer conductivity, Ω cm²."""
    return layer_asr(thickness_um, springer_conductivity(lam, T, ea_r))


def ohmic_overpotential(i, asr):
    """η_ohm = i R, V (i in A/cm², R in Ω cm²)."""
    return _out(np.asarray(i, dtype=float) * np.asarray(asr, dtype=float))


def equivalent_thickness(asr, lam, T, ea_r=SPRINGER_EA_R):
    """Thickness of a Nafion membrane whose Springer ASR equals ``asr``, µm."""
    return _out(1e4 * np.asarray(asr, dtype=float) * springer_conductivity(lam, T, ea_r))


# --------------------------------------------------------------------------
# Effective conductivity of heterogeneous media (DR-13)
# --------------------------------------------------------------------------


def maxwell_conductivity(sigma, phi):
    """Maxwell: σ_eff = σ 2(1 - φ)/(2 + φ) for non-conducting spheres at volume fraction φ."""
    phi = np.asarray(phi, dtype=float)
    return _out(np.asarray(sigma, dtype=float) * 2.0 * (1.0 - phi) / (2.0 + phi))


def bruggeman_conductivity(sigma, eps):
    """Bruggeman: σ_eff = σ ε^(3/2), with ε the volume fraction of the conducting phase."""
    return _out(np.asarray(sigma, dtype=float) * np.asarray(eps, dtype=float) ** 1.5)


# --------------------------------------------------------------------------
# Measured HFR: temperature split and equivalent thickness (WE-10)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HFRFit:
    """Least-squares split HFR(T) = R_m,ref f(T) + R_x (see :func:`fit_hfr_temperature`)."""

    names: tuple[str, ...]  # "r_mem_ref", "r_rest" and, when fitted, "ea_r"
    values: np.ndarray
    cov: np.ndarray  # covariance of the fitted parameters
    rms: float  # root-mean-square residual, Ω cm²
    dof: int  # residual degrees of freedom
    ea_r: float  # activation temperature E_a/R, assumed or fitted, K

    def value(self, name: str) -> float:
        return float(self.values[self.names.index(name)])

    def stderr(self, name: str) -> float:
        k = self.names.index(name)
        return float(np.sqrt(self.cov[k, k]))

    def half_width(self, name: str, level: float = 0.95) -> float:
        """Half-width of the two-sided confidence interval (Student t, ``dof``)."""
        return float(student_t.ppf(0.5 + level / 2.0, self.dof)) * self.stderr(name)

    def correlation(self) -> np.ndarray:
        s = np.sqrt(np.diag(self.cov))
        return self.cov / np.outer(s, s)

    def membrane_asr(self, T):
        """Fitted membrane term R_m,ref f(T), Ω cm²."""
        return self.value("r_mem_ref") * membrane_temperature_factor(T, self.ea_r)


def fit_hfr_temperature(T, hfr, ea_r=SPRINGER_EA_R) -> HFRFit:
    """Split measured HFR values into a membrane term and a remainder (WE-10).

    Model: HFR(T) = R_m,ref exp[E_a/R (1/T - 1/303 K)] + R_x. The membrane term follows the
    temperature dependence of the Springer conductivity at constant λ; R_x collects the contact
    and electronic resistances, taken as independent of temperature. For a given ``ea_r`` the
    model is linear in (R_m,ref, R_x); with ``ea_r=None`` the activation temperature is fitted
    as well, by minimising the residual sum of squares over E_a/R (100-5000 K) with the two
    linear parameters eliminated (variable projection). The covariance is s² (JᵀJ)⁻¹, with s²
    the residual variance (independent errors of equal variance).
    """
    T = np.asarray(T, dtype=float)
    hfr = np.asarray(hfr, dtype=float)

    def linear_fit(ea):
        design = np.column_stack([membrane_temperature_factor(T, ea), np.ones_like(T)])
        coef, *_ = np.linalg.lstsq(design, hfr, rcond=None)
        return coef, hfr - design @ coef

    if ea_r is None:
        ea = minimize_scalar(lambda a: np.sum(linear_fit(a)[1] ** 2), bounds=(100.0, 5000.0),
                             method="bounded", options={"xatol": 1e-3}).x
    else:
        ea = ea_r
    coef, residuals = linear_fit(ea)
    f = membrane_temperature_factor(T, ea)
    columns = [f, np.ones_like(T)]
    names = ("r_mem_ref", "r_rest")
    values = list(coef)
    if ea_r is None:
        columns.append(coef[0] * f * (1.0 / T - 1.0 / SPRINGER_T_REF))
        names += ("ea_r",)
        values.append(ea)
    jac = np.column_stack(columns)
    dof = T.size - len(values)
    cov = residuals @ residuals / dof * np.linalg.pinv(jac.T @ jac)
    return HFRFit(names, np.asarray(values, dtype=float), cov,
                  float(np.sqrt(np.mean(residuals**2))), dof, float(ea))


@dataclass(frozen=True)
class HFRAnalysis:
    """Identifiability of the HFR split (WE-10); activation temperatures E_a/R in K."""

    springer: HFRFit  # E_a fixed at the Springer value
    free: HFRFit  # E_a fitted as well
    ea_r_interval: tuple[float, float]  # profile-likelihood interval of E_a/R (NaN: unbounded)
    ea_r_zero_rest: float  # E_a/R at which the fitted remainder R_x is zero

    def admissible(self) -> tuple[float, float]:
        """Part of the profile interval in which R_x >= 0 (R_x rises with E_a)."""
        lo, hi = self.ea_r_interval
        return (self.ea_r_zero_rest if np.isnan(lo) else max(lo, self.ea_r_zero_rest)), hi


def analyse_hfr(T, hfr, level: float = 0.95) -> HFRAnalysis:
    """Fit the HFR split with E_a fixed and free, and bound E_a by its profile likelihood."""
    T = np.asarray(T, dtype=float)
    hfr = np.asarray(hfr, dtype=float)
    springer = fit_hfr_temperature(T, hfr)
    free = fit_hfr_temperature(T, hfr, None)
    threshold = profile_ssr_threshold(T.size * free.rms**2, T.size, len(free.names), level)

    def excess(ea):
        return T.size * fit_hfr_temperature(T, hfr, ea).rms ** 2 - threshold

    lo, hi = 100.0, 5000.0
    ea_lo = brentq(excess, lo, free.ea_r) if excess(lo) > 0 else float("nan")
    ea_hi = brentq(excess, free.ea_r, hi) if excess(hi) > 0 else float("nan")
    ea_zero = brentq(lambda ea: fit_hfr_temperature(T, hfr, ea).value("r_rest"), lo, hi)
    return HFRAnalysis(springer, free, (float(ea_lo), float(ea_hi)), float(ea_zero))
