"""Thermodynamics of water splitting (Module A; derivations DR-01 to DR-07).

Reaction: H2O (l or g) -> H2 (g) + 1/2 O2 (g), with n = 2 electrons per H2.

* Species properties come from NIST Shomate polynomials (Chase 1998, NIST-JANAF,
  as published in the NIST Chemistry WebBook): Cp(T), H(T), S(T), G(T) at the
  standard pressure p° = 1 bar.
* Reaction properties give the reversible voltage E° = ΔG/(nF) and the
  thermoneutral voltage E_tn = ΔH/(nF) (DR-01, DR-02).
* The Nernst equation adds pressure, water activity and water-saturated product
  gases (DR-04); saturation pressures follow IAPWS-IF97 region 4.
* The heat released by a cell is q = i (V - E_tn); the cell is endothermic for
  E_rev < V < E_tn and exothermic for V > E_tn (DR-07).

Conventions: temperatures in K, pressures absolute in bar, molar energies in
J/mol, voltages in V. All functions accept scalars or numpy arrays; scalar input
returns a float.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .constants import FARADAY, N_ELECTRONS, P_REF, R_GAS, T_REF, celsius_to_kelvin

NF = N_ELECTRONS * FARADAY  # C/mol of H2


# --------------------------------------------------------------------------
# Species data: NIST Shomate coefficients A..H (Chase 1998), accessed 2026-10-12
#   Cp = A + B t + C t^2 + D t^3 + E/t^2                       [J/(mol K)]
#   H  = A t + B t^2/2 + C t^3/3 + D t^4/4 - E/t + F            [kJ/mol]
#   S  = A ln t + B t + C t^2/2 + D t^3/3 - E/(2 t^2) + G       [J/(mol K)]
#   with t = T/1000 K. H is referenced to the elements at 298.15 K, so that
#   H(298.15 K) equals the standard enthalpy of formation (coefficient "H").
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ShomateRange:
    t_min: float  # K
    t_max: float  # K
    coeffs: tuple[float, float, float, float, float, float, float, float]


@dataclass(frozen=True)
class Species:
    name: str
    ranges: tuple[ShomateRange, ...]
    t_valid: tuple[float, float]  # interval accepted by this module, K
    source: str


SPECIES: dict[str, Species] = {
    "H2": Species(
        "H2(g)",
        (
            ShomateRange(298.0, 1000.0, (33.066178, -11.363417, 11.432816, -2.772874,
                                         -0.158558, -9.980797, 172.707974, 0.0)),
            ShomateRange(1000.0, 2500.0, (18.563083, 12.257357, -2.859786, 0.268238,
                                          1.977990, -1.147438, 156.288133, 0.0)),
        ),
        (273.15, 2500.0),
        "NIST WebBook, CAS 1333-74-0; 273.15-298 K is a short extrapolation of the first range",
    ),
    "O2": Species(
        "O2(g)",
        (
            ShomateRange(100.0, 700.0, (31.32234, -20.23531, 57.86644, -36.50624,
                                        -0.007374, -8.903471, 246.7945, 0.0)),
            ShomateRange(700.0, 2000.0, (30.03235, 8.772972, -3.988133, 0.788313,
                                         -0.741599, -11.32468, 236.1663, 0.0)),
        ),
        (100.0, 2000.0),
        "NIST WebBook, CAS 7782-44-7",
    ),
    "H2O(g)": Species(
        "H2O(g)",
        (
            ShomateRange(500.0, 1700.0, (30.09200, 6.832514, 6.793435, -2.534480,
                                         0.082139, -250.8810, 223.3967, -241.8264)),
            ShomateRange(1700.0, 6000.0, (41.96426, 8.622053, -1.499780, 0.098119,
                                          -11.15764, -272.1797, 219.7809, -241.8264)),
        ),
        (298.15, 1700.0),
        "NIST WebBook, CAS 7732-18-5; 298.15-500 K extrapolates the first range "
        "(checked against NIST-JANAF at 298.15, 400 and 500 K in the tests)",
    ),
    "H2O(l)": Species(
        "H2O(l)",
        (
            ShomateRange(298.0, 500.0, (-203.6060, 1523.290, -3196.413, 2474.455,
                                        3.855326, -256.5478, -488.7163, -285.8304)),
        ),
        (273.15, 500.0),
        "NIST WebBook, CAS 7732-18-5; 273.15-298 K is a short extrapolation",
    ),
}

WATER = {"liquid": "H2O(l)", "gas": "H2O(g)"}


def _out(value):
    """Return a float for a 0-d result, an array otherwise."""
    return float(value) if np.ndim(value) == 0 else np.asarray(value)


def _coefficients(species: str, T):
    """Shomate coefficients for each temperature (shape T.shape + (8,))."""
    sp = SPECIES[species]
    T = np.asarray(T, dtype=float)
    lo, hi = sp.t_valid
    if np.any((T < lo - 1e-9) | (T > hi + 1e-9)):
        raise ValueError(f"{sp.name}: temperature outside {lo}-{hi} K")
    edges = np.array([r.t_max for r in sp.ranges[:-1]])
    index = np.searchsorted(edges, T, side="left")  # a boundary value uses the lower range
    table = np.array([r.coeffs for r in sp.ranges])
    return T, table[index]


def heat_capacity(species: str, T):
    """Isobaric molar heat capacity Cp°(T), J/(mol K)."""
    T_arr, c = _coefficients(species, T)
    t = T_arr / 1000.0
    cp = c[..., 0] + c[..., 1] * t + c[..., 2] * t**2 + c[..., 3] * t**3 + c[..., 4] / t**2
    return _out(cp)


def enthalpy(species: str, T):
    """Molar enthalpy H°(T) relative to the elements at 298.15 K, J/mol."""
    T_arr, c = _coefficients(species, T)
    t = T_arr / 1000.0
    h = (c[..., 0] * t + c[..., 1] * t**2 / 2 + c[..., 2] * t**3 / 3
         + c[..., 3] * t**4 / 4 - c[..., 4] / t + c[..., 5])
    return _out(1e3 * h)


def entropy(species: str, T):
    """Absolute molar entropy S°(T) at p° = 1 bar, J/(mol K)."""
    T_arr, c = _coefficients(species, T)
    t = T_arr / 1000.0
    s = (c[..., 0] * np.log(t) + c[..., 1] * t + c[..., 2] * t**2 / 2
         + c[..., 3] * t**3 / 3 - c[..., 4] / (2 * t**2) + c[..., 6])
    return _out(s)


def gibbs(species: str, T):
    """Molar Gibbs energy G°(T) = H°(T) - T S°(T), J/mol (same reference as H)."""
    return enthalpy(species, T) - np.asarray(T) * entropy(species, T)


# --------------------------------------------------------------------------
# Reaction properties and the two characteristic voltages (DR-01 to DR-03, DR-05)
# --------------------------------------------------------------------------


def _water_species(water: str) -> str:
    try:
        return WATER[water]
    except KeyError:
        raise ValueError(f"water must be 'liquid' or 'gas', not {water!r}") from None


def reaction_enthalpy(T, water: str = "liquid"):
    """ΔH(T) of H2O -> H2 + 1/2 O2 at p°, J/mol."""
    w = _water_species(water)
    return enthalpy("H2", T) + 0.5 * enthalpy("O2", T) - enthalpy(w, T)


def reaction_entropy(T, water: str = "liquid"):
    """ΔS(T) of H2O -> H2 + 1/2 O2 at p°, J/(mol K)."""
    w = _water_species(water)
    return entropy("H2", T) + 0.5 * entropy("O2", T) - entropy(w, T)


def reaction_gibbs(T, water: str = "liquid"):
    """ΔG(T) = ΔH - T ΔS at p°, J/mol."""
    return reaction_enthalpy(T, water) - np.asarray(T) * reaction_entropy(T, water)


def reversible_voltage_standard(T, water: str = "liquid"):
    """Standard reversible voltage E°(T) = ΔG/(nF), unit activities (DR-01), V."""
    return reaction_gibbs(T, water) / NF


def thermoneutral_voltage(T, water: str = "liquid"):
    """Thermoneutral voltage E_tn(T) = ΔH/(nF), dry product gases (DR-02), V."""
    return reaction_enthalpy(T, water) / NF


def reversible_heat_voltage(T, water: str = "liquid"):
    """T ΔS/(nF) = E_tn - E°: total overpotential at which a cell is thermoneutral, V."""
    return np.asarray(T) * reaction_entropy(T, water) / NF


def reversible_voltage_slope(T, water: str = "liquid"):
    """(∂E°/∂T)_p = -ΔS/(nF) (DR-03), V/K."""
    return -reaction_entropy(T, water) / NF


def vaporisation_enthalpy(T):
    """ΔH_vap(T) = H°(g) - H°(l), J/mol."""
    return enthalpy("H2O(g)", T) - enthalpy("H2O(l)", T)


def shomate_boiling_point() -> float:
    """Temperature at which G°(l) = G°(g) at p° = 1 bar, from the Shomate data, K."""
    return brentq(lambda T: gibbs("H2O(l)", T) - gibbs("H2O(g)", T), 330.0, 420.0)


def standard_voltages(T):
    """E°(T) and E_tn(T) at p° with the stable water phase (liquid below the boiling
    point at 1 bar, gas above). Returns (E°, E_tn) in V."""
    T_arr = np.asarray(T, dtype=float)
    t_b = shomate_boiling_point()
    liquid = T_arr <= t_b
    # evaluate each phase only where it is stable; 400 K is a harmless placeholder
    T_l = np.where(liquid, T_arr, 400.0)
    T_g = np.where(liquid, 400.0, T_arr)
    e_rev = np.where(liquid, reversible_voltage_standard(T_l, "liquid"),
                     reversible_voltage_standard(T_g, "gas"))
    e_tn = np.where(liquid, thermoneutral_voltage(T_l, "liquid"),
                    thermoneutral_voltage(T_g, "gas"))
    return _out(e_rev), _out(e_tn)


# --------------------------------------------------------------------------
# Pressure, activity and wet gases (DR-04, DR-06)
# --------------------------------------------------------------------------

# IAPWS-IF97 region 4 coefficients n1..n10
_IF97 = (0.11670521452767e4, -0.72421316703206e6, -0.17073846940092e2,
         0.12020824702470e5, -0.32325550322333e7, 0.14915108613530e2,
         -0.48232657361591e4, 0.40511340542057e6, -0.23855557567849,
         0.65017534844798e3)


def saturation_pressure(T):
    """Saturation pressure of water (IAPWS-IF97, 273.15-647.096 K), bar."""
    n = _IF97
    T_arr = np.asarray(T, dtype=float)
    if np.any((T_arr < 273.15) | (T_arr > 647.096)):
        raise ValueError("IAPWS-IF97 saturation line covers 273.15-647.096 K")
    theta = T_arr + n[8] / (T_arr - n[9])
    a = theta**2 + n[0] * theta + n[1]
    b = n[2] * theta**2 + n[3] * theta + n[4]
    c = n[5] * theta**2 + n[6] * theta + n[7]
    p_mpa = (2 * c / (-b + np.sqrt(b**2 - 4 * a * c))) ** 4
    return _out(10.0 * p_mpa)


def saturation_temperature(p):
    """Saturation temperature of water (IAPWS-IF97 backward equation), K; p in bar."""
    n = _IF97
    p_arr = np.asarray(p, dtype=float)
    beta = (p_arr / 10.0) ** 0.25
    e = beta**2 + n[2] * beta + n[5]
    f = n[0] * beta**2 + n[3] * beta + n[6]
    g = n[1] * beta**2 + n[4] * beta + n[7]
    d = 2 * g / (-f - np.sqrt(f**2 - 4 * e * g))
    t = (n[9] + d - np.sqrt((n[9] + d) ** 2 - 4 * (n[8] + n[9] * d))) / 2
    return _out(t)


# IAPWS-IF97 region 1 (liquid water), Eq. (7) and Table 2 of the revised release (IAPWS R7-97(2012)):
# γ(π, τ) = Σ n_i (7.1 - π)^I_i (τ - 1.222)^J_i, π = p/16.53 MPa, τ = 1386 K/T, R = 0.461526 kJ/(kg K)
_IF97_R1 = (  # (I_i, J_i, n_i)
    (0, -2, 0.14632971213167), (0, -1, -0.84548187169114), (0, 0, -0.37563603672040e1),
    (0, 1, 0.33855169168385e1), (0, 2, -0.95791963387872), (0, 3, 0.15772038513228),
    (0, 4, -0.16616417199501e-1), (0, 5, 0.81214629983568e-3), (1, -9, 0.28319080123804e-3),
    (1, -7, -0.60706301565874e-3), (1, -1, -0.18990068218419e-1), (1, 0, -0.32529748770505e-1),
    (1, 1, -0.21841717175414e-1), (1, 3, -0.52838357969930e-4), (2, -3, -0.47184321073267e-3),
    (2, 0, -0.30001780793026e-3), (2, 1, 0.47661393906987e-4), (2, 3, -0.44141845330846e-5),
    (2, 17, -0.72694996297594e-15), (3, -4, -0.31679644845054e-4), (3, 0, -0.28270797985312e-5),
    (3, 6, -0.85205128120103e-9), (4, -5, -0.22425281908000e-5), (4, -2, -0.65171222895601e-6),
    (4, 10, -0.14341729937924e-12), (5, -8, -0.40516996860117e-6), (8, -11, -0.12734301741641e-8),
    (8, -6, -0.17424871230634e-9), (21, -29, -0.68762131295531e-18), (23, -31, 0.14478307828521e-19),
    (29, -38, 0.26335781662795e-22), (30, -39, -0.11947622640071e-22), (31, -40, 0.18228094581404e-23),
    (32, -41, -0.93537087292458e-25),
)
_IF97_R_KJ = 0.461526  # kJ/(kg K), specific gas constant of IAPWS-IF97, Eq. (1)


def _if97_region1(T, p_bar):
    """Derivatives γ_π, γ_τ and γ_ττ of the region-1 Gibbs function, and π, τ."""
    T_arr, p_arr = np.asarray(T, dtype=float), np.asarray(p_bar, dtype=float)
    if np.any((T_arr < 273.15) | (T_arr > 623.15)):
        raise ValueError("IAPWS-IF97 region 1 covers 273.15-623.15 K")
    if np.any(p_arr < saturation_pressure(T_arr) - 1e-9) or np.any(p_arr > 1000.0):
        raise ValueError("IAPWS-IF97 region 1 needs a pressure between p_sat(T) and 100 MPa")
    pi, tau = p_arr / 165.3, 1386.0 / T_arr
    g_p = g_t = g_tt = 0.0
    for I, J, n in _IF97_R1:
        a, b = (7.1 - pi), (tau - 1.222)
        g_p = g_p - n * I * a ** (I - 1) * b**J
        g_t = g_t + n * a**I * J * b ** (J - 1)
        g_tt = g_tt + n * a**I * J * (J - 1) * b ** (J - 2)
    return T_arr, pi, tau, g_p, g_t, g_tt


def water_specific_volume(T, p_bar):
    """Specific volume of liquid water (IAPWS-IF97 region 1), m³/kg; T in K, p in bar."""
    T_arr, pi, _, g_p, _, _ = _if97_region1(T, p_bar)
    return _out(_IF97_R_KJ * 1e3 * T_arr * pi * g_p / (np.asarray(p_bar, dtype=float) * 1e5))


def water_density(T, p_bar):
    """Density of liquid water (IAPWS-IF97 region 1), kg/m³."""
    return _out(1.0 / np.asarray(water_specific_volume(T, p_bar)))


def water_enthalpy(T, p_bar):
    """Specific enthalpy of liquid water (IAPWS-IF97 region 1), J/kg (zero internal energy and entropy of the
    saturated liquid at the triple point)."""
    T_arr, _, tau, _, g_t, _ = _if97_region1(T, p_bar)
    return _out(_IF97_R_KJ * 1e3 * T_arr * tau * g_t)


def water_heat_capacity_if97(T, p_bar):
    """Isobaric specific heat capacity of liquid water (IAPWS-IF97 region 1), J/(kg K)."""
    _, _, tau, _, _, g_tt = _if97_region1(T, p_bar)
    return _out(-_IF97_R_KJ * 1e3 * tau**2 * g_tt)


def nernst_term(T, p_h2, p_o2, a_h2o=1.0):
    """(RT/nF) ln[(p_H2/p°)(p_O2/p°)^(1/2) / a_H2O], V."""
    T_arr = np.asarray(T, dtype=float)
    q = (np.asarray(p_h2) / P_REF) * np.sqrt(np.asarray(p_o2) / P_REF) / np.asarray(a_h2o)
    return _out(R_GAS * T_arr / NF * np.log(q))


def reversible_voltage(T, p_h2=P_REF, p_o2=P_REF, a_h2o=1.0, water: str = "liquid"):
    """Reversible voltage with partial pressures (bar) and water activity (DR-04), V.

    For ``water='gas'`` pass the steam activity a_H2O = p_H2O/p°.
    """
    return reversible_voltage_standard(T, water) + nernst_term(T, p_h2, p_o2, a_h2o)


def saturated_partial_pressures(T, p_cathode=P_REF, p_anode=P_REF):
    """H2 and O2 partial pressures when each product gas is saturated with water
    vapour (Dalton's law): p_i = p_electrode - p_sat(T). Returns (p_H2, p_O2) in bar."""
    p_sat = saturation_pressure(T)
    p_h2 = np.asarray(p_cathode) - p_sat
    p_o2 = np.asarray(p_anode) - p_sat
    if np.any(p_h2 <= 0) or np.any(p_o2 <= 0):
        raise ValueError("electrode pressure must exceed the water saturation pressure")
    return p_h2, p_o2


def reversible_voltage_cell(T, p_cathode=P_REF, p_anode=P_REF, a_h2o=1.0, saturated=True):
    """Reversible voltage of a liquid-fed cell at the given electrode pressures, V.

    With ``saturated=True`` the product gases are diluted by water vapour, which
    lowers the H2 and O2 partial pressures (the wet-gas correction).
    """
    if saturated:
        p_h2, p_o2 = saturated_partial_pressures(T, p_cathode, p_anode)
    else:
        p_h2, p_o2 = p_cathode, p_anode
    return reversible_voltage(T, p_h2, p_o2, a_h2o, "liquid")


def vapour_carried(T, p_cathode=P_REF, p_anode=P_REF):
    """Moles of water vapour leaving with the saturated product gases per mole of H2:
    n_v = p_sat/(p_c - p_sat) + 1/2 p_sat/(p_a - p_sat)."""
    p_sat = saturation_pressure(T)
    p_h2, p_o2 = saturated_partial_pressures(T, p_cathode, p_anode)
    return p_sat / p_h2 + 0.5 * p_sat / p_o2


def thermoneutral_voltage_saturated(T, p_cathode=P_REF, p_anode=P_REF):
    """Thermoneutral voltage when liquid water enters at T and the product gases
    leave at T saturated with vapour (DR-06): (ΔH_l + n_v ΔH_vap)/(nF), V."""
    return (reaction_enthalpy(T, "liquid")
            + vapour_carried(T, p_cathode, p_anode) * vaporisation_enthalpy(T)) / NF


# --------------------------------------------------------------------------
# Heat balance and operating regimes (DR-02, DR-07)
# --------------------------------------------------------------------------


def heat_flux(V, i, e_tn):
    """Heat released by the cell, q = i (V - E_tn).

    Units follow the inputs: i in A/cm^2 gives W/cm^2. Positive values mean the
    cell rejects heat (exothermic), negative values mean it absorbs heat.
    """
    return np.asarray(i) * (np.asarray(V) - np.asarray(e_tn))


def heat_partition(i, overpotentials, t_ds_nf):
    """Split q into irreversible heat per loss and the reversible heat absorbed (DR-07).

    q = Σ_k η_k i - (TΔS/nF) i.  ``overpotentials`` maps a loss name to η_k (V).
    Returns a dict of heat fluxes (same units as i times V), including
    ``'reversible'`` (negative) and ``'total'``.
    """
    i = np.asarray(i, dtype=float)
    parts = {name: i * np.asarray(eta) for name, eta in overpotentials.items()}
    parts["reversible"] = -i * np.asarray(t_ds_nf)
    parts["total"] = sum(parts.values())
    return parts


def thermoneutral_current_density(i, V, e_tn) -> float:
    """Current density at which a measured polarization curve first rises through
    E_tn, by linear interpolation between the bracketing points (model-free).

    ``e_tn`` may be a scalar or one value per point. Returns NaN when the curve
    does not cross E_tn inside the measured range.
    """
    i = np.asarray(i, dtype=float)
    d = np.asarray(V, dtype=float) - np.broadcast_to(np.asarray(e_tn, dtype=float), i.shape)
    order = np.argsort(i)
    i, d = i[order], d[order]
    up = np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0]
    if up.size == 0:
        return float("nan")
    k = up[0]
    return float(i[k] + (i[k + 1] - i[k]) * (-d[k]) / (d[k + 1] - d[k]))


def regime_summary(pol):
    """Per-condition reference voltages and model-free thermoneutral current densities.

    ``pol`` is a per-cell polarization table with the common columns of
    ``elyzer.datasets`` (temperatures in °C, pressures in bar). The cell temperature
    and pressures are the condition means. Returns a pandas DataFrame.
    """
    import pandas as pd

    rows = []
    for condition, g in pol.groupby("condition", sort=False):
        T = celsius_to_kelvin(g["T_C"].mean())
        p_c, p_a = g["p_cat_bar"].mean(), g["p_an_bar"].mean()
        e_tn = thermoneutral_voltage(T)
        e_tn_sat = thermoneutral_voltage_saturated(T, p_c, p_a)
        rows.append({
            "condition": condition,
            "T_C": g["T_C"].mean(),
            "p_cat_bar": p_c,
            "p_an_bar": p_a,
            "E_rev_V": reversible_voltage_cell(T, p_c, p_a),
            "E_tn_V": e_tn,
            "E_tn_sat_V": e_tn_sat,
            "TdS_nF_V": reversible_heat_voltage(T),
            "i_tn_A_cm2": thermoneutral_current_density(g["i_A_cm2"], g["V_cell_V"], e_tn),
            "i_tn_sat_A_cm2": thermoneutral_current_density(g["i_A_cm2"], g["V_cell_V"], e_tn_sat),
        })
    return pd.DataFrame(rows)


def operating_regime(V, e_rev, e_tn):
    """Classify cell voltages: 'no electrolysis' (V < E_rev), 'endothermic'
    (E_rev <= V < E_tn) or 'exothermic' (V >= E_tn)."""
    V = np.asarray(V, dtype=float)
    regime = np.where(V < e_rev, "no electrolysis",
                      np.where(V < e_tn, "endothermic", "exothermic"))
    return str(regime) if regime.ndim == 0 else regime


# --------------------------------------------------------------------------
# Common shortcut formulas, kept for comparison (WE-02)
# --------------------------------------------------------------------------


def reversible_voltage_linear(T, slope=None):
    """First-order shortcut E ≈ E°(298.15 K) - s (T - 298.15 K).

    ``slope`` defaults to ΔS°(298.15 K)/(nF), the Gibbs–Helmholtz first-order term;
    0.9e-3 V/K is another value found in the literature.
    """
    s = -reversible_voltage_slope(T_REF) if slope is None else slope
    return reversible_voltage_standard(T_REF) - s * (np.asarray(T) - T_REF)


def reversible_voltage_leroy(T):
    """Empirical E_rev(T) at 1 atm attributed to LeRoy et al. (1980), as used by
    Ulleberg (2003): 1.5184 - 1.5421e-3 T + 9.523e-5 T ln T + 9.84e-8 T^2 (T in K)."""
    T = np.asarray(T, dtype=float)
    return 1.5184 - 1.5421e-3 * T + 9.523e-5 * T * np.log(T) + 9.84e-8 * T**2
