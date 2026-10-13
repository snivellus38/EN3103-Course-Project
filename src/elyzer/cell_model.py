"""Integrated per-cell voltage model (Module E; derivations DR-17, DR-18).

    V = E_rev(T, p) + η_kin(i, T) + i R_Ω(T) + η_mt(i)              (report eq. main-model)

A model is a sum of terms, each with its own parameters, so that the fitting protocols of
Module E differ only in the terms they combine (report §3.5):

* ``Tafel``      one combined Tafel term b log10(i/i0), the kinetic form that a full-cell curve
                 can identify (ID-1); per curve, or across temperatures with an Arrhenius law for
                 i0 and a constant Tafel slope or a constant transfer coefficient (DR-11).
* ``Ohmic``      i R_Ω with R_Ω free per curve, fixed at the measured HFR, or following the
                 membrane law of WE-10, R_m,303 f(T) + R_x.
* ``Transport``  a shape class of DR-14 (linear or saturating logarithm), shared or per curve.
* ``Cathode``    the hydrogen evolution overpotential in asinh form (α_a = α_c, DR-09) with an
                 Arrhenius exchange current density, fixed (e.g. at the D9 values) or fitted: the
                 second electrode of the two-electrode model that the in-silico study (ID-2) and
                 the model-form alternatives (ID-4) use.

Fit data are a DataFrame with the columns ``curve`` (e.g. the nominal temperature), ``i_A_cm2``,
``V_cell_V``, ``E_rev_V`` (per point), ``T_K`` (cell temperature per point) and, for an ohmic
term fixed at the measured HFR, ``HFR_ohm_cm2``. Units as in the rest of the package: A/cm², V,
Ω cm², K; activation energies in kJ/mol. Terms read their columns with ``np.asarray``, so they
also accept the dictionary of arrays that ``columns`` makes once per fit (much faster inside the
least-squares loop than DataFrame access).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from . import thermo
from .constants import FARADAY, R_GAS, celsius_to_kelvin
from .kinetics import LN10, d1_kinetic_overpotential, fit_arrhenius, overpotential_asinh
from .mass_transport import d9_overpotentials, form_value
from .ohmic import SPRINGER_EA_R, membrane_temperature_factor

T_REF_GLOBAL = 323.15  # K, reference temperature of the Arrhenius law (middle of 40-60 °C)


@dataclass(frozen=True)
class Parameter:
    """A model parameter with its start value, bounds and unit; ``per_curve`` parameters get one
    value per curve of a multi-curve fit."""

    name: str
    start: float
    lower: float
    upper: float
    unit: str
    per_curve: bool = False


# --------------------------------------------------------------------------
# Terms
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Tafel:
    """Combined Tafel term b (log10 i - log10 i0).

    ``i0_law``: "per_curve" (one log10 i0 per curve) or "arrhenius",
    log10 i0 = log10 i0,ref - E_a/(R ln 10) (1/T - 1/T_ref).
    ``slope_law``: "per_curve" (one b per curve), "constant_b" (one b for all curves) or
    "constant_alpha", b = ln(10) RT/(αF) with one α for all curves.
    """

    i0_law: str = "per_curve"
    slope_law: str = "per_curve"
    T_ref: float = T_REF_GLOBAL
    label: str = "kinetic"

    def parameters(self) -> list[Parameter]:
        if self.slope_law == "constant_alpha":
            ps = [Parameter("alpha", 1.2, 0.2, 4.0, "-")]
        else:
            ps = [Parameter("b", 0.055, 0.01, 0.30, "V/dec", per_curve=self.slope_law == "per_curve")]
        if self.i0_law == "arrhenius":
            ps += [Parameter("log10_i0_ref", -6.0, -14.0, -1.0, "log10(A/cm2)"),
                   Parameter("Ea_kJ", 30.0, 0.0, 200.0, "kJ/mol")]
        else:
            ps.append(Parameter("log10_i0", -6.0, -14.0, -1.0, "log10(A/cm2)", per_curve=True))
        return ps

    def evaluate(self, v: dict, data) -> np.ndarray:
        T = np.asarray(data["T_K"])
        b = LN10 * R_GAS * T / (FARADAY * v["alpha"]) if self.slope_law == "constant_alpha" else v["b"]
        if self.i0_law == "arrhenius":
            log10_i0 = v["log10_i0_ref"] - 1e3 * v["Ea_kJ"] / (R_GAS * LN10) * (1.0 / T - 1.0 / self.T_ref)
        else:
            log10_i0 = v["log10_i0"]
        return b * (np.log10(np.asarray(data["i_A_cm2"])) - log10_i0)


@dataclass(frozen=True)
class Ohmic:
    """Ohmic term i R_Ω. ``mode``: "free" (one R_Ω per curve), "hfr" (the measured HFR of each
    point, no parameter) or "membrane" (R_m,303 f(T; E_a,σ) + R_x, WE-10, with E_a,σ fixed)."""

    mode: str = "free"
    ea_r: float = SPRINGER_EA_R
    label: str = "ohmic"

    def parameters(self) -> list[Parameter]:
        if self.mode == "free":
            return [Parameter("R_ohm", 0.2, 0.0, 1.0, "ohm cm2", per_curve=True)]
        if self.mode == "membrane":
            return [Parameter("R_m303", 0.2, 0.0, 1.0, "ohm cm2"), Parameter("R_x", 0.04, -0.5, 0.5, "ohm cm2")]
        return []

    def evaluate(self, v: dict, data) -> np.ndarray:
        i = np.asarray(data["i_A_cm2"])
        if self.mode == "free":
            return i * v["R_ohm"]
        if self.mode == "hfr":
            return i * np.asarray(data["HFR_ohm_cm2"])
        return i * (v["R_m303"] * membrane_temperature_factor(np.asarray(data["T_K"]), self.ea_r) + v["R_x"])


@dataclass(frozen=True)
class Transport:
    """Mass-transport (and unassigned) term, a shape class of DR-14 with initial slope R_mt and,
    for the saturating logarithm, curvature q_mt = 1/i_c."""

    form: str = "linear"
    per_curve: bool = False
    label: str = "transport"

    def __post_init__(self):
        if self.form not in ("linear", "saturating"):
            raise ValueError("the cell model uses the linear or the saturating form")

    def parameters(self) -> list[Parameter]:
        if self.form == "linear":
            return [Parameter("R_mt", 0.03, -0.5, 0.5, "ohm cm2", self.per_curve)]
        return [Parameter("R_mt", 0.03, 0.0, 2.0, "ohm cm2", self.per_curve),
                Parameter("q_mt", 0.5, 0.0, 50.0, "cm2/A", self.per_curve)]

    def evaluate(self, v: dict, data) -> np.ndarray:
        return form_value(self.form, np.asarray(data["i_A_cm2"]), v["R_mt"], v.get("q_mt", 0.0))


@dataclass(frozen=True)
class Cathode:
    """Hydrogen evolution overpotential (RT/αF) asinh(i/2i0,c), the Butler-Volmer equation with
    α_a = α_c = α (DR-09). ``mode``: "fixed" (no parameter; log10 i0,c = log10_i0_ref -
    E_a,c/(R ln 10) (1/T - 1/T_ref), DR-11) or "free" (one log10 i0,c per curve)."""

    log10_i0_ref: float = 0.0  # log10(A/cm²) at T_ref, mode "fixed"
    ea_kj: float = 0.0  # kJ/mol, mode "fixed"
    alpha: float = 0.5
    mode: str = "fixed"
    T_ref: float = T_REF_GLOBAL
    label: str = "cathode"

    def parameters(self) -> list[Parameter]:
        if self.mode == "free":
            return [Parameter("log10_i0_c", -0.5, -4.0, 1.0, "log10(A/cm2)", per_curve=True)]
        return []

    def log10_i0(self, T):
        """log10 i0,c of the fixed mode at the temperature T (K)."""
        return self.log10_i0_ref - 1e3 * self.ea_kj / (R_GAS * LN10) * (1.0 / np.asarray(T, dtype=float) - 1.0 / self.T_ref)

    def evaluate(self, v: dict, data) -> np.ndarray:
        T = np.asarray(data["T_K"])
        log10_i0 = v["log10_i0_c"] if self.mode == "free" else self.log10_i0(T)
        return overpotential_asinh(np.asarray(data["i_A_cm2"]), 10.0**log10_i0, self.alpha, T)


def d9_cathode(exchange: pd.DataFrame) -> Cathode:
    """Cathode term with the hydrogen evolution kinetics of D9: the Arrhenius fit (unweighted, as in
    WE-06) of the published exchange current densities (``datasets.load_d9_exchange_current``) and
    the authors' α_a = α_c = 0.5."""
    her = exchange[exchange["electrode"] == "cathode"]
    fit = fit_arrhenius(her["T_K"], her["i0_A_cm2"], T_ref=T_REF_GLOBAL)
    return Cathode(float(np.log10(fit.i0(T_REF_GLOBAL))), fit.ea / 1e3, 0.5, "fixed")


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


def columns(data) -> dict:
    """The columns of fit data as a dictionary of numpy arrays (a dictionary is returned as is)."""
    if isinstance(data, dict):
        return data
    return {c: data[c].to_numpy() for c in data.columns}


@lru_cache(maxsize=512)
def _layout(model, curves: tuple) -> tuple:
    out = []
    for term in model.terms:
        for p in term.parameters():
            if p.per_curve and len(curves) > 1:
                out += [(f"{p.name}[{c}]", p, c) for c in curves]
            else:
                out.append((p.name, p, None))
    return tuple(out)


@dataclass(frozen=True)
class CellModel:
    """Sum of the reversible voltage of each point and the given terms."""

    terms: tuple
    name: str = ""

    def parameters(self, curves) -> list[tuple[str, Parameter, object]]:
        """(name, parameter, curve) for every fitted value; per-curve parameters of a fit with
        several curves are named ``name[curve]``."""
        return list(_layout(self, tuple(curves)))

    def _values(self, theta, data, curves) -> dict:
        values, curve = {}, np.asarray(data["curve"])
        for (_, p, c), x in zip(_layout(self, tuple(curves)), theta):
            if c is None:
                values[p.name] = x
            else:
                values.setdefault(p.name, np.full(curve.size, np.nan))[curve == c] = x
        return values

    def contributions(self, theta, data, curves) -> pd.DataFrame:
        """Reversible voltage and the contribution of each term at every point, V."""
        data = columns(data)
        values = self._values(theta, data, curves)
        out = pd.DataFrame({"curve": data["curve"], "i_A_cm2": data["i_A_cm2"], "E_rev_V": data["E_rev_V"]})
        for term in self.terms:
            out[f"{term.label}_V"] = term.evaluate(values, data)
        return out

    def predict(self, theta, data, curves) -> np.ndarray:
        data = columns(data)
        values = self._values(theta, data, curves)
        return data["E_rev_V"] + sum(term.evaluate(values, data) for term in self.terms)

    def term(self, theta, data, curves, label: str) -> np.ndarray:
        """Contribution of the term with the given label at every point, V (zero if the model has
        no such term)."""
        data = columns(data)
        values = self._values(theta, data, curves)
        out = np.zeros(np.asarray(data["i_A_cm2"]).size)
        for t in self.terms:
            if t.label == label:
                out = out + t.evaluate(values, data)
        return out


def point(curve, i, T_K, E_rev, hfr=np.nan) -> dict:
    """Evaluation points of one curve in the fit format (a dictionary of arrays): current densities
    ``i`` at the cell temperature ``T_K`` with the reversible voltage ``E_rev`` and the HFR ``hfr``."""
    i = np.atleast_1d(np.asarray(i, dtype=float))

    def full(x):
        return np.broadcast_to(np.asarray(x, dtype=float), i.shape).copy()

    return {"curve": np.full(i.size, curve), "i_A_cm2": i, "T_K": full(T_K), "E_rev_V": full(E_rev),
            "HFR_ohm_cm2": full(hfr)}


# --------------------------------------------------------------------------
# D1 data and the protocols of Module E
# --------------------------------------------------------------------------


def d1_fit_data(pol: pd.DataFrame, eis: pd.DataFrame, hfr: str = "mean") -> pd.DataFrame:
    """D1 points in the fit format: curve = nominal temperature (°C), the reversible voltage for
    water-saturated gases and the HFR of each temperature (mean, or interpolated in current)."""
    pts = d1_kinetic_overpotential(pol, eis, hfr)
    out = pd.DataFrame({"curve": pts["T_set_C"].astype(int).to_numpy(), "i_A_cm2": pts["i_A_cm2"].to_numpy(),
                        "V_cell_V": pts["V_cell_V"].to_numpy(), "E_rev_V": pts["E_rev_V"].to_numpy(),
                        "T_K": celsius_to_kelvin(pts["T_C"].to_numpy()), "HFR_ohm_cm2": pts["HFR_ohm_cm2"].to_numpy()})
    return out.sort_values(["curve", "i_A_cm2"]).reset_index(drop=True)


def d9_fit_data(pol: pd.DataFrame, hfr: pd.DataFrame) -> pd.DataFrame:
    """D9 cell points in the fit format: curve = cell inlet temperature (°C), with the reversible
    voltage and the cell HFR (the sum of the half-cell resistances interpolated in current) of
    ``mass_transport.d9_overpotentials``."""
    over = d9_overpotentials(pol, hfr)
    r = (over["R_anode_ohm_cm2"] + over["R_cathode_ohm_cm2"]).to_numpy()
    i = over["i_A_cm2"].to_numpy()
    out = pd.DataFrame({"curve": over["T_C"].round().astype(int).to_numpy(), "i_A_cm2": i,
                        "V_cell_V": over["eta_cell_V"].to_numpy() + over["E_rev_V"].to_numpy() + i * r,
                        "E_rev_V": over["E_rev_V"].to_numpy(), "T_K": celsius_to_kelvin(over["T_C"].to_numpy()),
                        "HFR_ohm_cm2": r})
    return out.sort_values(["curve", "i_A_cm2"]).reset_index(drop=True)


D2_T_ASSUMED = 333.15  # K, only for the reversible voltage of D2, whose temperature is not given


def d2_fit_data(sweeps: pd.DataFrame, cycle: str = "Initial") -> pd.DataFrame:
    """D2 sweeps of one characterisation cycle in the fit format, curve = cell.

    The deposit gives neither the cell area nor the temperature: the column ``i_A_cm2`` holds the
    current in A, so that resistances come out in Ω and exchange currents in A, and E_rev is that
    of water-saturated gases at D2_T_ASSUMED and 1 bar. A constant reversible voltage only shifts
    log10 i0; the Tafel slope, the resistance and the transport term do not depend on it.
    """
    g = sweeps[sweeps["cycle"] == cycle]
    out = pd.DataFrame({"curve": g["cell"].to_numpy(), "i_A_cm2": g["I_A"].to_numpy(), "V_cell_V": g["V_cell_V"].to_numpy(),
                        "E_rev_V": float(thermo.reversible_voltage_cell(D2_T_ASSUMED)), "T_K": D2_T_ASSUMED,
                        "HFR_ohm_cm2": np.nan})
    return out.sort_values(["curve", "i_A_cm2"]).reset_index(drop=True)


# Protocols of Module E (report §3.5, table T-05): 1 polarization curve only, 2 HFR-constrained,
# 3 global over temperature. Protocols 1 and 2 are fitted to each curve, protocol 3 to all at once.
PER_CURVE_PROTOCOLS = {
    "1a": CellModel((Tafel(), Ohmic("free")), "polarization only: Tafel + R_Ω"),
    "1b": CellModel((Tafel(), Ohmic("free"), Transport("saturating")), "polarization only, saturating transport"),
    "2a": CellModel((Tafel(), Ohmic("hfr"), Transport("linear")), "HFR-constrained, linear transport"),
    "2b": CellModel((Tafel(), Ohmic("hfr"), Transport("saturating")), "HFR-constrained, saturating transport"),
}
GLOBAL_PROTOCOLS = {
    "3a": CellModel((Tafel("arrhenius", "constant_b"), Ohmic("hfr"), Transport("linear")),
                    "global, HFR-constrained, linear transport, constant Tafel slope"),
    "3b": CellModel((Tafel("arrhenius", "constant_alpha"), Ohmic("hfr"), Transport("linear")),
                    "global, HFR-constrained, linear transport, constant transfer coefficient"),
    "3c": CellModel((Tafel("arrhenius", "constant_b"), Ohmic("hfr"), Transport("saturating")),
                    "global, HFR-constrained, saturating transport"),
    "3d": CellModel((Tafel("arrhenius", "constant_b"), Ohmic("free")), "global, polarization only: Tafel + R_Ω"),
    "3e": CellModel((Tafel("arrhenius", "constant_b"), Ohmic("free"), Transport("saturating")),
                    "global, polarization only, saturating transport"),
}
