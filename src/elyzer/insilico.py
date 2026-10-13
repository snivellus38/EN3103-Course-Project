"""In-silico identifiability study (ID-2, plan.md section 4; report §3.4 and §4.7).

Polarization data are simulated from known parameters, refitted with the protocols of Module E
(``cell_model``, ``fitting``), and the estimates are compared with the truth: the recovery error
(bias and root-mean-square error) and the coverage of the nominal 95 % intervals, the fraction of
replicates whose interval contains the true value.

* Part A, calibration: data simulated from each protocol's own fit to D1, at the D1 current
  densities and temperatures, with random voltage noise only. The model is then correctly
  specified, and the coverage tests the intervals of DR-18 themselves.
* Part B, what each measurement buys: data simulated from a two-electrode cell assembled from
  measured components (``two_electrode_truth``), with the errors of a test bench (``Noise``), and
  fitted by protocols that use the polarization curve alone (1a, 1b), the HFR (2a, 2b), three
  temperatures (3a, 3c) or the half-cell curves (H), over several current ranges and point
  densities (``DESIGNS``); two designs are repeated with voltage noise alone (``CASES_B``), which
  isolates the effect of the calibration errors that a residual-based covariance cannot see.

Every fit is ``fitting.fit``, the estimator used for the measured data, started from the
"pseudo-true" parameters (the fit of the same model to noise-free simulated data) and from two
points drawn around them. Replicates draw their random numbers from seeds that depend only on the
part, design and replicate number, so that the results do not depend on how the replicates are
distributed over worker processes. Units as in the rest of the package.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from . import thermo
from .cell_model import (GLOBAL_PROTOCOLS, PER_CURVE_PROTOCOLS, T_REF_GLOBAL, Cathode, CellModel, Ohmic, Tafel,
                         Transport, d9_cathode, point)
from .constants import celsius_to_kelvin
from .fitting import FitResult, fit, term_value
from .identifiability import expanded_uncertainty
from .kinetics import d9_half_cell_kinetics, fit_arrhenius
from .mass_transport import d1_remainders, fit_form

LEVEL = 0.95
I_TARGET = 1.0  # A/cm², current density of the contributions that are compared with the truth
CURVE = 60  # nominal temperature (°C) at which per-curve protocols are evaluated
SEED = 20261013
FIT_STARTS = 3
FIT_TOL = 1e-10


@dataclass(frozen=True)
class Noise:
    """Measurement errors (standard deviations): random voltage noise of every point and, per
    curve, a relative error of the current scale, an offset of the measured temperature and a
    relative error of the measured HFR (calibration errors, common to all points of a curve)."""

    sigma_V: float = 1e-3  # V
    current_rel: float = 0.005
    T_K: float = 0.5
    hfr_rel: float = 0.005


BENCH = Noise()
VOLTAGE_ONLY = Noise(1e-3, 0.0, 0.0, 0.0)
NOISES = {"bench": BENCH, "voltage": VOLTAGE_ONLY}
# Part B cases: every design with the errors of a test bench, and the reference and widest
# designs with voltage noise alone, which separates the effect of the calibration errors
CASES_B = tuple((d, "bench") for d in ("i1", "i2", "i4", "n10", "n38")) + (("i2", "voltage"), ("i4", "voltage"))


def design_currents(i_max: float = 2.0, n_low: int = 8, n_high: int = 11, i_min: float = 0.026,
                    i_knee: float = 0.285) -> np.ndarray:
    """D1-like sampling: ``n_low`` current densities spaced logarithmically from ``i_min`` to
    ``i_knee`` (the Tafel region) and ``n_high`` spaced linearly above it up to ``i_max``."""
    return np.concatenate([np.geomspace(i_min, i_knee, n_low), np.linspace(i_knee, i_max, n_high + 1)[1:]])


# Part B designs: the current range at 19 points, and the point density at 2 A/cm²
DESIGNS = {
    "i1": design_currents(1.0),
    "i2": design_currents(2.0),
    "i4": design_currents(4.0),
    "n10": design_currents(2.0, 4, 6),
    "n38": design_currents(2.0, 16, 22),
}


# --------------------------------------------------------------------------
# Part B truth: a two-electrode cell assembled from measured components
# --------------------------------------------------------------------------

ANODE_MODEL = CellModel((Tafel("arrhenius", "constant_b"), Ohmic("hfr"), Transport("saturating")), "anode")


@dataclass(frozen=True)
class Truth:
    """Two-electrode cell: anode U_A = E_rev + b log10(i/i0,a) + i R_A + η_mt and cathode
    -U_C = η_HER + i R_C, so that V = U_A - U_C; the oxygen-side transport term η_mt is the
    saturating form with initial slope ``s_mt`` and curvature ``q_mt``."""

    b_a: float  # V/dec
    log10_i0_a_ref: float  # at T_REF_GLOBAL
    ea_a_kj: float
    cathode: Cathode
    s_mt: float  # Ω cm²
    q_mt: float  # cm²/A
    r_anode: float  # Ω cm², ohmic resistance between the anode and the reference electrode
    r_ohm: tuple  # ((T_set_C, R_Ω), ...)
    T_C: tuple  # ((T_set_C, cell temperature in °C), ...)

    def resistance(self, curve) -> float:
        return dict(self.r_ohm)[curve]

    def temperature(self, curve) -> float:
        return celsius_to_kelvin(dict(self.T_C)[curve])

    @property
    def anode_theta(self) -> np.ndarray:
        return np.array([self.b_a, self.log10_i0_a_ref, self.ea_a_kj, self.s_mt, self.q_mt])

    def terms(self, curve, i) -> dict[str, np.ndarray]:
        """Overpotentials and ohmic drops of the truth at the current densities ``i``, V (arrays)."""
        i = np.atleast_1d(np.asarray(i, dtype=float))
        at = point(curve, i, self.temperature(curve), 0.0, self.r_anode)
        return {"anode": ANODE_MODEL.term(self.anode_theta, at, (curve,), "kinetic"),
                "transport": ANODE_MODEL.term(self.anode_theta, at, (curve,), "transport"),
                "cathode": self.cathode.evaluate({}, at),
                "ohmic_anode": self.r_anode * i, "ohmic_cathode": (self.resistance(curve) - self.r_anode) * i}


def two_electrode_truth(d9_kin: pd.DataFrame, d9_exchange: pd.DataFrame, d9_hfr: pd.DataFrame,
                        d1_pol: pd.DataFrame, d1_eis: pd.DataFrame) -> Truth:
    """The Part B truth, every component taken from a measurement of this study: the anode of D9
    (WE-06: the mean Tafel slope and the Arrhenius law of the refitted exchange current densities),
    the hydrogen evolution kinetics of D9 (``cell_model.d9_cathode``), the mean D1 HFR and cell
    temperature at each nominal temperature, the mean anode-side resistance of D9, and the
    saturating form fitted to the D1 remainder at 60 °C (WE-11) as the transport term."""
    k = d9_half_cell_kinetics(d9_kin)
    arr = fit_arrhenius(k["T_K"], k["i0_oer_A_cm2"], T_ref=T_REF_GLOBAL)
    sat = fit_form("saturating", d1_remainders(d1_pol, d1_eis)[CURVE])
    hfr = d1_eis.groupby("T_set_C")["HFR_ohm_cm2"].mean()
    T_C = d1_pol.groupby("T_set_C")["T_C"].mean()
    return Truth(float(k["b_oer_V_dec"].mean()), float(np.log10(arr.i0(T_REF_GLOBAL))), arr.ea / 1e3,
                 d9_cathode(d9_exchange), sat.s, sat.q, float(d9_hfr["HFR_anode_ohm_cm2"].mean()),
                 tuple((int(t), float(r)) for t, r in hfr.items()), tuple((int(t), float(c)) for t, c in T_C.items()))


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------


def _frame(curve, i, V, E_rev, T_K, hfr) -> pd.DataFrame:
    n = np.size(i)
    return pd.DataFrame({"curve": np.full(n, curve), "i_A_cm2": i, "V_cell_V": V, "E_rev_V": np.full(n, E_rev),
                         "T_K": np.full(n, T_K), "HFR_ohm_cm2": np.full(n, hfr)})


def simulate(truth: Truth, currents, noise: Noise, rng=None, curves=(40, 50, 60)) -> dict[str, pd.DataFrame]:
    """Measured data of one replicate in the fit format: the cell, the anode half-cell
    (U_A against the reference electrode, which holds E_rev) and the cathode half-cell (-U_C, with
    E_rev = 0). ``rng=None`` returns noise-free data. The analyst computes E_rev from the measured
    temperature and uses the measured current and HFR."""
    def draw(scale, size=None):
        if rng is None or scale == 0:
            return 0.0 if size is None else np.zeros(size)
        return scale * rng.standard_normal(size)

    i_true = np.asarray(currents, dtype=float)
    out: dict[str, list] = {"cell": [], "anode": [], "cathode": []}
    for c in curves:
        T, R = truth.temperature(c), truth.resistance(c)
        t = truth.terms(c, i_true)
        e_rev = float(thermo.reversible_voltage_cell(T))
        U_A = e_rev + t["anode"] + t["transport"] + t["ohmic_anode"]
        minus_U_C = t["cathode"] + t["ohmic_cathode"]
        i_meas = i_true * (1.0 + draw(noise.current_rel))
        T_meas = T + draw(noise.T_K)
        e_meas = float(thermo.reversible_voltage_cell(T_meas))
        n = i_true.size
        out["cell"].append(_frame(c, i_meas, U_A + minus_U_C + draw(noise.sigma_V, n), e_meas, T_meas,
                                  R * (1.0 + draw(noise.hfr_rel))))
        out["anode"].append(_frame(c, i_meas, U_A + draw(noise.sigma_V, n), e_meas, T_meas,
                                   truth.r_anode * (1.0 + draw(noise.hfr_rel))))
        out["cathode"].append(_frame(c, i_meas, minus_U_C + draw(noise.sigma_V, n), 0.0, T_meas,
                                     (R - truth.r_anode) * (1.0 + draw(noise.hfr_rel))))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


# --------------------------------------------------------------------------
# Estimates and their intervals
# --------------------------------------------------------------------------

CATHODE_FREE = CellModel((Cathode(mode="free"), Ohmic("hfr")), "cathode half-cell")
ROWS_B = ("1a", "1b", "2a", "2b", "3a", "3c", "H")
QUANTITIES_B = ("R_ohm", "eta_anode", "eta_act", "eta_mt")


def _rows_b() -> dict[str, CellModel]:
    models = {k: PER_CURVE_PROTOCOLS[k] for k in ("1a", "1b", "2a", "2b")}
    models.update({k: GLOBAL_PROTOCOLS[k] for k in ("3a", "3c")})
    return models


def _t(dof) -> float:
    return float(student_t.ppf(0.5 + LEVEL / 2, dof))


def _target_point(data: pd.DataFrame, curve=CURVE) -> dict:
    g = data[data["curve"] == curve]
    return point(curve, I_TARGET, g["T_K"].iloc[0], g["E_rev_V"].iloc[0], g["HFR_ohm_cm2"].iloc[0])


def estimates_b(fits: dict[str, FitResult], data: dict[str, pd.DataFrame]) -> list[dict]:
    """Estimates and 95 % half-widths of the Part B quantities at I_TARGET and 60 °C for every row.
    Full-cell protocols attribute their whole kinetic term to the anode, as an analysis without
    half-cell data does; the HFR rows take R_Ω from the measurement (no interval)."""
    out = []
    at = _target_point(data["cell"])
    for row, r in fits.items():
        if row in ("H_anode", "H_cathode"):
            continue
        kin, u_kin, dof = term_value(r, "kinetic", at)
        mt, u_mt, _ = term_value(r, "transport", at)
        t = _t(dof)
        if "R_ohm" in r.names:
            r_ohm, hw_r = r.value("R_ohm"), (np.nan if r.at_bound[r.names.index("R_ohm")] else r.half_width("R_ohm"))
        elif "R_ohm[60]" in r.names:
            r_ohm, hw_r = r.value("R_ohm[60]"), r.half_width("R_ohm[60]")
        else:
            r_ohm, hw_r = float(at["HFR_ohm_cm2"][0]), np.nan
        out += [{"row": row, "quantity": "R_ohm", "estimate": r_ohm, "half_width": hw_r},
                {"row": row, "quantity": "eta_anode", "estimate": kin, "half_width": t * u_kin},
                {"row": row, "quantity": "eta_act", "estimate": kin, "half_width": t * u_kin},
                {"row": row, "quantity": "eta_mt", "estimate": mt, "half_width": t * u_mt}]
    an, ca = fits["H_anode"], fits["H_cathode"]
    at_a, at_c = _target_point(data["anode"]), _target_point(data["cathode"])
    kin, u_kin, dof_a = term_value(an, "kinetic", at_a)
    mt, u_mt, _ = term_value(an, "transport", at_a)
    cat, u_cat, dof_c = term_value(ca, "cathode", at_c)
    U_act = expanded_uncertainty([u_kin, u_cat], [dof_a, dof_c], LEVEL)[0]
    out += [{"row": "H", "quantity": "R_ohm", "estimate": float(at_a["HFR_ohm_cm2"][0] + at_c["HFR_ohm_cm2"][0]),
             "half_width": np.nan},
            {"row": "H", "quantity": "eta_anode", "estimate": kin, "half_width": _t(dof_a) * u_kin},
            {"row": "H", "quantity": "eta_act", "estimate": kin + cat, "half_width": U_act},
            {"row": "H", "quantity": "eta_mt", "estimate": mt, "half_width": _t(dof_a) * u_mt}]
    return out


def truth_values_b(truth: Truth) -> dict[str, float]:
    t = truth.terms(CURVE, I_TARGET)
    return {"R_ohm": truth.resistance(CURVE), "eta_anode": float(t["anode"][0]),
            "eta_act": float(t["anode"][0] + t["cathode"][0]), "eta_mt": float(t["transport"][0])}


def _fit_all_b(data: dict[str, pd.DataFrame], starts: dict | None) -> dict[str, FitResult]:
    """Fits of every Part B row; ``starts=None`` fits from the default start values with 12
    starts (the pseudo-true parameters)."""
    def one(key, model, d):
        if starts is None:
            return fit(model, d)
        return fit(model, d, x0=starts[key], n_starts=FIT_STARTS, tol=FIT_TOL)

    cell60 = data["cell"][data["cell"]["curve"] == CURVE].reset_index(drop=True)
    fits = {}
    for key, model in _rows_b().items():
        fits[key] = one(key, model, data["cell"] if key.startswith("3") else cell60)
    for key, model, part in (("H_anode", PER_CURVE_PROTOCOLS["2b"], "anode"), ("H_cathode", CATHODE_FREE, "cathode")):
        d = data[part]
        fits[key] = one(key, model, d[d["curve"] == CURVE].reset_index(drop=True))
    return fits


def pseudo_true_b(truth: Truth, currents) -> dict[str, np.ndarray]:
    """Parameters of every Part B row fitted to noise-free data: the start values of the
    replicates; their difference from the truth is the bias that remains without noise."""
    return {k: r.values for k, r in _fit_all_b(simulate(truth, currents, BENCH, None), None).items()}


def replicate_b(truth: Truth, design: str, rep: int, starts: dict, noise: str = "bench") -> list[dict]:
    rng = np.random.default_rng([SEED, 2, list(DESIGNS).index(design), list(NOISES).index(noise), rep])
    data = simulate(truth, DESIGNS[design], NOISES[noise], rng)
    true = truth_values_b(truth)
    rows = estimates_b(_fit_all_b(data, starts), data)
    return [{"part": "B", "design": design, "noise": noise, "rep": rep, **r, "truth": true[r["quantity"]]}
            for r in rows]


# --------------------------------------------------------------------------
# Part A: calibration with correctly specified models
# --------------------------------------------------------------------------

ROWS_A = ("1a", "1b", "2a", "2b", "3a", "3c")


def _model_a(row: str) -> CellModel:
    return PER_CURVE_PROTOCOLS.get(row) or GLOBAL_PROTOCOLS[row]


def calibration_truth(d1: pd.DataFrame) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    """For every Part A row, the protocol's fit to D1 (the truth) and the D1 points it is fitted
    to (60 °C for the per-curve protocols, all temperatures for the global ones)."""
    out = {}
    for row in ROWS_A:
        d = d1 if row.startswith("3") else d1[d1["curve"] == CURVE].reset_index(drop=True)
        out[row] = (fit(_model_a(row), d).values, d)
    return out


def replicate_a(row: str, theta: np.ndarray, base: pd.DataFrame, rep: int, sigma_V: float = 1e-3) -> list[dict]:
    model = _model_a(row)
    curves = tuple(sorted(base["curve"].unique()))
    rng = np.random.default_rng([SEED, 1, ROWS_A.index(row), rep])
    d = base.copy()
    d["V_cell_V"] = model.predict(theta, d, curves) + sigma_V * rng.standard_normal(len(d))
    r = fit(model, d, x0=theta, n_starts=FIT_STARTS, tol=FIT_TOL)
    out = []
    for k, name in enumerate(r.names):
        hw = np.nan if r.at_bound[k] else r.half_width(name)
        out.append({"quantity": name, "truth": theta[k], "estimate": r.values[k], "half_width": hw})
    at = _target_point(d)
    for label in ("kinetic", "transport"):
        if any(t.label == label for t in model.terms):
            value, u, dof = term_value(r, label, at)
            true = float(model.term(theta, at, curves, label)[0])
            out.append({"quantity": f"eta_{label}", "truth": true, "estimate": value, "half_width": _t(dof) * u})
    return [{"part": "A", "design": "D1", "noise": "voltage", "row": row, "rep": rep, **o} for o in out]


# --------------------------------------------------------------------------
# Running the study
# --------------------------------------------------------------------------


def _run_a(args):
    row, theta, base, reps = args
    return [x for rep in reps for x in replicate_a(row, theta, base, rep)]


def _run_b(args):
    truth, design, noise, starts, reps = args
    return [x for rep in reps for x in replicate_b(truth, design, rep, starts, noise)]


def _chunks(n: int, size: int):
    return [range(k, min(k + size, n)) for k in range(0, n, size)]


def run(truth: Truth, d1: pd.DataFrame, n_a: int = 400, n_b: int = 200, workers: int | None = None,
        chunk: int = 10) -> pd.DataFrame:
    """Every replicate of both parts: one row per replicate, protocol and quantity with the truth,
    the estimate and the half-width of its 95 % interval (NaN where no interval exists)."""
    tasks_a = [(row, theta, base, reps) for row, (theta, base) in calibration_truth(d1).items()
               for reps in _chunks(n_a, chunk)]
    starts = {design: pseudo_true_b(truth, currents) for design, currents in DESIGNS.items()}
    tasks_b = [(truth, design, noise, starts[design], reps) for design, noise in CASES_B
               for reps in _chunks(n_b, chunk)]
    if workers == 1:
        results = [_run_a(t) for t in tasks_a] + [_run_b(t) for t in tasks_b]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_a, tasks_a)) + list(pool.map(_run_b, tasks_b))
    return pd.DataFrame([x for chunk_rows in results for x in chunk_rows])


def summarise(reps: pd.DataFrame) -> pd.DataFrame:
    """Bias, root-mean-square error, coverage of the 95 % intervals and mean half-width per part,
    design, protocol and quantity. Coverage counts the replicates whose interval contains the truth
    among all replicates; ``undefined`` is the fraction without an interval (a parameter at a bound,
    or a quantity taken from a measurement), which counts as not covered."""
    d = reps.copy()
    d["error"] = d["estimate"] - d["truth"]
    d["covered"] = np.abs(d["error"]) <= d["half_width"]  # False where the half-width is NaN
    d["undefined"] = ~np.isfinite(d["half_width"])
    g = d.groupby(["part", "design", "noise", "row", "quantity"], sort=False)
    return pd.DataFrame({
        "n": g.size(), "truth": g["truth"].mean(), "bias": g["error"].mean(),
        "rmse": g["error"].apply(lambda e: float(np.sqrt(np.mean(e**2)))),
        "coverage": g["covered"].mean(), "undefined": g["undefined"].mean(),
        "half_width": g["half_width"].mean(),
    }).reset_index()


def coverage_interval(k: int, n: int, level: float = LEVEL) -> tuple[float, float]:
    """Wilson score interval of a coverage estimate k/n."""
    from scipy.stats import norm

    z = norm.ppf(0.5 + level / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centre - half), float(centre + half)
