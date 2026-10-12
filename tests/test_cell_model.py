"""Tests for the cell model and the fitting protocols of Module E (slice 3a)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from elyzer import cell_model as cm
from elyzer import fitting, kinetics, mass_transport, ohmic
from elyzer.constants import FARADAY, R_GAS

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
I = np.array([0.026, 0.045, 0.085, 0.125, 0.165, 0.205, 0.245, 0.285, 0.405, 0.485, 0.605, 0.725, 0.885,
              1.04, 1.2, 1.4, 1.6, 1.8, 2.0])  # D1-like sampling


def _data(curves=(40, 50, 60), seed=None, noise=0.0, model=None, theta=None):
    """Synthetic fit data; with ``model`` and ``theta`` the voltage is that model's prediction."""
    frames = []
    for c in curves:
        T = 273.15 + c + 0.3 * np.linspace(-1, 1, I.size)
        frames.append(pd.DataFrame({"curve": c, "i_A_cm2": I, "E_rev_V": 1.20 - 8e-4 * (c - 40), "T_K": T,
                                    "HFR_ohm_cm2": 0.215 - 1.75e-3 * (c - 40), "V_cell_V": 0.0}))
    data = pd.concat(frames, ignore_index=True)
    if model is not None:
        data["V_cell_V"] = model.predict(np.asarray(theta, dtype=float), data, tuple(curves))
        if noise:
            data["V_cell_V"] += noise * np.random.default_rng(seed).standard_normal(len(data))
    return data


def test_parameter_names_and_contributions():
    model = cm.CellModel((cm.Tafel(), cm.Ohmic("free"), cm.Transport("saturating")))
    assert [n for n, _, _ in model.parameters((60,))] == ["b", "log10_i0", "R_ohm", "R_mt", "q_mt"]
    names = [n for n, _, _ in model.parameters((40, 60))]
    assert names == ["b[40]", "b[60]", "log10_i0[40]", "log10_i0[60]", "R_ohm[40]", "R_ohm[60]", "R_mt", "q_mt"]
    data = _data((40, 60))
    theta = [0.05, 0.06, -6.0, -5.5, 0.2, 0.18, 0.03, 0.4]
    contrib = model.contributions(theta, data, (40, 60))
    total = contrib[["E_rev_V", "kinetic_V", "ohmic_V", "transport_V"]].sum(axis=1).to_numpy()
    assert np.allclose(total, model.predict(theta, data, (40, 60)))
    g = data[data["curve"] == 60]
    expect = (g["E_rev_V"] + 0.06 * (np.log10(g["i_A_cm2"]) + 5.5) + 0.18 * g["i_A_cm2"]
              + mass_transport.form_value("saturating", g["i_A_cm2"], 0.03, 0.4))
    assert np.allclose(model.predict(theta, data, (40, 60))[data["curve"] == 60], expect)


def test_temperature_laws():
    data = _data((40, 60))
    T, i = data["T_K"].to_numpy(), data["i_A_cm2"].to_numpy()
    tafel = cm.Tafel("arrhenius", "constant_alpha", T_ref=323.15)
    v = {"alpha": 1.1, "log10_i0_ref": -6.0, "Ea_kJ": 40.0}
    i0 = kinetics.arrhenius(1e-6, 40e3, T, 323.15)
    expect = kinetics.overpotential_tafel(i, i0, kinetics.tafel_slope(1.1, T))
    assert np.allclose(tafel.evaluate(v, data), expect)
    membrane = cm.Ohmic("membrane")
    expect = i * (0.2 * ohmic.membrane_temperature_factor(T) + 0.03)
    assert np.allclose(membrane.evaluate({"R_m303": 0.2, "R_x": 0.03}, data), expect)
    assert np.allclose(cm.Ohmic("hfr").evaluate({}, data), i * data["HFR_ohm_cm2"])


@pytest.mark.parametrize("key, theta", [("1a", [0.055, -6.0, 0.2]), ("2b", [0.05, -6.5, 0.04, 0.6])])
def test_per_curve_fits_recover_synthetic_parameters(key, theta):
    model = cm.PER_CURVE_PROTOCOLS[key]
    data = _data((60,), model=model, theta=theta)
    result = fitting.fit(model, data)
    assert np.allclose(result.values, theta, rtol=1e-6, atol=1e-9)
    assert result.rms < 1e-10


@pytest.mark.parametrize("key, theta", [("3a", [0.058, -5.7, 30.0, 0.024]), ("3b", [1.1, -5.7, 60.0, 0.024])])
def test_global_fits_recover_synthetic_parameters(key, theta):
    model = cm.GLOBAL_PROTOCOLS[key]
    data = _data(model=model, theta=theta)
    result = fitting.fit(model, data)
    assert np.allclose(result.values, theta, rtol=1e-6)


def test_covariance_and_profile_of_a_linear_parameter():
    """DR-18: protocol 2a is linear in (b, a = -b log10 i0, R_mt); the half-width of R_mt equals the
    ordinary least-squares t interval, and its profile interval coincides with it."""
    model = cm.PER_CURVE_PROTOCOLS["2a"]
    data = _data((60,), model=model, theta=[0.055, -5.9, 0.025], noise=1.5e-3, seed=3)
    result = fitting.fit(model, data)
    i = data["i_A_cm2"].to_numpy()
    y = data["V_cell_V"] - data["E_rev_V"] - i * data["HFR_ohm_cm2"]
    X = np.column_stack([np.log10(i), np.ones_like(i), i])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    s2 = np.sum((y - X @ coef) ** 2) / (i.size - 3)
    hw = student_t.ppf(0.975, i.size - 3) * np.sqrt(s2 * np.linalg.inv(X.T @ X)[2, 2])
    assert result.value("R_mt") == pytest.approx(coef[2], rel=1e-7)
    assert result.half_width("R_mt") == pytest.approx(hw, rel=1e-5)
    prof = fitting.profile(result, data, "R_mt", grid=np.linspace(coef[2] - 1.5 * hw, coef[2] + 1.5 * hw, 301))
    assert prof.interval[0] == pytest.approx(coef[2] - hw, abs=2e-3 * hw)
    assert prof.interval[1] == pytest.approx(coef[2] + hw, abs=2e-3 * hw)


def test_parameter_at_its_bound_is_flagged():
    """A saturating transport term fitted to linear data ends at q = 0 and gets no standard error."""
    data = _data((60,), model=cm.PER_CURVE_PROTOCOLS["2a"], theta=[0.055, -5.9, 0.025])
    result = fitting.fit(cm.PER_CURVE_PROTOCOLS["2b"], data)
    assert result.at_bound[result.names.index("q_mt")]
    assert np.isnan(result.stderr("q_mt"))
    assert result.value("R_mt") == pytest.approx(0.025, rel=1e-6)


@pytest.mark.skipif(not (PROCESSED / "D1_impedance.csv").exists(), reason="run scripts/process_data.py first")
def test_d1_protocols():
    """Report §4.7 (ID-3 for D1): what each protocol infers about the ohmic resistance and the
    kinetics."""
    data = cm.d1_fit_data(pd.read_csv(PROCESSED / "D1_polarization.csv"), pd.read_csv(PROCESSED / "D1_impedance.csv"))
    hfr = data.groupby("curve")["HFR_ohm_cm2"].mean()
    fits = {k: fitting.fit_per_curve(m, data) for k, m in cm.PER_CURVE_PROTOCOLS.items()}
    for c in (40, 50, 60):
        r1a, r1b = fits["1a"][c], fits["1b"][c]
        # Tafel + R_Ω: precise but above the HFR
        assert r1a.value("R_ohm") - r1a.half_width("R_ohm") > hfr[c] + 0.01
        # with a saturating transport term: a better fit, but R_Ω below the HFR
        assert r1b.rms < 0.5e-3 < r1a.rms
        assert r1b.value("R_ohm") < hfr[c] - 0.02
        # HFR-constrained with saturating transport: kinetics and transport confounded
        assert fits["2b"][c].max_correlation() > 0.999
        assert fits["2a"][c].max_correlation() < 0.999
        # each Tafel slope is precise, but the two transport forms give intervals that exclude each other
        r2a, r2b = fits["2a"][c], fits["2b"][c]
        assert r2b.value("b") + r2b.half_width("b") < r2a.value("b") - r2a.half_width("b")
    for c in (40, 50, 60):  # the profile interval of R_Ω lies below the measured HFR
        prof = fitting.profile(fits["1b"][c], fitting.curve_data(data, c), "R_ohm", grid=np.linspace(0.0, 0.3, 121))
        assert prof.interval[0] > 0 and prof.interval[1] < hfr[c]
    g = {k: fitting.fit(m, data) for k, m in cm.GLOBAL_PROTOCOLS.items()}
    assert g["3b"].criteria.aicc - g["3a"].criteria.aicc > 4  # constant Tafel slope preferred
    assert g["3b"].value("Ea_kJ") > 1.8 * g["3a"].value("Ea_kJ")  # E_a depends on the slope law
    assert g["3c"].max_correlation() > 0.999
    for c in (40, 50, 60):
        r = g["3d"]
        assert r.value(f"R_ohm[{c}]") - r.half_width(f"R_ohm[{c}]") > hfr[c]
