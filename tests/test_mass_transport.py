"""Tests for Module D (mass transport): DR-14 relations, shape classes, the remainder analysis
of WE-11 on synthetic data, and the D1 and D9 results."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elyzer import datasets, kinetics
from elyzer import mass_transport as mt
from elyzer.constants import FARADAY, R_GAS

T = 333.15
ROOT = Path(__file__).resolve().parents[1]
D9 = ROOT / "data" / "digitized" / "D9"
PROCESSED = ROOT / "data" / "processed"


def test_limiting_current_units():
    # z = 4, D = 2e-9 m²/s, c = 1 mol/m³, δ = 100 µm: zFDc/δ = 7.72 A/m² = 7.72e-4 A/cm²
    assert mt.limiting_current(4, 2e-9, 1.0, 100.0) == pytest.approx(4 * FARADAY * 2e-9 / 1e-4 * 1e-4)


def test_concentration_overpotentials():
    vt = R_GAS * T / FARADAY
    assert mt.depletion_overpotential(0.5, 1.0, T, 2) == pytest.approx(vt / 2 * np.log(2))
    assert mt.depletion_overpotential(0.5, 1.0, T, 2, alpha=0.5) == pytest.approx(vt * (0.5 + 2.0) * np.log(2))
    assert mt.supersaturation_overpotential(9e-3, 1e-3, T, 4) == pytest.approx(vt / 4 * np.log(10))
    # a single-step reaction (z = 1, γ_P = α_a) shows no supersaturation loss in the Tafel regime
    assert mt.supersaturation_overpotential(0.1, 1e-3, T, 1, alpha=0.5, order=0.5) == pytest.approx(0.0)
    assert mt.coverage_overpotential(0.5, T, 1.0) == pytest.approx(vt * np.log(2))


def test_coverage_laws_give_the_two_shape_classes():
    """θ_b = i/i_θ gives the pole form, θ_b = i/(i + i_θ) the saturating form, both with c = RT/(αF)."""
    i, i_theta, alpha = np.linspace(0.05, 1.5, 20), 2.0, 0.6
    c = R_GAS * T / (alpha * FARADAY)
    assert np.allclose(mt.coverage_overpotential(i / i_theta, T, alpha),
                       mt.form_value("pole", i, c / i_theta, 1 / i_theta))
    assert np.allclose(mt.coverage_overpotential(i / (i + i_theta), T, alpha),
                       mt.form_value("saturating", i, c / i_theta, 1 / i_theta))


def test_forms_and_their_q_derivative():
    i = np.geomspace(1e-3, 3.0, 50)
    for form in ("pole", "saturating"):
        assert np.allclose(mt.form_value(form, i, 0.03, 0.0), 0.03 * i)
        assert np.allclose(mt.form_value(form, i, 0.03, 1e-12), 0.03 * i, rtol=1e-10)
        for q in (1e-7, 1e-4, 0.05, 0.3):  # both sides of the series switch at |q i| = 1e-3
            h = 1e-5  # the forms are smooth through q = 0, so q - h < 0 is allowed
            numeric = (mt.form_value(form, i, 1.0, q + h) - mt.form_value(form, i, 1.0, q - h)) / (2 * h)
            assert np.allclose(mt.form_q_derivative(form, i, q), numeric, rtol=1e-5, atol=1e-12)


def _synthetic_remainder(eta_extra, noise=0.0, seed=1):
    """A Tafel line plus an extra term, sampled like D1 (19 points, Tafel fit up to 0.21 A/cm²)."""
    i = np.array([0.026, 0.045, 0.085, 0.125, 0.165, 0.205, 0.245, 0.285, 0.405, 0.485, 0.605,
                  0.725, 0.885, 1.04, 1.2, 1.4, 1.6, 1.8, 2.0])
    eta = kinetics.overpotential_tafel(i, 6e-7, 0.052) + eta_extra(i)
    eta = eta + noise * np.random.default_rng(seed).standard_normal(i.size)
    return mt.remainder(i, eta, mt.D1_TAFEL_MAX)


@pytest.mark.parametrize("form, s, q", [("linear", 0.025, 0.0), ("pole", 0.02, 0.3), ("saturating", 0.035, 0.6)])
def test_fits_recover_synthetic_forms(form, s, q):
    """Without noise every form is recovered exactly once the Tafel range has no extra term."""
    rem = _synthetic_remainder(lambda i: np.where(i > 0.21, mt.form_value(form, i, s, q), 0.0))
    fit = mt.fit_form(form, rem)
    assert fit.s == pytest.approx(s, rel=1e-6)
    assert fit.q == pytest.approx(q, rel=1e-5, abs=1e-12)
    assert fit.rms < 1e-9


def test_pole_fit_of_concave_data_ends_at_the_linear_form():
    rem = _synthetic_remainder(lambda i: np.where(i > 0.21, mt.form_value("saturating", i, 0.035, 0.6), 0.0))
    pole = mt.fit_form("pole", rem)
    assert pole.at_bound and pole.q == 0.0
    assert pole.s == pytest.approx(mt.fit_form("linear", rem).s)
    table = mt.selection_table(mt.compare_forms(rem))
    assert table["w_aicc"].sum() == pytest.approx(1.0)
    assert table.loc[table["form"] == "saturating", "w_aicc"].item() > 0.99


def test_tafel_uncertainty_propagation_matches_monte_carlo():
    """The delta-method covariance of the fitted form from the Tafel line, G C_ab Gᵀ, against
    refits for Tafel lines drawn from N((a, b), C_ab)."""
    rem = _synthetic_remainder(lambda i: np.where(i > 0.21, mt.form_value("saturating", i, 0.035, 0.6), 0.0),
                               noise=1.5e-3)
    fit = mt.fit_form("saturating", rem)
    i_eval = np.array([0.5, 1.0, 2.0])
    u_tafel = fit.uncertainty(i_eval)["u_tafel_V"].to_numpy()
    rng = np.random.default_rng(7)
    draws = []
    for a, b in rng.multivariate_normal([rem.line.a, rem.line.b], rem.line.cov, size=400):
        line = kinetics.LineFit(a, b, rem.line.cov, rem.line.dof, rem.line.rms)
        draws.append(mt.fit_form("saturating", mt.Remainder(rem.i, rem.eta, line, rem.i_min, rem.i_max)).value(i_eval))
    assert np.allclose(np.std(draws, axis=0), u_tafel, rtol=0.15)


@pytest.mark.skipif(not (PROCESSED / "D1_impedance.csv").exists(), reason="run scripts/process_data.py first")
def test_d1_remainder():
    """WE-11: 40-50 mV at 2 A/cm², no limiting current, the concave form preferred at 40 and 50 °C."""
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    rems = mt.d1_remainders(pol, eis)
    assert sorted(rems) == [40, 50, 60]
    for t, rem in rems.items():
        assert rem.in_fit.sum() == 6 and rem.above.sum() == 13
        assert 0.040 < rem.values[-1] < 0.052
        fits = mt.compare_forms(rem)
        assert fits["pole"].at_bound  # the pole form ends at the linear one
        assert mt.best_form(fits).form == "saturating"
        if t in (40, 50):
            assert mt.selection_table(fits).set_index("form").loc["saturating", "w_aicc"] > 0.9
        sat = fits["saturating"]  # report: the curvature is not significant for the default Tafel range
        assert sat.q - sat.parameter_intervals()["q"] < 0
    # report: the preferred form follows the Tafel range (all saturating to 0.1, linear at 60 °C to 0.3)
    best_low = {t: mt.best_form(mt.compare_forms(r)).form for t, r in mt.d1_remainders(pol, eis, 0.1).items()}
    best_high = {t: mt.best_form(mt.compare_forms(r)).form for t, r in mt.d1_remainders(pol, eis, 0.3).items()}
    assert set(best_low.values()) == {"saturating"}
    assert best_high == {40: "saturating", 50: "saturating", 60: "linear"}


@pytest.mark.skipif(not (D9 / "D9_fig10a_hfr_cathode_4A.csv").exists(), reason="run scripts/digitize_d9.py first")
def test_d9_remainder_and_half_cell_split():
    """The cell remainder is positive, the anode remainder negative, and the HFR-free cathode loss
    at 4 A/cm² stays below the Butler-Volmer HER with α_a = α_c = 0.5."""
    hfr = datasets.load_d9_hfr(D9, with_4A=True)
    assert hfr.groupby("T_C").size().tolist() == [14] * 6
    assert np.allclose(hfr["HFR_ohm_cm2"], hfr["HFR_anode_ohm_cm2"] + hfr["HFR_cathode_ohm_cm2"], atol=1e-5)
    over = mt.d9_overpotentials(datasets.load_d9_polarization(D9), hfr)
    assert np.max(np.abs(over["eta_cell_V"] - over["eta_anode_V"] - over["eta_cathode_V"])) < 1e-4
    t9 = kinetics.d9_half_cell_kinetics(datasets.load_d9_kinetics(D9)).set_index("T_C")
    for T_C, rems in mt.d9_remainders(over).items():
        assert rems["cell"].in_fit.sum() == 10
        cell, anode = rems["cell"].values, rems["anode"].values
        assert cell[-1] > 0.04 and anode[-1] < -0.02
        assert np.allclose(mt.cathode_share(rems), cell - anode)
        # report: saturating best from 30 to 70 °C; at 80 °C a nearly linear pole leads
        fits = mt.compare_forms(rems["cell"])
        assert mt.best_form(fits).form == ("pole" if T_C == 80 else "saturating")
        if T_C == 80:
            assert fits["pole"].characteristic_current > 5 * rems["cell"].i[-1]
        g = over[over["T_C"] == T_C]
        her_bv = kinetics.overpotential_bv(4.0, t9.loc[T_C, "i0_her_A_cm2"], 0.5, 0.5, 273.15 + T_C)
        assert g["eta_cathode_V"].iloc[-1] < her_bv
