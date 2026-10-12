"""Tests for Module B (kinetics): limits of the rate equations, fits, and reproduction of the
published D9 results (Bühre et al. 2024)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elyzer import datasets, kinetics
from elyzer.constants import FARADAY, R_GAS

T = 353.15
ROOT = Path(__file__).resolve().parents[1]
D9 = ROOT / "data" / "digitized" / "D9"


def test_butler_volmer_is_zero_at_equilibrium_and_inverts():
    assert kinetics.butler_volmer(0.0, 1e-3, 0.7, 0.3, T) == 0.0
    i = np.array([-2.0, -1e-3, 1e-6, 0.05, 1.0, 3.0])
    eta = kinetics.overpotential_bv(i, 0.3, 0.5, 0.5, T)
    assert np.allclose(kinetics.butler_volmer(eta, 0.3, 0.5, 0.5, T), i, rtol=1e-9, atol=1e-12)
    eta = kinetics.overpotential_bv(i, 1e-8, 1.6, 0.4, T)
    assert np.allclose(kinetics.butler_volmer(eta, 1e-8, 1.6, 0.4, T), i, rtol=1e-9)


def test_tafel_linear_and_asinh_limits():
    i0, aa, ac = 1e-4, 0.6, 0.4
    i = 1e6 * i0  # far in the Tafel region: the back reaction is negligible
    b = kinetics.tafel_slope(aa, T)
    assert kinetics.overpotential_bv(i, i0, aa, ac, T) == pytest.approx(kinetics.overpotential_tafel(i, i0, b), abs=1e-9)
    i = 1e-3 * i0  # linear region
    assert kinetics.overpotential_bv(i, i0, aa, ac, T) == pytest.approx(
        kinetics.overpotential_linear(i, i0, aa + ac, T), rel=1e-3)
    i = np.array([0.01, 0.3, 2.0])  # asinh is exact for alpha_a = alpha_c
    assert np.allclose(kinetics.overpotential_asinh(i, 0.3, 0.5, T), kinetics.overpotential_bv(i, 0.3, 0.5, 0.5, T))


def test_tafel_slopes_and_transfer_coefficients():
    T25 = 298.15
    assert kinetics.tafel_slope(0.5, T25) == pytest.approx(0.1183, abs=1e-4)
    assert kinetics.mechanism_tafel_slope(0, T25) == pytest.approx(0.1183, abs=1e-4)  # 118 mV/dec
    assert kinetics.mechanism_tafel_slope(1, T25) == pytest.approx(0.0394, abs=1e-4)  # 39 mV/dec
    assert kinetics.mechanism_tafel_slope(2, T25, chemical=True) == pytest.approx(0.0296, abs=1e-4)  # 30
    assert kinetics.transfer_coefficient(kinetics.tafel_slope(1.3, T), T) == pytest.approx(1.3)
    assert kinetics.charge_transfer_resistance(0.4, 1.0, T) == pytest.approx(R_GAS * T / FARADAY / 0.4)


def test_fits_recover_synthetic_parameters():
    i = np.geomspace(0.01, 0.1, 9)
    fit = kinetics.fit_tafel(i, kinetics.overpotential_tafel(i, 3e-8, 0.042))
    assert fit.b == pytest.approx(0.042)
    assert fit.i0 == pytest.approx(3e-8, rel=1e-9)
    i = np.linspace(0.006, 0.1, 12)
    lin = kinetics.fit_linear_kinetics(i, -kinetics.overpotential_linear(i, 0.35, 1.0, T), T)
    assert lin.i0 == pytest.approx(0.35)
    Ts = np.arange(303.15, 354.0, 10.0)
    arr = kinetics.fit_arrhenius(Ts, kinetics.arrhenius(4e-8, 30e3, Ts, 353.15))
    assert arr.ea == pytest.approx(30e3, rel=1e-6)
    assert arr.i0(353.15) == pytest.approx(4e-8, rel=1e-6)


@pytest.mark.skipif(not (D9 / "D9_fig11_oer_overpotential.csv").exists(), reason="run scripts/digitize_d9.py")
def test_d9_published_results_are_reproduced():
    """Bühre et al. report E_a = 29.5 ± 7.8 kJ/mol and i0(T -> inf) = 1.1 mA/cm² for the OER and
    9.9 ± 1.2 kJ/mol for the HER; the HER exchange current densities follow from the linear fits."""
    pub = datasets.load_d9_exchange_current(D9)
    oer, her = pub[pub["electrode"] == "anode"], pub[pub["electrode"] == "cathode"]
    f_oer = kinetics.fit_arrhenius(oer["T_K"], oer["i0_A_cm2"], oer["i0_err_A_cm2"])
    assert f_oer.ea == pytest.approx(29.5e3, abs=100)
    assert f_oer.ea_hw == pytest.approx(7.8e3, abs=100)
    assert f_oer.i0_infinite_T == pytest.approx(1.1e-3, abs=0.05e-3)
    assert kinetics.fit_arrhenius(her["T_K"], her["i0_A_cm2"]).ea == pytest.approx(9.9e3, abs=100)
    table = kinetics.d9_half_cell_kinetics(datasets.load_d9_kinetics(D9))
    assert np.allclose(table["i0_her_A_cm2"], her["i0_A_cm2"], rtol=5e-3)
    assert np.all(np.abs(table["offset_her_V"]) < 1e-4)  # the authors removed the offset
    assert np.all((table["b_oer_V_dec"] > 0.040) & (table["b_oer_V_dec"] < 0.045))
    assert np.all(table["b_cell_V_dec"] - table["b_oer_V_dec"] > 0.005)  # HER biases the full cell


@pytest.mark.skipif(not (ROOT / "data" / "processed" / "D1_impedance.csv").exists(), reason="process D1 first")
def test_d1_kinetic_overpotential_and_tafel_fit():
    pol = pd.read_csv(ROOT / "data" / "processed" / "D1_polarization.csv")
    eis = pd.read_csv(ROOT / "data" / "processed" / "D1_impedance.csv")
    pts = kinetics.d1_kinetic_overpotential(pol, eis)
    assert (pts["eta_V"] > 0.2).all() and (pts["eta_V"] < 0.45).all()
    table = kinetics.tafel_table(pts, "T_set_C", i_max=0.21)
    assert np.all((table["b_V_dec"] > 0.045) & (table["b_V_dec"] < 0.065))
    assert np.all(table["rms_V"] < 2e-3)
