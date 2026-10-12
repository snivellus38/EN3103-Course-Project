"""Tests for Module C (ohmic) against reference values, analytic limits and the D1 data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elyzer import ohmic
from elyzer.constants import celsius_to_kelvin

D1_IMPEDANCE = Path(__file__).resolve().parents[1] / "data" / "processed" / "D1_impedance.csv"


def test_springer_reference_value():
    # plan.md section 14.3: sigma(lambda = 22, 80 °C) ≈ 0.20 S/cm
    assert ohmic.springer_conductivity(22.0, 353.15) == pytest.approx(0.1989, abs=2e-4)


def test_springer_at_reference_temperature_is_the_linear_fit():
    lam = np.array([1.0, 5.0, 14.0, 22.0])
    assert np.allclose(ohmic.springer_conductivity(lam, 303.0), 0.005139 * lam - 0.00326)


def test_springer_clips_water_content_below_one():
    assert ohmic.springer_conductivity(0.2, 303.0) == pytest.approx(0.005139 - 0.00326)


def test_springer_activation_energy():
    """d ln σ / d(1/T) = -E_a/R, and 1268 K corresponds to 10.54 kJ/mol."""
    T1, T2 = 330.0, 331.0
    slope = ((np.log(ohmic.springer_conductivity(22.0, T2)) - np.log(ohmic.springer_conductivity(22.0, T1)))
             / (1 / T2 - 1 / T1))
    assert slope == pytest.approx(-ohmic.SPRINGER_EA_R, rel=1e-9)
    assert ohmic.activation_temperature(10.54) == pytest.approx(ohmic.SPRINGER_EA_R, abs=0.5)


def test_layer_asr_and_overpotential_units():
    r = ohmic.layer_asr(183.0, 0.1)  # 183 µm at 0.1 S/cm
    assert r == pytest.approx(0.183)
    assert ohmic.ohmic_overpotential(2.0, r) == pytest.approx(0.366)


def test_inverse_functions_recover_thickness_and_water_content():
    T = np.array([313.15, 333.15, 353.15])
    r = ohmic.membrane_asr(127.0, 18.0, T)
    assert np.allclose(ohmic.equivalent_thickness(r, 18.0, T), 127.0)
    assert np.allclose(ohmic.implied_water_content(r, 127.0, T), 18.0)


def test_temperature_factor_is_the_conductivity_ratio():
    assert ohmic.membrane_temperature_factor(340.0) == pytest.approx(
        ohmic.springer_conductivity(22.0, 303.0) / ohmic.springer_conductivity(22.0, 340.0))


def test_effective_medium_limits():
    assert ohmic.bruggeman_conductivity(0.5, 1.0) == pytest.approx(0.5)
    assert ohmic.maxwell_conductivity(0.5, 0.0) == pytest.approx(0.5)
    phi = 1e-3  # dilute inclusions: both reduce to 1 - 3φ/2
    assert ohmic.bruggeman_conductivity(1.0, 1 - phi) == pytest.approx(1 - 1.5 * phi, abs=1e-6)
    assert ohmic.maxwell_conductivity(1.0, phi) == pytest.approx(1 - 1.5 * phi, abs=1e-6)
    assert ohmic.bruggeman_conductivity(1.0, 0.7) < ohmic.maxwell_conductivity(1.0, 0.3)


def test_hfr_split_recovers_synthetic_parameters():
    T = np.linspace(313.0, 333.0, 12)
    fit = ohmic.fit_hfr_temperature(T, 0.2 * ohmic.membrane_temperature_factor(T) + 0.05)
    assert fit.value("r_mem_ref") == pytest.approx(0.2)
    assert fit.value("r_rest") == pytest.approx(0.05)
    assert fit.rms == pytest.approx(0.0, abs=1e-12)


def test_hfr_split_with_free_activation_energy_recovers_synthetic_parameters():
    T = np.linspace(303.0, 353.0, 11)
    ea = ohmic.activation_temperature(15.0)
    fit = ohmic.fit_hfr_temperature(T, 0.15 * ohmic.membrane_temperature_factor(T, ea) + 0.03, None)
    assert fit.ea_r == pytest.approx(ea, rel=1e-5)
    assert fit.value("r_rest") == pytest.approx(0.03, abs=1e-5)


@pytest.mark.skipif(not D1_IMPEDANCE.exists(), reason="run scripts/process_data.py first")
def test_d1_hfr_split_is_identifiable_only_for_a_given_activation_energy():
    """WE-10: tight split for a fixed E_a, but E_a itself is not identifiable from 40-60 °C."""
    eis = pd.read_csv(D1_IMPEDANCE)
    result = ohmic.analyse_hfr(celsius_to_kelvin(eis["T_C"].to_numpy()), eis["HFR_ohm_cm2"].to_numpy())
    fit = result.springer
    assert 0.03 < fit.value("r_rest") < 0.06
    assert fit.half_width("r_rest") < 0.005
    assert fit.rms < 1e-3  # Ω cm²
    corr = result.free.correlation()[np.triu_indices(3, 1)]
    assert np.all(np.abs(corr) > 0.99)
    lo, hi = result.ea_r_interval
    assert hi / lo > 5  # the profile interval of E_a spans an order of magnitude
    assert lo < result.ea_r_zero_rest < hi
