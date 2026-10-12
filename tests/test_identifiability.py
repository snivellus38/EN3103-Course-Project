"""Tests for the identifiability tools (DR-17, ID-1) and the model-selection criteria (WE-11)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from elyzer import datasets, kinetics
from elyzer import identifiability as idf

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
D9 = ROOT / "data" / "digitized" / "D9"


def test_sensitivity_matrix_of_a_linear_model():
    x = np.linspace(0.1, 2.0, 7)
    S = idf.sensitivity_matrix(lambda x, p: p[0] + p[1] * x, [0.3, 0.7], x)
    assert np.allclose(S, np.column_stack([np.full_like(x, 0.3), 0.7 * x]))
    with pytest.raises(ValueError):
        idf.sensitivity_matrix(lambda x, p: p[0] * x, [-1.0], x)


def test_rank_and_collinearity_index():
    x = np.linspace(-1.0, 1.0, 9)
    assert idf.collinearity_index(np.column_stack([np.ones_like(x), x])) == pytest.approx(1.0)  # orthogonal
    dependent = np.column_stack([x + 2, 2 * x + 4, x**2])
    assert idf.numerical_rank(dependent) == 2
    assert idf.collinearity_index(dependent) == float("inf")
    a, b = np.ones_like(x), np.ones_like(x) + 0.1 * x  # two columns with cosine r
    r = np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
    assert idf.collinearity_index(np.column_stack([a, b])) == pytest.approx(1 / np.sqrt(1 - r))


def test_intercept_extrapolation_se_is_the_tafel_fit_interval():
    """DR-17 (b): the delta-method half-width of log10 i0 in kinetics.fit_tafel equals
    t σ/|b| sqrt[1/n + (x0 - x̄)²/S_xx]."""
    i = np.geomspace(0.02, 0.2, 6)
    eta = kinetics.overpotential_tafel(i, 6e-7, 0.052) + 1e-3 * np.array([1, -1, 0.5, -0.4, 0.8, -0.9])
    fit = kinetics.fit_tafel(i, eta)
    line = kinetics.fit_line(np.log10(i), eta)
    sigma = np.sqrt(np.sum((eta - line.a - line.b * np.log10(i)) ** 2) / (i.size - 2))
    se = idf.intercept_extrapolation_se(np.log10(i), fit.log10_i0, fit.b, sigma)
    assert fit.log10_i0_hw == pytest.approx(student_t.ppf(0.975, i.size - 2) * se, rel=1e-9)


def test_information_criteria_and_weights():
    ic = idf.information_criteria(ssr=2e-5, n_obs=13, n_params=2)
    base = 13 * np.log(2e-5 / 13)
    assert ic.aic == pytest.approx(base + 6)
    assert ic.aicc == pytest.approx(base + 6 + 2 * 3 * 4 / (13 - 3 - 1))
    assert ic.bic == pytest.approx(base + 3 * np.log(13))
    w = idf.akaike_weights([10.0, 12.0, 30.0])
    assert w.sum() == pytest.approx(1.0)
    assert w[0] / w[1] == pytest.approx(np.exp(1.0))


def test_expanded_uncertainty():
    U, uc, nu = idf.expanded_uncertainty([2.0], [5])
    assert (uc, nu) == (2.0, 5.0) and U == pytest.approx(student_t.ppf(0.975, 5) * 2.0)
    U, uc, nu = idf.expanded_uncertainty([1.0, 1.0], [4, 4])  # Welch-Satterthwaite: (2)²/(1/4 + 1/4) = 8
    assert uc == pytest.approx(np.sqrt(2)) and nu == pytest.approx(8.0)


@pytest.mark.skipif(not (PROCESSED / "D1_impedance.csv").exists() or not (D9 / "D9_fig12_her_overpotential.csv").exists(),
                    reason="needs the processed D1 data and the digitized D9 data")
def test_id1_table():
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    table = idf.id1_table(pol, eis, datasets.load_d9_kinetics(D9)).set_index("case")
    assert list(table.index) == list(idf.ID1_CASES)
    two = table.loc["two_tafel"]
    assert two["rank"] == 2 and two["gamma"] == np.inf and two["gamma_sep"] < 50  # half-cells resolve it
    assert table.loc["ohmic_mt", "gamma"] > 100 and table.loc["ohmic_mt", "gamma_sep"] < 10  # the HFR resolves it
    assert table.loc["her_linear", "gamma_sep"] > 1000  # the HFR does not resolve α_a and α_c
    assert table.loc["tafel_supersaturation", "gamma"] > 1e4
    assert table.loc["hfr_split", "gamma"] > 100 and table.loc["hfr_split", "gamma_sep"] < 30
