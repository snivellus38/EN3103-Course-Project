"""Checks of the digitized D9 data (Bühre et al. 2024; data/digitized/D9/LOG.md)."""

from pathlib import Path

import numpy as np
import pytest

from elyzer import datasets

D9 = Path(__file__).resolve().parents[1] / "data" / "digitized" / "D9"
pytestmark = pytest.mark.skipif(not (D9 / "D9_fig6a_cell_anode_voltage.csv").exists(),
                                reason="run scripts/digitize_d9.py first")


@pytest.fixture(scope="module")
def pol():
    return datasets.load_d9_polarization(D9)


def test_polarization_structure(pol):
    assert sorted(pol["T_C"].unique()) == [30, 40, 50, 60, 70, 80]
    assert pol.groupby("T_C").size().tolist() == [53] * 6
    assert pol["i_A_cm2"].min() == pytest.approx(0.006, abs=0.001)
    assert pol["i_A_cm2"].max() == pytest.approx(4.0, abs=0.01)


def test_cell_voltage_equals_difference_of_half_cell_voltages(pol):
    """The reference potential cancels: V_cell = U_anode - U_cathode at every current step."""
    residual = pol["V_cell_V"] - (pol["U_anode_V"] - pol["U_cathode_V"])
    assert np.max(np.abs(residual)) < 2e-4  # V


def test_curves_are_monotonic(pol):
    for _, g in pol.groupby("T_C"):
        g = g.sort_values("i_A_cm2")
        assert np.all(np.diff(g["V_cell_V"].to_numpy()[5:]) > 0)  # above the first, noisiest steps
        assert np.all(np.diff(g["U_cathode_V"].to_numpy()[5:]) < 0)


def test_hfr_reproduces_published_anode_resistance():
    """The article gives 14.1 ± 0.7 mΩ cm² for the mean anode-side HFR at 4 A/cm² (Fig. 10b)."""
    df = datasets._d9(D9, "fig10b_hfr_anode_4A")
    assert df["y"].mean() == pytest.approx(14.1, abs=0.05)
    hfr = datasets.load_d9_hfr(D9)
    assert hfr.groupby("T_C").size().tolist() == [13] * 6
    assert (hfr["HFR_ohm_cm2"] > hfr["HFR_cathode_ohm_cm2"]).all()


def test_kinetic_figures():
    kin = datasets.load_d9_kinetics(D9)
    assert kin.groupby(["electrode", "T_C"]).size().unstack().loc["anode"].tolist() == [10] * 6
    assert kin.groupby(["electrode", "T_C"]).size().unstack().loc["cathode"].tolist() == [14] * 6
    i0 = datasets.load_d9_exchange_current(D9)
    assert i0["T_C"].tolist()[:6] == [30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    assert np.allclose(i0["T_K"], np.tile(273.15 + np.arange(30, 81, 10), 2), atol=0.1)
