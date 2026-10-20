"""Tests for the cathode-pressure series D7 (WE-12) and the compression comparison (WE-25; slice 5b). The
qualitative statements of report §4.9 on WE-12 and WE-25 are asserted here."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elyzer import datasets, pressure, thermo
from elyzer.constants import FARADAY, R_GAS

ROOT = Path(__file__).resolve().parents[1]
D7 = ROOT / "data" / "digitized" / "D7"
T60 = 333.15


@pytest.fixture(scope="module")
def d7():
    return datasets.load_d7(D7)


@pytest.fixture(scope="module")
def effect(d7):
    return pressure.pressure_effect(*d7)


def test_test_five_is_the_same_in_both_figures():
    """The 3 bar curve of Fig. 8 and the 60 °C curve of Fig. 7 are test 5 of Zuo et al.: identical extractions."""
    pol_p, hfr_p = datasets.load_d7(D7, "pressure")
    pol_t, hfr_t = datasets.load_d7(D7, "temperature")
    a, b = pol_p[pol_p["p_cat_bar"] == 3.0], pol_t[pol_t["T_C"] == 60.0]
    assert np.allclose(a["i_A_cm2"], b["i_A_cm2"], atol=1e-6) and np.allclose(a["V_cell_V"], b["V_cell_V"], atol=1e-6)
    a, b = hfr_p[hfr_p["p_cat_bar"] == 3.0], hfr_t[hfr_t["T_C"] == 60.0]
    assert np.allclose(a["HFR_ohm_cm2"], b["HFR_ohm_cm2"], atol=1e-6)


def test_digitized_values_reproduce_the_numbers_quoted_in_the_text(d7):
    """Onset voltages 'approximately 14.2, 14.4, and 14.5 V' (stack) at 1, 3 and 5 bar; 0.196 Ω cm² per cell at
    40 °C and 1 A/cm² (Fig. 7f)."""
    pol, _ = d7
    first = pol.sort_values("i_A_cm2").groupby("p_cat_bar").first()
    assert np.allclose(np.round(10 * first["V_cell_V"], 1), [14.2, 14.4, 14.5])
    _, hfr_t = datasets.load_d7(D7, "temperature")
    h = hfr_t[(hfr_t["T_C"] == 40.0) & np.isclose(hfr_t["i_A_cm2"], 1.0)]
    assert round(float(h["HFR_ohm_cm2"].iloc[0]), 3) == 0.196
    summary = pd.read_csv(D7 / "digitization_summary.csv")
    assert (summary[["max_abs_dy_line_vs_marker", "max_abs_dy_grid_vs_tick"]] < 1e-5).all().all()


def test_nernst_shift_by_hand():
    p_sat = thermo.saturation_pressure(T60)
    for p in (3.0, 5.0):
        hand = R_GAS * T60 / (2 * FARADAY) * np.log((p - p_sat) / (1.0 - p_sat))
        assert pressure.nernst_shift(T60, p) == pytest.approx(hand, rel=1e-12)
        assert pressure.nernst_shift(T60, p, saturated=False) == pytest.approx(
            R_GAS * T60 / (2 * FARADAY) * np.log(p), rel=1e-12)


def test_onset_shift_is_the_nernst_shift_for_absolute_pressures(effect):
    """§4.9: near the onset ΔV equals the Nernst shift within 2 mV, the repeatability of a point (1.4 mV for the
    duplicated 1 bar point); a gauge reading of the pressures would predict 7-11 mV less."""
    onset = effect[effect["i_A_cm2"] == pressure.I_ONSET].set_index("p_cat_bar")
    assert (abs(onset["d_rest_V"]) < 2e-3).all()
    for p in (3.0, 5.0):
        gauge = pressure.nernst_shift(T60, p + pressure.P_ATM, 1.0 + pressure.P_ATM)
        assert onset.loc[p, "dV_V"] - gauge > 6e-3


def test_pressure_lowers_the_hfr_free_overpotential_more_with_current(effect):
    """§4.9: above the onset the HFR-free overpotential falls at every impedance current, by more the higher the
    current density; at the last common point the cell voltage itself falls, by 4-6 mV, although E_rev rises by
    18 and 26 mV; the HFR falls by 1-3 mΩ cm²."""
    for p, g in effect[effect["i_A_cm2"] > pressure.I_ONSET].groupby("p_cat_bar"):
        rest = g.sort_values("i_A_cm2")["d_rest_V"].to_numpy()
        assert (rest < 0).all() and (np.diff(rest) < 0).all()
        top = g.loc[g["i_A_cm2"].idxmax()]
        assert -6e-3 < top["dV_V"] < -4e-3
        assert (-3e-3 < g["dHFR_ohm_cm2"]).all() and (g["dHFR_ohm_cm2"] < -1e-3).all()
    # interpolation in log i and in i agree to better than 1 mV above the onset
    high = effect[effect["i_A_cm2"] > pressure.I_ONSET]
    assert (abs(high["dV_V"] - high["dV_linear_V"]) < 1e-3).all()


def test_duplicate_point_scatter(d7):
    pol, _ = d7
    assert 1.2e-3 < pressure.duplicate_scatter(pol[pol["p_cat_bar"] == 1.0]) < 1.6e-3
    assert np.isnan(pressure.duplicate_scatter(pol[pol["p_cat_bar"] == 3.0]))


def test_compression_work():
    """WE-25: the dry Nernst term is the isothermal work; staged isentropic compression needs more and approaches it
    as the number of stages grows; γ of hydrogen at 60 °C is close to 1.40."""
    assert 1.39 < pressure.heat_capacity_ratio_h2(T60) < 1.41
    t = pressure.compression_table(T60).set_index("p2_bar")
    assert np.allclose(t["nernst_dry_V"], t["iso_V"], rtol=1e-12)
    assert (t["nernst_sat_V"] > t["nernst_dry_V"]).all()
    for p2 in (5.0, 30.0):
        r = [t.loc[p2, f"isentropic_{n}_ratio"] for n in (1, 2, 3)]
        assert r[0] > r[1] > r[2] > 1.0
    many = pressure.isentropic_work(T60, 1.0, 30.0, stages=10000)
    assert many == pytest.approx(pressure.isothermal_work(T60, 1.0, 30.0), rel=1e-3)
    # the gain over a single stage grows with the pressure ratio
    assert t.loc[30.0, "isentropic_1_ratio"] > t.loc[5.0, "isentropic_1_ratio"]
