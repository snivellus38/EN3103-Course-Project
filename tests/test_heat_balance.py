"""Tests for the measured heat balance of D1 (WE-26; slice 5d). The statements of report §4.9 on WE-26 are asserted
here."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elyzer import datasets, heat_balance, thermo

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "D1"
PROCESSED = ROOT / "data" / "processed"
needs_raw = pytest.mark.skipif(not (RAW / "Polarization_Data.xlsx").exists(), reason="run scripts/fetch_data.py D1")


@pytest.fixture(scope="module")
def steps():
    return datasets.d1_step_ends(RAW)


@pytest.fixture(scope="module")
def bal(steps):
    return heat_balance.balance(steps)


@needs_raw
def test_step_ends_reproduce_the_averaged_points(steps):
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    m = steps.merge(pol, on=["condition", "I_set_A"], suffixes=("", "_p"))
    assert len(m) == len(pol) == 57
    for c in ("i_A_cm2", "V_cell_V", "T_an_in_C", "T_an_out_C", "flow_an_L_min"):
        assert np.allclose(m[c], m[f"{c}_p"], atol=1e-6)


@needs_raw
def test_water_heat_uptake_by_hand(bal):
    r = bal.iloc[18]  # 40 °C, last step
    T_in, T_out = r["T_an_in_C"] + 273.15, r["T_an_out_C"] + 273.15
    m = thermo.water_density(T_in, r["p_an_bar"]) * r["flow_an_L_min"] / 60e3
    assert r["Q_w_W"] == pytest.approx(m * (thermo.water_enthalpy(T_out, r["p_an_bar"])
                                            - thermo.water_enthalpy(T_in, r["p_an_bar"])), rel=1e-12)
    # with a constant c_p the uptake is ṁ c_p ΔT to within 0.1 %
    assert r["Q_w_W"] == pytest.approx(r["mcp_W_K"] * (T_out - T_in), rel=1e-3)
    assert r["Q_pred_W"] == pytest.approx(10 * r["I_A"] * (r["V_cell_V"] - thermo.thermoneutral_voltage(
        r["T_C"] + 273.15)), rel=1e-12)


@needs_raw
def test_the_water_carries_less_than_half_of_the_additional_heat(bal):
    """§4.9: the slope of Q_w against the predicted heat is 0.2-0.45 for both control volumes at every
    temperature, far below 1; the water loses 70-100 W at zero predicted heat."""
    f = heat_balance.incremental_fraction(bal)
    assert f["slope"].between(0.2, 0.45).all()
    assert (f["slope"] + f["slope_hw"] < 0.6).all()
    dry = f[f["control"] == "dry"].set_index("T_set_C")
    assert dry["intercept_W"].between(-105, -65).all()


@needs_raw
def test_the_stack_had_not_reached_steady_state(bal):
    """§4.9: at the last step the outlet still warmed by 0.5-0.8 K/min; at steady state the water would warm by
    3.4-4.1 K (dry gases), and the two control volumes would differ by 0.2-0.6 K."""
    e = heat_balance.end_state(bal).set_index("T_set_C")
    assert e["dTout_dt_K_min"].between(0.5, 0.8).all()
    assert e["dT_dry_K"].between(3.4, 4.1).all()
    assert e["dT_latent_K"].between(0.2, 0.6).all() and e["dT_latent_K"].is_monotonic_increasing
    assert (e["T_out_minus_in_K"] < e["dT_sat_K"] - 2.0).all()
