"""Tests for the DC-AC consistency of D1 (WE-24a; slice 5a). The qualitative statements of report §4.9 on WE-24a are
asserted here."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elyzer import impedance, kinetics

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
needs_d1 = pytest.mark.skipif(not (PROCESSED / "D1_impedance.csv").exists(), reason="run scripts/process_data.py first")


@pytest.fixture(scope="module")
def d1():
    return pd.read_csv(PROCESSED / "D1_polarization.csv"), pd.read_csv(PROCESSED / "D1_impedance.csv")


@pytest.fixture(scope="module")
def points(d1):
    pol, eis = d1
    kin = kinetics.d1_kinetic_overpotential(pol, eis)
    b = kinetics.tafel_table(kin, "T_set_C", 0.21).set_index("T_set_C")["b_V_dec"].to_dict()
    return impedance.dcac_points(pol, eis, b)


def test_local_slope_of_a_parabola_is_exact():
    i = np.array([0.1, 0.4, 0.7, 1.0, 1.6, 2.0])
    V = 1.4 + 0.3 * i - 0.04 * i**2
    for x in (0.4, 0.85, 2.0):
        assert impedance.local_slope(i, V, x) == pytest.approx(0.3 - 0.08 * x, abs=1e-12)
    # the secant between the bracketing points equals the derivative at their midpoint
    assert impedance.local_slope(i, V, 0.55, "secant") == pytest.approx(0.3 - 0.08 * 0.55, abs=1e-12)
    with pytest.raises(ValueError):
        impedance.local_slope(i, V, 0.5, "spline")


@needs_d1
def test_impedance_closes_on_the_slope_of_the_polarization_curve(points):
    """§4.9: HFR + R_pol equals dV/di within about ±6 % at all 16 impedance points, by both slope estimates."""
    assert len(points) == 16
    for key in ("closure_q", "closure_s"):
        assert points[key].between(0.94, 1.06).all()


@needs_d1
def test_polarization_resistance_exceeds_the_tafel_prediction(points):
    """§4.9: R_pol exceeds b/(ln 10 i) at every point; the excess falls with current density at every temperature,
    from about 35 mΩ cm² at 0.2 A/cm² to about 10 mΩ cm² at 2 A/cm²."""
    assert (points["excess_ohm_cm2"] > 0).all()
    for _, g in points.groupby("T_set_C"):
        g = g.sort_values("i_A_cm2")
        assert g["excess_ohm_cm2"].iloc[0] > 3 * g["excess_ohm_cm2"].iloc[-1]
        assert g["excess_ohm_cm2"].iloc[0] == pytest.approx(0.035, abs=0.003)


@needs_d1
def test_impedance_rejects_the_linear_transport_form_at_high_current(points):
    """§4.9: at the highest current density the linear form 2a overestimates R_pol by more than 40 %, whereas 2b and
    2c reproduce R_pol within 20 % at every point; 2a lies between 2b and 2c in the activation/transport split, so
    excluding it leaves the range of the forms unchanged (ID4_forms.csv)."""
    ratio = {f: points[f"R_pol_{f}_ohm_cm2"] / points["R_pol_ohm_cm2"] for f in ("2a", "2b", "2c")}
    top = points.groupby("T_set_C")["i_A_cm2"].idxmax()
    assert (ratio["2a"].loc[top] > 1.4).all()
    for f in ("2b", "2c"):
        assert ratio[f].between(0.8, 1.2).all()
    forms = pd.read_csv(ROOT / "report" / "results" / "ID4_forms.csv")
    act = forms[(forms["variant"] == "reference") & (forms["contribution"] == "act")]
    p = act.pivot_table(index=["curve", "i_A_cm2"], columns="form", values="value")
    assert ((p["2a"] > p["2b"]) & (p["2a"] < p["2c"])).all()


@needs_d1
def test_increment_shares_reproduce_the_impedance_breakdown_of_zuo(d1):
    """§4.9 and §5.4: integrated from 0.2 A/cm², the HFR takes 76-80 % of the rise in voltage by both routes, within
    one percentage point of the 79.4 % of Zuo et al. at 40 °C, while 0.29-0.31 V of HFR-free overpotential is already
    present at 0.2 A/cm²."""
    s = impedance.increment_shares(*d1).set_index("T_set_C")
    assert s["share_dc"].between(0.76, 0.80).all() and s["share_ac"].between(0.76, 0.80).all()
    assert np.allclose(s["share_dc"], s["share_ac"], atol=0.003)
    assert abs(s.loc[40, "share_dc"] - impedance.ZUO_HFR_SHARE) < 0.01
    assert s["eta_low_V"].between(0.28, 0.32).all()
    # the DC route is exact: the rise in voltage is the ohmic and the HFR-free increment
    assert (s["dV_V"] > s["ohmic_dc_V"]).all()
