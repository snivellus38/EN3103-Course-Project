"""Tests for the energy, efficiency and heat analysis of D1 (WE-17; slice 4b)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elyzer import cell_model as cm
from elyzer import decomposition, efficiency, energy, fitting, thermo
from elyzer.constants import M_H2

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "report" / "results"
PROCESSED = ROOT / "data" / "processed"
needs_d1 = pytest.mark.skipif(not (PROCESSED / "D1_impedance.csv").exists(), reason="run scripts/process_data.py first")
ITN = RESULTS / "WE17_thermoneutral_budget.csv"
needs_itn = pytest.mark.skipif(not ITN.exists(), reason="run scripts/run_energy.py first")
BUDGET = RESULTS / "ID4_budget.csv"
needs_budget = pytest.mark.skipif(not BUDGET.exists(), reason="run scripts/run_budget.py first")


@pytest.fixture(scope="module")
def d1():
    return pd.read_csv(PROCESSED / "D1_polarization.csv"), pd.read_csv(PROCESSED / "D1_impedance.csv")


@needs_d1
def test_measured_performance_balances(d1):
    m = energy.measured_performance(*d1)
    assert np.allclose(m["q_ohmic_W_cm2"] + m["q_rest_W_cm2"] + m["q_reversible_W_cm2"], m["q_W_cm2"], atol=1e-12)
    assert np.allclose(m["q_W_cm2"] + m["q_latent_W_cm2"], m["q_sat_W_cm2"], atol=1e-12)
    assert np.allclose(m["SEC_V_kWh_kg"], efficiency.SEC_PER_VOLT * m["V_cell_V"])
    assert (m["SEC_V_kWh_kg"] < m["SEC_kWh_kg"]).all() and (m["SEC_kWh_kg"] < m["SEC_bound_kWh_kg"]).all()
    assert (m["eff_HHV_V"] > m["eff_LHV_V"]).all() and (m["eff_LHV_V"] > m["eff_exergy_V"]).all()
    # the bound edges are the edges of the uniform distribution: midpoint ± √3 u
    assert np.allclose(m["eta_F"] - np.sqrt(3) * m["u_eta_F"], m["eta_F_bound"])
    # the ten-cell D1 stack is a 1 kW stack: about 1 kW at 2 A/cm², with Faraday's law for its hydrogen
    top = m.loc[m.groupby("T_set_C")["i_A_cm2"].idxmax()]
    assert top["stack_power_W"].between(900, 1100).all()
    h2 = 3600e3 * 10 * top["i_A_cm2"] * 25 * top["eta_F"] / (2 * efficiency.FARADAY) * M_H2
    assert np.allclose(top["stack_h2_g_h"], h2)


@needs_d1
def test_model_thermoneutral_point_lies_on_the_thermoneutral_voltage(d1):
    pol, eis = d1
    data = cm.d1_fit_data(pol, eis)
    pressures = energy.curve_pressures(pol)[60]
    g = fitting.curve_data(data, 60)
    r = fitting.fit(decomposition.FORMS["2b"], g)
    summary = thermo.regime_summary(pol).set_index("condition")
    for control, column in (("dry", "i_tn_A_cm2"), ("saturated", "i_tn_sat_A_cm2")):
        i = energy.thermoneutral_function(r, data, 60, control, pressures)(r.values)
        T = float(np.interp(i, g["i_A_cm2"], g["T_K"]))
        at = cm.point(60, i, T, float(np.interp(i, g["i_A_cm2"], g["E_rev_V"])), float(g["HFR_ohm_cm2"].mean()))
        V = float(r.model.predict(r.values, at, r.curves)[0])
        assert V == pytest.approx(float(energy.thermoneutral_voltage(T, control, pressures)), abs=1e-9)
        interpolated = summary.loc[summary.index.str.contains("60C"), column].iloc[0]
        assert i == pytest.approx(interpolated, rel=0.05)


@needs_itn
def test_report_claims_of_the_thermoneutral_budget(d1):
    """Report §4.1 and §4.8 (WE-17)."""
    pol, _ = d1
    b = pd.read_csv(ITN).set_index(["curve", "contribution"])
    summary = thermo.regime_summary(pol)
    summary["curve"] = summary["condition"].map(pol.groupby("condition")["T_set_C"].first())
    for _, s in summary.iterrows():
        dry, sat = b.loc[(s["curve"], "i_tn")], b.loc[(s["curve"], "i_tn_sat")]
        # the model forms and the interpolation agree within the 95 % interval
        assert abs(dry["value"] - s["i_tn_A_cm2"]) < dry["U"]
        assert abs(sat["value"] - s["i_tn_sat_A_cm2"]) < sat["U"]
        assert 2.0 < sat["value"] / dry["value"] < 4.5  # the control volume matters more than the uncertainty
        assert sat["value"] - dry["value"] > 3 * (dry["U"] + sat["U"])
    for name in ("i_tn", "i_tn_sat"):
        values = [b.loc[(c, name), "value"] for c in (40, 50, 60)]
        assert values[0] < values[1] < values[2]  # rises with temperature
    ratio = [b.loc[(c, "i_tn_sat"), "value"] / b.loc[(c, "i_tn"), "value"] for c in (40, 50, 60)]
    assert ratio[0] < ratio[1] < ratio[2]  # the control-volume factor grows with temperature
    forms = pd.read_csv(RESULTS / "WE17_thermoneutral_forms.csv")
    ref = forms[forms["variant"] == "reference"]
    for lo, hi in (("boot_low", "boot_high"), ("prof_low", "prof_high")):
        ratio = np.maximum(ref["value"] - ref[lo], ref[hi] - ref["value"]) / ref["hw_cov"]
        assert ratio.between(0.5, 1.5).all()


@needs_budget
def test_scale_up_balances(d1):
    pol, eis = d1
    s = energy.scale_up(pd.read_csv(BUDGET), pol, eis).set_index("i_A_cm2")
    for i, row in s.iterrows():
        assert row["area_m2"] * 1e4 * i * row["V"] == pytest.approx(energy.SCALE_POWER_W)
        assert row["heat_fraction"] == pytest.approx(1 - row["E_tn"] / row["V"])
        assert row["h2_kg_h"] * row["sec_kWh_kg"] == pytest.approx(1e3)
        assert row["heat_sat_W"] < row["heat_W"]
    # at the lower current density the stack needs more area but makes more hydrogen per kWh and far less heat
    assert s.loc[1.0, "area_m2"] > 1.8 * s.loc[2.0, "area_m2"]
    assert s.loc[1.0, "h2_kg_h"] > 1.1 * s.loc[2.0, "h2_kg_h"]
    assert s.loc[1.0, "heat_sat_W"] < 0.6 * s.loc[2.0, "heat_sat_W"]


@needs_budget
def test_loss_ledger_closes(d1):
    """WE-18: at every operating point the terms add up to V/η_F, the SEC, 100 points and the heat flux."""
    pol, eis = d1
    budget = pd.read_csv(BUDGET)
    ledger = energy.loss_ledger(budget, pol, eis)
    perf = energy.performance_at(budget, pol, eis).set_index(["curve", "i_A_cm2"])
    for (c, i), g in ledger.groupby(["curve", "i_A_cm2"]):
        g = g.set_index("contribution")
        parts, total = g.loc[list(energy.LEDGER_SUM)], g.loc["total"]
        for column in ("mV", "kWh_kg", "points", "W_cm2", "INR_kg_solar", "INR_kg_grid"):
            assert parts[column].sum() == pytest.approx(total[column], rel=1e-12, abs=1e-12)
        assert total["kWh_kg"] == pytest.approx(perf.loc[(c, i), "SEC_kWh_kg"])
        assert total["W_cm2"] == pytest.approx(perf.loc[(c, i), "q_W_cm2"])
        assert g.loc["E_rev", "points"] == pytest.approx(100 * perf.loc[(c, i), "eff_exergy"])
        # the midpoints of the parts add up to that of the sum only approximately (WE-14 check)
        assert g.loc["act", "mV"] + g.loc["mt", "mV"] == pytest.approx(g.loc["act_mt", "mV"], abs=2.5)
        # the Faradaic term lies inside its bound, which is the ledger value of the lower edge of η_F
        assert 0 < g.loc["faradaic", "mV"] < g.loc["faradaic", "faradaic_max_mV"]
        assert g.loc["faradaic", "U_mV"] < 0.5 * g.loc["faradaic", "faradaic_max_mV"]


@needs_budget
def test_report_claims_of_the_ledger(d1):
    """Report §4.8 (WE-18)."""
    pol, eis = d1
    led = energy.loss_ledger(pd.read_csv(BUDGET), pol, eis).set_index(["curve", "i_A_cm2", "contribution"])
    x = led.loc[(60, 2.0)]
    assert abs(x.loc["ohmic", "points"] - x.loc["act_mt", "points"]) < 3  # similar levers at 2 A/cm²
    assert led.loc[(60, 0.5, "act_mt"), "mV"] > 3 * led.loc[(60, 0.5, "ohmic"), "mV"]
    ohm = [led.loc[(60, i, "ohmic"), "points"] for i in (0.5, 1.0, 2.0)]
    assert ohm[0] < ohm[1] < ohm[2]
    for name in ("ohmic", "act_mt"):
        rel = led.xs(name, level="contribution")
        assert (rel["U_mV"] / rel["mV"] < 0.016).all()  # known to within 1.6 %
    split = led[led.index.get_level_values("contribution").isin(["act", "mt"])]
    assert (split["U_mV"] > 25).all()  # the split is not determined
    assert (led.xs("faradaic", level="contribution")["points"] < 1).all()


@needs_budget
def test_report_claims_of_the_discussion(d1):
    """Report §5.2 and §5.3: the HFR-free share stays nearly constant while the ohmic share grows; the D1 HFR exceeds the
    resistance of a Nafion 117 membrane; at 30 bar the saturated thermoneutral voltage approaches the dry one."""
    from elyzer import ohmic

    pol, eis = d1
    led = energy.loss_ledger(pd.read_csv(BUDGET), pol, eis).set_index(["curve", "i_A_cm2", "contribution"])
    rest = [led.loc[(60, i, "act_mt"), "points"] for i in (0.5, 1.0, 2.0)]
    assert max(rest) - min(rest) < 1.5
    hfr60 = eis.loc[eis["T_set_C"] == 60, "HFR_ohm_cm2"].mean()
    T = float(pol.loc[pol["T_set_C"] == 60, "T_C"].mean()) + 273.15
    assert hfr60 > ohmic.membrane_asr(ohmic.NAFION_THICKNESS_UM["N117"], ohmic.LAMBDA_LIQUID, T)
    T80 = 353.15
    assert abs(thermo.thermoneutral_voltage_saturated(T80, 30.0, 30.0) - thermo.thermoneutral_voltage(T80)) < 0.01
    assert thermo.thermoneutral_voltage_saturated(T80) - thermo.thermoneutral_voltage(T80) > 0.2


@needs_budget
def test_report_claims_of_the_energy_section(d1):
    """Report §4.8 (WE-17): the operating points of the decomposition."""
    pol, eis = d1
    p = energy.performance_at(pd.read_csv(BUDGET), pol, eis).set_index(["curve", "i_A_cm2"])
    for i in (0.5, 1.0, 2.0):
        sec = [p.loc[(c, i), "SEC_kWh_kg"] for c in (40, 50, 60)]
        assert sec[0] > sec[1] > sec[2]  # warmer is cheaper at every current density
        assert p.loc[(60, i), "q_sat_W_cm2"] < p.loc[(60, i), "q_W_cm2"]
    assert (p["U_SEC_kWh_kg"] < 0.6).all()  # the consumption is known to about 1 %
    # the HHV efficiency exceeds 100 % close to the thermoneutral voltage
    m = energy.measured_performance(pol, eis)
    assert (m.loc[m["V_cell_V"] < efficiency.E_HHV, "eff_HHV_V"] > 1).all()
    assert (m["eff_HHV_V"] > 1).any()
