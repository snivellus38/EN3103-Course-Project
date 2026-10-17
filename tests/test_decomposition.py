"""Tests for the voltage-loss decomposition and its uncertainty budget (ID-4, WE-14, WE-15; slice 3d)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from elyzer import cell_model as cm
from elyzer import datasets, decomposition, fitting, ground_truth, mass_transport

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "report" / "results"
D9 = ROOT / "data" / "digitized" / "D9"
I = np.array([0.026, 0.045, 0.085, 0.125, 0.165, 0.205, 0.245, 0.285, 0.405, 0.485, 0.605, 0.725, 0.885,
              1.04, 1.2, 1.4, 1.6, 1.8, 2.0])


@pytest.fixture(scope="module")
def linear_fit():
    """Protocol 2a (linear in transformed parameters) fitted to noisy synthetic D1-like data."""
    d = pd.DataFrame({"curve": 60, "i_A_cm2": I, "E_rev_V": 1.19, "T_K": 333.15, "HFR_ohm_cm2": 0.18, "V_cell_V": 0.0})
    model = cm.PER_CURVE_PROTOCOLS["2a"]
    d["V_cell_V"] = model.predict(np.array([0.055, -5.9, 0.025]), d, (60,)) + 1.5e-3 * np.random.default_rng(5).standard_normal(I.size)
    r = fitting.fit(model, d)
    at = cm.point(60, 1.0, 333.15, 1.19, 0.18)
    return r, d, decomposition.contribution(r, "act_mt", at)


def test_profile_of_a_contribution_is_the_delta_method_interval(linear_fit):
    """DR-18, eq. profile-derived: for a linear model and a linear quantity the profile interval is the t
    interval, up to the relative error 1/PENALTY of the penalty."""
    r, d, f = linear_fit
    g0, u, dof = fitting.derived(r, f)
    hw = student_t.ppf(0.975, dof) * u
    lo, hi = fitting.profile_derived(r, d, f).interval
    assert lo == pytest.approx(g0 - hw, abs=1e-3 * hw)
    assert hi == pytest.approx(g0 + hw, abs=1e-3 * hw)


def test_bootstrap_percentiles(linear_fit):
    """The residual bootstrap reproduces the estimate on average and its percentile interval is close to the
    t interval (sampling error of 400 replicates)."""
    r, d, f = linear_fit
    g0, u, dof = fitting.derived(r, f)
    boot = fitting.bootstrap(r, d, {"g": f}, n_boot=400, seed=1)
    assert boot["theta"].shape == (400, r.p) and not np.isnan(boot["g"]).any()
    lo, hi = np.percentile(boot["g"], [2.5, 97.5])
    hw = student_t.ppf(0.975, dof) * u
    assert abs(np.mean(boot["g"]) - g0) < 0.2 * u
    assert 0.75 * hw < (hi - lo) / 2 < 1.15 * hw


def test_budget_by_hand():
    """The budget of one contribution from hand-made form results: midpoint and range of the forms, rectangular
    data components, the HFR standard error through its sensitivity, Welch-Satterthwaite combination."""
    rows = []
    for form, value, u_cov in (("2a", 0.300, 0.002), ("2b", 0.340, 0.004), ("2c", 0.320, 0.001)):
        base = {"form": form, "curve": 60, "i_A_cm2": 1.0, "contribution": "act", "u_cov": u_cov, "dof": 15,
                "hw_cov": student_t.ppf(0.975, 15) * u_cov}
        rows.append({**base, "variant": "reference", "value": value})
        rows.append({**base, "variant": "T_inlet", "value": value + 0.001})
        rows.append({**base, "variant": "T_outlet", "value": value - (0.003 if form == "2b" else 0.001)})
        rows.append({**base, "variant": "hfr_interpolated", "value": value + 0.0005})
        rows.append({**base, "variant": "hfr_plus_se", "value": value - 0.0002})
    b = decomposition.budget(pd.DataFrame(rows), pd.Series({60: 6})).iloc[0]
    assert b["value"] == pytest.approx(0.320)
    assert b["u_model"] == pytest.approx(0.040 / np.sqrt(12))
    assert b["u_param"] == pytest.approx(0.004)  # the largest of the forms (covariance only here)
    assert b["u_temperature"] == pytest.approx(0.003 / np.sqrt(3))
    assert b["u_hfr_treatment"] == pytest.approx(0.0005 / np.sqrt(3))
    assert b["u_hfr_scatter"] == pytest.approx(0.0002)
    u = np.array([0.004, 0.040 / np.sqrt(12), 0.003 / np.sqrt(3), 0.0005 / np.sqrt(3), 0.0002])
    uc = np.sqrt(np.sum(u**2))
    nu = uc**4 / (u[0] ** 4 / 15 + u[4] ** 4 / 5)
    assert b["u_c"] == pytest.approx(uc)
    assert b["U"] == pytest.approx(student_t.ppf(0.975, nu) * uc, rel=1e-6)
    assert (b["low_form"], b["high_form"]) == pytest.approx((0.300, 0.340))


def test_d9_breakdown_closes():
    """The measured contributions of D9 add up to the measured cell voltage (to the digitization identity
    V = U_A-RE - U_C-RE), and the cathode share agrees with ID-3."""
    pol, hfr = datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True)
    br = decomposition.d9_breakdown(pol, hfr)
    wide = br.pivot_table(index=["T_C", "i_A_cm2"], columns="contribution", values="value")
    total = wide[["E_rev", "ohmic", "anode", "cathode"]].sum(axis=1)
    assert np.allclose(total, wide["V_cell"], rtol=0, atol=1e-4)
    split = ground_truth.d9_split(mass_transport.d9_overpotentials(pol, hfr)).set_index(["T_C", "i_A_cm2"])
    for (T_C, i), row in wide.iterrows():
        if i in (1.0, 4.0):
            share = row["cathode"] / (row["anode"] + row["cathode"])  # the cell term from V differs by the identity residual
            assert share == pytest.approx(split.loc[(T_C, i), "cathode_share"], abs=1e-4)
    assert (br.loc[br["contribution"].isin(["anode", "cathode", "ohmic"]), "U"] > 0).all()


BUDGET = RESULTS / "ID4_budget.csv"
needs_budget = pytest.mark.skipif(not BUDGET.exists(), reason="run scripts/run_budget.py first")
PROCESSED = ROOT / "data" / "processed"


@needs_budget
def test_report_claims_of_the_budget():
    """Report §4.5 and §4.7 (WE-14, ID-4): what the polarization curve and the HFR determine, and what they do not."""
    b = pd.read_csv(BUDGET)
    for k in ("E_rev", "ohmic", "act_mt"):
        assert (b.loc[b["contribution"] == k, "U"] < 0.007).all()  # within a few millivolts
    split = b[b["contribution"].isin(["act", "mt"])]
    assert (split["U"] > 0.025).all()  # the split is not determined
    assert (split["u_model"] ** 2 / split["u_c"] ** 2 > 0.6).all()  # and the model form dominates
    two = b[(b["i_A_cm2"] == 2.0) & (b["contribution"] == "act")]
    assert ((two["high_form"] - two["low_form"]) > 0.08).all()
    mt = b[(b["i_A_cm2"] == 2.0) & (b["contribution"] == "mt")]
    assert (mt["low_form"] < 0).all() and (mt["high_form"] > 0.08).all()  # 2c negative, 2b large
    forms = pd.read_csv(RESULTS / "ID4_forms.csv")
    ref = forms[(forms["variant"] == "reference") & forms["contribution"].isin(["act", "mt", "act_mt"])]
    for lo, hi in (("boot_low", "boot_high"), ("prof_low", "prof_high")):
        ratio = np.maximum(ref["value"] - ref[lo], ref[hi] - ref["value"]) / ref["hw_cov"]
        assert ratio.between(0.6, 1.2).all()
    # closure on the measured voltage (linear extrapolation beyond the last point)
    data = cm.d1_fit_data(pd.read_csv(PROCESSED / "D1_polarization.csv"), pd.read_csv(PROCESSED / "D1_impedance.csv"))
    wide = b.pivot_table(index=["curve", "i_A_cm2"], columns="contribution", values="value")
    for (c, i), row in wide.iterrows():
        g = data[data["curve"] == c].sort_values("i_A_cm2")
        x, v = g["i_A_cm2"].to_numpy(), g["V_cell_V"].to_numpy()
        v_i = np.interp(i, x, v) if i <= x[-1] else v[-1] + (v[-1] - v[-2]) / (x[-1] - x[-2]) * (i - x[-1])
        assert abs(row["E_rev"] + row["ohmic"] + row["act_mt"] - v_i) < 0.005


@pytest.mark.skipif(not (PROCESSED / "D1_impedance.csv").exists(), reason="run scripts/process_data.py first")
def test_two_electrode_form_against_d9():
    """Report §4.5: the two-electrode form fits at the scatter of the points, with the anode slope and the
    hydrogen evolution kinetics of D9 and a negative linear term."""
    data = cm.d1_fit_data(pd.read_csv(PROCESSED / "D1_polarization.csv"), pd.read_csv(PROCESSED / "D1_impedance.csv"))
    cathode = cm.d9_cathode(datasets.load_d9_exchange_current(D9))
    noise = pd.read_csv(PROCESSED / "D1_point_noise.csv")
    for c in (40, 50, 60):
        g = fitting.curve_data(data, c)
        r = {f: fitting.fit(m, g) for f, m in decomposition.FORMS.items()}
        assert r["2c"].rms < r["2b"].rms < r["2a"].rms
        assert r["2c"].rms < noise["se_V"].max()
        assert abs(r["2c"].value("log10_i0_c") - float(cathode.log10_i0(g["T_K"].mean()))) < 0.1
        assert 0.038 < r["2c"].value("b") < 0.046 and r["2c"].value("R_mt") < 0


@needs_budget
def test_report_claims_of_the_temperature_effect():
    """Report §4.6 (WE-15)."""
    forms = pd.read_csv(RESULTS / "ID4_forms.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    d1 = decomposition.temperature_effect(forms, eis.groupby("T_set_C").size())
    for i in decomposition.CURRENTS:
        x = d1[d1["i_A_cm2"] == i].set_index("contribution")["value"]
        main = x[["E_rev", "ohmic", "act_mt"]]
        if i >= 1.0:
            assert main.idxmin() == "ohmic"  # the largest fall
        else:
            assert main.max() - main.min() < 0.003  # similar changes
    assert (d1.loc[d1["contribution"].isin(["act", "mt"]), "U"] > 0.025).all()
    pol, hfr = datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True)
    d9 = decomposition.d9_temperature_effect(decomposition.d9_breakdown(pol, hfr))
    for i in decomposition.D9_CURRENTS:
        x = d9[d9["i_A_cm2"] == i].set_index("contribution")["value"]
        main = x[["E_rev", "ohmic", "anode", "cathode"]]
        assert main.idxmin() == ("E_rev" if i == 0.5 else "ohmic")
        assert abs(x["anode"] - x["cathode"]) < 0.01
