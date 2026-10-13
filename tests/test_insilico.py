"""Tests for the in-silico identifiability study ID-2 (slice 3b)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elyzer import cell_model as cm
from elyzer import datasets, fitting, insilico, kinetics, mass_transport

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
D9 = ROOT / "data" / "digitized" / "D9"
SUMMARY = ROOT / "report" / "results" / "ID2_summary.csv"
needs_d1 = pytest.mark.skipif(not (PROCESSED / "D1_impedance.csv").exists(), reason="run scripts/process_data.py first")


@pytest.fixture(scope="module")
def d1():
    return pd.read_csv(PROCESSED / "D1_polarization.csv"), pd.read_csv(PROCESSED / "D1_impedance.csv")


@pytest.fixture(scope="module")
def truth(d1):
    pol, eis = d1
    return insilico.two_electrode_truth(datasets.load_d9_kinetics(D9), datasets.load_d9_exchange_current(D9),
                                        datasets.load_d9_hfr(D9, with_4A=True), pol, eis)


def test_designs():
    """D1-like sampling: eight points in the Tafel region, the rest linear up to i_max."""
    for key, n, i_max in (("i1", 19, 1.0), ("i2", 19, 2.0), ("i4", 19, 4.0), ("n10", 10, 2.0), ("n38", 38, 2.0)):
        i = insilico.DESIGNS[key]
        assert i.size == n and i[-1] == pytest.approx(i_max) and np.all(np.diff(i) > 0)
        assert i[0] == pytest.approx(0.026)
    assert np.sum(insilico.DESIGNS["i2"] <= 0.285 + 1e-12) == 8


@needs_d1
def test_truth_is_assembled_from_measurements(truth, d1):
    pol, eis = d1
    k = kinetics.d9_half_cell_kinetics(datasets.load_d9_kinetics(D9))
    assert truth.b_a == pytest.approx(k["b_oer_V_dec"].mean())
    assert truth.resistance(60) == pytest.approx(eis.loc[eis["T_set_C"] == 60, "HFR_ohm_cm2"].mean())
    sat = mass_transport.fit_form("saturating", mass_transport.d1_remainders(pol, eis)[60])
    assert (truth.s_mt, truth.q_mt) == (sat.s, sat.q)
    assert truth.cathode == cm.d9_cathode(datasets.load_d9_exchange_current(D9))
    # the anode of the truth reproduces the refitted D9 exchange current densities within the Arrhenius scatter
    for row in k.itertuples():
        log10_i0 = truth.log10_i0_a_ref - 1e3 * truth.ea_a_kj / (8.314462618 * np.log(10)) * (1 / row.T_K - 1 / cm.T_REF_GLOBAL)
        assert abs(log10_i0 - np.log10(row.i0_oer_A_cm2)) < 0.15


@needs_d1
def test_noise_free_simulation_and_half_cell_recovery(truth):
    """Without noise the cell voltage is the anode minus the cathode half-cell voltage, and the
    half-cell protocols recover the truth exactly; the full-cell protocols do not."""
    data = insilico.simulate(truth, insilico.DESIGNS["i2"], insilico.BENCH, None)
    cell, anode, cathode = data["cell"], data["anode"], data["cathode"]
    assert np.allclose(cell["V_cell_V"], anode["V_cell_V"] + cathode["V_cell_V"], atol=1e-14)
    assert np.allclose(cell["HFR_ohm_cm2"], anode["HFR_ohm_cm2"] + cathode["HFR_ohm_cm2"])
    starts = insilico.pseudo_true_b(truth, insilico.DESIGNS["i2"])
    an = starts["H_anode"]
    assert an == pytest.approx([truth.b_a, truth.log10_i0_a_ref - 1e3 * truth.ea_a_kj / (8.314462618 * np.log(10))
                                * (1 / truth.temperature(60) - 1 / cm.T_REF_GLOBAL), truth.s_mt, truth.q_mt], rel=1e-5)
    true = insilico.truth_values_b(truth)
    est = pd.DataFrame(insilico.estimates_b(
        {k: fitting.fit(m, d) for k, m, d in _rows(data)}, data)).set_index(["row", "quantity"])["estimate"]
    for q in insilico.QUANTITIES_B:
        assert est["H", q] == pytest.approx(true[q], abs=1e-6)
    assert est["1a", "R_ohm"] - true["R_ohm"] > 0.03  # Tafel + R_Ω books the cathode and transport as resistance
    assert true["eta_act"] - est["2b", "eta_act"] > 0.05  # one Tafel term misses the hydrogen evolution loss


def _rows(data):
    cell60 = data["cell"][data["cell"]["curve"] == 60].reset_index(drop=True)
    for k in ("1a", "1b", "2a", "2b"):
        yield k, cm.PER_CURVE_PROTOCOLS[k], cell60
    for k in ("3a", "3c"):
        yield k, cm.GLOBAL_PROTOCOLS[k], data["cell"]
    for k, m, part in (("H_anode", cm.PER_CURVE_PROTOCOLS["2b"], "anode"), ("H_cathode", insilico.CATHODE_FREE, "cathode")):
        d = data[part]
        yield k, m, d[d["curve"] == 60].reset_index(drop=True)


@needs_d1
def test_calibration_of_a_linear_protocol(d1):
    """Part A for protocol 2a, which is linear in transformed parameters: its covariance intervals
    have their nominal coverage (60 replicates; binomial standard error 2.8 %)."""
    data = cm.d1_fit_data(*d1)
    theta, base = insilico.calibration_truth(data)["2a"]
    reps = pd.DataFrame([x for rep in range(60) for x in insilico.replicate_a("2a", theta, base, rep)])
    s = insilico.summarise(reps).set_index("quantity")
    for q in ("b", "R_mt", "eta_kinetic"):
        assert 0.88 <= s.loc[q, "coverage"] <= 1.0
        assert abs(s.loc[q, "bias"]) < 0.5 * s.loc[q, "rmse"] + 1e-12


@pytest.mark.skipif(not SUMMARY.exists(), reason="run scripts/run_insilico.py first")
def test_report_claims_of_the_insilico_study():
    """Report §4.7 (ID-2): the qualitative statements about the calibration of the intervals and
    about what each measurement buys."""
    s = pd.read_csv(SUMMARY)
    a, b = s[s["part"] == "A"], s[s["part"] == "B"]
    # correctly specified protocols other than 1b have their nominal coverage (400 replicates)
    assert a[a["row"].isin(["1a", "2a", "2b", "3a", "3c"])]["coverage"].between(0.92, 0.98).all()
    one_b = a[a["row"] == "1b"].set_index("quantity")
    assert max(one_b.loc["R_ohm", "coverage"], one_b.loc["eta_transport", "coverage"]) < 0.85
    assert one_b.loc["R_ohm", "undefined"] > 0.05

    def x(design, row, quantity, column, noise="bench"):
        return float(b[(b["design"] == design) & (b["noise"] == noise) & (b["row"] == row)
                       & (b["quantity"] == quantity)][column].iloc[0])

    designs, full = ("i1", "i2", "i4", "n10", "n38"), ("1a", "1b", "2a", "2b", "3a", "3c")
    for d in designs:
        # Tafel + R_Ω: the ohmic resistance is biased high and never covered
        assert x(d, "1a", "R_ohm", "coverage") == 0.0 and x(d, "1a", "R_ohm", "bias") > 0.03
        # one Tafel term misses the cathodic loss in every full-cell protocol
        for r in full:
            assert x(d, r, "eta_act", "coverage") <= 0.02 and x(d, r, "eta_act", "bias") < -0.01
        # a saturating transport term takes the cathodic loss; its Tafel term is the anode alone
        for r in ("2b", "3c"):
            assert x(d, r, "eta_mt", "bias") > 0.06 and abs(x(d, r, "eta_anode", "bias")) < 0.01
        # three temperatures change the estimates by a few millivolts only
        for k2, k3 in (("2a", "3a"), ("2b", "3c")):
            for q in ("eta_anode", "eta_act", "eta_mt"):
                assert abs(x(d, k3, q, "bias") - x(d, k2, q, "bias")) < 0.005
        # half-cells recover all three overpotentials
        for q in ("eta_anode", "eta_act", "eta_mt"):
            assert x(d, "H", q, "rmse") < 0.005 and abs(x(d, "H", q, "bias")) < 0.002
    # 1b determines R_Ω only when the curve reaches 4 A/cm²
    assert x("i4", "1b", "R_ohm", "rmse") < 0.01 < x("i2", "1b", "R_ohm", "rmse")
    # more points narrow the intervals around a biased value and lower the coverage
    assert x("n10", "2b", "eta_anode", "coverage") > x("i2", "2b", "eta_anode", "coverage") > \
        x("n38", "2b", "eta_anode", "coverage")
    assert x("n38", "2b", "eta_anode", "half_width") < x("n10", "2b", "eta_anode", "half_width")
    # a wider range reduces the bias of the linear transport form but not that of the saturating one
    lin = [abs(x(d, "2a", "eta_act", "bias")) for d in ("i1", "i2", "i4")]
    assert lin[0] > lin[1] > lin[2]
    assert min(abs(x(d, "2b", "eta_act", "bias")) for d in ("i1", "i2", "i4")) > 0.06
    # the coverage shortfall of the half-cell analysis comes from the calibration errors
    assert x("i4", "H", "eta_act", "coverage") < 0.8
    assert min(x(d, "H", q, "coverage", "voltage") for d in ("i2", "i4") for q in ("eta_anode", "eta_act", "eta_mt")) > 0.93


def test_summary_statistics():
    reps = pd.DataFrame({"part": "B", "design": "i2", "noise": "bench", "row": "x", "quantity": "q",
                         "truth": [1.0, 1.0, 1.0, 1.0], "estimate": [1.1, 0.8, 1.0, 1.3],
                         "half_width": [0.2, 0.1, np.nan, 0.5]})
    s = insilico.summarise(reps).iloc[0]
    assert s["bias"] == pytest.approx(0.05)
    assert s["rmse"] == pytest.approx(np.sqrt((0.01 + 0.04 + 0 + 0.09) / 4))
    assert s["coverage"] == pytest.approx(0.5)  # 0.1 <= 0.2 and 0.3 <= 0.5; the NaN interval counts as not covered
    assert s["undefined"] == pytest.approx(0.25)
    lo, hi = insilico.coverage_interval(95, 100)
    assert lo < 0.95 < hi and hi < 1.0 and lo == pytest.approx(0.8882, abs=1e-3)
