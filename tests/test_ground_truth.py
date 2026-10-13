"""Tests for the ground-truth analyses of ID-3 (slice 3c): D9 full cell against its HFR and
half-cells, and the cell-to-cell spread of D2."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from elyzer import cell_model as cm
from elyzer import datasets, ground_truth, identifiability, mass_transport

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
D9 = ROOT / "data" / "digitized" / "D9"
RAW_D2 = ROOT / "data" / "raw" / "D2" / "extracted" / "Data_Deposit_JPS"
needs_d2 = pytest.mark.skipif(not (PROCESSED / "D2_sweeps.csv").exists(), reason="run scripts/process_data.py first")


def test_homogeneity_by_hand():
    """Cochran's Q for three estimates 1, 2, 3 with unit standard errors: weighted mean 2, Q = 2,
    p = P(χ²(2) >= 2) = exp(-1)."""
    h = identifiability.homogeneity([1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
    assert (h.mean, h.q, h.sd, h.rms_se, h.ratio) == pytest.approx((2.0, 2.0, 1.0, 1.0, 1.0))
    assert h.p == pytest.approx(np.exp(-1.0))
    h = identifiability.homogeneity([1.0, 1.2], [0.1, 0.2])  # weights 100 and 25
    assert h.mean == pytest.approx(1.04)
    assert h.q == pytest.approx(100 * 0.04**2 + 25 * 0.16**2)
    assert h.p == pytest.approx(chi2.sf(h.q, 1))


@needs_d2
def test_d2_sweeps_and_checks():
    sweeps, checks = pd.read_csv(PROCESSED / "D2_sweeps.csv"), pd.read_csv(PROCESSED / "D2_checks.csv")
    assert len(checks) == 36 and checks["ladder"].sum() == 35
    assert checks.loc[checks["cycle"] == "Initial", "usable"].all()  # go
    for _, g in sweeps.groupby(["cell", "cycle"]):
        assert np.allclose(g["I_set_A"], datasets.D2_LADDER_A)
        assert np.all(np.abs(g["I_A"] - g["I_set_A"]) < datasets.D2_STEP_TOL_A)
        assert np.all(np.diff(g.sort_values("step")["V_cell_V"]) < 0)  # the voltage falls with the current
    usable = checks[checks["ladder"]]
    dev = usable.filter(like="V_dev").abs().max(axis=1)
    assert (dev <= datasets.D2_STEADY_TOL_V).equals(usable["steady"].astype(bool))


@pytest.mark.skipif(not RAW_D2.exists(), reason="D2 not downloaded")
def test_d2_loader_reads_the_raw_files():
    """The processed sweeps are what the loader extracts from the raw files, and the authors' table
    is copied unchanged."""
    sweeps, checks = datasets.load_d2(RAW_D2)
    stored = pd.read_csv(PROCESSED / "D2_sweeps.csv")
    assert np.allclose(sweeps["V_cell_V"], stored["V_cell_V"], rtol=0, atol=1e-7)
    authors, raw = pd.read_csv(PROCESSED / "D2_author_fits.csv"), datasets.load_d2_author_fits(RAW_D2)
    assert list(authors.columns) == list(raw.columns) and authors[["PEM", "Cycle"]].equals(raw[["PEM", "Cycle"]])
    numeric = authors.select_dtypes("number").columns
    assert np.allclose(authors[numeric], raw[numeric], rtol=1e-12, atol=0)  # CSV round trip to the last bit


def test_d9_fit_data_reproduces_the_measured_voltages():
    pol, hfr = datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True)
    data = cm.d9_fit_data(pol, hfr)
    merged = data.merge(pol.assign(curve=pol["T_C"].round().astype(int)), on=["curve", "i_A_cm2"], suffixes=("", "_pol"))
    assert len(merged) == len(pol) == len(data)
    assert np.allclose(merged["V_cell_V"], merged["V_cell_V_pol"], rtol=0, atol=1e-12)
    assert sorted(data["curve"].unique()) == [30, 40, 50, 60, 70, 80]


@pytest.fixture(scope="module")
def d9():
    pol, hfr = datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True)
    data = cm.d9_fit_data(pol, hfr)
    fits = ground_truth.d9_protocols(data)
    return {"data": data, "over": mass_transport.d9_overpotentials(pol, hfr), "fits": fits,
            "profiles": ground_truth.d9_ohmic_profiles(fits, data)}


def test_d9_ground_truth_claims(d9):
    """Report §4.7 (ID-3 for D9)."""
    fits, profs = d9["fits"], d9["profiles"]
    rng = ground_truth.d9_hfr_range(d9["data"])
    ref = ground_truth.d9_anode_reference(d9["over"])
    temps = sorted(fits["1a"])
    for t in temps:
        # 1a: within the measured HFR range up to 50 °C, above it from 60 °C by a few mΩ cm²
        lo, hi = profs[("1a", t)].interval
        if t <= 50:
            assert lo <= rng.loc[t, "max"] and hi >= rng.loc[t, "min"]
        else:
            assert rng.loc[t, "max"] < lo and fits["1a"][t].value("R_ohm") - rng.loc[t, "max"] < 0.005
        # 1b: the profile interval of R_Ω excludes the measured HFR at every temperature
        assert profs[("1b", t)].interval[1] < rng.loc[t, "min"]
        # every full-cell protocol overestimates the anode's Tafel slope; 2b least, 1a most
        b_anode = ref.loc[float(t), "b_anode"]
        excess = {k: fits[k][t].value("b") - b_anode for k in ("1a", "2a", "2b")}
        assert 0 < excess["2b"] < excess["2a"] < excess["1a"]
    assert sum(fits["1b"][t].at_bound[fits["1b"][t].names.index("R_ohm")] for t in temps) >= 4
    split = ground_truth.d9_split(d9["over"])
    assert split.loc[split["i_A_cm2"] == 1.0, "cathode_share"].between(0.05, 0.15).all()
    assert split.loc[split["i_A_cm2"] == 4.0, "cathode_share"].between(0.2, 0.3).all()
    glob = ground_truth.d9_global(d9["data"])
    assert glob["3a"].value("Ea_kJ") < glob["3b"].value("Ea_kJ") and glob["3a"].criteria.aicc < glob["3b"].criteria.aicc


@needs_d2
def test_d2_spread_claims():
    """Report §4.7 (ID-3 for D2): protocol 1a reproduces the authors' fits of the initial sweeps, and
    the cells differ by far more than the uncertainty of one fit."""
    fits = ground_truth.d2_protocols(cm.d2_fit_data(pd.read_csv(PROCESSED / "D2_sweeps.csv")))
    cmp_ = ground_truth.d2_author_comparison(fits["1a"], pd.read_csv(PROCESSED / "D2_author_fits.csv"))
    assert np.all(np.abs(cmp_["R_ohm"] / cmp_["R_mem"] - 1) < 0.005)
    assert np.all(np.abs(cmp_["rms_V"] / cmp_["RMSE_V"] - 1) < 0.001)
    assert np.all(cmp_["I_lim_A"] > 99.9)  # the authors' limiting current at its bound
    r, b = ground_truth.d2_spread(fits["1a"], "R_ohm"), ground_truth.d2_spread(fits["1a"], "b")
    assert r.ratio > 5 and r.p < 1e-6 and b.ratio > 1.5 and b.p < 1e-3
    assert sum(f.at_bound.any() for f in fits["1b"].values()) >= 2
