"""Consistency checks of the processed D1 data (plan.md, section 14.3)."""

from pathlib import Path

import numpy as np
import pytest

from elyzer import datasets, thermo
from elyzer.constants import celsius_to_kelvin

RAW_D1 = Path(__file__).resolve().parents[1] / "data" / "raw" / "D1"
pytestmark = pytest.mark.skipif(not (RAW_D1 / datasets.D1_POLARIZATION_FILE).exists(),
                                reason="D1 not downloaded (run scripts/fetch_data.py D1)")


@pytest.fixture(scope="module")
def pol():
    return datasets.load_d1_polarization(RAW_D1)


@pytest.fixture(scope="module")
def eis():
    return datasets.load_d1_impedance(RAW_D1)


def test_polarization_structure(pol):
    assert list(pol.columns[: len(datasets.COMMON_COLUMNS)]) == datasets.COMMON_COLUMNS
    assert len(pol) == 57
    assert pol.groupby("condition").size().tolist() == [19, 19, 19]
    assert sorted(pol["T_set_C"].unique()) == [40, 50, 60]


def test_per_cell_normalisation(pol):
    assert np.allclose(pol["V_cell_V"] * datasets.D1_N_CELLS, pol["V_stack_V"])
    assert np.allclose(pol["i_A_cm2"] * datasets.D1_AREA_CM2, pol["I_A"])
    assert pol["i_A_cm2"].between(0.02, 2.01).all()


def test_temperature_proxy_lies_between_inlet_and_outlet(pol):
    lo = pol[["T_an_in_C", "T_an_out_C"]].min(axis=1)
    hi = pol[["T_an_in_C", "T_an_out_C"]].max(axis=1)
    assert ((pol["T_C"] >= lo) & (pol["T_C"] <= hi)).all()


def test_impedance_resistances(eis):
    hfr = eis.groupby("T_set_C")["HFR_ohm_cm2"].mean()
    assert hfr.loc[40] == pytest.approx(0.215, abs=2e-3)
    assert hfr.loc[50] == pytest.approx(0.195, abs=2e-3)
    assert hfr.loc[60] == pytest.approx(0.180, abs=2e-3)
    assert (eis["R_pol_ohm_cm2"] < eis["HFR_ohm_cm2"]).all()
    for _, g in eis.groupby("condition"):
        r = g.sort_values("i_A_cm2")["R_pol_ohm_cm2"].to_numpy()
        assert np.all(np.diff(r) < 0)  # polarization resistance falls with current


def _local_slope(x, y, x0, n=5):
    """dy/dx at x0 from a quadratic through the n points nearest to x0."""
    idx = np.argsort(np.abs(x - x0))[:n]
    return np.polyfit(x[idx] - x0, y[idx], 2)[1]


def test_rbf_is_the_polarization_resistance(pol, eis):
    """HFR + Rbf equals dV/di, the low-frequency limit of the impedance, so Rbf = R_LF - R_HF."""
    for cond, g in eis.groupby("condition"):
        curve = pol[pol["condition"] == cond]
        i, v = curve["i_A_cm2"].to_numpy(), curve["V_cell_V"].to_numpy()
        slope = np.array([_local_slope(i, v, x0) for x0 in g["i_A_cm2"]])
        ratio = (g["HFR_ohm_cm2"] + g["R_pol_ohm_cm2"]).to_numpy() / slope
        assert np.all(np.abs(ratio - 1) < 0.05), (cond, ratio.round(3))


def test_point_noise_from_the_raw_time_series(pol):
    """The averaged points are the means of the last ten 10 Hz samples of each 30 s step, and their
    standard error is a fraction of a millivolt (the noise level of ID-2 and ID-4)."""
    noise = datasets.d1_point_noise(RAW_D1)
    assert len(noise) == len(pol)
    merged = noise.merge(pol[["condition", "I_set_A", "V_cell_V"]], on=["condition", "I_set_A"], suffixes=("", "_point"))
    assert len(merged) == len(pol)
    assert np.allclose(merged["V_cell_V"], merged["V_cell_V_point"], rtol=0, atol=1e-9)
    assert np.allclose(noise["se_V"], noise["sd_V"] / np.sqrt(datasets.D1_SAMPLES_PER_POINT))
    assert noise["se_V"].between(1e-4, 1e-3).all()


def test_ohmic_drop_never_exceeds_overvoltage(pol, eis):
    """HFR * i must stay below V - E_rev at every point (no negative residual losses)."""
    hfr = eis.groupby("condition")["HFR_ohm_cm2"].mean()
    T = celsius_to_kelvin(pol["T_C"].to_numpy())
    e_rev = thermo.reversible_voltage_cell(T, pol["p_cat_bar"].to_numpy(), pol["p_an_bar"].to_numpy())
    overvoltage = pol["V_cell_V"].to_numpy() - e_rev
    ohmic = pol["condition"].map(hfr).to_numpy() * pol["i_A_cm2"].to_numpy()
    assert np.all(overvoltage > 0)
    assert np.all(ohmic < overvoltage)
