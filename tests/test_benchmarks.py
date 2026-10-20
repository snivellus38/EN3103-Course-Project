"""Tests for the benchmarks and the voltage budget (WE-20; slice 5c). The statements of report §4.9 on WE-20 are
asserted here."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elyzer import benchmarks, efficiency

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
needs_d1 = pytest.mark.skipif(not (PROCESSED / "D1_impedance.csv").exists(), reason="run scripts/process_data.py first")


@pytest.fixture(scope="module")
def d1():
    return pd.read_csv(PROCESSED / "D1_polarization.csv"), pd.read_csv(PROCESSED / "D1_impedance.csv")


@pytest.fixture(scope="module")
def budget(d1):
    return benchmarks.voltage_budget(*d1).set_index("name")


def test_doe_efficiencies_are_consistent_with_their_consumption():
    """The stated LHV efficiencies are LHV/SEC to within half a percentage point, and the consumptions correspond to
    the stated cell voltages to within 0.02 V for η_F = 1 (DR-15)."""
    for tgt in benchmarks.DOE_TARGETS:
        assert 100 * benchmarks.lhv_efficiency(tgt.sec_kWh_kg) == pytest.approx(tgt.lhv_pct, abs=0.5)
        assert benchmarks.equivalent_voltage(tgt.sec_kWh_kg) == pytest.approx(tgt.V, abs=0.02)
    v = benchmarks.equivalent_voltage(48.0, 0.975)
    assert v == pytest.approx(0.975 * 48.0 / efficiency.SEC_PER_VOLT)


@needs_d1
def test_d1_misses_the_2022_status_by_a_few_tens_of_millivolts(d1):
    """§4.9: at 2 A/cm² the D1 stack lies 46 mV above the 2022 status at 60 °C and more at lower temperature."""
    gap = benchmarks.gap_to_status(d1[0])
    assert 0.040 < gap[60] < 0.050 and gap[50] > gap[60] and gap[40] > gap[50]


@needs_d1
def test_voltage_budget(budget):
    """§4.9: with the HFR-free overpotential of D1, the 2022 status needs an HFR about 13 % lower; the 2026 target
    an HFR of 0.06-0.07 Ω cm², about a third of the measured one; the ultimate target leaves less than the HFR-free
    overpotential of D1 alone, so it cannot be met by the ohmic resistance."""
    s, t, u = budget.loc["2022 status"], budget.loc["2026 target"], budget.loc["Ultimate"]
    assert not s["extrapolated"] and t["extrapolated"]
    assert 0.85 < s["HFR_needed_min"] / s["HFR_ohm_cm2"] and s["HFR_needed_max"] / s["HFR_ohm_cm2"] < 0.9
    assert 0.05 < t["HFR_needed_min"] < t["HFR_needed_max"] < 0.07
    assert t["HFR_needed_max"] / t["HFR_ohm_cm2"] < 0.4
    assert u["allowed_V"] < u["rest_min_V"] and u["HFR_needed_max"] <= 0.0
    # the forms agree at 2 A/cm² but spread when extrapolated to 3 A/cm²
    assert s["rest_max_V"] - s["rest_min_V"] < 0.006 < t["rest_max_V"] - t["rest_min_V"]
    assert np.isclose(t["V_D1_min"], t["E_rev_V"] + t["ohmic_V"] + t["rest_min_V"])
