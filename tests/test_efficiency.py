"""Tests for elyzer.efficiency (Module F; DR-15, DR-16)."""

import numpy as np
import pytest

from elyzer import efficiency as ef
from elyzer import thermo
from elyzer.constants import M_H2


def test_specific_consumption_reference_values():
    """plan.md §14.3: SEC at 1.8 V ≈ 47.9 kWh/kg; SEC at E_tn = HHV = 39.4 kWh/kg."""
    assert ef.SEC_PER_VOLT == pytest.approx(26.590, abs=5e-4)
    assert ef.specific_consumption(1.8) == pytest.approx(47.86, abs=0.01)
    assert ef.specific_consumption(ef.E_HHV) == pytest.approx(39.39, abs=0.01)
    # the heating values per kg from the formation enthalpies of water (285.83 and 241.83 kJ/mol)
    assert ef.HHV_KWH_KG * 3.6 == pytest.approx(285.830e-3 / M_H2, rel=2e-4)
    assert ef.LHV_KWH_KG * 3.6 == pytest.approx(241.826e-3 / M_H2, rel=2e-4)
    assert ef.specific_consumption(1.8, eta_F=0.9) == pytest.approx(47.86 / 0.9, abs=0.02)


def test_normal_volume_and_water_demand():
    """CODATA molar volume of an ideal gas at 273.15 K and 101.325 kPa: 22.413 969 54 L/mol."""
    assert ef.MOLAR_VOLUME_NORMAL * 1e3 == pytest.approx(22.41396954, abs=1e-8)
    assert ef.specific_consumption_nm3(1.8) == pytest.approx(4.305, abs=1e-3)
    # per kg: 1/(M V_m) Nm³ of hydrogen, so the two consumptions differ by that factor
    nm3_per_kg = 1.0 / (M_H2 / ef.MOLAR_VOLUME_NORMAL)
    assert ef.specific_consumption(1.8) == pytest.approx(ef.specific_consumption_nm3(1.8) * nm3_per_kg)
    assert ef.WATER_PER_H2 == pytest.approx(8.937, abs=1e-3)


def test_faraday_rate():
    """1 A for one hour produces 3600/(2F) mol of hydrogen, 37.6 mg."""
    assert ef.hydrogen_rate(1.0) * 3600 * M_H2 == pytest.approx(37.60e-6, rel=1e-3)
    assert ef.hydrogen_rate(np.array([1.0, 2.0]), 0.5)[1] == pytest.approx(ef.hydrogen_rate(1.0))


def test_efficiencies_and_their_relations():
    V, e_rev, eta_F = 1.95, 1.196, 0.997
    assert ef.voltage_efficiency(ef.E_HHV) == pytest.approx(1.0)
    # 70 % on the LHV basis corresponds to about 1.79 V (Bernt et al. 2020)
    assert ef.E_LHV / 0.70 == pytest.approx(1.79, abs=5e-3)
    hhv = ef.energy_efficiency(V, eta_F)
    assert hhv == pytest.approx(ef.HHV_KWH_KG / ef.specific_consumption(V, eta_F))
    assert ef.energy_efficiency(V, eta_F, "LHV") == pytest.approx(ef.LHV_KWH_KG / ef.specific_consumption(V, eta_F))
    exergy = ef.exergy_efficiency(V, e_rev, eta_F)
    assert hhv - exergy == pytest.approx(eta_F * (ef.E_HHV - e_rev) / V)


def test_efficiency_points_add_up_to_100():
    """DR-16: V/η_F = E_rev + Σ η_k + V(1 - η_F)/η_F, so the shares add up to 100 points."""
    e_rev, etas, eta_F = 1.196, (0.36, 0.358, 0.032), 0.9977
    V = e_rev + sum(etas)
    v_F = ef.faradaic_voltage(V, eta_F)
    shares = [ef.efficiency_points(x, V, eta_F) for x in (e_rev, *etas, v_F)]
    assert sum(shares) == pytest.approx(100.0)
    assert shares[0] == pytest.approx(100 * ef.exergy_efficiency(V, e_rev, eta_F))
    assert shares[-1] == pytest.approx(100 * (1 - eta_F))
    assert ef.SEC_PER_VOLT * (V + v_F) == pytest.approx(ef.specific_consumption(V, eta_F))


def test_crossover_bound_and_faradaic_efficiency():
    """Twice 3.3 mA/cm² for 178 µm (Bernt et al. 2020), scaled to the thickness."""
    assert ef.crossover_bound(178.0) == pytest.approx(6.6e-3)
    assert ef.crossover_bound(127.0) == pytest.approx(6.6e-3 * 178 / 127)
    assert ef.faradaic_efficiency(2.0, 0.01) == pytest.approx(0.995)
    eta, u = ef.faradaic_bound(2.0, 0.01)
    rng = np.random.default_rng(1)
    sample = ef.faradaic_efficiency(2.0, rng.uniform(0.0, 0.01, 400_000))
    assert eta == pytest.approx(sample.mean(), abs=1e-5)
    assert u == pytest.approx(sample.std(), rel=5e-3)


def test_water_heat_capacity():
    """Liquid water near 4.18 kJ/(kg K) between 40 and 60 °C."""
    cp = ef.water_heat_capacity(np.array([313.15, 333.15]))
    assert np.all((cp > 4170) & (cp < 4190))


def test_scale_to_power_balances():
    T, V, i = 333.15, 1.95, 2.0
    e_tn, e_tn_sat = thermo.thermoneutral_voltage(T), thermo.thermoneutral_voltage_saturated(T)
    s = ef.scale_to_power(1e6, i, V, T, e_tn, e_tn_sat, eta_F=0.998, delta_T=5.0)
    assert s.area_m2 * 1e4 * i * V == pytest.approx(1e6)
    assert s.h2_kg_h * s.sec_kWh_kg == pytest.approx(1e3)  # kWh/h = kW
    assert s.heat_W == pytest.approx(1e6 * (1 - e_tn / V))
    assert s.heat_sat_W == pytest.approx(1e6 * (1 - e_tn_sat / V))
    assert s.coolant_kg_s * ef.water_heat_capacity(T) * 5.0 == pytest.approx(s.heat_sat_W)
    assert s.water_kg_h == pytest.approx(s.h2_kg_h * ef.WATER_PER_H2)
    assert s.h2_Nm3_h == pytest.approx(s.h2_kg_h / M_H2 * ef.MOLAR_VOLUME_NORMAL)


def test_ledger_columns_close():
    """The rows add up to SEC, 100 points and the heat flux i (V - E_tn)."""
    T, i = 333.15, 2.0
    e_rev = thermo.reversible_voltage_cell(T)
    e_tn = thermo.thermoneutral_voltage(T)
    eta_ohm, eta_rest, eta_F = 0.36, 0.39, 0.998
    V = e_rev + eta_ohm + eta_rest
    v_F = ef.faradaic_voltage(V, eta_F)
    rows = {"E_rev": (e_rev, 2e-4), "ohmic": (eta_ohm, 5e-4), "act+mt": (eta_rest, 4e-3), "faradaic": (v_F, 2e-3)}
    heat = {"E_rev": (-(e_tn - e_rev), 0.0), "faradaic": (0.0, 0.0)}
    table = ef.ledger(rows, V, i, eta_F, heat=heat)
    assert table["kWh_kg"].sum() == pytest.approx(ef.specific_consumption(V, eta_F))
    assert table["points"].sum() == pytest.approx(100.0)
    assert table["W_cm2"].sum() == pytest.approx(i * (V - e_tn))
    assert table["INR_kg_grid"].sum() == pytest.approx(ef.specific_consumption(V, eta_F) * 7.69)
    assert table.loc[2, "U_INR_kg_solar"] == pytest.approx(ef.SEC_PER_VOLT * 4e-3 * 2.48)
    assert table.loc[0, "U_W_cm2"] == 0.0 and table.loc[1, "U_W_cm2"] == pytest.approx(5e-4 * i)


def test_prices_are_in_rupees_per_kwh():
    assert ef.PRICES["solar"].value == 2.48 and ef.PRICES["solar"].source == "CERC2025"
    assert ef.PRICES["grid"].value == 7.69 and ef.PRICES["grid"].source == "AERC2026"
