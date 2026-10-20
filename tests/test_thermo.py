"""Tests for Module A (thermo) against independent reference data.

References
* CODATA key values (Cox, Wagman & Medvedev), via the NIST Chemistry WebBook.
* NIST-JANAF tables (Chase 1998): H-063 water (l), H-064 water (g).
* IAPWS-IF97 verification values for the region-4 equations (Tables 35 and 36) and region 1 (Table 5).
"""

import numpy as np
import pytest

from elyzer import thermo
from elyzer.constants import FARADAY, R_GAS

NF = 2 * FARADAY

S_298 = {"H2": 130.680, "O2": 205.152, "H2O(g)": 188.835, "H2O(l)": 69.95}  # J/(mol K)
DFH_298 = {"H2": 0.0, "O2": 0.0, "H2O(g)": -241.826e3, "H2O(l)": -285.830e3}  # J/mol

# JANAF rows: T -> (Cp [J/(mol K)], S [J/(mol K)], H - H298 [J/mol])
JANAF_GAS = {298.15: (33.590, 188.834, 0.0), 400.0: (34.262, 198.788, 3452.0),
             500.0: (35.226, 206.534, 6925.0), 1000.0: (41.268, 232.738, 26000.0)}
JANAF_LIQUID = {298.15: (75.351, 69.950, 0.0), 400.0: (76.770, 92.189, 7711.0),
                500.0: (83.694, 109.898, 15659.0)}
# JANAF formation data of H2O(g): T -> (ΔfH, ΔfG) in J/mol
JANAF_FORMATION_GAS = {298.15: (-241826.0, -228582.0), 1000.0: (-247857.0, -192590.0),
                       1100.0: (-248460.0, -187033.0)}


@pytest.mark.parametrize("species", S_298)
def test_standard_entropy_matches_codata(species):
    assert thermo.entropy(species, 298.15) == pytest.approx(S_298[species], abs=0.05)


@pytest.mark.parametrize("species", DFH_298)
def test_enthalpy_reference_is_formation_enthalpy(species):
    assert thermo.enthalpy(species, 298.15) == pytest.approx(DFH_298[species], abs=20.0)


@pytest.mark.parametrize("species, table", [("H2O(g)", JANAF_GAS), ("H2O(l)", JANAF_LIQUID)])
def test_water_properties_match_janaf(species, table):
    h298 = thermo.enthalpy(species, 298.15)
    for T, (cp, s, dh) in table.items():
        assert thermo.heat_capacity(species, T) == pytest.approx(cp, rel=2e-3), T
        assert thermo.entropy(species, T) == pytest.approx(s, abs=0.1), T
        assert thermo.enthalpy(species, T) - h298 == pytest.approx(dh, abs=30.0), T


@pytest.mark.parametrize("species, edge", [("H2", 1000.0), ("O2", 700.0)])
def test_shomate_ranges_join_smoothly(species, edge):
    below, above = edge - 1e-6, edge + 1e-6
    assert thermo.heat_capacity(species, above) == pytest.approx(
        thermo.heat_capacity(species, below), rel=5e-3)
    assert thermo.enthalpy(species, above) == pytest.approx(thermo.enthalpy(species, below), abs=20.0)
    assert thermo.entropy(species, above) == pytest.approx(thermo.entropy(species, below), abs=0.05)


def test_out_of_range_temperature_raises():
    with pytest.raises(ValueError):
        thermo.enthalpy("H2O(l)", 600.0)
    with pytest.raises(ValueError):
        thermo.reaction_gibbs(250.0)


def test_standard_voltages_at_25C():
    assert thermo.reversible_voltage_standard(298.15, "liquid") == pytest.approx(237141 / NF, abs=3e-4)
    assert thermo.thermoneutral_voltage(298.15, "liquid") == pytest.approx(285830 / NF, abs=3e-4)
    assert thermo.reversible_voltage_standard(298.15, "gas") == pytest.approx(228582 / NF, abs=3e-4)
    assert thermo.thermoneutral_voltage(298.15, "gas") == pytest.approx(241826 / NF, abs=3e-4)
    # the textbook values
    assert round(thermo.reversible_voltage_standard(298.15), 3) == 1.229
    assert round(thermo.thermoneutral_voltage(298.15), 3) == 1.481


@pytest.mark.parametrize("T", sorted(JANAF_FORMATION_GAS))
def test_steam_voltages_match_janaf(T):
    dfh, dfg = JANAF_FORMATION_GAS[T]
    assert thermo.reversible_voltage_standard(T, "gas") == pytest.approx(-dfg / NF, abs=1e-3)
    assert thermo.thermoneutral_voltage(T, "gas") == pytest.approx(-dfh / NF, abs=1e-3)


def test_soec_operating_point():
    T = 1073.15
    assert thermo.reversible_voltage_standard(T, "gas") == pytest.approx(0.977, abs=2e-3)
    assert thermo.thermoneutral_voltage(T, "gas") == pytest.approx(1.287, abs=2e-3)


def test_temperature_coefficient_at_25C():
    # -ΔS°/(nF) with ΔS° = 130.680 + 205.152/2 - 69.95 J/(mol K)
    expected = -(130.680 + 205.152 / 2 - 69.95) / NF
    assert thermo.reversible_voltage_slope(298.15) == pytest.approx(expected, rel=1e-3)
    # consistent with a finite difference of E°(T)
    fd = (thermo.reversible_voltage_standard(298.65) - thermo.reversible_voltage_standard(297.65))
    assert fd == pytest.approx(expected, rel=1e-3)


def test_reversible_heat_voltage_is_gap_between_voltages():
    T = np.array([298.15, 333.15, 353.15])
    gap = thermo.thermoneutral_voltage(T) - thermo.reversible_voltage_standard(T)
    assert np.allclose(thermo.reversible_heat_voltage(T), gap, atol=1e-12)
    assert 0.25 < gap[0] < 0.26 and 0.28 < gap[-1] < 0.30


def test_iapws_if97_saturation_line():
    # IF97 verification values (pressures in MPa converted to bar)
    for T, p_mpa in [(300.0, 0.353658941e-2), (500.0, 0.263889776e1), (600.0, 0.123443146e2)]:
        assert thermo.saturation_pressure(T) == pytest.approx(10 * p_mpa, rel=1e-8)
    for p_mpa, T in [(0.1, 0.372755919e3), (1.0, 0.453035632e3), (10.0, 0.584149488e3)]:
        assert thermo.saturation_temperature(10 * p_mpa) == pytest.approx(T, rel=1e-8)


def test_iapws_if97_region1_liquid():
    """Region 1 (liquid water) against the verification values of Table 5 of the revised release: v in m³/kg,
    h and c_p in kJ/kg and kJ/(kg K), at (300 K, 3 MPa), (300 K, 80 MPa) and (500 K, 3 MPa)."""
    table5 = [(300.0, 3.0, 0.100215168e-2, 0.115331273e3, 0.417301218e1),
              (300.0, 80.0, 0.971180894e-3, 0.184142828e3, 0.401008987e1),
              (500.0, 3.0, 0.120241800e-2, 0.975542239e3, 0.465580682e1)]
    for T, p_mpa, v, h, cp in table5:
        assert thermo.water_specific_volume(T, 10 * p_mpa) == pytest.approx(v, rel=1e-8)
        assert thermo.water_enthalpy(T, 10 * p_mpa) == pytest.approx(1e3 * h, rel=1e-8)
        assert thermo.water_heat_capacity_if97(T, 10 * p_mpa) == pytest.approx(1e3 * cp, rel=1e-8)
    # liquid water at 1 bar: IF97 and the NIST Shomate heat capacity agree to 0.1 % at 40-60 °C
    for T in (313.15, 333.15):
        assert thermo.water_heat_capacity_if97(T, 1.0) == pytest.approx(
            thermo.heat_capacity("H2O(l)", T) / 18.01528e-3, rel=1e-3)
    with pytest.raises(ValueError):
        thermo.water_density(400.0, 1.0)  # steam at 1 bar is not region 1


def test_nist_and_iapws_are_mutually_consistent():
    # ΔG_vap(298.15 K) at 1 bar must equal RT ln(p°/p_sat)
    T = 298.15
    dg_vap = thermo.gibbs("H2O(g)", T) - thermo.gibbs("H2O(l)", T)
    assert dg_vap == pytest.approx(R_GAS * T * np.log(1.0 / thermo.saturation_pressure(T)), abs=30.0)
    # the boiling point implied by the Shomate data agrees with IF97 at 1 bar
    assert thermo.shomate_boiling_point() == pytest.approx(thermo.saturation_temperature(1.0), abs=0.5)


def test_phase_change_at_boiling_point():
    t_b = thermo.shomate_boiling_point()
    e_l = thermo.reversible_voltage_standard(t_b, "liquid")
    e_g = thermo.reversible_voltage_standard(t_b, "gas")
    assert abs(e_l - e_g) < 1e-6  # E_rev is continuous (ΔG_vap = 0)
    jump = thermo.thermoneutral_voltage(t_b, "liquid") - thermo.thermoneutral_voltage(t_b, "gas")
    assert jump == pytest.approx(thermo.vaporisation_enthalpy(t_b) / NF, rel=1e-12)
    assert jump == pytest.approx(0.2107, abs=2e-3)  # ΔH_vap ≈ 40.66 kJ/mol


def test_standard_voltages_select_the_stable_phase():
    T = np.array([298.15, 350.0, 400.0, 1000.0])
    e_rev, e_tn = thermo.standard_voltages(T)
    assert e_rev[0] == pytest.approx(thermo.reversible_voltage_standard(298.15, "liquid"))
    assert e_tn[2] == pytest.approx(thermo.thermoneutral_voltage(400.0, "gas"))
    assert e_rev[3] == pytest.approx(thermo.reversible_voltage_standard(1000.0, "gas"))


def test_nernst_pressure_shift():
    T = 353.15
    shift = thermo.reversible_voltage(T, p_h2=30.0) - thermo.reversible_voltage_standard(T)
    assert shift == pytest.approx(R_GAS * T / NF * np.log(30.0), rel=1e-12)
    assert shift == pytest.approx(0.05175, abs=1e-4)
    balanced = thermo.reversible_voltage(T, 30.0, 30.0) - thermo.reversible_voltage_standard(T)
    assert balanced == pytest.approx(1.5 * shift, rel=1e-12)


def test_wet_gas_correction_at_80C_1bar():
    T = 353.15
    correction = thermo.reversible_voltage_cell(T) - thermo.reversible_voltage_standard(T)
    p = 1.0 - thermo.saturation_pressure(T)
    assert correction == pytest.approx(1.5 * R_GAS * T / NF * np.log(p), rel=1e-10)
    assert correction == pytest.approx(-0.01466, abs=1e-4)


def test_saturated_thermoneutral_voltage():
    T = 353.15
    n_v = thermo.vapour_carried(T)
    p_sat = thermo.saturation_pressure(T)
    assert n_v == pytest.approx(1.5 * p_sat / (1.0 - p_sat), rel=1e-12)
    extra = thermo.thermoneutral_voltage_saturated(T) - thermo.thermoneutral_voltage(T)
    assert extra == pytest.approx(n_v * thermo.vaporisation_enthalpy(T) / NF, rel=1e-12)
    # at 30 bar the vapour term almost vanishes
    extra_30 = thermo.thermoneutral_voltage_saturated(T, 30.0, 30.0) - thermo.thermoneutral_voltage(T)
    assert 0 < extra_30 < 0.01


def test_heat_flux_and_regimes():
    e_rev, e_tn = 1.18, 1.48
    assert thermo.heat_flux(1.9, 2.0, e_tn) == pytest.approx(0.84)
    assert thermo.heat_flux(1.3, 0.1, e_tn) < 0
    regimes = thermo.operating_regime([1.1, 1.3, 1.6], e_rev, e_tn)
    assert list(regimes) == ["no electrolysis", "endothermic", "exothermic"]
    assert thermo.operating_regime(1.5, e_rev, e_tn) == "exothermic"


def test_thermoneutral_current_density_interpolates_crossing():
    i = np.array([0.4, 0.0, 0.1, 0.2])  # unsorted on purpose
    V = np.array([1.60, 1.40, 1.45, 1.55])
    # crossing of 1.48 V between 0.1 A/cm2 (1.45 V) and 0.2 A/cm2 (1.55 V)
    assert thermo.thermoneutral_current_density(i, V, 1.48) == pytest.approx(0.13)
    assert np.isnan(thermo.thermoneutral_current_density(i, V, 1.70))  # never reached
    assert np.isnan(thermo.thermoneutral_current_density(i, V, 1.30))  # already above


def test_heat_partition_sums_to_total():
    i = 2.0
    eta = {"activation": 0.30, "ohmic": 0.36, "mass transport": 0.05}
    t_ds_nf = 0.276
    parts = thermo.heat_partition(i, eta, t_ds_nf)
    V = 1.199 + sum(eta.values())
    e_tn = 1.199 + t_ds_nf
    assert parts["total"] == pytest.approx(thermo.heat_flux(V, i, e_tn), rel=1e-12)
    assert parts["reversible"] == pytest.approx(-i * t_ds_nf)


def test_shortcut_formulas():
    T = np.linspace(298.15, 373.15, 16)
    exact = thermo.reversible_voltage_standard(T)
    assert np.max(np.abs(thermo.reversible_voltage_leroy(T) - exact)) < 1e-3
    linear = thermo.reversible_voltage_linear(T)
    assert linear[0] == pytest.approx(exact[0])
    assert np.max(np.abs(linear - exact)) < 5e-3


def test_array_input_returns_array_and_scalar_returns_float():
    T = np.array([300.0, 320.0, 340.0])
    out = thermo.reversible_voltage_standard(T)
    assert isinstance(out, np.ndarray) and out.shape == (3,)
    assert isinstance(thermo.thermoneutral_voltage(300.0), float)
