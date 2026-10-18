"""SymPy checks of the efficiency derivations DR-15 and DR-16 (report Appendix A)."""

import sympy as sp


def test_specific_consumption_from_faradays_law():
    """DR-15: SEC = P/ṁ with P = N V I and ṁ = M N η_F I/(nF) gives nFV/(η_F M)."""
    N, V, I, M, n, F, eta_F = sp.symbols("N V I M n F eta_F", positive=True)
    P = N * V * I
    m_dot = M * N * eta_F * I / (n * F)
    assert sp.simplify(P / m_dot - n * F * V / (eta_F * M)) == 0
    # the constant in kWh/(kg V) with CODATA F and the IUPAC molar mass of H2 (kg/mol)
    c = 2 * sp.Rational("96485.33212") / (sp.Rational("2.01588e-3") * 3600000)
    assert abs(float(c) - 26.5904) < 1e-4
    assert abs(float(c * sp.Rational("1.8")) - 47.86) < 0.01


def test_normal_volume_consumption():
    """DR-15: per normal cubic metre, nFV/(η_F V_m) with V_m = R T_N/p_N."""
    n, F, V, eta_F, R, T_N, p_N, M = sp.symbols("n F V eta_F R T_N p_N M", positive=True)
    V_m = R * T_N / p_N
    sec_kg = n * F * V / (eta_F * M)
    nm3_per_kg = V_m / M  # 1/M moles per kg, each of volume V_m
    assert sp.simplify(sec_kg / nm3_per_kg - n * F * V / (eta_F * V_m)) == 0


def test_stack_balances():
    """DR-15: A = P/(V i); ṁ = P/SEC; heat Q = I_tot (V - E_tn) = P (1 - E_tn/V); ṁ_c = Q/(c_p ΔT)."""
    P, V, i, E_tn, n, F, M, eta_F = sp.symbols("P V i E_tn n F M eta_F", positive=True)
    A = P / (V * i)
    I_tot = i * A
    m_dot = M * eta_F * I_tot / (n * F)
    assert sp.simplify(m_dot - P / (n * F * V / (eta_F * M))) == 0
    Q = I_tot * (V - E_tn)
    assert sp.simplify(Q - P * (1 - E_tn / V)) == 0


def test_shares_of_the_electrical_work():
    """DR-16: V/η_F = E_rev + Σ η_k + V(1 - η_F)/η_F; dividing by V/η_F, the exergy efficiency,
    the points of each loss and 100(1 - η_F) add up to 100."""
    E_rev, eta_F = sp.symbols("E_rev eta_F", positive=True)
    etas = sp.symbols("eta_ohm eta_act eta_mt", positive=True)
    V = E_rev + sum(etas)
    v_F = V * (1 - eta_F) / eta_F
    assert sp.simplify(E_rev + sum(etas) + v_F - V / eta_F) == 0
    shares = [x / (V / eta_F) for x in (E_rev, *etas, v_F)]
    assert sp.simplify(sum(shares) - 1) == 0
    assert sp.simplify(shares[0] - eta_F * E_rev / V) == 0  # exergy efficiency
    assert sp.simplify(shares[-1] - (1 - eta_F)) == 0


def test_heating_value_and_exergy_efficiencies():
    """DR-16: η_HHV = η_F E_HHV/V = HHV/SEC; η_HHV - η_ex = η_F (E_HHV - E_rev)/V."""
    n, F, M, V, eta_F, E_HHV, E_rev = sp.symbols("n F M V eta_F E_HHV E_rev", positive=True)
    HHV = n * F * E_HHV / M  # per kg
    SEC = n * F * V / (eta_F * M)
    eta_HHV = eta_F * E_HHV / V
    assert sp.simplify(eta_HHV - HHV / SEC) == 0
    assert sp.simplify(eta_HHV - eta_F * E_rev / V - eta_F * (E_HHV - E_rev) / V) == 0


def test_faradaic_efficiency_with_oxygen_permeation():
    """DR-16: each permeating O2 consumes two H2, so the lost hydrogen J_H2 + 2 J_O2 corresponds to
    the current density 2F J_H2 + 4F J_O2 = i_H2 + i_O2."""
    F, J_h2, J_o2, i = sp.symbols("F J_H2 J_O2 i", positive=True)
    lost = J_h2 + 2 * J_o2  # mol H2 per area and time
    produced = i / (2 * F)
    eta_F = (produced - lost) / produced
    i_h2, i_o2 = 2 * F * J_h2, 4 * F * J_o2
    assert sp.simplify(eta_F - (1 - (i_h2 + i_o2) / i)) == 0


def test_rectangular_bound_of_the_faradaic_efficiency():
    """DR-16: for i_x uniform on [0, a], η_F = 1 - i_x/i has mean 1 - a/(2i) and variance a²/(12 i²)."""
    x, a, i = sp.symbols("x a i", positive=True)
    pdf = 1 / a
    mean = sp.integrate((1 - x / i) * pdf, (x, 0, a))
    var = sp.integrate((1 - x / i - mean) ** 2 * pdf, (x, 0, a))
    assert sp.simplify(mean - (1 - a / (2 * i))) == 0
    assert sp.simplify(var - a**2 / (12 * i**2)) == 0
