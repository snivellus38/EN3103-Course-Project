"""SymPy checks of the thermodynamic derivations DR-01 to DR-07 (report Appendix A)."""

import sympy as sp


def test_shomate_enthalpy_and_entropy_integrate_heat_capacity():
    """DR-03: d(1000 H)/dT = Cp and dS/dT = Cp/T for the Shomate forms (t = T/1000)."""
    T = sp.symbols("T", positive=True)
    A, B, C, D, E, F, G = sp.symbols("A B C D E F G")
    t = T / 1000
    cp = A + B * t + C * t**2 + D * t**3 + E / t**2
    h_kj = A * t + B * t**2 / 2 + C * t**3 / 3 + D * t**4 / 4 - E / t + F
    s = A * sp.log(t) + B * t + C * t**2 / 2 + D * t**3 / 3 - E / (2 * t**2) + G
    assert sp.simplify(sp.diff(1000 * h_kj, T) - cp) == 0
    assert sp.simplify(sp.diff(s, T) - cp / T) == 0


def test_gibbs_helmholtz_and_temperature_coefficient():
    """DR-03: with dH/dT = Cp and dS/dT = Cp/T, d(G/T)/dT = -H/T^2 and dG/dT = -S."""
    T, n, F = sp.symbols("T n F", positive=True)
    H, S = sp.Function("H")(T), sp.Function("S")(T)
    cp = sp.Function("C_p")(T)
    G = H - T * S
    subs = {sp.Derivative(H, T): cp, sp.Derivative(S, T): cp / T}
    assert sp.simplify(sp.diff(G / T, T).subs(subs) + H / T**2) == 0
    dG = sp.diff(G, T).subs(subs)
    assert sp.simplify(dG + S) == 0
    E_rev = G / (n * F)
    assert sp.simplify(sp.diff(E_rev, T).subs(subs) + S / (n * F)) == 0


def test_minimum_work_and_heat_balance():
    """DR-01/DR-02: first law Q + W = ΔH, second law Q = TΔS - T S_gen."""
    T, dH, dS, S_gen, n, F, V = sp.symbols("T Delta_H Delta_S S_gen n F V", real=True)
    Q = T * dS - T * S_gen
    W = dH - Q
    assert sp.simplify(W - ((dH - T * dS) + T * S_gen)) == 0  # W = ΔG + T S_gen >= ΔG
    # heat released by the cell when W = nFV
    q_released = -(dH - n * F * V)
    E_tn = dH / (n * F)
    assert sp.simplify(q_released - n * F * (V - E_tn)) == 0


def test_nernst_equation_from_chemical_potentials():
    """DR-04: ΔG = ΔG° + RT ln(a_H2 a_O2^(1/2) / a_H2O)."""
    R, T, n, F = sp.symbols("R T n F", positive=True)
    mu0_h2, mu0_o2, mu0_w = sp.symbols("mu0_H2 mu0_O2 mu0_W", real=True)
    a_h2, a_o2, a_w = sp.symbols("a_H2 a_O2 a_W", positive=True)
    mu = lambda mu0, a: mu0 + R * T * sp.log(a)  # noqa: E731
    dG = mu(mu0_h2, a_h2) + sp.Rational(1, 2) * mu(mu0_o2, a_o2) - mu(mu0_w, a_w)
    dG0 = mu0_h2 + sp.Rational(1, 2) * mu0_o2 - mu0_w
    E = dG / (n * F)
    E_nernst = dG0 / (n * F) + R * T / (n * F) * sp.log(a_h2 * sp.sqrt(a_o2) / a_w)
    assert sp.simplify(sp.expand_log(E - E_nernst, force=True)) == 0


def test_saturated_thermoneutral_voltage_energy_balance():
    """DR-06: liquid in at T, H2 + 1/2 O2 + n_v H2O(g) out at T, Q = 0."""
    n, F, h_h2, h_o2, h_l, h_g, n_v = sp.symbols("n F h_H2 h_O2 h_l h_g n_v", real=True)
    W = (h_h2 + h_o2 / 2 + n_v * h_g) - (1 + n_v) * h_l  # energy balance with Q = 0
    dH = h_h2 + h_o2 / 2 - h_l
    dH_vap = h_g - h_l
    assert sp.simplify(W / (n * F) - (dH + n_v * dH_vap) / (n * F)) == 0


def test_heat_partition_identity():
    """DR-07: q = i (V - E_tn) = i Σ η_k - i TΔS/(nF), with V = E_rev + Σ η_k."""
    i, T, n, F, dH, dS = sp.symbols("i T n F Delta_H Delta_S", real=True)
    etas = sp.symbols("eta_act eta_ohm eta_mt", real=True)
    E_rev = (dH - T * dS) / (n * F)
    E_tn = dH / (n * F)
    V = E_rev + sum(etas)
    q = i * (V - E_tn)
    assert sp.simplify(q - (i * sum(etas) - i * T * dS / (n * F))) == 0
