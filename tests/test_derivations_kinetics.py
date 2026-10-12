"""SymPy checks of the kinetic derivations DR-08 to DR-11 (report Appendix A)."""

import sympy as sp

f, eta, i0 = sp.symbols("f eta i_0", positive=True)  # f = F/(RT)


def test_butler_volmer_from_transition_state_theory():
    """DR-08: rate constants with potential-dependent activation free energies give the Nernst
    equation at equilibrium and the Butler-Volmer equation with alpha_a = 1 - beta, alpha_c = beta."""
    F, k0, E, E0 = sp.symbols("F k_0 E E0", positive=True)
    beta = sp.symbols("beta", positive=True)
    lox, lred = sp.symbols("l_ox l_red", real=True)  # concentrations as exponentials, so that
    c_ox, c_red = sp.exp(lox), sp.exp(lred)  # their logarithms simplify
    k_a = k0 * sp.exp((1 - beta) * f * (E - E0))  # oxidation (anodic)
    k_c = k0 * sp.exp(-beta * f * (E - E0))  # reduction (cathodic)
    i = F * (k_a * c_red - k_c * c_ox)
    E_eq = E0 + sp.log(c_ox / c_red) / f
    assert sp.simplify(i.subs(E, E_eq)) == 0  # Nernst equation at zero net current
    i_0 = sp.simplify(F * k_a.subs(E, E_eq) * c_red)
    assert sp.simplify(i_0 - F * k0 * c_ox ** (1 - beta) * c_red**beta) == 0
    bv = i_0 * (sp.exp((1 - beta) * f * eta) - sp.exp(-beta * f * eta))
    assert sp.simplify(sp.expand(i.subs(E, E_eq + eta) - bv)) == 0


def test_butler_volmer_limits_and_asinh_form():
    """DR-09: slope at eta = 0, Tafel limit at large eta, exact asinh form for alpha_a = alpha_c."""
    aa, ac, a = sp.symbols("alpha_a alpha_c alpha", positive=True)
    i = i0 * (sp.exp(aa * f * eta) - sp.exp(-ac * f * eta))
    assert sp.simplify(sp.diff(i, eta).subs(eta, 0) - i0 * (aa + ac) * f) == 0  # 1/R_ct
    assert sp.limit(i * sp.exp(-aa * f * eta), eta, sp.oo) == i0  # back reaction vanishes
    ii = sp.symbols("i", positive=True)
    eta_asinh = sp.asinh(ii / (2 * i0)).rewrite(sp.log) / (a * f)
    sym = i0 * (sp.exp(a * f * eta_asinh) - sp.exp(-a * f * eta_asinh))
    assert sp.simplify(sym - ii) == 0


def test_tafel_slopes_of_sequential_mechanisms():
    """DR-10: with the preceding one-electron steps in quasi-equilibrium and low coverage, the
    rate goes as exp[(n + beta) f E] (electrochemical RDS) or exp(n f E) (chemical RDS)."""
    E, beta, K, k = sp.symbols("E beta K k", positive=True)
    theta = K * sp.exp(f * E)  # coverage of the first intermediate, Langmuir at low coverage
    cases = {
        "first step rate-determining": (k * sp.exp(beta * f * E), beta),
        "second step rate-determining": (k * theta * sp.exp(beta * f * E), 1 + beta),
        "chemical step after two electrons": (k * theta**2, 2),  # e.g. Volmer-Tafel for the HER
    }
    for name, (rate, alpha) in cases.items():
        assert sp.simplify(sp.diff(sp.log(rate), E) - alpha * f) == 0, name
    # at full coverage the second-step mechanism reverts to the first-step slope
    theta_l = K * sp.exp(f * E) / (1 + K * sp.exp(f * E))
    slope = sp.simplify(sp.diff(sp.log(k * theta_l * sp.exp(beta * f * E)), E))
    assert sp.limit(slope, K, sp.oo) == beta * f
    assert sp.limit(slope, K, 0) == (1 + beta) * f


def test_arrhenius_and_tafel_slope_temperature_dependence():
    """DR-11: d ln i0/d(1/T) = -E_a/R for an Arrhenius law; with the transition-state prefactor
    k_B T/h the apparent activation energy is dH + RT; b = ln(10) RT/(alpha F) scales with T."""
    T, R, Ea, A, dH, F, alpha = sp.symbols("T R E_a A Delta_H F alpha", positive=True)
    u = sp.symbols("u", positive=True)  # u = 1/T
    ln_i0 = sp.log(A) - Ea * u / R
    assert sp.diff(ln_i0, u) == -Ea / R
    ln_i0_tst = sp.log(A / u) - dH * u / R  # prefactor proportional to T = 1/u
    assert sp.simplify(-R * sp.diff(ln_i0_tst, u) - (dH + R / u)) == 0
    b = sp.log(10) * R * T / (alpha * F)
    assert sp.simplify(b.subs(T, 2 * T) / b - 2) == 0
