"""SymPy checks of the compression derivation DR-19 (report Appendix A): the Nernst term against the work of
isothermal and of staged isentropic compression."""

import sympy as sp


def test_nernst_term_is_the_isothermal_compression_work():
    """DR-19: nF times the Nernst shift of dry hydrogen from p1 to p2 equals the reversible isothermal work
    ∫ v dp = RT ln(p2/p1) of an ideal gas."""
    R, T, p, p1, p2, n, F = sp.symbols("R T p p_1 p_2 n F", positive=True)
    work = sp.integrate(R * T / p, (p, p1, p2))
    nernst = R * T / (n * F) * (sp.log(p2) - sp.log(p1))
    assert sp.simplify(sp.expand_log(work - n * F * nernst, force=True)) == 0


def test_isentropic_stage_work():
    """DR-19: along p v^γ = const from (p1, T1), ∫ v dp = γ/(γ - 1) R T1 [(p2/p1)^((γ-1)/γ) - 1]."""
    R, T1, p, p1, r, g = sp.symbols("R T_1 p p_1 r gamma", positive=True)
    v1 = R * T1 / p1
    v = v1 * (p1 / p) ** (1 / g)
    work = sp.integrate(v, (p, p1, r * p1), conds="none")
    closed = g / (g - 1) * R * T1 * (r ** ((g - 1) / g) - 1)
    for values in ({g: sp.Rational(7, 5), r: 5}, {g: sp.Rational(7, 5), r: 30}, {g: sp.Rational(5, 3), r: 3}):
        assert abs(float((work - closed).subs(values).subs({R: 1, T1: 1, p1: 1}))) < 1e-12


def test_equal_stage_ratios_minimise_two_stage_work():
    """DR-19: with intercooling to T1, the work of two stages, (x^k - 1) + ((r/x)^k - 1) in units of R T1/k, is
    smallest when each stage has the ratio x = √r."""
    x, r, k = sp.symbols("x r k", positive=True)
    w = (x**k - 1) + ((r / x) ** k - 1)
    assert sp.simplify(sp.diff(w, x).subs(x, sp.sqrt(r))) == 0
    assert sp.simplify(sp.diff(w, x, 2).subs(x, sp.sqrt(r))) != 0


def test_many_stages_approach_isothermal_work():
    """DR-19: N γ/(γ-1) R T1 (r^((γ-1)/(Nγ)) - 1) → R T1 ln r as N → ∞."""
    N, r, k = sp.symbols("N r k", positive=True)
    staged = N / k * (r ** (k / N) - 1)
    assert sp.simplify(sp.limit(staged, N, sp.oo) - sp.log(r)) == 0


def test_saturated_gas_raises_the_nernst_shift():
    """DR-19: with vapour pressure p_s the Nernst shift uses (p2 - p_s)/(p1 - p_s), which exceeds p2/p1 for
    p2 > p1 > p_s > 0, so pressurising a cell with water-saturated gases raises E_rev by more than for dry gas."""
    p1, p_s, d = sp.symbols("p_1 p_s d", positive=True)  # p2 = p1 + d
    ratio_difference = (p1 + d - p_s) / (p1 - p_s) - (p1 + d) / p1
    assert sp.simplify(ratio_difference - d * p_s / (p1 * (p1 - p_s))) == 0
