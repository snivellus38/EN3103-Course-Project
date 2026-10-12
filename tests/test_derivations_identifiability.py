"""SymPy checks of the structural identifiability results DR-17 (report Appendix A, ID-1)."""

import sympy as sp

i, f = sp.symbols("i f", positive=True)  # current density; f = F/(RT)
L = sp.log(i)


def _coefficients_in(sensitivity, basis):
    """Coefficients of a sensitivity function in a basis of functions of i, or None if it is not
    a combination of them."""
    c = sp.symbols(f"c0:{len(basis)}")
    residual = sp.expand(sensitivity - sum(ck * b for ck, b in zip(c, basis)))
    sol = sp.solve(sp.Poly(residual, *[b for b in basis if b != 1]).coeffs(), c, dict=True)
    return [sp.simplify(sol[0].get(ck, ck)) for ck in c] if sol else None


def test_two_tafel_terms_collapse_into_one():
    """(a) b_a log10(i/i0a) + b_c log10(i/i0c): all four sensitivities lie in span{1, ln i}, so
    only B = b_a + b_c and C = b_a ln i0a + b_c ln i0c are identifiable."""
    ba, bc, la, lc = sp.symbols("b_a b_c l_a l_c", real=True)  # l = ln i0
    V = (ba * (L - la) + bc * (L - lc)) / sp.log(10)
    M = sp.Matrix([_coefficients_in(sp.diff(V, p), [1, L]) for p in (ba, bc, la, lc)])
    assert M.rank() == 2
    B, C = ba + bc, ba * la + bc * lc
    assert sp.simplify(V - (B * L - C) / sp.log(10)) == 0


def test_extrapolated_intercept_variance():
    """(b) For the least-squares line a + b x (covariance σ²(AᵀA)⁻¹), the abscissa x0 = -a/b has
    Var(x0) = (σ²/b²)[1/n + (x0 - x̄)²/S_xx] by the delta method."""
    n, sx, sxx2, sigma, b, x0 = sp.symbols("n S_x S_xx2 sigma b x_0", positive=True)
    AtA = sp.Matrix([[n, sx], [sx, sxx2]])
    C = sigma**2 * AtA.inv()
    a = -b * x0
    g = sp.Matrix([-1 / b, a / b**2])  # gradient of -a/b with respect to (a, b)
    var = (g.T * C * g)[0]
    xbar, Sxx = sx / n, sxx2 - sx**2 / n
    assert sp.simplify(var - sigma**2 / b**2 * (1 / n + (x0 - xbar) ** 2 / Sxx)) == 0


def test_linear_kinetics_are_confounded_with_the_ohmic_resistance():
    """(c) Near equilibrium η = i/[(α_a + α_c) f i0]: the sensitivities to i0, α_a, α_c and R_Ω are
    all proportional to i, so only R_Ω + R_ct, R_ct = 1/[(α_a + α_c) f i0], is identifiable."""
    R, i0, aa, ac = sp.symbols("R_Omega i_0 alpha_a alpha_c", positive=True)
    V = R * i + i / ((aa + ac) * f * i0)
    for p in (R, i0, aa, ac):
        assert sp.simplify(sp.diff(V, p) / i).free_symbols.isdisjoint({i})
    assert sp.simplify(V - (R + 1 / ((aa + ac) * f * i0)) * i) == 0


def test_near_linear_mass_transport_is_confounded_with_the_ohmic_resistance():
    """(d) R_Ω i + (s/q) ln(1 ± q i): as q -> 0 the sensitivities to R_Ω and s coincide (only R_Ω + s
    is identifiable), and R_Ω and s separate only through the curvature, ∂V/∂q -> ∓ s i²/2."""
    R, s, q = sp.symbols("R_Omega s q", positive=True)
    for eta, sign in ((s / q * sp.log(1 + q * i), -1), (-s / q * sp.log(1 - q * i), 1)):
        V = R * i + eta
        assert sp.limit(sp.diff(V, s) - sp.diff(V, R), q, 0) == 0
        assert sp.simplify(sp.limit(sp.diff(V, q), q, 0) - sign * s * i**2 / 2) == 0


def test_supersaturation_becomes_a_tafel_term():
    """(e) For i >> i* the term c ln(1 + i/i*) approaches c ln i - c ln i*: its sensitivities tend
    to those of a Tafel slope and intercept, so it cannot be separated from the kinetics."""
    c, istar = sp.symbols("c i_star", positive=True)
    term = c * sp.log(1 + i / istar)
    assert sp.limit(term - (c * L - c * sp.log(istar)), i, sp.oo) == 0
    assert sp.limit(sp.diff(term, c) - (L - sp.log(istar)), i, sp.oo) == 0
    assert sp.limit(istar * sp.diff(term, istar), i, sp.oo) == -c


def test_collinearity_index_of_two_columns():
    """γ = 1/sqrt(λ_min) for two unit columns with cosine r: λ = 1 ± r, so γ = 1/sqrt(1 - |r|)."""
    r = sp.symbols("r", positive=True)
    lam = sp.Matrix([[1, r], [r, 1]]).eigenvals()
    assert set(lam) == {1 - r, 1 + r}
