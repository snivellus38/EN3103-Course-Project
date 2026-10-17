"""SymPy checks of the estimation and uncertainty results DR-18 (report Appendix A)."""

import sympy as sp


def test_gauss_newton_step_solves_a_linear_model():
    """For a model linear in its parameters, one Gauss-Newton step from any start reaches the
    least-squares solution (XᵀX)⁻¹Xᵀy."""
    x1, x2, x3, y1, y2, y3, b0, b1 = sp.symbols("x1 x2 x3 y1 y2 y3 b0 b1", real=True)
    X = sp.Matrix([[1, x1], [1, x2], [1, x3]])
    y = sp.Matrix([y1, y2, y3])
    beta = sp.Matrix([b0, b1])
    r = y - X * beta
    J = -X  # dr/dbeta
    step = -(J.T * J).inv() * J.T * r
    ls = (X.T * X).inv() * X.T * y
    assert sp.simplify(beta + step - ls) == sp.zeros(2, 1)


def test_profile_of_a_linear_model_is_the_t_interval():
    """S(β) = S_min + (β - β̂)ᵀ M (β - β̂) with M = XᵀX; minimising over β2 at fixed β1 leaves
    (β1 - β̂1)²/(M⁻¹)₁₁, so S(β1) <= S_min [1 + F(1, ν)/ν] is |β1 - β̂1| <= sqrt(F) s sqrt((M⁻¹)₁₁),
    the t interval because F(1, ν) = t(ν)²."""
    a, c, d = sp.symbols("a c d", positive=True)  # M = [[a, c], [c, d]], positive definite
    u, v = sp.symbols("u v", real=True)  # u = β1 - β̂1, v = β2 - β̂2
    M = sp.Matrix([[a, c], [c, d]])
    q = (sp.Matrix([[u, v]]) * M * sp.Matrix([u, v]))[0]
    v_opt = sp.solve(sp.diff(q, v), v)[0]
    profiled = sp.simplify(q.subs(v, v_opt))
    assert sp.simplify(profiled - u**2 / M.inv()[0, 0]) == 0


def test_profile_of_a_linear_function_and_its_penalty_form():
    """DR-18: with S(β) = S_min + vᵀMv, v = β - β̂, minimising over v subject to gᵀv = d (the derived
    quantity gᵀβ fixed at gᵀβ̂ + d) leaves S_min + d²/(gᵀM⁻¹g), the delta-method t interval; the
    quadratic penalty w(gᵀv - d)² instead of the constraint leaves S_min + d²/(gᵀM⁻¹g + 1/w)."""
    a, c, e = sp.symbols("a c e", positive=True)  # M = [[a, c], [c, e]]
    g1, g2, d, lam, w = sp.symbols("g1 g2 d lambda w", real=True)
    v1, v2 = sp.symbols("v1 v2", real=True)
    M = sp.Matrix([[a, c], [c, e]])
    g = sp.Matrix([g1, g2])
    v = sp.Matrix([v1, v2])
    q = (v.T * M * v)[0]
    gMg = (g.T * M.inv() * g)[0]
    # constrained minimum by a Lagrange multiplier
    lagrange = q - lam * ((g.T * v)[0] - d)
    sol = sp.solve([sp.diff(lagrange, v1), sp.diff(lagrange, v2), (g.T * v)[0] - d], [v1, v2, lam], dict=True)[0]
    assert sp.simplify(q.subs(sol) - d**2 / gMg) == 0
    # penalised minimum
    penalised = q + w * ((g.T * v)[0] - d) ** 2
    sol = sp.solve([sp.diff(penalised, v1), sp.diff(penalised, v2)], [v1, v2], dict=True)[0]
    assert sp.simplify(penalised.subs(sol) - d**2 / (gMg + 1 / w)) == 0


def test_delta_method_is_exact_for_linear_functions():
    """Var(gᵀθ) = gᵀ C g for any covariance C; the delta method linearises g(θ) to this form."""
    g1, g2, c11, c12, c22 = sp.symbols("g1 g2 c11 c12 c22", real=True)
    t1, t2 = sp.symbols("t1 t2", real=True)
    C = sp.Matrix([[c11, c12], [c12, c22]])
    g = sp.Matrix([g1, g2])
    # variance of g1 t1 + g2 t2 from the bilinearity of the covariance
    var = g1**2 * c11 + 2 * g1 * g2 * c12 + g2**2 * c22
    assert sp.expand((g.T * C * g)[0] - var) == 0
    f = t1 / t2  # e.g. a prefactor R_mt i_c = s/q
    grad = sp.Matrix([sp.diff(f, t1), sp.diff(f, t2)])
    assert sp.simplify(grad - sp.Matrix([1 / t2, -t1 / t2**2])) == sp.zeros(2, 1)


def test_arrhenius_law_in_log10_form():
    """log10 i0 = log10 i0,ref - E_a/(R ln 10) (1/T - 1/T_ref) is the Arrhenius law of DR-11, and
    with a constant transfer coefficient b = ln(10) RT/(αF) the Tafel term
    b (log10 i - log10 i0) is linear in 1/α, ln(i0,ref)/α and E_a/α."""
    i, i0r, Ea, R, T, Tr, F, alpha = sp.symbols("i i0r E_a R T T_r F alpha", positive=True)
    log10_i0 = sp.log(i0r, 10) - Ea / (R * sp.log(10)) * (1 / T - 1 / Tr)
    arrhenius = i0r * sp.exp(-Ea / R * (1 / T - 1 / Tr))
    assert sp.simplify(10**log10_i0 - arrhenius) == 0
    b = sp.log(10) * R * T / (alpha * F)
    term = sp.expand(sp.expand_log(b * (sp.log(i, 10) - log10_i0), force=True))
    # coefficients of the three linear parameters
    k1, k2, k3 = sp.symbols("k1 k2 k3")
    linear = k1 * R * T / F * sp.log(i) - k2 * R * T / F + k3 * (1 - T / Tr) / F
    sol = {k1: 1 / alpha, k2: sp.log(i0r) / alpha, k3: Ea / alpha}
    assert sp.simplify(term - linear.subs(sol)) == 0
