"""SymPy checks of the ohmic derivations DR-12 and DR-13 (report Appendix A)."""

import sympy as sp


def test_slab_resistance():
    """DR-12: integrating Ohm's law i = -σ dφ/dx across a slab gives Δφ = i L/σ."""
    x, L, sigma, i = sp.symbols("x L sigma i", positive=True)
    phi = sp.Function("phi")
    sol = sp.dsolve(sp.Eq(phi(x).diff(x), -i / sigma), phi(x)).rhs
    assert sp.simplify(sol.subs(x, 0) - sol.subs(x, L) - i * L / sigma) == 0


def test_randles_limits_and_semicircle():
    """DR-12: Z = R_Ω + R_ct/(1 + jω R_ct C): Z(∞) = R_Ω, Z(0) = R_Ω + R_ct, a semicircle
    with its apex at ω = 1/(R_ct C)."""
    w, r0, rct, c = sp.symbols("omega R_Omega R_ct C_dl", positive=True)
    Z = r0 + rct / (1 + sp.I * w * rct * c)
    assert sp.limit(Z, w, sp.oo) == r0
    assert sp.simplify(Z.subs(w, 0) - (r0 + rct)) == 0
    re, im = sp.re(Z), sp.im(Z)
    assert sp.simplify((re - r0 - rct / 2) ** 2 + im**2 - (rct / 2) ** 2) == 0
    assert sp.solve(sp.diff(-im, w), w) == [1 / (rct * c)]


def test_two_electrodes_in_series():
    """DR-12: with two R ∥ C arcs the limits are R_Ω and R_Ω + R_1 + R_2."""
    w, r0, r1, r2, c1, c2 = sp.symbols("omega R_Omega R_1 R_2 C_1 C_2", positive=True)
    Z = r0 + r1 / (1 + sp.I * w * r1 * c1) + r2 / (1 + sp.I * w * r2 * c2)
    assert sp.limit(Z, w, sp.oo) == r0
    assert sp.simplify(Z.subs(w, 0) - (r0 + r1 + r2)) == 0


def test_transmission_line_catalyst_layer():
    """DR-12: u'' = ν² u on 0 <= ξ <= 1 with u'(1) = 0 and u'(0) = -R_CL i gives
    Z = sqrt(R_CL z) coth(sqrt(R_CL/z)); Z -> 0 as z -> 0 and Z -> z + R_CL/3 for R_CL << z."""
    xi, rcl, z, i = sp.symbols("xi R_CL z i", positive=True)
    nu = sp.sqrt(rcl / z)
    u = rcl * i / (nu * sp.sinh(nu)) * sp.cosh(nu * (1 - xi))
    assert sp.simplify(u.diff(xi, 2) - nu**2 * u) == 0
    assert sp.simplify(u.diff(xi).subs(xi, 1)) == 0
    assert sp.simplify(u.diff(xi).subs(xi, 0) + rcl * i) == 0
    Z = u.subs(xi, 0) / i
    target = sp.sqrt(rcl * z) * sp.coth(nu)
    assert sp.simplify((Z - target).rewrite(sp.exp)) == 0
    assert sp.limit(target, z, 0) == 0
    eps = sp.symbols("epsilon", positive=True)  # eps = R_CL/z, so Z = z sqrt(eps) coth(sqrt(eps))
    series = sp.series(z * sp.sqrt(eps) * sp.coth(sp.sqrt(eps)), eps, 0, 2).removeO()
    assert sp.simplify(series - (z + z * eps / 3)) == 0


def test_insulating_sphere_and_maxwell_formula():
    """DR-13: the field around a sphere of conductivity σ_i in σ_m; Maxwell's equivalent
    sphere gives σ_eff = σ 2(1 - φ)/(2 + φ) for insulating inclusions, slope -3/2 at φ = 0."""
    r, th, a, E0 = sp.symbols("r theta a E_0", positive=True)
    s_m, s_i, B, C = sp.symbols("sigma_m sigma_i B C", real=True)
    phi_in = -C * r * sp.cos(th)
    phi_out = -E0 * (r + B / r**2) * sp.cos(th)
    laplace = (sp.diff(r**2 * sp.diff(phi_out, r), r) / r**2
               + sp.diff(sp.sin(th) * sp.diff(phi_out, th), th) / (r**2 * sp.sin(th)))
    assert sp.simplify(laplace) == 0
    conditions = [sp.Eq(phi_in.subs(r, a), phi_out.subs(r, a)),
                  sp.Eq(s_i * sp.diff(phi_in, r).subs(r, a), s_m * sp.diff(phi_out, r).subs(r, a))]
    sol = sp.solve(conditions, [B, C], dict=True)[0]
    assert sp.simplify(sol[B] - a**3 * (s_m - s_i) / (s_i + 2 * s_m)) == 0
    assert sp.simplify(sol[B].subs(s_i, 0) - a**3 / 2) == 0
    s, s_eff, f = sp.symbols("sigma sigma_eff phi", positive=True)
    # equivalent sphere of radius R with σ_eff has B = R³ (σ - σ_eff)/(σ_eff + 2σ) = φ R³/2
    maxwell = sp.solve(sp.Eq((s - s_eff) / (s_eff + 2 * s), f / 2), s_eff)[0]
    assert sp.simplify(maxwell - s * 2 * (1 - f) / (2 + f)) == 0
    assert sp.diff(maxwell / s, f).subs(f, 0) == sp.Rational(-3, 2)


def test_bruggeman_differential_scheme_and_macmullin_number():
    """DR-13: dσ/σ = -(3/2) dφ/(1 - φ) is solved by σ0 (1 - φ)^(3/2); N_M = ε^(-3/2), τ = ε^(-1/2)."""
    f, s0, eps = sp.symbols("phi sigma_0 epsilon", positive=True)
    sigma = s0 * (1 - f) ** sp.Rational(3, 2)
    assert sp.simplify(sp.diff(sigma, f) + sp.Rational(3, 2) * sigma / (1 - f)) == 0
    assert sigma.subs(f, 0) == s0
    n_m = s0 / sigma.subs(f, 1 - eps)
    assert sp.simplify(n_m - eps ** sp.Rational(-3, 2)) == 0
    assert sp.simplify(n_m * eps - eps ** sp.Rational(-1, 2)) == 0  # tortuosity factor τ = N_M ε


def test_springer_temperature_dependence():
    """DR-13: d ln σ / d(1/T) = -E_a/R for the Springer correlation at constant λ."""
    lam, ea_r, u = sp.symbols("lambda E u", positive=True)  # u = 1/T
    sigma = ((sp.Rational(5139, 10**6) * lam - sp.Rational(326, 10**5))
             * sp.exp(ea_r * (sp.Rational(1, 303) - u)))
    assert sp.simplify(sp.diff(sp.log(sigma), u) + ea_r) == 0
