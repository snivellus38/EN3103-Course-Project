"""SymPy checks of the mass-transport derivation DR-14 (report Appendix A)."""

import sympy as sp

f, z, D, delta, F = sp.symbols("f z D delta F", positive=True)  # f = F/(RT)
i, cb, i0, alpha, gamma = sp.symbols("i c_b i_0 alpha gamma", positive=True)


def test_nernst_diffusion_layer():
    """Steady 1-D diffusion without reaction gives a linear profile; Faraday's law at the surface
    gives c_s/c_b = 1 - i/i_L for a consumed and 1 + i/i* for a produced species, with
    i_L = i* = zFDc_b/δ."""
    x, cs = sp.symbols("x c_s", positive=True)
    c = sp.Function("c")
    profile = sp.dsolve(sp.Eq(c(x).diff(x, 2), 0), c(x), ics={c(0): cs, c(delta): cb}).rhs
    assert sp.simplify(profile.diff(x, 2)) == 0
    flux_to_bulk = -D * profile.diff(x)  # molar flux in +x, away from the electrode
    i_char = z * F * D * cb / delta
    consumed = sp.solve(sp.Eq(-flux_to_bulk, i / (z * F)), cs)[0]  # reactant flows towards x = 0
    produced = sp.solve(sp.Eq(flux_to_bulk, i / (z * F)), cs)[0]
    assert sp.simplify(consumed / cb - (1 - i / i_char)) == 0
    assert sp.simplify(produced / cb - (1 + i / i_char)) == 0


def _total_overpotential(ratio, nu, order):
    """η relative to the bulk equilibrium potential for Tafel kinetics on the surface:
    Nernst shift (ν/zf) ln(c_s/c_b) plus η_s = (1/αf) ln[i/i0(c_s)], i0(c_s) = i0 (c_s/c_b)^γ."""
    nernst = nu / (z * f) * sp.log(ratio)
    surface = sp.log(i / (i0 * ratio**order)) / (alpha * f)
    return nernst + surface


def test_depletion_overpotential():
    """DR-14a: η_dep = (1/f)(1/z + γ/α) ln[i_L/(i_L - i)] on top of the Tafel line."""
    iL = sp.symbols("i_L", positive=True)
    ratio = 1 - i / iL
    eta = _total_overpotential(ratio, -1, gamma)  # reactant: ν = -1 per z electrons
    extra = sp.expand_log(eta - sp.log(i / i0) / (alpha * f), force=True)
    target = (1 / z + gamma / alpha) / f * sp.log(iL / (iL - i))
    assert sp.simplify(sp.expand_log(extra - target, force=True)) == 0


def test_supersaturation_overpotential():
    """DR-14b: η_ss = (1/f)(1/z - γ_P/α) ln(1 + i/i*); for γ_P = 0 the Nernst shift (1/zf) ln(1 + i/i*),
    whose slope at i >> i* is ln(10)/(zf) per decade."""
    istar = sp.symbols("i_star", positive=True)
    ratio = 1 + i / istar
    eta = _total_overpotential(ratio, 1, gamma)
    extra = eta - sp.log(i / i0) / (alpha * f)
    target = (1 / z - gamma / alpha) / f * sp.log(1 + i / istar)
    assert sp.simplify(sp.expand_log(extra - target, force=True)) == 0
    nernst = sp.log(1 + i / istar) / (z * f)
    assert sp.limit(sp.diff(nernst, i) * i * sp.log(10), i, sp.oo) == sp.log(10) / (z * f)


def test_single_step_reaction_reduces_to_current_overpotential_equation():
    """For one electron (z = 1) and a single step, i0 ∝ c_R^(α_c) c_O^(α_a) with α_a + α_c = 1:
    depletion costs (1/α_a f) ln(c_b/c_s), the Tafel limit of the current-overpotential equation
    i = i0 (c_R,s/c_R,b) exp(α_a f η), and product accumulation costs nothing."""
    aa = sp.symbols("alpha_a", positive=True)
    istar, eta, w = sp.symbols("i_star eta w", positive=True)
    iL = i + w  # i < i_L keeps every logarithm real
    one_step = {alpha: aa, z: 1}
    tafel = sp.log(i / i0) / (aa * f)
    dep = _total_overpotential(1 - i / iL, -1, 1 - aa).subs(one_step) - tafel  # γ_R = α_c = 1 - α_a
    assert sp.simplify(sp.expand_log(dep - sp.log(iL / (iL - i)) / (aa * f), force=True)) == 0
    sup = _total_overpotential(1 + i / istar, 1, aa).subs(one_step) - tafel  # γ_P = α_a
    assert sp.simplify(sp.expand_log(sup, force=True)) == 0
    # current-overpotential equation in the Tafel limit, solved for η
    eta_bf = sp.solve(sp.Eq(i, i0 * (1 - i / iL) * sp.exp(aa * f * eta)), eta)[0]
    assert sp.simplify(sp.expand_log(eta_bf - tafel - sp.log(iL / (iL - i)) / (aa * f), force=True)) == 0


def test_bubble_coverage():
    """DR-14c: the free area carries i/(1 - θ_b): η_bub = (1/αf) ln[1/(1 - θ_b)]; θ_b = i/i_θ gives
    the pole form, θ_b = i/(i + i_θ) the saturating form, both with prefactor 1/(αf)."""
    theta, ith = sp.symbols("theta i_theta", positive=True)
    tafel = sp.log(i / i0) / (alpha * f)
    eta = sp.log(i / ((1 - theta) * i0)) / (alpha * f)
    assert sp.simplify(sp.expand_log(eta - tafel + sp.log(1 - theta) / (alpha * f), force=True)) == 0
    bub = -sp.log(1 - theta) / (alpha * f)
    pole = bub.subs(theta, i / ith)
    assert sp.simplify(sp.expand_log(pole - sp.log(ith / (ith - i)) / (alpha * f), force=True)) == 0
    sat = bub.subs(theta, i / (i + ith))
    assert sp.simplify(sp.expand_log(sat - sp.log(1 + i / ith) / (alpha * f), force=True)) == 0


def test_shape_classes_share_the_linear_limit():
    """Pole -(s/q) ln(1 - q i) and saturating (s/q) ln(1 + q i): slope s at i = 0, curvature ±s q,
    the linear form s i for q -> 0, and c ln i + const (a Tafel term) for q i >> 1."""
    s, q = sp.symbols("s q", positive=True)
    pole = -s / q * sp.log(1 - q * i)
    sat = s / q * sp.log(1 + q * i)
    for form, sign in ((pole, 1), (sat, -1)):
        assert sp.simplify(sp.diff(form, i).subs(i, 0) - s) == 0
        assert sp.simplify(sp.diff(form, i, 2).subs(i, 0) - sign * s * q) == 0
        assert sp.limit(form, q, 0) == s * i
    assert sp.limit(sat - s / q * sp.log(q * i), i, sp.oo) == 0
