"""Parameter estimation for the cell model (Module E; derivation DR-18).

* ``fit``      bounded nonlinear least squares (scipy.optimize.least_squares, trust-region
               reflective) from several starting points; the covariance s² (JᵀJ)⁻¹ with s² the
               residual variance and J a central-difference Jacobian at the optimum.
* ``profile``  profile likelihood of one parameter: the residual sum of squares with that
               parameter fixed and the others refitted, and the interval where it stays below the
               threshold S_min [1 + F(1, n - p)/(n - p)] (Bates & Watts 1988); ``profile_derived``
               does the same for a function of the parameters, such as a loss contribution.
* ``derived``  delta-method uncertainty of a function of the parameters.
* ``bootstrap`` residual bootstrap of the parameters and of functions of them (Efron & Tibshirani 1993).

Residuals are unweighted (independent errors of equal variance). A parameter that ends at one of
its bounds, or that has no influence on the residuals there (the curvature of a transport term
whose slope ended at zero), is excluded from the covariance; its standard error is reported as
NaN. An exact dependence among the remaining parameters leaves the covariance undefined (NaN).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import t as student_t

from .cell_model import GLOBAL_PROTOCOLS, PER_CURVE_PROTOCOLS, CellModel, columns
from .identifiability import InformationCriteria, collinearity_index, information_criteria, profile_ssr_threshold


def _jacobian(fun, x: np.ndarray, rel_step: float = 1e-6) -> np.ndarray:
    columns = []
    for j in range(x.size):
        h = rel_step * max(abs(x[j]), 1e-3)
        up, down = x.copy(), x.copy()
        up[j] += h
        down[j] -= h
        columns.append((fun(up) - fun(down)) / (2 * h))
    return np.column_stack(columns)


@dataclass(frozen=True)
class FitResult:
    """Least-squares fit of a cell model to one or several curves."""

    model: CellModel
    curves: tuple
    names: tuple[str, ...]
    units: tuple[str, ...]
    values: np.ndarray
    at_bound: np.ndarray  # bool per parameter
    cov: np.ndarray  # NaN in the rows and columns of parameters at a bound
    jac: np.ndarray
    residuals: np.ndarray  # model - data, V
    lower: np.ndarray
    upper: np.ndarray

    @property
    def n(self) -> int:
        return int(self.residuals.size)

    @property
    def p(self) -> int:
        return len(self.names)

    @property
    def dof(self) -> int:
        return self.n - self.p

    @property
    def ssr(self) -> float:
        return float(np.sum(self.residuals**2))

    @property
    def rms(self) -> float:
        return float(np.sqrt(self.ssr / self.n))

    @property
    def criteria(self) -> InformationCriteria:
        return information_criteria(self.ssr, self.n, self.p)

    def value(self, name: str) -> float:
        return float(self.values[self.names.index(name)])

    def stderr(self, name: str) -> float:
        k = self.names.index(name)
        return float(np.sqrt(self.cov[k, k]))

    def half_width(self, name: str, level: float = 0.95) -> float:
        """Half-width of the two-sided interval from the covariance (Student t, n - p)."""
        return float(student_t.ppf(0.5 + level / 2, self.dof)) * self.stderr(name)

    def correlation(self) -> pd.DataFrame:
        """Correlation matrix of the parameters that are not at a bound."""
        free = ~self.at_bound
        c = self.cov[np.ix_(free, free)]
        s = np.sqrt(np.diag(c))
        names = [n for n, f in zip(self.names, free) if f]
        return pd.DataFrame(c / np.outer(s, s), index=names, columns=names)

    def max_correlation(self) -> float:
        r = self.correlation().to_numpy()
        return float(np.max(np.abs(r[np.triu_indices(len(r), 1)]))) if len(r) > 1 else 0.0

    def collinearity(self) -> float:
        """Collinearity index of the Jacobian columns of the parameters not at a bound."""
        return collinearity_index(self.jac[:, ~self.at_bound])

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.values, data, self.curves)

    def contributions(self, data: pd.DataFrame) -> pd.DataFrame:
        return self.model.contributions(self.values, data, self.curves)

    def table(self, level: float = 0.95) -> pd.DataFrame:
        hw = [self.half_width(n, level) if not b else np.nan for n, b in zip(self.names, self.at_bound)]
        return pd.DataFrame({"parameter": self.names, "value": self.values, "half_width": hw, "unit": self.units,
                             "at_bound": self.at_bound})


def _starts(x0, lower, upper, n_starts: int, seed: int):
    """The given start and ``n_starts - 1`` points drawn around it, within the bounds."""
    rng = np.random.default_rng(seed)
    yield np.asarray(x0, dtype=float)
    span = np.where(np.isfinite(upper - lower), upper - lower, 10.0)
    for _ in range(n_starts - 1):
        x = x0 + 0.5 * np.maximum(np.abs(x0), 0.05 * span) * rng.uniform(-1, 1, len(x0))
        yield np.clip(x, lower + 1e-9 * span, upper - 1e-9 * span)


def fit(model: CellModel, data: pd.DataFrame, x0=None, n_starts: int = 12, seed: int = 0,
        tol: float = 1e-15) -> FitResult:
    """Fit ``model`` to ``data`` (all curves at once) by bounded least squares; ``tol`` is the
    tolerance of scipy.optimize.least_squares (xtol, ftol and gtol)."""
    curves = tuple(sorted(data["curve"].unique()))
    spec = model.parameters(curves)
    lower = np.array([p.lower for _, p, _ in spec])
    upper = np.array([p.upper for _, p, _ in spec])
    start = np.array([p.start for _, p, _ in spec]) if x0 is None else np.asarray(x0, dtype=float)
    cols = columns(data)
    V = cols["V_cell_V"]

    def residuals(theta):
        return model.predict(theta, cols, curves) - V

    best = None
    for x in _starts(start, lower, upper, n_starts, seed):
        res = least_squares(residuals, x, bounds=(lower, upper), x_scale="jac", xtol=tol, ftol=tol, gtol=tol)
        if best is None or res.cost < best.cost:
            best = res
    theta = best.x
    bound_tol = 1e-6 * (upper - lower)
    at_lower, at_upper = theta - lower < bound_tol, upper - theta < bound_tol
    # the Jacobian is taken with the parameters at a bound held there, so that a parameter whose
    # influence vanishes at that point shows a zero column and is excluded as well
    J = _jacobian(residuals, np.where(at_lower, lower, np.where(at_upper, upper, theta)))
    at_bound = at_lower | at_upper | np.all(J == 0.0, axis=0)
    r = residuals(theta)
    cov = np.full((theta.size, theta.size), np.nan)
    free = ~at_bound
    if free.any():
        Jf = J[:, free]
        try:
            cov[np.ix_(free, free)] = np.sum(r**2) / (r.size - theta.size) * np.linalg.inv(Jf.T @ Jf)
        except np.linalg.LinAlgError:
            pass
    return FitResult(model, curves, tuple(n for n, _, _ in spec), tuple(p.unit for _, p, _ in spec), theta, at_bound,
                     cov, J, r, lower, upper)


def fit_per_curve(model: CellModel, data: pd.DataFrame, **kwargs) -> dict:
    """Fit ``model`` to each curve separately."""
    return {c: fit(model, g.reset_index(drop=True), **kwargs) for c, g in data.groupby("curve")}


def protocol_fits(data: pd.DataFrame) -> tuple[dict, dict]:
    """All protocols of Module E: {key: {curve: FitResult}} for the per-curve protocols and
    {key: FitResult} for the global ones (cell_model.PER_CURVE_PROTOCOLS, GLOBAL_PROTOCOLS)."""
    per_curve = {k: fit_per_curve(m, data) for k, m in PER_CURVE_PROTOCOLS.items()}
    return per_curve, {k: fit(m, data) for k, m in GLOBAL_PROTOCOLS.items()}


def curve_data(data: pd.DataFrame, curve) -> pd.DataFrame:
    return data[data["curve"] == curve].reset_index(drop=True)


def derived(result: FitResult, func) -> tuple[float, float, int]:
    """Value, standard uncertainty and degrees of freedom of a derived quantity g(θ) by the delta
    method (DR-18): u² = ∇gᵀ C ∇g, with the gradient by central differences over the parameters that
    are not at a bound."""
    g0 = float(func(result.values))
    free = ~result.at_bound
    if not free.any():
        return g0, 0.0, result.dof
    grad = _jacobian(lambda th: np.atleast_1d(float(func(th))), result.values)[0][free]
    return g0, float(np.sqrt(grad @ result.cov[np.ix_(free, free)] @ grad)), result.dof


def term_value(result: FitResult, label: str, at: dict) -> tuple[float, float, int]:
    """A term of the fitted model at one evaluation point (``cell_model.point``) with its standard
    uncertainty and degrees of freedom (``derived``)."""
    return derived(result, lambda th: result.model.term(th, at, result.curves, label)[0])


@dataclass(frozen=True)
class Profile:
    """Profile of one parameter: the minimum residual sum of squares at each fixed value."""

    name: str
    grid: np.ndarray
    ssr: np.ndarray
    threshold: float
    interval: tuple[float, float]  # NaN where the profile stays below the threshold up to the grid end

    def statistic(self, ssr_min: float, dof: int) -> np.ndarray:
        """(S - S_min)/(S_min/(n - p)), approximately F(1, n - p) distributed."""
        return (self.ssr - ssr_min) / (ssr_min / dof)


def profile(result: FitResult, data: pd.DataFrame, name: str, grid=None, level: float = 0.95,
            span: float = 4.0, n_grid: int = 41) -> Profile:
    """Profile likelihood of ``name``: refit the other parameters at each fixed value, starting
    from the optimum and continuing outwards from the neighbouring grid point."""
    k = result.names.index(name)
    cols = columns(data)
    V = cols["V_cell_V"]
    if grid is None:
        se = result.stderr(name)
        width = span * se if np.isfinite(se) else 0.5 * (result.upper[k] - result.lower[k])
        grid = np.linspace(max(result.lower[k], result.values[k] - width),
                           min(result.upper[k], result.values[k] + width), n_grid)
    grid = np.asarray(grid, dtype=float)
    others = [j for j in range(result.p) if j != k]
    ssr = np.full(grid.size, np.nan)
    centre = int(np.argmin(np.abs(grid - result.values[k])))
    for direction in (range(centre, grid.size), range(centre - 1, -1, -1)):
        x = result.values[others].copy()
        for g in direction:
            def residuals(sub, g=g):
                theta = result.values.copy()
                theta[k] = grid[g]
                theta[others] = sub
                return result.model.predict(theta, cols, result.curves) - V
            res = least_squares(residuals, np.clip(x, result.lower[others], result.upper[others]),
                                bounds=(result.lower[others], result.upper[others]), x_scale="jac",
                                xtol=1e-14, ftol=1e-14, gtol=1e-14)
            x = res.x
            ssr[g] = 2 * res.cost
    threshold = profile_ssr_threshold(result.ssr, result.n, result.p, level)
    return Profile(name, grid, ssr, float(threshold), _crossings(grid, ssr, threshold, centre))


def _crossings(grid: np.ndarray, ssr: np.ndarray, threshold: float, centre: int) -> tuple[float, float]:
    """Where the profile crosses the threshold on either side of the grid point ``centre``, by linear
    interpolation; NaN where it stays below the threshold up to the end of the grid."""
    inside = ssr <= threshold
    bounds = []
    for side in (-1, 1):
        idx = range(centre, -1, -1) if side < 0 else range(centre, grid.size)
        edge = float("nan")
        prev = None
        for g in idx:
            if not inside[g]:  # crossing between prev (inside) and g (outside): interpolate
                if prev is not None:
                    edge = float(np.interp(threshold, [ssr[prev], ssr[g]], [grid[prev], grid[g]]))
                break
            prev = g
        bounds.append(edge)
    return bounds[0], bounds[1]


PENALTY = 1e4  # w u_g²/s² of the constraint penalty in profile_derived (relative error 1/PENALTY)


def profile_derived(result: FitResult, data: pd.DataFrame, func, grid=None, level: float = 0.95, span: float = 4.0,
                    n_grid: int = 41, name: str = "derived") -> Profile:
    """Profile likelihood of a derived quantity g(θ) (DR-18): the smallest residual sum of squares
    subject to g(θ) = c on a grid of c, with the threshold of a single parameter.

    The constraint is imposed by the penalty w (g(θ) - c)² with w = PENALTY s²/u_g², where s² is the
    residual variance and u_g the delta-method standard uncertainty of g; for a model that is linear
    in its parameters this changes the profile statistic by the relative amount 1/PENALTY (DR-18).
    The default grid spans ±``span`` u_g around the estimate.
    """
    g0, u_g, _ = derived(result, func)
    if not u_g > 0:
        raise ValueError("the quantity does not depend on the free parameters")
    cols = columns(data)
    V = cols["V_cell_V"]
    grid = g0 + span * u_g * np.linspace(-1.0, 1.0, n_grid) if grid is None else np.asarray(grid, dtype=float)
    sqrt_w = np.sqrt(PENALTY * result.ssr / result.dof) / u_g
    ssr = np.full(grid.size, np.nan)
    centre = int(np.argmin(np.abs(grid - g0)))
    for direction in (range(centre, grid.size), range(centre - 1, -1, -1)):
        x = result.values.copy()
        for g in direction:
            def residuals(theta, c=grid[g]):
                return np.append(result.model.predict(theta, cols, result.curves) - V, sqrt_w * (func(theta) - c))
            res = least_squares(residuals, np.clip(x, result.lower, result.upper), bounds=(result.lower, result.upper),
                                x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14)
            x = res.x
            ssr[g] = float(np.sum((result.model.predict(x, cols, result.curves) - V) ** 2))
    threshold = profile_ssr_threshold(result.ssr, result.n, result.p, level)
    return Profile(name, grid, ssr, float(threshold), _crossings(grid, ssr, threshold, centre))


def bootstrap(result: FitResult, data: pd.DataFrame, funcs: dict | None = None, n_boot: int = 1000, seed: int = 0,
              tol: float = 1e-10) -> dict:
    """Residual bootstrap (DR-18): refit the model to V̂ + e*, where e* is drawn with replacement from the
    residuals e = V - V̂ scaled by sqrt(N/(N - p)), starting from the estimate. Returns the refitted
    parameters under the key "theta" (shape (n_boot, p)) and, for every key of ``funcs``, the
    function of each refitted parameter vector; a refit that fails gives NaN."""
    rng = np.random.default_rng(seed)
    cols = columns(data)
    fitted = result.model.predict(result.values, cols, result.curves)
    e = -result.residuals * np.sqrt(result.n / result.dof)
    funcs = funcs or {}
    thetas = np.full((n_boot, result.p), np.nan)
    out = {key: np.full(n_boot, np.nan) for key in funcs}
    d = data.copy()
    for k in range(n_boot):
        d["V_cell_V"] = fitted + rng.choice(e, size=e.size, replace=True)
        try:
            r = fit(result.model, d, x0=result.values, n_starts=1, tol=tol)
        except (ValueError, np.linalg.LinAlgError):
            continue
        thetas[k] = r.values
        for key, f in funcs.items():
            out[key][k] = f(r.values)
    out["theta"] = thetas
    return out
