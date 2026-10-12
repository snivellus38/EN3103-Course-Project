"""Identifiability and uncertainty analysis (plan.md section 4; derivation DR-18).

Structural analysis, in-silico recovery studies, covariance, profile likelihood,
bootstrap and delta-method propagation (ID-1 to ID-5).

Implemented so far: the profile-likelihood threshold, used by WE-10. The rest follows at
milestone M3, workstream WS4 (plan.md section 13).
"""

from __future__ import annotations

from scipy.stats import f as fisher_f


def profile_ssr_threshold(ssr_min: float, n_obs: int, n_params: int, level: float = 0.95) -> float:
    """Largest residual sum of squares inside the profile-likelihood interval of one parameter.

    For least squares with independent normal errors, a value θ_k belongs to the interval
    when the minimum of the residual sum of squares with θ_k fixed satisfies
    S(θ_k) <= S_min [1 + F(1, n - p; level)/(n - p)] (Bates & Watts 1988, ch. 6).
    """
    dof = n_obs - n_params
    return ssr_min * (1.0 + fisher_f.ppf(level, 1, dof) / dof)
