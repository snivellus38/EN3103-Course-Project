"""Ground-truth tests of the fitting protocols (ID-3, plan.md section 4; report §4.7).

* D1: the ohmic resistance of polarization-only fits against the measured HFR (slice 3a; the fits
  are in ``fitting.protocol_fits``).
* D9: the same against the measured cell HFR, and the kinetics that a full-cell fit infers against
  the anode half-cell: the Tafel slope, the activation energy, and the loss on the cathode side,
  which a full-cell analysis cannot see (``d9_*``).
* D2: the spread of the fitted parameters over four cells of one study, characterised before their
  different treatments, against the uncertainty of a single fit (``identifiability.homogeneity``),
  and the authors' published fits (``d2_*``).

Units as in ``cell_model``; for D2 the current is in A and resistances in Ω (``cell_model.d2_fit_data``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cell_model import GLOBAL_PROTOCOLS, PER_CURVE_PROTOCOLS
from .fitting import FitResult, Profile, curve_data, fit, fit_per_curve, profile
from .identifiability import Homogeneity, homogeneity
from .mass_transport import d9_remainders

R_OHM_GRID_D9 = np.linspace(0.0, 0.3, 61)  # Ω cm², profile grid of R_Ω for D9
SPLIT_CURRENTS = (1.0, 4.0)  # A/cm², where the cathode share of D9 is reported


# --------------------------------------------------------------------------
# D9: full cell against half-cells and HFR
# --------------------------------------------------------------------------


def d9_protocols(data: pd.DataFrame, keys=("1a", "1b", "2a", "2b")) -> dict[str, dict]:
    """Per-temperature fits of the D9 cell (``cell_model.d9_fit_data``) with the protocols of D1."""
    return {k: fit_per_curve(PER_CURVE_PROTOCOLS[k], data) for k in keys}


def d9_global(data: pd.DataFrame, keys=("3a", "3b")) -> dict[str, FitResult]:
    """Global fits over 30-80 °C with the HFR and a linear transport term: one Tafel slope (3a) or
    one transfer coefficient (3b), and the Arrhenius law of the exchange current density."""
    return {k: fit(GLOBAL_PROTOCOLS[k], data) for k in keys}


def d9_hfr_range(data: pd.DataFrame) -> pd.DataFrame:
    """Measured cell HFR at each temperature: smallest, largest and mean value over the current
    steps (the resistances vary with current in D9)."""
    return data.groupby("curve")["HFR_ohm_cm2"].agg(["min", "max", "mean"])


def profile_grid(result: FitResult, name: str, base=R_OHM_GRID_D9, n: int = 41, span: float = 4.0) -> np.ndarray:
    """A fixed grid refined by ``n`` points within ±``span`` standard errors of the estimate, so
    that an interval narrower than the spacing of the fixed grid is still resolved."""
    se = result.stderr(name)
    if not np.isfinite(se):
        return np.asarray(base, dtype=float)
    k = result.names.index(name)
    fine = np.clip(result.values[k] + span * se * np.linspace(-1, 1, n), result.lower[k], result.upper[k])
    return np.unique(np.concatenate([base, fine]))


def d9_ohmic_profiles(fits: dict[str, dict], data: pd.DataFrame, keys=("1a", "1b")) -> dict[tuple, Profile]:
    """Profile likelihood of R_Ω for the polarization-only protocols at every temperature."""
    return {(k, c): profile(fits[k][c], curve_data(data, c), "R_ohm", grid=profile_grid(fits[k][c], "R_ohm"))
            for k in keys for c in fits[k]}


def d9_anode_reference(over: pd.DataFrame) -> pd.DataFrame:
    """The anode's own Tafel slope (half-cell, 0.01-0.1 A/cm², WE-11) with its 95 % half-width, the
    ground truth for the slope that a full-cell fit attributes to the oxygen evolution reaction;
    and the slope of the cell over the same range."""
    rows = []
    for T_C, rems in d9_remainders(over).items():
        a, c = rems["anode"].line, rems["cell"].line
        rows.append({"T_C": T_C, "b_anode": a.b, "b_anode_hw": a.t95() * float(np.sqrt(a.cov[1, 1])),
                     "b_cell_low": c.b, "b_cell_low_hw": c.t95() * float(np.sqrt(c.cov[1, 1]))})
    return pd.DataFrame(rows).set_index("T_C")


def d9_split(over: pd.DataFrame, currents=SPLIT_CURRENTS) -> pd.DataFrame:
    """HFR-free overpotentials of the cell, the anode and the cathode at the given current
    densities (interpolated): what the half-cells measure, and what a full-cell analysis, which
    attributes the whole HFR-free overpotential to the oxygen electrode and to transport, cannot
    see (the cathode share)."""
    rows = []
    for T_C, g in over.groupby("T_C"):
        g = g.sort_values("i_A_cm2")
        for i in currents:
            cell, anode, cathode = (float(np.interp(i, g["i_A_cm2"], g[f"eta_{k}_V"])) for k in ("cell", "anode", "cathode"))
            rows.append({"T_C": T_C, "i_A_cm2": i, "eta_cell_V": cell, "eta_anode_V": anode, "eta_cathode_V": cathode,
                         "cathode_share": cathode / cell})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# D2: cell-to-cell spread
# --------------------------------------------------------------------------


def d2_protocols(data: pd.DataFrame, keys=("1a", "1b")) -> dict[str, dict]:
    """Per-cell fits of the D2 sweeps (``cell_model.d2_fit_data``); D2 has no HFR, so only the
    polarization-only protocols apply."""
    return {k: fit_per_curve(PER_CURVE_PROTOCOLS[k], data) for k in keys}


def d2_spread(fits: dict, name: str) -> Homogeneity:
    """Spread of one parameter over the cells against the standard errors of the single fits."""
    return homogeneity([r.value(name) for r in fits.values()], [r.stderr(name) for r in fits.values()])


def d2_author_comparison(fits_1a: dict, authors: pd.DataFrame, cycle: str = "Initial") -> pd.DataFrame:
    """Protocol 1a against the authors' four-parameter fits of the same sweeps: their R_mem and RMSE
    are those of Tafel + R_Ω when their limiting current ends at its bound."""
    a = authors[authors["Cycle"] == cycle].set_index("PEM")
    rows = []
    for cell, r in fits_1a.items():
        rows.append({"cell": cell, "R_ohm": r.value("R_ohm"), "R_mem": a.loc[cell, "R_mem"], "rms_V": r.rms,
                     "RMSE_V": a.loc[cell, "RMSE"], "I_lim_A": a.loc[cell, "I_lim"]})
    return pd.DataFrame(rows).set_index("cell")
