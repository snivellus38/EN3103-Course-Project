"""Loaders that bring raw datasets into the per-cell schema (plan.md, section 7.4).

Common columns of every processed polarization table::

    source_id, condition, i_A_cm2, V_cell_V, T_C, p_cat_bar, p_an_bar, HFR_ohm_cm2

Dataset-specific columns follow. Raw files are only read, never modified.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COMMON_COLUMNS = ["source_id", "condition", "i_A_cm2", "V_cell_V", "T_C",
                  "p_cat_bar", "p_an_bar", "HFR_ohm_cm2"]

# --------------------------------------------------------------------------
# D1: FEMTO-ST 10-cell, 25 cm^2 PEM stack (Zenodo doi:10.5281/zenodo.23079142)
# Sheets are named LCWE_25_10_<T>C_<p>bara_<flow>L. Each row of the
# "DataPoint_End10Mean" files is the mean of the last ten samples of a current step.
# --------------------------------------------------------------------------

D1_N_CELLS = 10
D1_AREA_CM2 = 25.0
D1_POLARIZATION_FILE = "Polarization_DataPoint_End10Mean.xlsx"
D1_IMPEDANCE_FILE = "EIS_Polarization_DataPoint_End10Mean.xlsx"

_D1_OPERATING = {  # raw column -> processed column
    "Current_A": "I_A",
    "Voltage_stack_V": "V_stack_V",
    "T_ain_C": "T_an_in_C",
    "T_aout_C": "T_an_out_C",
    "T_cout_C": "T_cat_out_C",
    "Flow_ain_Lmin": "flow_an_L_min",
    "P_aout_bar": "p_an_bar",
    "P_cout_bar": "p_cat_bar",
    "Conductivity_uScm": "water_conductivity_uS_cm",
}


def _d1_operating_columns(raw: pd.DataFrame, sheet: str) -> pd.DataFrame:
    out = raw[list(_D1_OPERATING)].rename(columns=_D1_OPERATING)
    out.insert(0, "source_id", "D1")
    out.insert(1, "condition", sheet)
    out["T_set_C"] = raw["Tset_C"]
    out["p_set_bar"] = raw["Pset_bar"]
    out["I_set_A"] = raw["Currentset_A"]
    out["i_A_cm2"] = out["I_A"] / D1_AREA_CM2
    out["V_cell_V"] = out["V_stack_V"] / D1_N_CELLS
    # cell-temperature proxy (plan.md section 6): mean of anode inlet and outlet
    out["T_C"] = 0.5 * (out["T_an_in_C"] + out["T_an_out_C"])
    return out


def load_d1_polarization(raw_dir: str | Path) -> pd.DataFrame:
    """Step-averaged polarization curves of D1, one row per current step."""
    sheets = pd.read_excel(Path(raw_dir) / D1_POLARIZATION_FILE, sheet_name=None,
                           engine="openpyxl")
    frames = []
    for sheet, raw in sheets.items():
        raw = raw.dropna(how="all")
        out = _d1_operating_columns(raw, sheet)
        out["flow_set_L_min"] = raw["Flowset_Lmin"]
        out["HFR_ohm_cm2"] = np.nan  # impedance was measured at separate points
        frames.append(out)
    df = pd.concat(frames, ignore_index=True)
    extra = [c for c in df.columns if c not in COMMON_COLUMNS]
    return df[COMMON_COLUMNS + extra]


def load_d1_impedance(raw_dir: str | Path) -> pd.DataFrame:
    """Resistances from the D1 impedance measurements, per cell.

    ``HFR_ohm_cm2`` is the high-frequency resistance (source column ``Relec``).
    ``R_pol_ohm_cm2`` is the source column ``Rbf`` (presumably *résistance basse
    fréquence*); it is smaller than the HFR and falls with current, so it is read
    as the polarization resistance R_LF - R_HF. This interpretation is to be
    confirmed with the data authors.
    """
    sheets = pd.read_excel(Path(raw_dir) / D1_IMPEDANCE_FILE, sheet_name=None,
                           engine="openpyxl")
    frames = []
    for sheet, raw in sheets.items():
        raw = raw.dropna(how="all")
        out = _d1_operating_columns(raw, sheet)
        out["flow_set_L_min"] = raw["Flow_L_min"]
        out["HFR_ohm_cm2"] = raw["ASRelec_cell_Ohm_m2"] * 1e4
        out["R_pol_ohm_cm2"] = raw["ASRbf_cell_Ohm_m2"] * 1e4
        # consistency of the source columns: per-cell ASR = R_cell * area = R_stack/N * area
        asr_from_r = raw["Relec_stack_Ohm"] / D1_N_CELLS * D1_AREA_CM2
        if not np.allclose(asr_from_r, out["HFR_ohm_cm2"], rtol=1e-6):
            raise ValueError(f"D1 {sheet}: inconsistent resistance columns")
        frames.append(out)
    df = pd.concat(frames, ignore_index=True)
    extra = [c for c in df.columns if c not in COMMON_COLUMNS]
    return df[COMMON_COLUMNS + extra]
