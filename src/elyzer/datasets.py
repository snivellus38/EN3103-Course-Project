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
D1_MODEL_MEMBRANE_UM = 127.0  # assumed in the data authors' model of the stack, not a measured specification
D1_POLARIZATION_FILE = "Polarization_DataPoint_End10Mean.xlsx"
D1_IMPEDANCE_FILE = "EIS_Polarization_DataPoint_End10Mean.xlsx"
D1_TIME_SERIES_FILE = "Polarization_Data.xlsx"
D1_SAMPLES_PER_POINT = 10  # the "End10Mean" points average the last ten samples (1 s at 10 Hz)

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


def d1_point_noise(raw_dir: str | Path, min_samples: int = 100) -> pd.DataFrame:
    """Scatter behind each D1 polarization point, from the raw 10 Hz time series.

    The current steps of the polarization points last 30 s; the short steps in between, where the
    set point ramps, are skipped (fewer than ``min_samples`` samples). For every point, per cell:
    the standard deviation of the last ten voltage samples, the standard error of their mean (the
    random error of the averaged point), and the relative standard error of the mean current.
    ``V_cell_V`` is the mean of the last ten samples, which reproduces the averaged point.
    """
    sheets = pd.read_excel(Path(raw_dir) / D1_TIME_SERIES_FILE, sheet_name=None, engine="openpyxl")
    n = D1_SAMPLES_PER_POINT
    rows = []
    for sheet, raw in sheets.items():
        raw = raw.dropna(how="all").reset_index(drop=True)
        setpoint = raw["Currentset_A"].to_numpy()
        edges = np.r_[0, np.flatnonzero(np.diff(setpoint) != 0) + 1, len(raw)]
        for a, b in zip(edges[:-1], edges[1:]):
            if setpoint[a] <= 0 or b - a < min_samples:
                continue
            last = raw.iloc[b - n:b]
            v = last["Voltage_V"].to_numpy() / D1_N_CELLS
            current = last["Current_A"].to_numpy()
            rows.append({"source_id": "D1", "condition": sheet, "T_set_C": raw["Tset_C"].iloc[a],
                         "I_set_A": setpoint[a], "i_A_cm2": current.mean() / D1_AREA_CM2, "V_cell_V": v.mean(),
                         "sd_V": v.std(ddof=1), "se_V": v.std(ddof=1) / np.sqrt(n),
                         "se_I_rel": current.std(ddof=1) / np.sqrt(n) / current.mean()})
    return pd.DataFrame(rows)


D1_RATE_WINDOW_S = 10.0  # s, window at the end of a step over which the temperature rates are fitted


def d1_step_ends(raw_dir: str | Path, min_samples: int = 100) -> pd.DataFrame:
    """State of the D1 stack at the end of every 30 s polarization step, from the raw 10 Hz time series (WE-26).

    Per step (the ramps between steps skipped as in ``d1_point_noise``): the means of the last ten samples of the
    current, stack voltage, anode inlet and outlet and cathode outlet temperatures, anode water flow and pressures,
    which reproduce the averaged points of ``load_d1_polarization``; the time of the step end from the start of the
    run; and the rates dT/dt of the anode inlet and outlet temperatures from a straight line through the samples of
    the last ``D1_RATE_WINDOW_S`` seconds of the step.
    """
    sheets = pd.read_excel(Path(raw_dir) / D1_TIME_SERIES_FILE, sheet_name=None, engine="openpyxl")
    n = D1_SAMPLES_PER_POINT
    rows = []
    for sheet, raw in sheets.items():
        raw = raw.dropna(how="all").reset_index(drop=True)
        setpoint = raw["Currentset_A"].to_numpy()
        edges = np.r_[0, np.flatnonzero(np.diff(setpoint) != 0) + 1, len(raw)]
        for a, b in zip(edges[:-1], edges[1:]):
            if setpoint[a] <= 0 or b - a < min_samples:
                continue
            last = raw.iloc[b - n:b]
            t = raw["Time_s"].to_numpy()
            window = (t >= t[b - 1] - D1_RATE_WINDOW_S) & (np.arange(len(raw)) < b) & (np.arange(len(raw)) >= a)
            rate = {c: float(np.polyfit(t[window], raw[c].to_numpy()[window], 1)[0]) for c in ("T_ain_C", "T_aout_C")}
            current = float(last["Current_A"].mean())
            rows.append({"source_id": "D1", "condition": sheet, "T_set_C": raw["Tset_C"].iloc[a],
                         "I_set_A": setpoint[a], "I_A": current, "i_A_cm2": current / D1_AREA_CM2,
                         "V_cell_V": float(last["Voltage_V"].mean()) / D1_N_CELLS,
                         "T_an_in_C": float(last["T_ain_C"].mean()), "T_an_out_C": float(last["T_aout_C"].mean()),
                         "T_cat_out_C": float(last["T_cout_C"].mean()), "flow_an_L_min": float(last["Flow_ain_Lmin"].mean()),
                         "p_an_bar": float(last["P_aout_bar"].mean()), "p_cat_bar": float(last["P_cout_bar"].mean()),
                         "t_end_s": float(t[b - 1] - t[0]), "step_s": float(t[b - 1] - t[a]),
                         "dTin_dt_K_s": rate["T_ain_C"], "dTout_dt_K_s": rate["T_aout_C"]})
    out = pd.DataFrame(rows)
    out["T_C"] = 0.5 * (out["T_an_in_C"] + out["T_an_out_C"])
    return out


# --------------------------------------------------------------------------
# D9: reference-electrode PEM cell of Bühre et al. (2024), doi:10.1149/1945-7111/ad4b5d,
# digitized from the vector figures of the article (data/digitized/D9/LOG.md). Single cell,
# 4 cm², ambient pressure; temperatures are cell inlet temperatures; error bars are standard
# deviations of duplicated measurements. Half-cell voltages are referred to the anode-side
# reference electrode, so that V_cell = U_anode - U_cathode.
# --------------------------------------------------------------------------


def _d9(digitized_dir, name: str) -> pd.DataFrame:
    return pd.read_csv(Path(digitized_dir) / f"D9_{name}.csv")


def _d9_series(df: pd.DataFrame, series: str, T: int) -> pd.DataFrame:
    return df[(df["series"] == series) & (df["T_C"] == T)].sort_values("x").reset_index(drop=True)


def load_d9_polarization(digitized_dir: str | Path) -> pd.DataFrame:
    """Cell and half-cell voltages (Fig. 6 of the article), one row per current step.

    The three curves share the current steps; the current is the mean of the three digitized
    abscissae (they agree to within 0.0007 A/cm²).
    """
    a = _d9(digitized_dir, "fig6a_cell_anode_voltage")
    b = _d9(digitized_dir, "fig6b_cathode_voltage")
    frames = []
    for T in sorted(a["T_C"].unique()):
        cell, anode, cathode = _d9_series(a, "cell", T), _d9_series(a, "anode", T), _d9_series(b, "cathode", T)
        if not len(cell) == len(anode) == len(cathode):
            raise ValueError(f"D9 {T} °C: curves of different length")
        frames.append(pd.DataFrame({
            "source_id": "D9", "condition": f"D9_{T}C_1bar", "T_C": float(T),
            "i_A_cm2": (cell["x"] + anode["x"] + cathode["x"]) / 3,
            "V_cell_V": cell["y"], "p_cat_bar": 1.0, "p_an_bar": 1.0, "HFR_ohm_cm2": np.nan,
            "U_anode_V": anode["y"], "U_cathode_V": cathode["y"],
            "V_cell_err_V": cell["y_err"], "U_anode_err_V": anode["y_err"], "U_cathode_err_V": cathode["y_err"],
        }))
    df = pd.concat(frames, ignore_index=True)
    extra = [c for c in df.columns if c not in COMMON_COLUMNS]
    return df[COMMON_COLUMNS + extra]


def load_d9_hfr(digitized_dir: str | Path, with_4A: bool = False) -> pd.DataFrame:
    """HFR of the cell and of both half-cells (Fig. 7; every fourth current step), Ω cm².

    Below 0.5 A/cm² the authors extrapolated the HFR because of noise in the spectra. Fig. 7
    ends at 3.6 A/cm²; with ``with_4A=True`` the half-cell resistances at 4 A/cm² (Fig. 10, the
    same measurement) are appended, with the cell HFR as their sum, which is how the cell HFR of
    Fig. 7 relates to the half-cell values (to within 4 µΩ cm²). The cell error bar is not
    published at 4 A/cm² and is left empty.
    """
    a = _d9(digitized_dir, "fig7a_hfr_cell_cathode")
    b = _d9(digitized_dir, "fig7b_hfr_anode")
    frames = []
    for T in sorted(a["T_C"].unique()):
        cell, cathode, anode = _d9_series(a, "cell", T), _d9_series(a, "cathode", T), _d9_series(b, "anode", T)
        frames.append(pd.DataFrame({
            "source_id": "D9", "T_C": float(T), "i_A_cm2": (cell["x"] + cathode["x"] + anode["x"]) / 3,
            "HFR_ohm_cm2": 1e-3 * cell["y"], "HFR_cathode_ohm_cm2": 1e-3 * cathode["y"],
            "HFR_anode_ohm_cm2": 1e-3 * anode["y"], "HFR_err_ohm_cm2": 1e-3 * cell["y_err"],
        }))
    if with_4A:
        c4, a4 = _d9(digitized_dir, "fig10a_hfr_cathode_4A"), _d9(digitized_dir, "fig10b_hfr_anode_4A")
        T4 = c4["x"].round().to_numpy()
        if not np.array_equal(T4, a4["x"].round().to_numpy()):
            raise ValueError("D9 Fig. 10: the two panels have different temperatures")
        frames.append(pd.DataFrame({
            "source_id": "D9", "T_C": T4, "i_A_cm2": 4.0,
            "HFR_ohm_cm2": 1e-3 * (c4["y"] + a4["y"]).to_numpy(), "HFR_cathode_ohm_cm2": 1e-3 * c4["y"].to_numpy(),
            "HFR_anode_ohm_cm2": 1e-3 * a4["y"].to_numpy(), "HFR_err_ohm_cm2": np.nan,
        }))
    return pd.concat(frames, ignore_index=True).sort_values(["T_C", "i_A_cm2"]).reset_index(drop=True)


def load_d9_kinetics(digitized_dir: str | Path) -> pd.DataFrame:
    """The authors' kinetic overpotentials below 0.1 A/cm²: OER (Fig. 11) and HER (Fig. 12).

    They are half-cell voltages corrected for the Nernst potential, the half-cell HFR and a shift
    of the reference potential; mass transport is neglected in this range.
    """
    frames = []
    for name, electrode in (("fig11_oer_overpotential", "anode"), ("fig12_her_overpotential", "cathode")):
        df = _d9(digitized_dir, name)
        frames.append(pd.DataFrame({
            "source_id": "D9", "electrode": electrode,
            "T_C": df["series"].str.replace(" C", "", regex=False).astype(float),
            "i_A_cm2": df["x"], "eta_V": df["y"], "eta_err_V": df["y_err"],
        }))
    return pd.concat(frames, ignore_index=True).sort_values(["electrode", "T_C", "i_A_cm2"]).reset_index(drop=True)


def load_d9_exchange_current(digitized_dir: str | Path) -> pd.DataFrame:
    """Exchange current densities reported by the authors (Figs. 13 and 14), A/cm²."""
    frames = []
    for name, electrode in (("fig13_i0_oer", "anode"), ("fig14_i0_her", "cathode")):
        df = _d9(digitized_dir, name)
        T_K = 1.0 / df["x"]
        frames.append(pd.DataFrame({"source_id": "D9", "electrode": electrode, "T_K": T_K,
                                    "T_C": (T_K - 273.15).round(1), "i0_A_cm2": df["y"],
                                    "i0_err_A_cm2": df["y_err"]}))
    return pd.concat(frames, ignore_index=True).sort_values(["electrode", "T_K"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# D2: four single PEM cells of a current-ripple degradation study (Nguyen et al., Mendeley Data
# doi:10.17632/93jz2rgy4d.1). One CSV per cell and characterisation cycle; no cell area or
# temperature is given, so currents stay in A and resistances in Ω. The first block of each file
# (between rows with step_index 0) is a stepped sweep from 3 A down, one sample per step; the next
# four blocks hold 3, 2, 1 and 0.5 A for 1000 samples and then 0.01 A for 4000 samples.
# --------------------------------------------------------------------------

D2_IV_DIR = Path("Figure4_IV_curves_raw")
D2_CELLS = ("PEM1", "PEM2", "PEM3", "PEM4")
D2_CYCLES = ("Initial",) + tuple(f"Cycle{k}" for k in range(1, 9))
D2_LADDER_A = np.round(np.arange(3.0, 0.05, -0.1), 1)  # the 30 sweep steps common to all files
D2_STEP_TOL_A = 0.02  # a sample belongs to a ladder step when its current is this close to it
D2_HOLD_A = (3.0, 2.0, 1.0, 0.5)
D2_HOLD_SAMPLES = 1000
D2_STEADY_TOL_V = 2e-3  # go/no-go: the sweep agrees with the following holds to within this voltage


def _d2_blocks(df: pd.DataFrame) -> list[pd.DataFrame]:
    edges = np.flatnonzero(df["step_index"].to_numpy() == 0)
    return [df.iloc[a + 1:b] for a, b in zip(edges[:-1], edges[1:])]


def load_d2(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The sweeps of D2 and the checks that decide whether a sweep is usable (go/no-go, ID-3).

    Returns ``(sweeps, checks)``. ``sweeps`` has one row per cell, cycle and ladder step (3.0, 2.9,
    ..., 0.1 A) with the sample of the first block that belongs to it. ``checks`` has one row per
    file: ``ladder`` is True when every step occurs exactly once and in order; ``I_dev_max_A`` is the
    largest deviation of a step current from its set value; ``V_dev_*`` is the sweep voltage at the
    hold current (interpolated) minus the mean of the 1000-sample hold that follows the sweep, V,
    a test of whether the single-sample sweep is in steady state; ``steady`` is True when all of
    them stay within D2_STEADY_TOL_V; ``usable`` = ``ladder`` and ``steady``.
    """
    sweeps, checks = [], []
    for cell in D2_CELLS:
        for cycle in D2_CYCLES:
            df = pd.read_csv(Path(raw_dir) / D2_IV_DIR / cell / f"{cell}_{cycle}.csv")
            blocks = _d2_blocks(df)
            first = blocks[0]
            current, voltage = first["current_A"].to_numpy(), first["voltage_V"].to_numpy()
            hits = [np.flatnonzero(np.abs(current - step) < D2_STEP_TOL_A) for step in D2_LADDER_A]
            ladder = all(h.size == 1 for h in hits) and bool(np.all(np.diff([h[0] for h in hits]) > 0))
            row = {"source_id": "D2", "cell": cell, "cycle": cycle, "ladder": ladder, "I_dev_max_A": np.nan}
            if ladder:
                k = np.array([h[0] for h in hits])
                sweeps.append(pd.DataFrame({"source_id": "D2", "cell": cell, "cycle": cycle,
                                            "step": np.arange(1, k.size + 1), "I_set_A": D2_LADDER_A,
                                            "I_A": current[k], "V_cell_V": voltage[k]}))
                row["I_dev_max_A"] = float(np.max(np.abs(current[k] - D2_LADDER_A)))
                order = np.argsort(current[k])
                for hold, block in zip(D2_HOLD_A, blocks[1:5]):
                    h = block.iloc[:D2_HOLD_SAMPLES]
                    v_sweep = np.interp(h["current_A"].mean(), current[k][order], voltage[k][order])
                    row[f"V_dev_{hold:g}A"] = float(v_sweep - h["voltage_V"].mean())
            dev = [abs(v) for key, v in row.items() if key.startswith("V_dev")]
            row["steady"] = bool(dev) and max(dev) <= D2_STEADY_TOL_V
            row["usable"] = row["ladder"] and row["steady"]
            checks.append(row)
    return pd.concat(sweeps, ignore_index=True), pd.DataFrame(checks)


def load_d2_author_fits(raw_dir: str | Path) -> pd.DataFrame:
    """The authors' four-parameter fits (``Paper1_fit_4param.csv``): R_mem (Ω), α, i_0 (A),
    I_lim (A) and RMSE (V) per cell and cycle; cycles named Initial, C1, ..., C8."""
    return pd.read_csv(Path(raw_dir) / "Paper1_fit_4param.csv")


def load_d1_impedance(raw_dir: str | Path) -> pd.DataFrame:
    """Resistances from the D1 impedance measurements, per cell.

    ``HFR_ohm_cm2`` is the high-frequency resistance (source column ``Relec``).
    ``R_pol_ohm_cm2`` is the source column ``Rbf`` (*résistance basse fréquence*), the
    polarization resistance R_LF - R_HF: HFR + Rbf equals the local slope dV/di of the
    polarization curve, the low-frequency limit of the impedance (tests/test_datasets.py).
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


# --------------------------------------------------------------------------
# D7: pressure and temperature series of the FEMTO-ST stack type of D1, digitized from the vector figures 7 and 8
# of Zuo et al. (2025), doi:10.1016/j.apenergy.2025.125543 (data/digitized/D7/LOG.md). Stack quantities of ten
# 25 cm² cells; polarization curves ramped from 0 to 2 A/cm² in 8000 s; HFR at 0.6, 1, 1.5 and 2 A/cm². Only the
# cathode is pressurised (absolute pressures); the anode is at atmospheric pressure.
# --------------------------------------------------------------------------

D7_N_CELLS = 10
D7_FILES = {"pressure": ("D7_fig8a_polarization_pressure.csv", "D7_fig8f_hfr_pressure.csv", "p_cat_bar"),
            "temperature": ("D7_fig7a_polarization_temperature.csv", "D7_fig7f_hfr_temperature.csv", "T_C")}
D7_PRESSURE_SERIES_T_C = 60.0  # °C, tests 1, 2 and 5
D7_TEMPERATURE_SERIES_P_BAR = 3.0  # bar, tests 3-5


def load_d7(digitized_dir: str | Path, series: str = "pressure") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-cell polarization curves and HFR of the pressure series (Fig. 8: 60 °C, cathode at 1, 3 and 5 bar) or of
    the temperature series (Fig. 7: cathode at 3 bar; 40, 50 and 60 °C). Returns ``(pol, hfr)`` with the columns
    ``T_C``, ``p_cat_bar``, ``i_A_cm2`` and ``V_cell_V`` or ``HFR_ohm_cm2``."""
    pol_file, hfr_file, key = D7_FILES[series]
    pol = pd.read_csv(Path(digitized_dir) / pol_file)
    hfr = pd.read_csv(Path(digitized_dir) / hfr_file)
    pol["V_cell_V"] = pol["V_stack_V"] / D7_N_CELLS
    hfr["HFR_ohm_cm2"] = hfr["HFR_stack_ohm_cm2"] / D7_N_CELLS
    for df in (pol, hfr):
        if key == "p_cat_bar":
            df["T_C"] = D7_PRESSURE_SERIES_T_C
        else:
            df["p_cat_bar"] = D7_TEMPERATURE_SERIES_P_BAR
    return (pol[["T_C", "p_cat_bar", "i_A_cm2", "V_cell_V"]].sort_values([key, "i_A_cm2"]).reset_index(drop=True),
            hfr[["T_C", "p_cat_bar", "i_A_cm2", "HFR_ohm_cm2"]].sort_values([key, "i_A_cm2"]).reset_index(drop=True))
