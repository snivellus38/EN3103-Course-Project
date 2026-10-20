"""Generate report figures from the package and the processed data.

Figure IDs follow report/figure_registry.md:

* F-02  E°_rev(T) and E_tn(T) at 1 bar, 0-1000 °C; error of shortcut formulas
* F-03  Pressure and wet-gas dependence of E_rev at 80 °C
* F-04  (WE-17) measured D1 curves against E_rev and E_tn; thermoneutral current densities interpolated
        between points and from the model forms with 95 % intervals (reads
        report/results/WE17_thermoneutral_budget.csv, written by scripts/run_energy.py)
* F-05  Operating-regime map in the (T, V) plane
* F-06  (WE-10) D1 HFR vs temperature: membrane/remainder split, identifiability of the
        activation energy, equivalent membrane thickness
* F-07  (WE-06) Tafel analysis: D1 HFR-free overpotential, D9 anode vs full cell, Arrhenius
* F-08  (WE-05) error of the Tafel, asinh and linear approximations against Butler-Volmer
* F-09  (WE-11) remainder after the Tafel extrapolation: D1 with the best shape class, D9 split
        into the half-cells, Akaike weights of the three shape classes
* F-10  (WE-14) overpotential breakdown of D1 vs current density with the range of the model forms and
        the 95 % intervals of the budget (reads report/results/ID4_budget.csv, scripts/run_budget.py)
* F-11  (WE-15) change of each contribution with temperature: D1 40 → 60 °C, D9 30 → 80 °C
* F-12  (Module E, ID-3) profile likelihoods and correlation matrices of the fitting protocols (D1)
* F-13  (ID-2) in-silico study: coverage and RMSE of four quantities per protocol and design
        (reads report/results/ID2_summary.csv, written by scripts/run_insilico.py)
* F-14  (ID-3) inferred vs measured: ohmic resistance from polarization curves vs the measured HFR
        (D1, D9); Tafel slope of full-cell fits vs the anode half-cell (D9)
* F-15  (WE-18) loss-ledger waterfall at 2 A/cm² and 60 °C: mV, kWh/kg and ₹/kg of every term of V/η_F
* F-16  (WE-17) heat flux of D1 by mechanism (60 °C) and the share of the power released as heat, with the
        model-based thermoneutral current densities
* F-17  (WE-17, WE-20) specific electricity consumption and energy/exergy efficiencies of D1, with the range that
        the gas-permeation bound of the Faradaic efficiency allows, and the DOE stack targets
* F-19  (WE-12) cathode pressure: change of the cell voltage from 1 bar against the Nernst shift, and its parts
        (Zuo et al. 2025, digitized: data/digitized/D7)
* F-21  (WE-26) measured heat balance: water temperatures of a run, and the heat the anode water takes up against
        the heat released
* F-22  (WE-24a) impedance against the polarization curve at 60 °C, and the ohmic share of the overpotential
        and of its rise above 0.2 A/cm²

Usage::

    python scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter  # noqa: E402

from elyzer import (benchmarks, cell_model, datasets, decomposition, efficiency, energy, fitting,  # noqa: E402
                    ground_truth, heat_balance, impedance, kinetics, mass_transport, ohmic, pressure, thermo)
from elyzer import plotting as pl  # noqa: E402
from elyzer.constants import R_GAS, celsius_to_kelvin, kelvin_to_celsius  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures" / "generated"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "report" / "results"

BLUE, ORANGE, AQUA = pl.SERIES[:3]


def _label(ax, x, y, text, **kw):
    kw.setdefault("fontsize", 7)
    kw.setdefault("color", pl.INK_2)
    ax.annotate(text, (x, y), textcoords="offset points", **kw)


def fig_f02() -> None:
    t_b = thermo.shomate_boiling_point()
    T_liq = np.linspace(273.15, t_b, 200)
    T_gas = np.linspace(t_b, 1273.15, 800)
    branches = {
        "liquid": (T_liq, thermo.reversible_voltage_standard(T_liq, "liquid"),
                   thermo.thermoneutral_voltage(T_liq, "liquid")),
        "gas": (T_gas, thermo.reversible_voltage_standard(T_gas, "gas"),
                thermo.thermoneutral_voltage(T_gas, "gas")),
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(pl.WIDTH_FULL, 2.6),
                               gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.32})
    rows = []
    for phase, (T, e_rev, e_tn) in branches.items():
        a.plot(kelvin_to_celsius(T), e_tn, color=ORANGE)
        a.plot(kelvin_to_celsius(T), e_rev, color=BLUE)
        rows.append(pd.DataFrame({"panel": "a", "phase": phase, "T_C": kelvin_to_celsius(T),
                                  "E_rev_V": e_rev, "E_tn_V": e_tn}))

    tb_c = kelvin_to_celsius(t_b)
    tn_l, tn_g = branches["liquid"][2][-1], branches["gas"][2][0]
    a.annotate("", xy=(tb_c, tn_g), xytext=(tb_c, tn_l),
               arrowprops=dict(arrowstyle="<->", color=pl.INK_2, lw=0.6, shrinkA=0, shrinkB=0))
    a.text(tb_c + 18, 0.5 * (tn_l + tn_g), rf"$\Delta H_{{\mathrm{{vap}}}}/2F$ = {tn_l - tn_g:.2f} V",
           va="center", fontsize=7, color=pl.INK_2)

    offsets = {(298.15, "tn"): (6, 4), (298.15, "rev"): (12, -42),
               (1073.15, "tn"): (4, 5), (1073.15, "rev"): (4, 5)}
    for T, water in ((298.15, "liquid"), (1073.15, "gas")):
        for key, func, color in (("tn", thermo.thermoneutral_voltage, ORANGE),
                                 ("rev", thermo.reversible_voltage_standard, BLUE)):
            v = func(T, water)
            a.plot(kelvin_to_celsius(T), v, linestyle="none", color=color, **pl.MARKER)
            leader = dict(arrowstyle="-", color=pl.INK_2, lw=0.5, shrinkA=1, shrinkB=3)
            _label(a, kelvin_to_celsius(T), v, f"{v:.3f} V", xytext=offsets[(T, key)],
                   arrowprops=leader if (T, key) == (298.15, "rev") else None)

    mid = celsius_to_kelvin(450.0)
    a.text(450, thermo.thermoneutral_voltage(mid, "gas") + 0.025, r"$E_{\mathrm{tn}} = \Delta H/2F$",
           ha="center", va="bottom", fontsize=7.5)
    a.text(450, thermo.reversible_voltage_standard(mid, "gas") - 0.03,
           r"$E^{\circ}_{\mathrm{rev}} = \Delta G/2F$", ha="center", va="top", fontsize=7.5)
    a.set(xlabel="Temperature (°C)", ylabel="Voltage (V)", xlim=(0, 1000), ylim=(0.8, 1.6))
    a.legend(handles=[Line2D([0], [0], color=ORANGE, label=r"Thermoneutral voltage $E_{\mathrm{tn}}$"),
                      Line2D([0], [0], color=BLUE, label=r"Reversible voltage $E^{\circ}_{\mathrm{rev}}$")],
             loc="lower left")
    a.set_title("(a)  Characteristic voltages at 1 bar", loc="left", fontsize=8)

    T = np.linspace(298.15, 373.15, 151)
    exact = thermo.reversible_voltage_standard(T)
    shortcuts = {
        r"Linear, slope $\Delta S^{\circ}/2F$": thermo.reversible_voltage_linear(T),
        "Linear, slope 0.9 mV/K": thermo.reversible_voltage_linear(T, 0.9e-3),
        "LeRoy et al. fit": thermo.reversible_voltage_leroy(T),
    }
    Tc = kelvin_to_celsius(T)
    b.axhline(0, color=pl.AXIS, lw=0.6)
    for (name, e), color in zip(shortcuts.items(), (BLUE, ORANGE, AQUA)):
        err = 1e3 * (e - exact)
        b.plot(Tc, err, color=color, label=name)
        _label(b, Tc[-1], err[-1], f"{err[-1]:+.1f}", xytext=(3, -3))
        rows.append(pd.DataFrame({"panel": "b", "phase": name, "T_C": Tc, "error_mV": err}))
    b.set(xlabel="Temperature (°C)", ylabel="Shortcut − exact (mV)", xlim=(25, 100), ylim=(-6.5, 1.5))
    b.legend(loc="lower left")
    b.set_title("(b)  Shortcut formulas, liquid water", loc="left", fontsize=8)
    pl.save(fig, "F-02_reversible_thermoneutral_vs_T", OUT, pd.concat(rows, ignore_index=True))
    plt.close(fig)


def fig_f03() -> None:
    T = 353.15
    p = np.geomspace(1.0, 100.0, 300)
    e0 = thermo.reversible_voltage_standard(T)
    cases = {
        "(a)  Dry product gases": (thermo.reversible_voltage(T, p, p) - e0,
                                   thermo.reversible_voltage(T, p, 1.0) - e0),
        "(b)  Product gases saturated with water vapour": (
            thermo.reversible_voltage_cell(T, p, p) - e0,
            thermo.reversible_voltage_cell(T, p, 1.0) - e0),
    }
    fig, axes = plt.subplots(1, 2, figsize=(pl.WIDTH_FULL, 2.5), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    rows = []
    for ax, (title, (balanced, differential)) in zip(axes, cases.items()):
        ax.axhline(0, color=pl.AXIS, lw=0.6)
        ax.plot(p, 1e3 * balanced, color=BLUE, label=r"Balanced: $p_{\mathrm{c}} = p_{\mathrm{a}} = p$")
        ax.plot(p, 1e3 * differential, color=ORANGE,
                label=r"Differential: $p_{\mathrm{c}} = p$, $p_{\mathrm{a}}$ = 1 bar")
        for series, color in ((balanced, BLUE), (differential, ORANGE)):
            v = 1e3 * np.interp(np.log(30.0), np.log(p), series)
            ax.plot(30.0, v, linestyle="none", color=color, **pl.MARKER)
            _label(ax, 30.0, v, f"{v:+.1f} mV", xytext=(5, -9))
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set(xlim=(1, 100), xlabel="Electrode pressure $p$ (bar)")
        ax.set_title(title, loc="left", fontsize=8)
        rows.append(pd.DataFrame({"case": title[5:], "p_bar": p, "balanced_mV": 1e3 * balanced,
                                  "differential_mV": 1e3 * differential}))
    axes[0].set_ylabel(r"$E_{\mathrm{rev}} - E^{\circ}_{\mathrm{rev}}$ at 80 °C (mV)")
    axes[0].legend(loc="upper left")
    pl.save(fig, "F-03_pressure_wet_gas", OUT, pd.concat(rows, ignore_index=True))
    plt.close(fig)


def _d1_conditions(pol: pd.DataFrame) -> list[str]:
    return sorted(pol["condition"].unique(),
                  key=lambda c: pol.loc[pol["condition"] == c, "T_set_C"].iloc[0])


CONTROL_WORDS = {"i_tn": "dry gases", "i_tn_sat": "saturated gases"}


def fig_f04() -> None:
    """Regime map of D1 (WE-17): the measured curves against E_rev and E_tn, with the thermoneutral crossings
    interpolated between measured points and those of the model forms with their 95 % intervals (reads
    report/results/WE17_thermoneutral_budget.csv, written by scripts/run_energy.py)."""
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    summary = thermo.regime_summary(pol).set_index("condition")
    itn = pd.read_csv(RESULTS / "WE17_thermoneutral_budget.csv").set_index(["curve", "contribution"])
    rows = []
    conds = _d1_conditions(pol)
    fig, (a, b) = plt.subplots(1, 2, figsize=(pl.WIDTH_FULL, 2.8),
                               gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.28})

    e_rev_lo, e_rev_hi = summary["E_rev_V"].min(), summary["E_rev_V"].max()
    e_tn = summary["E_tn_V"].mean()
    x = np.array([0.0, 2.1])
    a.fill_between(x, 1.1, e_rev_lo, color=pl.NEUTRAL, lw=0)
    a.fill_between(x, e_rev_hi, e_tn, color=pl.ENDO, alpha=pl.WASH_ALPHA, lw=0)
    a.fill_between(x, e_tn, 2.15, color=pl.EXO, alpha=0.07, lw=0)
    a.fill_between(x, e_rev_lo, e_rev_hi, color=BLUE, alpha=0.35, lw=0)
    a.axhline(e_tn, color=ORANGE, lw=1.2)
    a.text(1.98, e_tn + 0.135, "Exothermic:\n$(V-E_{\\mathrm{tn}})\\,i$ rejected as heat", ha="right",
           va="center", fontsize=7, color=pl.INK_2)
    a.text(1.98, e_tn + 0.012, rf"$E_{{\mathrm{{tn}}}}$ = {e_tn:.3f} V (dry gases)", ha="right",
           va="bottom", fontsize=7, color=pl.INK_2)
    a.text(1.98, 0.5 * (e_rev_hi + e_tn), "Endothermic", ha="right", va="center", fontsize=7,
           color=pl.INK_2)
    a.text(0.05, e_rev_hi + 0.012, rf"$E_{{\mathrm{{rev}}}}$ = {e_rev_lo:.3f}–{e_rev_hi:.3f} V (wet gases)",
           va="bottom", fontsize=7, color=pl.INK_2)
    a.text(1.98, 1.15, "No electrolysis", ha="right", va="center", fontsize=7, color=pl.INK_2)

    for k, cond in enumerate(conds):
        g = pol[pol["condition"] == cond].sort_values("i_A_cm2")
        color = pl.ORDINAL_BLUE[k]
        label = f"{g['T_set_C'].iloc[0]:.0f} °C"
        a.plot(g["i_A_cm2"], g["V_cell_V"], color=color, lw=1.0, label=label, **pl.MARKER)
        b.plot(g["i_A_cm2"], g["V_cell_V"], color=color, lw=1.0, label=label, **pl.MARKER)
        s = summary.loc[cond]
        b.axhline(s["E_tn_sat_V"], color=color, lw=0.9)
        b.text(0.445, s["E_tn_sat_V"] - 0.002, rf"$E_{{\mathrm{{tn,sat}}}}$ {label}", ha="right",
               va="top", fontsize=6.5, color=pl.INK_2)
        c = int(g["T_set_C"].iloc[0])
        for name, (i_tn, e) in (("i_tn", (s["i_tn_A_cm2"], s["E_tn_V"])),
                                ("i_tn_sat", (s["i_tn_sat_A_cm2"], s["E_tn_sat_V"]))):
            m = itn.loc[(c, name)]
            b.errorbar(m["value"], e, xerr=m["U"], fmt="none", ecolor=color, elinewidth=1.3, capsize=2.5,
                       capthick=1.1, zorder=4)
            if np.isfinite(i_tn):
                b.plot(i_tn, e, linestyle="none", color=color, marker="D", markersize=5,
                       markeredgecolor=pl.SURFACE, markeredgewidth=0.8, zorder=5)
            rows.append({"T_set_C": c, "control_volume": CONTROL_WORDS[name], "E_tn_V": e,
                         "i_tn_interpolated_A_cm2": i_tn, "i_tn_model_A_cm2": m["value"], "i_tn_model_U_A_cm2": m["U"]})

    a.set(xlabel=r"Current density (A cm$^{-2}$)", ylabel="Cell voltage (V)", xlim=(0, 2.1),
          ylim=(1.1, 2.15))
    a.legend(title="D1 stack, 1 bar", loc="upper left", title_fontsize=7.5)
    a.set_title("(a)  Measured curves and heat regimes", loc="left", fontsize=8)

    b.axhline(e_tn, color=ORANGE, lw=1.2)
    b.text(0.445, e_tn - 0.002, r"$E_{\mathrm{tn}}$ (dry gases)", ha="right", va="top", fontsize=6.5,
           color=pl.INK_2)
    b.set(xlabel=r"Current density (A cm$^{-2}$)", xlim=(0, 0.45), ylim=(1.43, 1.60))
    b.legend(handles=[Line2D([0], [0], linestyle="none", marker="D", markersize=5, color=pl.INK_2,
                             markeredgecolor=pl.SURFACE, label="Interpolated"),
                      Line2D([0], [0], color=pl.INK_2, lw=1.3, marker="|", markersize=5,
                             label="Model forms, 95 %")],
             loc="lower right", title="Crossing", title_fontsize=7, fontsize=6.5)
    b.set_title("(b)  Thermoneutral crossings at low current", loc="left", fontsize=8)
    pl.save(fig, "F-04_D1_regimes", OUT, pd.DataFrame(rows))
    plt.close(fig)


def fig_f05() -> None:
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    t_b = thermo.shomate_boiling_point()
    Tc = np.linspace(0.0, 1000.0, 2001)
    e_rev, e_tn = thermo.standard_voltages(celsius_to_kelvin(Tc))
    fig, ax = plt.subplots(figsize=(pl.WIDTH_SINGLE + 0.8, 3.0))
    lo, hi = 0.8, 2.2
    ax.fill_between(Tc, lo, e_rev, color=pl.NEUTRAL, lw=0)
    ax.fill_between(Tc, e_rev, e_tn, color=pl.ENDO, alpha=pl.WASH_ALPHA, lw=0)
    ax.fill_between(Tc, e_tn, hi, color=pl.EXO, alpha=0.07, lw=0)
    liquid = Tc <= kelvin_to_celsius(t_b)
    for mask in (liquid, ~liquid):
        ax.plot(Tc[mask], e_tn[mask], color=ORANGE)
        ax.plot(Tc[mask], e_rev[mask], color=BLUE)

    v_lo, v_hi = pol["V_cell_V"].min(), pol["V_cell_V"].max()
    ax.plot([50, 50], [v_lo, v_hi], color=AQUA, lw=2.5, solid_capstyle="butt")
    ax.text(70, v_hi, "D1 PEM stack, 40–60 °C,\n0.03–2 A cm$^{-2}$", va="top", fontsize=7,
            color=pl.INK_2)
    e_soec = thermo.thermoneutral_voltage(1073.15, "gas")
    ax.plot(800, e_soec, linestyle="none", color=ORANGE, **pl.MARKER)
    ax.annotate(f"SOEC thermoneutral point\n800 °C, {e_soec:.2f} V", (800, e_soec),
                xytext=(-10, 30), textcoords="offset points", ha="right", fontsize=7,
                color=pl.INK_2, arrowprops=dict(arrowstyle="-", color=pl.INK_2, lw=0.5))
    ax.text(985, 2.12, "Exothermic", ha="right", va="top", fontsize=7.5, color=pl.INK_2)
    ax.text(985, 1.14, "Endothermic", ha="right", va="center", fontsize=7.5, color=pl.INK_2)
    ax.text(985, 0.86, "No electrolysis", ha="right", va="center", fontsize=7.5, color=pl.INK_2)
    ax.set(xlabel="Temperature (°C)", ylabel="Cell voltage (V)", xlim=(0, 1000), ylim=(lo, hi))
    ax.legend(handles=[Line2D([0], [0], color=ORANGE, label=r"$E_{\mathrm{tn}}$ (1 bar)"),
                       Line2D([0], [0], color=BLUE, label=r"$E^{\circ}_{\mathrm{rev}}$ (1 bar)"),
                       Line2D([0], [0], color=AQUA, lw=2.5, label="Measured range, D1")],
              loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.12))
    data = pd.DataFrame({"T_C": Tc, "E_rev_V": e_rev, "E_tn_V": e_tn})
    pl.save(fig, "F-05_regime_map_T_V", OUT, data)
    plt.close(fig)


def fig_f06() -> None:
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    T, hfr = celsius_to_kelvin(eis["T_C"].to_numpy()), eis["HFR_ohm_cm2"].to_numpy()
    result = ohmic.analyse_hfr(T, hfr)
    fit = result.springer
    ea_lo, ea_hi = result.admissible()
    kj = R_GAS / 1e3  # K -> kJ/mol
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(pl.WIDTH_FULL, 2.7), gridspec_kw={"wspace": 0.55})
    rows = []

    # (a) HFR against temperature with the split for the Springer activation energy
    Tc = np.linspace(38.0, 62.0, 121)
    Tk = celsius_to_kelvin(Tc)
    nominal = 127.0
    wet = ohmic.membrane_asr(nominal, ohmic.LAMBDA_LIQUID, Tk)
    dry = ohmic.membrane_asr(nominal, ohmic.LAMBDA_VAPOUR, Tk)
    mem, rest = fit.membrane_asr(Tk), fit.value("r_rest")
    a.fill_between(Tc, wet, dry, color=AQUA, alpha=0.22, lw=0)
    a.plot(Tc, np.full_like(Tc, rest), color=ORANGE)
    a.plot(Tc, mem, color=BLUE)
    a.plot(Tc, mem + rest, color=pl.INK, lw=1.0)
    a.plot(eis["T_C"], hfr, linestyle="none", color=pl.INK, **pl.MARKER)
    _label(a, 38.5, 0.226, "Measured HFR and fit", xytext=(0, 0))
    _label(a, 38.5, float(fit.membrane_asr(celsius_to_kelvin(38.5))), "Membrane", xytext=(0, 6))
    _label(a, 61.5, 0.103, f"{nominal:.0f} µm, λ = {ohmic.LAMBDA_VAPOUR:.0f}–{ohmic.LAMBDA_LIQUID:.0f}",
           xytext=(0, 0), ha="right", va="center")
    _label(a, 38.5, rest, r"Remainder $R_{\mathrm{x}}$", xytext=(0, 4))
    a.set(xlabel="Cell temperature (°C)", ylabel=r"Resistance ($\Omega$ cm$^2$)", xlim=(38, 62),
          ylim=(0, 0.25))
    a.set_title("(a)  Split at $E_{\\mathrm{a},\\sigma}$ = %.1f kJ/mol" % (ohmic.SPRINGER_EA_R * kj), loc="left",
                fontsize=8)
    rows.append(pd.DataFrame({"panel": "a", "T_C": Tc, "fit_ohm_cm2": mem + rest, "membrane_ohm_cm2": mem,
                              "remainder_ohm_cm2": rest, "nominal127_lambda22_ohm_cm2": wet,
                              "nominal127_lambda14_ohm_cm2": dry}))
    rows.append(pd.DataFrame({"panel": "a", "T_C": eis["T_C"], "hfr_measured_ohm_cm2": hfr}))

    # (b) remainder against the assumed activation energy; profile-likelihood interval
    ea = np.linspace(6.0, 16.0, 201)
    rx = np.array([ohmic.fit_hfr_temperature(T, hfr, ohmic.activation_temperature(e)).value("r_rest")
                   for e in ea])
    b.axvspan(6.0, ea_hi * kj, color=pl.NEUTRAL, lw=0)
    b.axhline(0, color=pl.AXIS, lw=0.8)
    b.plot(ea, rx, color=ORANGE, alpha=0.35, lw=1.2)
    inside = (ea >= ea_lo * kj) & (ea <= ea_hi * kj)
    b.plot(ea[inside], rx[inside], color=ORANGE, lw=2.0)
    for name, value in ohmic.ACTIVATION_ENERGY_KJ.items():
        r = ohmic.fit_hfr_temperature(T, hfr, ohmic.activation_temperature(value)).value("r_rest")
        b.plot(value, r, linestyle="none", color=ORANGE, **pl.MARKER)
        offset = {"Meier": (5, -9), "Springer": (-5, 2), "Weber": (-5, 3)}[name.split()[0]]
        _label(b, value, r, name.split(" ")[0], xytext=offset, ha="left" if offset[0] > 0 else "right")
    b.plot(result.free.ea_r * kj, result.free.value("r_rest"), linestyle="none", marker="o", markersize=4.5,
           markerfacecolor=pl.SURFACE, markeredgecolor=pl.INK_2, markeredgewidth=0.9)
    _label(b, result.free.ea_r * kj, result.free.value("r_rest"), "Least-squares\noptimum", xytext=(4, -10),
           va="top")
    b.text(6.3, 0.112, "95 % profile\ninterval of $E_{\\mathrm{a},\\sigma}$", fontsize=6.5, color=pl.INK_2, va="top")
    b.set(xlabel=r"Assumed $E_{\mathrm{a},\sigma}$ (kJ/mol)", ylabel=r"$R_{\mathrm{x}}$ ($\Omega$ cm$^2$)",
          xlim=(6, 16), ylim=(-0.06, 0.12), xticks=[6, 8, 10, 12, 14, 16])
    b.set_title("(b)  Remainder vs $E_{\\mathrm{a},\\sigma}$", loc="left", fontsize=8)
    rows.append(pd.DataFrame({"panel": "b", "Ea_kJ_mol": ea, "remainder_ohm_cm2": rx,
                              "admissible": inside}))

    # (c) equivalent membrane thickness against the assumed water content
    lam = np.linspace(10.0, 24.0, 141)
    r_mem = {key: ohmic.fit_hfr_temperature(T, hfr, e).value("r_mem_ref") for key, e in
             (("lo", ea_lo), ("hi", ea_hi))}
    thick = {key: ohmic.equivalent_thickness(r, lam, ohmic.SPRINGER_T_REF) for key, r in r_mem.items()}
    central = ohmic.equivalent_thickness(fit.value("r_mem_ref"), lam, ohmic.SPRINGER_T_REF)
    c.fill_between(lam, thick["hi"], thick["lo"], color=BLUE, alpha=0.16, lw=0)
    c.plot(lam, central, color=BLUE)
    for value, text, x, ha in ((nominal, "127 µm", 23.7, "right"),
                               (ohmic.NAFION_THICKNESS_UM["N117"], "183 µm (N117)", 10.3, "left")):
        c.axhline(value, color=pl.INK_2, lw=0.7)
        _label(c, x, value, text, xytext=(0, 2.5), va="bottom", ha=ha)
    for value, text in ((ohmic.LAMBDA_VAPOUR, "vapour,\n30 °C"), (ohmic.LAMBDA_LIQUID, "liquid")):
        c.axvline(value, color=pl.AXIS, lw=0.8)
        _label(c, value, 292, text, xytext=(2, 0), va="top", fontsize=6.5)
    c.set(xlabel=r"Water content $\lambda$", ylabel=r"Equivalent thickness ($\mu$m)", xlim=(10, 24),
          ylim=(60, 300))
    c.set_title("(c)  Thickness vs hydration", loc="left", fontsize=8)
    rows.append(pd.DataFrame({"panel": "c", "lambda": lam, "thickness_um": central,
                              "thickness_low_um": thick["hi"], "thickness_high_um": thick["lo"]}))
    pl.save(fig, "F-06_hfr_temperature", OUT, pd.concat(rows, ignore_index=True))
    plt.close(fig)


D9 = ROOT / "data" / "digitized" / "D9"
TAFEL_I_MAX = 0.21  # A/cm², upper end of the D1 Tafel fits (six points)


def _tafel_band(ax, i, eta, color, i_plot, fit_max):
    """Tafel line with its 95 % confidence band inside the fit range and an extrapolation."""
    line = kinetics.fit_line(np.log10(i), eta)
    x = np.log10(i_plot)
    y = line.a + line.b * x
    X = np.column_stack([np.ones_like(x), x])
    hw = line.t95() * np.sqrt(np.einsum("ij,jk,ik->i", X, line.cov, X))
    inside = i_plot <= fit_max * 1.0001
    ax.fill_between(i_plot[inside], (y - hw)[inside], (y + hw)[inside], color=color, alpha=0.18, lw=0)
    ax.plot(i_plot[inside], y[inside], color=color, lw=1.2)
    ax.plot(i_plot[~inside], y[~inside], color=color, lw=1.0, linestyle=(0, (3, 2)))
    return line, y, hw


def fig_f07() -> None:
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    pts = kinetics.d1_kinetic_overpotential(pol, eis)
    kin = datasets.load_d9_kinetics(D9)
    pub = datasets.load_d9_exchange_current(D9)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(pl.WIDTH_FULL, 2.7), gridspec_kw={"wspace": 0.5})
    rows = []

    # (a) D1: HFR-free overpotential with Tafel fits up to TAFEL_I_MAX
    i_plot = np.geomspace(0.02, 2.2, 200)
    for k, (t_set, g) in enumerate(pts.groupby("T_set_C")):
        g = g.sort_values("i_A_cm2")
        colour = pl.ORDINAL_BLUE[k]
        fit_pts = g[g["i_A_cm2"] <= TAFEL_I_MAX]
        line, y, hw = _tafel_band(a, fit_pts["i_A_cm2"], fit_pts["eta_V"], colour, i_plot, TAFEL_I_MAX)
        inside = g["i_A_cm2"] <= TAFEL_I_MAX
        a.plot(g.loc[inside, "i_A_cm2"], g.loc[inside, "eta_V"], linestyle="none", color=colour,
               label=f"{t_set:.0f} °C", **pl.MARKER)
        a.plot(g.loc[~inside, "i_A_cm2"], g.loc[~inside, "eta_V"], linestyle="none", marker="o",
               markersize=4.0, markerfacecolor=pl.SURFACE, markeredgecolor=colour, markeredgewidth=0.9)
        rows.append(pd.DataFrame({"panel": "a", "T_set_C": t_set, "i_A_cm2": g["i_A_cm2"], "eta_V": g["eta_V"],
                                  "in_fit": inside}))
        rows.append(pd.DataFrame({"panel": "a_fit", "T_set_C": t_set, "i_A_cm2": i_plot, "eta_V": y,
                                  "band_hw_V": hw}))
    a.set_xscale("log")
    a.set(xlabel=r"Current density (A cm$^{-2}$)", ylabel="HFR-free overpotential (V)",
          xlim=(0.02, 2.2), ylim=(0.23, 0.43))
    a.legend(title="D1, fit ≤ 0.21 A cm$^{-2}$", loc="upper left", title_fontsize=7)
    a.set_title("(a)  D1 full cell", loc="left", fontsize=8)

    # (b) D9 at 80 °C: anode alone vs full cell (anode + cathode)
    T80 = kin[kin["T_C"] == 80.0]
    oer = T80[T80["electrode"] == "anode"].sort_values("i_A_cm2")
    her = T80[T80["electrode"] == "cathode"].sort_values("i_A_cm2")
    cell = oer["eta_V"].to_numpy() - np.interp(oer["i_A_cm2"], her["i_A_cm2"], her["eta_V"])
    i_plot = np.geomspace(0.008, 0.12, 100)
    for label, eta, colour in (("Cell", cell, ORANGE), ("Anode", oer["eta_V"].to_numpy(), BLUE)):
        line, y, hw = _tafel_band(b, oer["i_A_cm2"].to_numpy(), eta, colour, i_plot, 0.12)
        b.plot(oer["i_A_cm2"], eta, linestyle="none", color=colour, label=f"{label}: {1e3 * line.b:.1f} mV/dec",
               **pl.MARKER)
        rows.append(pd.DataFrame({"panel": "b", "series": label, "i_A_cm2": oer["i_A_cm2"], "eta_V": eta}))
    b.set_xscale("log")
    b.set(xlabel=r"Current density (A cm$^{-2}$)", ylabel="Kinetic overpotential (V)", xlim=(0.008, 0.12),
          ylim=(0.21, 0.30))
    b.legend(loc="upper left", fontsize=6.5, handletextpad=0.3)
    b.set_title("(b)  D9 at 80 °C", loc="left", fontsize=8)

    # (c) D9 exchange current densities: Arrhenius fits, normalised at 80 °C
    for electrode, colour, name, weighted in (("anode", BLUE, "OER", True), ("cathode", AQUA, "HER", False)):
        p = pub[pub["electrode"] == electrode].sort_values("T_K")
        fit = kinetics.fit_arrhenius(p["T_K"], p["i0_A_cm2"], p["i0_err_A_cm2"] if weighted else None)
        ref = fit.i0(353.15)
        x = 1e3 / p["T_K"]
        c.errorbar(x, p["i0_A_cm2"] / ref, yerr=p["i0_err_A_cm2"] / ref, linestyle="none", color=colour,
                   elinewidth=0.8, capsize=0, **pl.MARKER)
        Tl = np.linspace(300.0, 356.0, 50)
        c.plot(1e3 / Tl, fit.i0(Tl) / ref, color=colour, lw=1.2,
               label=f"{name}: {fit.ea / 1e3:.1f} ± {fit.ea_hw / 1e3:.1f} kJ/mol")
        rows.append(pd.DataFrame({"panel": "c", "series": name, "T_K": p["T_K"], "i0_A_cm2": p["i0_A_cm2"],
                                  "i0_rel": p["i0_A_cm2"] / ref}))
    c.set_yscale("log")
    c.yaxis.set_major_locator(FixedLocator([0.2, 0.3, 0.5, 1.0]))
    c.yaxis.set_major_formatter(ScalarFormatter())
    c.yaxis.set_minor_locator(FixedLocator([]))
    c.set(xlabel=r"$1000/T$ (K$^{-1}$)", ylabel=r"$i_0/i_0$(80 °C)", xlim=(2.80, 3.33), ylim=(0.12, 1.3))
    c.legend(loc="lower left", fontsize=6.5, handlelength=1.2)
    c.set_title("(c)  D9 exchange currents", loc="left", fontsize=8)
    pl.save(fig, "F-07_tafel_analysis", OUT, pd.concat(rows, ignore_index=True))
    plt.close(fig)


def fig_f08() -> None:
    T = 353.15
    x = np.linspace(-2.0, 8.0, 301)  # log10(i/i0)
    share = np.linspace(0.1, 0.9, 161)  # alpha_a/(alpha_a + alpha_c), with alpha_a + alpha_c = 1
    X, S = np.meshgrid(x, share)
    i = 10.0**X
    exact = kinetics.overpotential_bv(i, 1.0, S, 1.0 - S, T)
    approx = {
        "(a)  Tafel": kinetics.overpotential_tafel(i, 1.0, kinetics.tafel_slope(S, T)),
        r"(b)  asinh, $\alpha$ = 0.5": kinetics.overpotential_asinh(i, 1.0, 0.5, T),
        "(c)  Linear": kinetics.overpotential_linear(i, 1.0, 1.0, T),
    }
    levels = [0.0, 1.0, 10.0, 100.0, 1e300]
    colours = [pl.NEUTRAL, *pl.ORDINAL_BLUE]
    from matplotlib import patheffects

    halo = [patheffects.withStroke(linewidth=3.5, foreground=pl.SURFACE)]
    # D9 HER at 80 °C over its current range, with the authors' alpha_a = alpha_c = 0.5
    t = kinetics.d9_half_cell_kinetics(datasets.load_d9_kinetics(D9))
    i0_her = float(t.loc[t["T_C"] == 80.0, "i0_her_A_cm2"].iloc[0])
    pol9 = datasets.load_d9_polarization(D9)
    her_range = np.log10(np.array([pol9["i_A_cm2"].min(), pol9["i_A_cm2"].max()]) / i0_her)
    fig, axes = plt.subplots(1, 3, figsize=(pl.WIDTH_FULL, 2.4), sharey=True, gridspec_kw={"wspace": 0.12})
    rows = []
    for ax, (title, eta) in zip(axes, approx.items()):
        err = 1e3 * np.abs(eta - exact)
        ax.contourf(X, S, err, levels=levels, colors=colours)
        ax.contour(X, S, err, levels=[1.0, 10.0], colors=[pl.INK_2], linewidths=0.5)
        ax.plot(her_range, [0.5, 0.5], color=pl.INK, lw=1.8, solid_capstyle="butt", path_effects=halo)
        ax.text(her_range.mean(), 0.53, "HER, D9", ha="center", va="bottom", fontsize=6.5, color=pl.INK,
                path_effects=halo)
        ax.set(xlabel=r"$\log_{10}(i/i_0)$", xlim=(-2, 8), ylim=(0.1, 0.9), xticks=[-2, 0, 2, 4, 6, 8])
        ax.grid(False)
        ax.set_title(title, loc="left", fontsize=8)
        rows.append(pd.DataFrame({"approximation": title[5:], "log10_i_over_i0": X.ravel(),
                                  "alpha_a_share": S.ravel(), "error_mV": err.ravel()})[::25])
    axes[0].set_ylabel(r"$\alpha_\mathrm{a}/(\alpha_\mathrm{a} + \alpha_\mathrm{c})$")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c_) for c_ in colours]
    fig.legend(handles, ["< 1 mV", "1–10 mV", "10–100 mV", "> 100 mV"], loc="upper center", ncols=4,
               bbox_to_anchor=(0.5, -0.02), title="Error against Butler–Volmer at 80 °C", title_fontsize=7.5)
    pl.save(fig, "F-08_kinetic_approximations", OUT, pd.concat(rows, ignore_index=True))
    plt.close(fig)


FORM_COLOURS = {"linear": BLUE, "pole": ORANGE, "saturating": AQUA}


def fig_f09() -> None:
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    fig = plt.figure(figsize=(pl.WIDTH_FULL, 4.9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.62, wspace=0.3)
    a, b, c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    rows = []

    # (a) D1: remainder after the Tafel line of WE-06, prediction band, best form per temperature
    rems = mass_transport.d1_remainders(pol, eis)
    i_band = np.geomspace(0.02, 2.05, 200)
    band = np.max([rem.prediction_uncertainty(i_band) for rem in rems.values()], axis=0)
    a.fill_between(i_band, -1e3 * band, 1e3 * band, color=pl.NEUTRAL, lw=0, zorder=0)
    a.axhline(0, color=pl.AXIS, lw=0.6)
    for k, (t_set, rem) in enumerate(rems.items()):
        colour = pl.ORDINAL_BLUE[k]
        best = mass_transport.best_form(mass_transport.compare_forms(rem))
        i_fit = np.linspace(0.0, 2.05, 120)
        a.plot(i_fit, 1e3 * best.value(i_fit), color=colour, lw=1.2)
        a.plot(rem.i, 1e3 * rem.values, linestyle="none", color=colour, label=f"{t_set} °C, {best.form}", **pl.MARKER)
        rows.append(pd.DataFrame({"panel": "a", "series": f"D1 {t_set} C", "i_A_cm2": rem.i,
                                  "remainder_mV": 1e3 * rem.values,
                                  "prediction_hw_mV": 1e3 * rem.prediction_uncertainty(rem.i)}))
        rows.append(pd.DataFrame({"panel": "a_fit", "series": f"D1 {t_set} C {best.form}", "i_A_cm2": i_fit,
                                  "remainder_mV": 1e3 * best.value(i_fit)}))
    a.annotate("Tafel fit", (0.11, -4.5), ha="center", va="top", fontsize=6.5, color=pl.INK_2)
    a.plot([0.026, 0.21], [-3.5, -3.5], color=pl.INK_2, lw=0.6)
    a.set(xlabel=r"Current density (A cm$^{-2}$)", ylabel="Remainder (mV)", xlim=(0, 2.1), ylim=(-15, 82))
    handles, labels = a.get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color=pl.NEUTRAL))
    labels.append("95 % prediction band")
    a.legend(handles, labels, loc="upper left", fontsize=6.5, title="Best form (AICc)", title_fontsize=6.5)
    a.set_title("(a)  D1 stack", loc="left", fontsize=8)

    # (b) D9 at 80 °C: cell, anode and cathode side after their own Tafel lines
    over = mass_transport.d9_overpotentials(datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True))
    rems9 = mass_transport.d9_remainders(over)[80.0]
    cell, anode = rems9["cell"], rems9["anode"]
    band9 = cell.prediction_uncertainty(cell.i)
    b.fill_between(cell.i, -1e3 * band9, 1e3 * band9, color=pl.NEUTRAL, lw=0, zorder=0)
    b.axhline(0, color=pl.AXIS, lw=0.6)
    series = {"Cell": cell.values, "Anode": anode.values, "Cathode side": mass_transport.cathode_share(rems9)}
    for (name, values), colour in zip(series.items(), (BLUE, ORANGE, AQUA)):
        b.plot(cell.i, 1e3 * values, color=colour, label=name)
        _label(b, cell.i[-1], 1e3 * values[-1], name, xytext=(4, 0), va="center")
        rows.append(pd.DataFrame({"panel": "b", "series": f"D9 80 C {name}", "i_A_cm2": cell.i,
                                  "remainder_mV": 1e3 * values}))
    b.set(xlabel=r"Current density (A cm$^{-2}$)", ylabel="Remainder (mV)", xlim=(0, 4.0), ylim=(-50, 110),
          xticks=[0, 1, 2, 3, 4])
    b.legend(loc="upper left", fontsize=6.5)
    b.set_title("(b)  D9 at 80 °C: cell and half-cells", loc="left", fontsize=8)

    # (c) Akaike weights of the three shape classes
    groups = [("D1, Tafel fit\nto 0.1 A cm$^{-2}$", mass_transport.d1_remainders(pol, eis, 0.1)),
              ("D1, Tafel fit\nto 0.21 (default)", rems),
              ("D1, Tafel fit\nto 0.3 A cm$^{-2}$", mass_transport.d1_remainders(pol, eis, 0.3)),
              ("D9 cell, Tafel fit\n0.01–0.1 A cm$^{-2}$",
               {int(T): r["cell"] for T, r in mass_transport.d9_remainders(over).items()})]
    x, ticks, ticklabels = 0.0, [], []
    for name, group in groups:
        start = x
        for t, rem in group.items():
            w = mass_transport.selection_table(mass_transport.compare_forms(rem)).set_index("form")["w_aicc"]
            bottom = 0.0
            for form in mass_transport.FORMS:
                c.bar(x, w[form], width=0.62, bottom=bottom, color=FORM_COLOURS[form],
                      edgecolor=pl.SURFACE, linewidth=0.8)
                bottom += w[form]
            rows.append(pd.DataFrame({"panel": "c", "series": f"{name}, {t} C", "form": list(mass_transport.FORMS),
                                      "w_aicc": [w[f] for f in mass_transport.FORMS]}))
            ticks.append(x)
            ticklabels.append(f"{t}")
            x += 1.0
        c.text(0.5 * (start + x - 1.0), -0.2, name, ha="center", va="top", fontsize=7, color=pl.INK_2,
               transform=c.get_xaxis_transform())
        x += 0.8
    c.set_xticks(ticks, ticklabels)
    c.tick_params(axis="x", length=0)
    c.set(ylabel=r"Akaike weight ($w_{\mathrm{AICc}}$)", ylim=(0, 1), xlim=(-0.7, x - 1.1), yticks=[0, 0.5, 1])
    c.grid(axis="x", visible=False)
    c.text(-0.75, -0.035, r"$T$ (°C)", ha="right", va="top", fontsize=7.5, color=pl.INK_2,
           transform=c.get_xaxis_transform())
    c.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=FORM_COLOURS[f]) for f in mass_transport.FORMS],
             labels=["Linear", "Pole (limiting current)", "Saturating logarithm"], loc="upper center",
             bbox_to_anchor=(0.5, 1.2), ncols=3, fontsize=7)
    c.set_title("(c)  Support for the three shape classes", loc="left", fontsize=8, pad=16)
    pl.save(fig, "F-09_mass_transport_remainder", OUT, pd.concat(rows, ignore_index=True))
    plt.close(fig)


_FITS: dict = {}


def _d1_protocols():
    """D1 fit data and the fits of all protocols (computed once per run)."""
    if not _FITS:
        data = cell_model.d1_fit_data(pd.read_csv(PROCESSED / "D1_polarization.csv"),
                                      pd.read_csv(PROCESSED / "D1_impedance.csv"))
        _FITS["data"] = data
        _FITS["per_curve"], _FITS["global"] = fitting.protocol_fits(data)
    return _FITS["data"], _FITS["per_curve"], _FITS["global"]


PARAM_LABELS = {"b": r"$b$", "alpha": r"$\alpha$", "log10_i0": r"$\log i_0$", "log10_i0_ref": r"$\log i_{0,\mathrm{ref}}$",
                "Ea_kJ": r"$E_\mathrm{a}$", "R_ohm": r"$R_\Omega$", "R_mt": r"$R_\mathrm{mt}$", "q_mt": r"$1/i_\mathrm{c}$"}


def _normalised(prof: fitting.Profile, result: fitting.FitResult) -> np.ndarray:
    """Profile statistic scaled so that the 95 % limit is 1."""
    return (prof.ssr - result.ssr) / (prof.threshold - result.ssr)


def fig_f12() -> None:
    from matplotlib.colors import LinearSegmentedColormap

    data, per_curve, glob = _d1_protocols()
    d60 = fitting.curve_data(data, 60)
    hfr60 = float(d60["HFR_ohm_cm2"].mean())
    fig = plt.figure(figsize=(pl.WIDTH_FULL, 4.9))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], hspace=0.75, wspace=0.55)
    top = grid[0, :].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.3)
    a, b = fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])
    rows = []

    # (a) profile of R_Ω at 60 °C: polarization only, without and with a saturating transport term
    r_grid = np.linspace(0.05, 0.26, 85)
    a.axhline(1.0, color=pl.INK_2, lw=0.8)
    a.text(0.258, 1.05, "95 % limit", fontsize=6.5, color=pl.INK_2, va="bottom", ha="right")
    for key, colour, label in (("1a", BLUE, "1a: Tafel + $R_\\Omega$"), ("1b", ORANGE, "1b: + saturating transport")):
        r = per_curve[key][60]
        prof = fitting.profile(r, d60, "R_ohm", grid=r_grid)
        y = _normalised(prof, r)
        a.plot(r_grid, y, color=colour, label=label)
        rows.append(pd.DataFrame({"panel": "a", "series": key, "R_ohm": r_grid, "normalised_profile": y}))
    a.axvline(hfr60, color=pl.INK, lw=1.0, label="Measured HFR")
    a.set(xlabel=r"$R_\Omega$ at 60 °C ($\Omega$ cm$^2$)", ylabel="Profile statistic (95 % limit = 1)",
          xlim=(0.05, 0.26), ylim=(0, 4))
    a.legend(loc="upper left", fontsize=6.5)
    a.set_title("(a)  $R_\\Omega$ from the polarization curve alone", loc="left", fontsize=8)

    # (b) profile of the Tafel slope at 60 °C with R_Ω fixed at the HFR
    b_grid = np.linspace(0.010, 0.080, 71)
    b.axhline(1.0, color=pl.INK_2, lw=0.8)
    for key, colour, label in (("2a", BLUE, "2a: linear"), ("2b", ORANGE, "2b: saturating")):
        r = per_curve[key][60]
        prof = fitting.profile(r, d60, "b", grid=b_grid)
        y = _normalised(prof, r)
        b.plot(1e3 * b_grid, y, color=colour, label=label)
        rows.append(pd.DataFrame({"panel": "b", "series": key, "b_mV_dec": 1e3 * b_grid, "normalised_profile": y}))
    b.set(xlabel=r"$b$ at 60 °C (mV dec$^{-1}$)", ylabel="Profile statistic", xlim=(10, 120), ylim=(0, 4),
          xticks=[25, 50, 75, 100])
    b.legend(loc="center right", fontsize=6.5, handlelength=1.2)
    b.set_title("(b)  Tafel slope, $R_\\Omega$ = HFR", loc="left", fontsize=8)

    # (c) correlation matrices
    cmap = LinearSegmentedColormap.from_list("diverging", [pl.ENDO, pl.NEUTRAL, pl.EXO])
    for k, (key, r, title) in enumerate((("1b", per_curve["1b"][60], "(c)  1b, 60 °C"),
                                         ("2b", per_curve["2b"][60], "(d)  2b, 60 °C"),
                                         ("3a", glob["3a"], "(e)  3a, 40–60 °C"))):
        ax = fig.add_subplot(grid[1, k])
        corr = r.correlation()
        ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
        labels = [PARAM_LABELS[n.split("[")[0]] for n in corr.columns]
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.tick_params(length=0)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for (row, col), v in np.ndenumerate(corr.to_numpy()):
            if row != col:
                ax.text(col, row, f"{v:.2f}".replace("-0.", "−.").replace("0.", ".").replace("1.00", "1"),
                        ha="center", va="center", fontsize=5.5, color=pl.SURFACE if abs(v) > 0.75 else pl.INK)
        ax.set_title(title, loc="left", fontsize=8)
        rows.append(corr.reset_index().melt(id_vars="index", var_name="column", value_name="correlation")
                    .assign(panel=key))
    pl.save(fig, "F-12_profiles_correlations", OUT, pd.concat(rows, ignore_index=True))
    plt.close(fig)


_D9: dict = {}


def _d9_ground_truth():
    """D9 fit data, the per-temperature protocol fits and the R_Ω profiles (computed once per run)."""
    if not _D9:
        pol, hfr = datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True)
        data = cell_model.d9_fit_data(pol, hfr)
        _D9["data"], _D9["over"] = data, mass_transport.d9_overpotentials(pol, hfr)
        _D9["fits"] = ground_truth.d9_protocols(data)
        _D9["profiles"] = ground_truth.d9_ohmic_profiles(_D9["fits"], data)
    return _D9


def _interval_marker(ax, x, v, lo, hi, colour, marker, label=None):
    ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=colour, marker=marker, markersize=5, markeredgecolor=pl.SURFACE,
                markeredgewidth=0.8, elinewidth=1.0, capsize=0, linestyle="none", label=label)


def _category_axis(ax, labels):
    ax.set_xticks(range(len(labels)), labels)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, len(labels) - 0.5)


def fig_f14() -> None:
    data, per_curve, glob = _d1_protocols()
    hfr = data.groupby("curve")["HFR_ohm_cm2"].mean()
    d9 = _d9_ground_truth()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(pl.WIDTH_FULL, 3.2),
                                  gridspec_kw={"width_ratios": [3, 6, 6], "wspace": 0.38})
    grid = np.linspace(0.0, 0.3, 121)
    rows = []
    measured = {"color": pl.INK, "lw": 1.6, "solid_capstyle": "butt"}

    # (a) D1: R_Ω of the polarization-only protocols against the measured HFR
    series = (("1a", BLUE, "o", -0.27), ("3d", BLUE, "s", -0.09), ("1b", ORANGE, "o", 0.09), ("3e", ORANGE, "s", 0.27))
    for k, t in enumerate((40, 50, 60)):
        a.plot([k - 0.4, k + 0.4], [hfr[t]] * 2, **measured)
        for key, colour, marker, dx in series:
            if key in per_curve:
                r, d, name = per_curve[key][t], fitting.curve_data(data, t), "R_ohm"
            else:
                r, d, name = glob[key], data, f"R_ohm[{t}]"
            lo, hi = fitting.profile(r, d, name, grid=grid).interval
            lo = 0.0 if np.isnan(lo) else lo
            hi = grid[-1] if np.isnan(hi) else hi
            _interval_marker(a, k + dx, r.value(name), lo, hi, colour, marker)
            rows.append({"panel": "a", "dataset": "D1", "T_C": t, "protocol": key, "quantity": "R_ohm",
                         "value": r.value(name), "low": lo, "high": hi, "measured_low": hfr[t], "measured_high": hfr[t]})
    _category_axis(a, ["40", "50", "60"])
    a.set(xlabel="Temperature (°C)", ylabel=r"$R_\Omega$ ($\Omega$ cm$^2$)", ylim=(-0.008, 0.3))
    a.set_title("(a)  D1, $R_\\Omega$", loc="left", fontsize=8)

    # (b) D9: R_Ω of the polarization-only protocols against the range of the measured HFR
    temps = sorted(d9["fits"]["1a"])
    rng = ground_truth.d9_hfr_range(d9["data"])
    for k, t in enumerate(temps):
        b.add_patch(plt.Rectangle((k - 0.4, rng.loc[t, "min"]), 0.8, rng.loc[t, "max"] - rng.loc[t, "min"],
                                  facecolor=pl.NEUTRAL, edgecolor=pl.INK, lw=0.8))
        for key, colour, dx in (("1a", BLUE, -0.15), ("1b", ORANGE, 0.15)):
            r, (lo, hi) = d9["fits"][key][t], d9["profiles"][(key, t)].interval
            lo = 0.0 if np.isnan(lo) else lo
            _interval_marker(b, k + dx, r.value("R_ohm"), lo, hi, colour, "o")
            rows.append({"panel": "b", "dataset": "D9", "T_C": t, "protocol": key, "quantity": "R_ohm",
                         "value": r.value("R_ohm"), "low": lo, "high": hi, "measured_low": rng.loc[t, "min"],
                         "measured_high": rng.loc[t, "max"]})
    _category_axis(b, [f"{t}" for t in temps])
    b.set(xlabel="Temperature (°C)", ylim=(-0.008, 0.3))  # same quantity and scale as (a)
    b.set_title("(b)  D9, $R_\\Omega$", loc="left", fontsize=8)

    # (c) D9: Tafel slope of the full-cell protocols against the anode's own (half-cell)
    ref = ground_truth.d9_anode_reference(d9["over"])
    for k, t in enumerate(temps):
        v, hw = 1e3 * ref.loc[float(t), "b_anode"], 1e3 * ref.loc[float(t), "b_anode_hw"]
        c.add_patch(plt.Rectangle((k - 0.4, v - hw), 0.8, 2 * hw, facecolor=pl.NEUTRAL, edgecolor=pl.INK, lw=0.8))
        rows.append({"panel": "c", "dataset": "D9", "T_C": t, "protocol": "anode half-cell", "quantity": "b_mV_dec",
                     "value": v, "low": v - hw, "high": v + hw})
        for key, colour, dx in (("1a", BLUE, -0.2), ("2a", AQUA, 0.0), ("2b", ORANGE, 0.2)):
            r = d9["fits"][key][t]
            v, hw = 1e3 * r.value("b"), 1e3 * r.half_width("b")
            _interval_marker(c, k + dx, v, v - hw, v + hw, colour, "D" if key.startswith("2") else "o")
            rows.append({"panel": "c", "dataset": "D9", "T_C": t, "protocol": key, "quantity": "b_mV_dec",
                         "value": v, "low": v - hw, "high": v + hw})
    _category_axis(c, [f"{t}" for t in temps])
    c.set(xlabel="Temperature (°C)", ylabel=r"Tafel slope $b$ (mV dec$^{-1}$)", ylim=(35, 85))
    c.set_title("(c)  D9, Tafel slope", loc="left", fontsize=8)

    def marker(colour, symbol):
        return Line2D([0], [0], color=colour, marker=symbol, linestyle="none", markersize=5,
                      markeredgecolor=pl.SURFACE, markeredgewidth=0.8)

    handles = [Line2D([0], [0], **measured), plt.Rectangle((0, 0), 1, 1, facecolor=pl.NEUTRAL, edgecolor=pl.INK, lw=0.8),
               marker(BLUE, "o"), marker(BLUE, "s"), marker(ORANGE, "o"), marker(ORANGE, "s"), marker(AQUA, "D"),
               marker(ORANGE, "D")]
    labels = ["Measured HFR (D1)", "Measured: HFR range (b), anode half-cell (c)", r"1a: Tafel + $R_\Omega$",
              r"3d: Tafel + $R_\Omega$, global", "1b: + saturating transport", "3e: + saturating transport, global",
              "2a: HFR, linear transport", "2b: HFR, saturating transport"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=4, fontsize=6.5,
               columnspacing=1.0, handletextpad=0.4)
    pl.save(fig, "F-14_inferred_vs_measured", OUT, pd.DataFrame(rows))
    plt.close(fig)


def fig_f10() -> None:
    """WE-14: the overpotential V - E_rev of D1 split into ohmic, activation and transport (and unassigned) losses,
    at the midpoint of the model forms, with the range of the forms for the activation/transport boundary and the
    95 % intervals of the budget at 0.5, 1 and 2 A/cm²."""
    data, _, _ = _d1_protocols()
    budget = pd.read_csv(RESULTS / "ID4_budget.csv").set_index(["curve", "i_A_cm2", "contribution"])
    fig, axes = plt.subplots(1, 3, figsize=(pl.WIDTH_FULL, 2.9), sharey=True, gridspec_kw={"wspace": 0.12})
    i_grid = np.linspace(0.026, 2.0, 160)
    rows = []
    for ax, c in zip(axes, (40, 50, 60)):
        g = fitting.curve_data(data, c).sort_values("i_A_cm2")
        hfr = float(g["HFR_ohm_cm2"].mean())
        at = cell_model.point(c, i_grid, np.interp(i_grid, g["i_A_cm2"], g["T_K"]),
                              np.interp(i_grid, g["i_A_cm2"], g["E_rev_V"]), hfr)
        act, mt = [], []
        for form, model in decomposition.FORMS.items():
            r = fitting.fit(model, g.reset_index(drop=True))
            act.append(model.term(r.values, at, r.curves, "kinetic") + model.term(r.values, at, r.curves, "cathode"))
            mt.append(model.term(r.values, at, r.curves, "transport"))
        act, mt = 1e3 * np.array(act), 1e3 * np.array(mt)
        ohm = 1e3 * hfr * i_grid
        act_mid, mt_mid = 0.5 * (act.min(0) + act.max(0)), 0.5 * (mt.min(0) + mt.max(0))
        ax.fill_between(i_grid, 0, ohm, color=BLUE, lw=0)
        ax.fill_between(i_grid, ohm, ohm + act_mid, color=ORANGE, lw=0)
        ax.fill_between(i_grid, ohm + act_mid, ohm + act_mid + mt_mid, color=AQUA, lw=0)
        for y in (ohm, ohm + act_mid):
            ax.plot(i_grid, y, color=pl.SURFACE, lw=1.2)
        ax.fill_between(i_grid, ohm + act.min(0), ohm + act.max(0), color=pl.INK, alpha=0.16, lw=0)
        for edge in (act.min(0), act.max(0)):
            ax.plot(i_grid, ohm + edge, color=pl.INK_2, lw=0.6, linestyle=(0, (2.5, 1.5)))
        measured = 1e3 * (g["V_cell_V"] - g["E_rev_V"])
        ax.plot(g["i_A_cm2"], measured, linestyle="none", marker="o", markersize=3.2, markerfacecolor=pl.INK,
                markeredgecolor=pl.SURFACE, markeredgewidth=0.6)
        for i_star in decomposition.CURRENTS:
            b = budget.loc[(c, i_star, "act")]
            y = 1e3 * (hfr * i_star + b["value"])
            ax.errorbar(i_star, y, yerr=1e3 * b["U"], color=pl.INK, elinewidth=1.0, capsize=2.5, capthick=1.0,
                        linestyle="none")
            rows.append({"T_set_C": c, "i_A_cm2": i_star, "ohmic_mV": 1e3 * hfr * i_star,
                         "activation_mV": 1e3 * b["value"], "activation_U_mV": 1e3 * b["U"],
                         "transport_mV": 1e3 * budget.loc[(c, i_star, "mt"), "value"],
                         "transport_U_mV": 1e3 * budget.loc[(c, i_star, "mt"), "U"]})
        rows.extend({"T_set_C": c, "i_A_cm2": x, "ohmic_mV": o, "activation_mid_mV": a, "transport_mid_mV": m,
                     "activation_min_mV": lo, "activation_max_mV": hi}
                    for x, o, a, m, lo, hi in zip(i_grid[::8], ohm[::8], act_mid[::8], mt_mid[::8], act.min(0)[::8],
                                                   act.max(0)[::8]))
        ax.set_xticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
        ax.set(xlabel=r"Current density (A cm$^{-2}$)", xlim=(0, 2.05), ylim=(0, 900))
        ax.set_title(f"({'abc'[(c - 40) // 10]})  {c} °C", loc="left", fontsize=8)
    axes[0].set_ylabel(r"$V - E_{\mathrm{rev}}$ (mV)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Rectangle((0, 0), 1, 1, color=AQUA),
               plt.Rectangle((0, 0), 1, 1, facecolor=pl.INK, alpha=0.16, edgecolor=pl.INK_2, linestyle="--", lw=0.6),
               Line2D([0], [0], linestyle="none", marker="o", markersize=3.2, markerfacecolor=pl.INK,
                      markeredgecolor=pl.SURFACE),
               Line2D([0], [0], color=pl.INK, lw=1.0)]
    labels = [r"Ohmic $i R_{\mathrm{HF}}$", "Activation", "Transport and unassigned",
              "Activation/transport boundary, range of the model forms", "Measured",
              "95 % interval of the activation overpotential"]
    fig.legend(handles, labels, loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.04), fontsize=6.5,
               handlelength=1.4, columnspacing=1.2)
    pl.save(fig, "F-10_loss_breakdown", OUT, pd.DataFrame(rows))
    plt.close(fig)


WE15_D1 = (("E_rev", "Reversible voltage", pl.INK_MUTED), ("ohmic", "Ohmic", BLUE), ("act", "Activation", ORANGE),
           ("mt", "Transport and unassigned", AQUA), ("act_mt", "Activation + transport", pl.SERIES[3]))
WE15_D9 = (("E_rev", "Reversible voltage", pl.INK_MUTED), ("ohmic", "Ohmic", BLUE), ("anode", "Anode (HFR-free)", pl.SERIES[4]),
           ("cathode", "Cathode (HFR-free)", pl.SERIES[5]))


def _change_bars(ax, effect: pd.DataFrame, series, currents) -> list[dict]:
    rows = []
    width = 0.8 / len(series)
    for k, i_star in enumerate(currents):
        for j, (name, label, colour) in enumerate(series):
            x = effect[(effect["i_A_cm2"] == i_star) & (effect["contribution"] == name)].iloc[0]
            pos = k + (j - (len(series) - 1) / 2) * width
            ax.bar(pos, 1e3 * x["value"], width=width * 0.9, color=colour, label=label if k == 0 else None)
            ax.errorbar(pos, 1e3 * x["value"], yerr=1e3 * x["U"], color=pl.INK, elinewidth=0.9, capsize=1.8,
                        capthick=0.9, linestyle="none")
            rows.append({"i_A_cm2": i_star, "contribution": name, "change_mV": 1e3 * x["value"], "U_mV": 1e3 * x["U"]})
    ax.axhline(0, color=pl.AXIS, lw=0.8)
    ax.set_xticks(range(len(currents)), [f"{i:g}" for i in currents])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(r"Current density (A cm$^{-2}$)")
    return rows


def fig_f11() -> None:
    """WE-15: change of every contribution with temperature, with 95 % intervals: D1 from 40 to 60 °C (budget of
    ID-4) and D9 from 30 to 80 °C (half-cells)."""
    forms = pd.read_csv(RESULTS / "ID4_forms.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    d1 = decomposition.temperature_effect(forms, eis.groupby("T_set_C").size())
    pol9, hfr9 = datasets.load_d9_polarization(D9), datasets.load_d9_hfr(D9, with_4A=True)
    d9 = decomposition.d9_temperature_effect(decomposition.d9_breakdown(pol9, hfr9))
    fig, (a, b) = plt.subplots(1, 2, figsize=(pl.WIDTH_FULL, 2.9), gridspec_kw={"width_ratios": [3, 4], "wspace": 0.25})
    rows = [{"dataset": "D1", **r} for r in _change_bars(a, d1, WE15_D1, decomposition.CURRENTS)]
    rows += [{"dataset": "D9", **r} for r in _change_bars(b, d9, WE15_D9, decomposition.D9_CURRENTS)]
    a.set(ylabel="Change of the contribution (mV)", ylim=(-90, 40))
    a.set_title("(a)  D1, 40 → 60 °C", loc="left", fontsize=8)
    b.set(ylim=(-280, 40))
    b.set_title("(b)  D9, 30 → 80 °C", loc="left", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c_) for *_, c_ in WE15_D1 + WE15_D9[2:]]
    labels = [lab for _, lab, _ in WE15_D1 + WE15_D9[2:]]
    fig.legend(handles, labels, loc="upper center", ncols=4, bbox_to_anchor=(0.5, -0.04), fontsize=6.5,
               handlelength=1.2, columnspacing=1.0)
    pl.save(fig, "F-11_temperature_effect", OUT, pd.DataFrame(rows))
    plt.close(fig)


ID2_ROWS =(("1a", "1a"), ("1b", "1b"), ("2a", "2a"), ("2b", "2b"), ("3a", "3a"), ("3c", "3c"), ("H", "H"))
ID2_GROUPS = (("Curve only", 0, 1), ("+ HFR", 2, 3), ("+ 3 temperatures", 4, 5), ("+ half-cells", 6, 6))
ID2_CASES = (("i1", "bench", "1"), ("i2", "bench", "2"), ("i4", "bench", "4"), ("n10", "bench", "10"),
             ("n38", "bench", "38"), ("i2", "voltage", "2"), ("i4", "voltage", "4"))
ID2_CASE_GROUPS = (("Range\n(A cm$^{-2}$)", 0, 2), ("Points", 3, 4), ("Voltage\nnoise only", 5, 6))
COVERAGE_BINS = (0.5, 0.8, 0.9)  # class edges of the coverage map


def fig_f13() -> None:
    """ID-2: coverage of the 95 % intervals (colour class) and root-mean-square error (text) of four
    quantities for every protocol and design of Part B."""
    s = pd.read_csv(RESULTS / "ID2_summary.csv")
    b = s[s["part"] == "B"].set_index(["design", "noise", "row", "quantity"])
    colours = [pl.NEUTRAL, *pl.ORDINAL_BLUE]
    panels = (("R_ohm", r"(a)  Ohmic resistance (m$\Omega$ cm$^2$)"),
              ("eta_anode", "(b)  Anode overpotential (mV)"),
              ("eta_act", "(c)  Total activation overpotential (mV)"),
              ("eta_mt", "(d)  Transport overpotential (mV)"))
    fig, axes = plt.subplots(2, 2, figsize=(pl.WIDTH_FULL, 5.4), gridspec_kw={"hspace": 0.62, "wspace": 0.18})
    rows = []
    for k_ax, (ax, (quantity, title)) in enumerate(zip(axes.ravel(), panels)):
        for r, (row, _) in enumerate(ID2_ROWS):
            for c, (design, noise, _) in enumerate(ID2_CASES):
                x = b.loc[(design, noise, row, quantity)]
                measured = x["undefined"] == 1.0
                if measured:
                    face, text, ink = pl.SURFACE, "meas.", pl.INK_MUTED
                else:
                    k = int(np.searchsorted(COVERAGE_BINS, x["coverage"], side="right"))
                    face, text = colours[k], f"{1e3 * x['rmse']:.0f}"
                    ink = pl.SURFACE if k >= 2 else pl.INK
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=face, edgecolor=pl.SURFACE, lw=1.5))
                ax.text(c, r, text, ha="center", va="center", fontsize=6.5 if not measured else 5.5, color=ink)
                rows.append({"quantity": quantity, "row": row, "design": design, "noise": noise,
                             "coverage": x["coverage"], "rmse": x["rmse"], "bias": x["bias"],
                             "half_width": x["half_width"], "undefined": x["undefined"]})
        for c in (2.5, 4.5):
            ax.axvline(c, color=pl.SURFACE, lw=4)
        for r in (1.5, 3.5, 5.5):
            ax.axhline(r, color=pl.SURFACE, lw=4)
        ax.set(xlim=(-0.5, len(ID2_CASES) - 0.5), ylim=(len(ID2_ROWS) - 0.5, -0.5))
        ax.set_xticks(range(len(ID2_CASES)), [lab for *_, lab in ID2_CASES], fontsize=7)
        ax.set_yticks(range(len(ID2_ROWS)), [lab for _, lab in ID2_ROWS], fontsize=7)
        ax.tick_params(length=0)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for name, lo, hi in ID2_CASE_GROUPS:
            ax.text(0.5 * (lo + hi), len(ID2_ROWS) + 0.1, name, ha="center", va="top", fontsize=6.3,
                    color=pl.INK_2, linespacing=1.0)
        if k_ax % 2 == 0:  # the rows are shared, so their groups are named on the left only
            for name, lo, hi in ID2_GROUPS:
                ax.text(-1.2, 0.5 * (lo + hi), name, ha="right", va="center", fontsize=6.3, color=pl.INK_2)
        ax.set_title(title, loc="left", fontsize=7.5)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c_, edgecolor=pl.AXIS, lw=0.4) for c_ in colours]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=pl.SURFACE, edgecolor=pl.AXIS, lw=0.4))
    fig.legend(handles, ["< 50 %", "50–80 %", "80–90 %", "≥ 90 %", "from the measured HFR"], loc="upper center",
               ncols=5, bbox_to_anchor=(0.5, 1.0),
               title="Colour: coverage of the nominal 95 % intervals.  Numbers: root-mean-square error",
               title_fontsize=7.5, fontsize=7, handlelength=1.2, columnspacing=1.2)
    pl.save(fig, "F-13_insilico_coverage", OUT, pd.DataFrame(rows))
    plt.close(fig)


def _measured_performance() -> pd.DataFrame:
    if "performance" not in _FITS:
        _FITS["performance"] = energy.measured_performance(pd.read_csv(PROCESSED / "D1_polarization.csv"),
                                                          pd.read_csv(PROCESSED / "D1_impedance.csv"))
    return _FITS["performance"]


def fig_f16() -> None:
    """WE-17: heat flux of D1 split by mechanism at 60 °C, and the share of the electrical power released as heat at
    every temperature, with the model-based thermoneutral current densities."""
    perf = _measured_performance()
    itn = pd.read_csv(RESULTS / "WE17_thermoneutral_budget.csv").set_index(["curve", "contribution"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(pl.WIDTH_FULL, 2.9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.3})
    g = perf[perf["T_set_C"] == 60].sort_values("i_A_cm2")
    i = g["i_A_cm2"].to_numpy()
    ohm, rest = g["q_ohmic_W_cm2"].to_numpy(), g["q_rest_W_cm2"].to_numpy()
    rev, latent = g["q_reversible_W_cm2"].to_numpy(), g["q_latent_W_cm2"].to_numpy()
    a.fill_between(i, 0, ohm, color=BLUE, lw=0)
    a.fill_between(i, ohm, ohm + rest, color=ORANGE, lw=0)
    a.fill_between(i, rev, 0, color=pl.INK_MUTED, alpha=0.45, lw=0)
    a.fill_between(i, rev + latent, rev, color=AQUA, alpha=0.55, lw=0)
    a.plot(i, ohm, color=pl.SURFACE, lw=1.0)
    a.plot(i, g["q_W_cm2"], color=pl.INK, lw=1.4)
    a.plot(i, g["q_sat_W_cm2"], color=pl.INK, lw=1.2, linestyle=(0, (3, 1.5)))
    a.axhline(0, color=pl.INK_2, lw=0.6)
    a.set(xlabel=r"Current density (A cm$^{-2}$)", ylabel=r"Heat flux (W cm$^{-2}$)", xlim=(0, 2.05), ylim=(-1.0, 1.6))
    a.set_title("(a)  Heat by mechanism, 60 °C", loc="left", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Rectangle((0, 0), 1, 1, color=pl.INK_MUTED, alpha=0.45),
               plt.Rectangle((0, 0), 1, 1, color=AQUA, alpha=0.55),
               Line2D([0], [0], color=pl.INK, lw=1.4), Line2D([0], [0], color=pl.INK, lw=1.2, linestyle=(0, (3, 1.5)))]
    labels = [r"Ohmic, $i^2R_{\mathrm{HF}}$", r"HFR-free overpotential, $i\,(\eta_{\mathrm{act}}+\eta_{\mathrm{mt}})$",
              r"Reversible heat absorbed, $-i\,T\Delta_{\mathrm{r}}S/nF$", "Latent heat of the vapour",
              r"Net heat, dry gases: $i\,(V-E_{\mathrm{tn}})$", r"Net heat, saturated gases: $i\,(V-E_{\mathrm{tn,sat}})$"]
    a.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=1, fontsize=6.5, handlelength=1.6)
    rows = [{"T_set_C": 60, "i_A_cm2": x, "ohmic_W_cm2": o, "hfr_free_W_cm2": r, "reversible_W_cm2": v,
             "latent_W_cm2": la, "net_dry_W_cm2": q, "net_saturated_W_cm2": qs}
            for x, o, r, v, la, q, qs in zip(i, ohm, rest, rev, latent, g["q_W_cm2"], g["q_sat_W_cm2"])]

    for k, (c, g) in enumerate(perf.groupby("T_set_C")):
        g = g.sort_values("i_A_cm2")
        power = g["i_A_cm2"] * g["V_cell_V"]
        color = pl.ORDINAL_BLUE[k]
        b.plot(g["i_A_cm2"], 100 * g["q_W_cm2"] / power, color=color, lw=1.2, label=f"{c} °C", **pl.MARKER)
        b.plot(g["i_A_cm2"], 100 * g["q_sat_W_cm2"] / power, color=color, lw=1.0, linestyle=(0, (3, 1.5)))
        for name in ("i_tn", "i_tn_sat"):
            m = itn.loc[(c, name)]
            b.errorbar(m["value"], 0, xerr=m["U"], fmt="none", ecolor=color, elinewidth=1.3, capsize=2.5, capthick=1.1,
                       zorder=5)
        rows.extend({"T_set_C": c, "i_A_cm2": x, "heat_share_dry_pct": 100 * q / p, "heat_share_saturated_pct": 100 * qs / p}
                    for x, q, qs, p in zip(g["i_A_cm2"], g["q_W_cm2"], g["q_sat_W_cm2"], power))
    b.axhline(0, color=pl.INK_2, lw=0.6)
    b.set_xscale("log")
    b.xaxis.set_major_formatter(ScalarFormatter())
    b.set_xticks([0.03, 0.1, 0.3, 1, 2], ["0.03", "0.1", "0.3", "1", "2"])
    b.set(xlabel=r"Current density (A cm$^{-2}$)", ylabel="Heat released / electrical power (%)", xlim=(0.022, 2.3),
          ylim=(-12, 30))
    b.set_title("(b)  Share of the power released as heat", loc="left", fontsize=8)
    handles, labels = b.get_legend_handles_labels()
    handles += [Line2D([0], [0], color=pl.INK_2, lw=1.2), Line2D([0], [0], color=pl.INK_2, lw=1.0, linestyle=(0, (3, 1.5))),
                Line2D([0], [0], color=pl.INK_2, lw=1.3, marker="|", markersize=5)]
    labels += ["Dry gases", "Saturated gases", r"$i_{\mathrm{tn}}$ of the model forms, 95 % interval"]
    b.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, fontsize=6.5, columnspacing=1.0,
             handlelength=1.6)
    pl.save(fig, "F-16_heat_partition", OUT, pd.DataFrame(rows))
    plt.close(fig)


def fig_f17() -> None:
    """WE-17: specific electricity consumption of D1 at every temperature, and the energy and exergy efficiencies at
    60 °C, from the cell voltage (η_F = 1) with the range that the gas-permeation bound allows."""
    perf = _measured_performance()
    fig, (a, b) = plt.subplots(1, 2, figsize=(pl.WIDTH_FULL, 2.8), gridspec_kw={"wspace": 0.3})
    rows = []
    for k, (c, g) in enumerate(perf.groupby("T_set_C")):
        g = g.sort_values("i_A_cm2")
        color = pl.ORDINAL_BLUE[k]
        if c == 60:
            a.fill_between(g["i_A_cm2"], g["SEC_V_kWh_kg"], g["SEC_bound_kWh_kg"], color=color, alpha=0.18, lw=0)
        a.plot(g["i_A_cm2"], g["SEC_V_kWh_kg"], color=color, lw=1.2, label=f"{c} °C", **pl.MARKER)
        rows.extend({"T_set_C": c, "i_A_cm2": x, "SEC_eta_F_1_kWh_kg": s, "SEC_bound_kWh_kg": sb}
                    for x, s, sb in zip(g["i_A_cm2"], g["SEC_V_kWh_kg"], g["SEC_bound_kWh_kg"]))
    a.axhline(efficiency.HHV_KWH_KG, color=pl.INK_2, lw=0.8, linestyle=(0, (3, 1.5)))
    a.text(0.11, efficiency.HHV_KWH_KG - 0.25, f"HHV, {efficiency.HHV_KWH_KG:.1f} kWh/kg", ha="left", va="top",
           fontsize=6.5, color=pl.INK_2)
    doe = {"marker": "D", "markersize": 4.0, "markerfacecolor": pl.INK, "markeredgecolor": pl.SURFACE,
           "markeredgewidth": 0.6, "linestyle": "none"}
    # short labels where the measured curves have ended (they stop at 2 A/cm²)
    for tgt, (x, y, ha) in zip(benchmarks.DOE_TARGETS, ((2.1, 50.6, "left"), (2.8, 48.0, "right"), (2.8, 43.0, "right"))):
        a.plot(tgt.i_A_cm2, tgt.sec_kWh_kg, **doe)
        a.text(x, y, tgt.name.split()[0] if tgt.name[0].isdigit() else tgt.name.lower(), fontsize=6, color=pl.INK_2,
               ha=ha, va="center")
        rows.append({"benchmark": f"DOE {tgt.name}", "i_A_cm2": tgt.i_A_cm2, "SEC_kWh_kg": tgt.sec_kWh_kg,
                     "LHV_pct": tgt.lhv_pct})
    handles, labels = a.get_legend_handles_labels()
    handles.append(Line2D([0], [0], **doe))
    labels.append("DOE stack targets")
    handles.append(plt.Rectangle((0, 0), 1, 1, color=pl.ORDINAL_BLUE[2], alpha=0.18))
    labels.append("Permeation range, 60 °C")
    a.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, fontsize=6.5, columnspacing=1.0)
    a.set_yticks([36, 40, 44, 48, 52, 56])
    a.set_title("(a)  Specific electricity consumption", loc="left", fontsize=8)

    g = perf[perf["T_set_C"] == 60].sort_values("i_A_cm2")
    for key, label, color in (("eff_HHV", "Energy, HHV", BLUE), ("eff_LHV", "Energy, LHV", ORANGE),
                              ("eff_exergy", "Exergy", AQUA)):
        b.fill_between(g["i_A_cm2"], 100 * g[f"{key}_bound"], 100 * g[f"{key}_V"], color=color, alpha=0.2, lw=0)
        b.plot(g["i_A_cm2"], 100 * g[f"{key}_V"], color=color, lw=1.2, label=label, **pl.MARKER)
        rows.extend({"T_set_C": 60, "i_A_cm2": x, f"{key}_eta_F_1_pct": 100 * v, f"{key}_bound_pct": 100 * vb}
                    for x, v, vb in zip(g["i_A_cm2"], g[f"{key}_V"], g[f"{key}_bound"]))
    b.axhline(100, color=pl.INK_2, lw=0.6)
    for tgt in benchmarks.DOE_TARGETS:
        b.plot(tgt.i_A_cm2, tgt.lhv_pct, **doe)
    handles, labels = b.get_legend_handles_labels()
    handles += [plt.Rectangle((0, 0), 1, 1, color=pl.INK_MUTED, alpha=0.25), Line2D([0], [0], **doe)]
    labels += ["Permeation range", "DOE stack targets (LHV)"]
    b.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, fontsize=6.5, columnspacing=1.0)
    b.set_title("(b)  Efficiencies, 60 °C", loc="left", fontsize=8)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
        ax.set(xlabel=r"Current density (A cm$^{-2}$)", xlim=(0.022, 3.6))
    a.set(ylabel=r"SEC (kWh kg$^{-1}$)", ylim=(36, 58))
    b.set(ylabel="Efficiency (%)", ylim=(40, 105))
    pl.save(fig, "F-17_sec_efficiency", OUT, pd.DataFrame(rows))
    plt.close(fig)


def fig_f15() -> None:
    """WE-18: the loss ledger as a waterfall from E_rev to V/η_F at 2 A/cm² and 60 °C, in mV with the consumption and
    cost of each step as labels (one voltage axis; kWh/kg and ₹/kg are proportional to it)."""
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    eis = pd.read_csv(PROCESSED / "D1_impedance.csv")
    budget = pd.read_csv(RESULTS / "ID4_budget.csv")
    ledger = energy.loss_ledger(budget, pol, eis)
    g = ledger[(ledger["curve"] == 60) & (ledger["i_A_cm2"] == 2.0)].set_index("contribution")
    act = budget.set_index(["curve", "i_A_cm2", "contribution"]).loc[(60, 2.0, "act")]
    solar, grid = efficiency.PRICES["solar"].value, efficiency.PRICES["grid"].value
    steps = [("E_rev", "Reversible\nvoltage", pl.INK_MUTED), ("ohmic", "Ohmic", BLUE),
             ("act_mt", "Activation +\ntransport", ORANGE), ("faradaic", "Faradaic\n(bound)", AQUA)]
    fig, ax = plt.subplots(figsize=(pl.WIDTH_FULL, 3.1))
    bottom, rows = 0.0, []
    for k, (name, label, color) in enumerate(steps):
        r = g.loc[name]
        height = r["mV"]
        ax.bar(k, height, bottom=bottom, width=0.62, color=color, edgecolor=pl.SURFACE, lw=0.8)
        top = bottom + height
        if name == "faradaic":
            ax.errorbar(k, top, yerr=[[height], [r["faradaic_max_mV"] - height]], color=pl.INK, elinewidth=1.0,
                        capsize=3, capthick=1.0)
        elif r["U_mV"] > 0:
            ax.errorbar(k, top, yerr=r["U_mV"], color=pl.INK, elinewidth=1.0, capsize=3, capthick=1.0)
        if name == "act_mt":  # the activation/transport boundary: midpoint and range of the model forms
            lo, hi = bottom + 1e3 * act["low_form"], bottom + 1e3 * act["high_form"]
            ax.fill_between([k - 0.31, k + 0.31], lo, min(hi, top), color=pl.INK, alpha=0.16, lw=0)
            ax.plot([k - 0.31, k + 0.31], [bottom + 1e3 * act["value"]] * 2, color=pl.SURFACE, lw=1.2,
                    linestyle=(0, (2.5, 1.5)))
            ax.annotate("act./transport boundary:\nrange of the model forms", (k + 0.31, 0.5 * (lo + min(hi, top))),
                        xytext=(k + 0.62, top - 330), fontsize=6.5, color=pl.INK_2, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=pl.INK_2, lw=0.6))
        if k < len(steps) - 1:
            ax.plot([k + 0.31, k + 0.69], [top, top], color=pl.INK_2, lw=0.6, linestyle=(0, (1, 1.5)))
        mv = f"≤ {r['faradaic_max_mV']:.0f} mV" if name == "faradaic" else f"{r['mV']:.0f} mV"
        text = f"{mv}\n{r['kWh_kg']:.2f} kWh/kg\n₹{r['INR_kg_solar']:.1f}/kg\n₹{r['INR_kg_grid']:.1f}/kg"
        ax.text(k, top + (r["faradaic_max_mV"] - height if name == "faradaic" else r["U_mV"]) + 25, text,
                ha="center", va="bottom", fontsize=6.5, color=pl.INK_2)
        rows.append({"step": name, "bottom_mV": bottom, "mV": r["mV"], "U_mV": r["U_mV"], "kWh_kg": r["kWh_kg"],
                     "INR_kg_solar": r["INR_kg_solar"], "INR_kg_grid": r["INR_kg_grid"], "points": r["points"]})
        bottom = top
    t = g.loc["total"]
    k = len(steps)
    ax.bar(k, t["mV"], width=0.62, color=pl.INK, edgecolor=pl.SURFACE, lw=0.8)
    ax.errorbar(k, t["mV"], yerr=t["U_mV"], color=pl.INK_2, elinewidth=1.0, capsize=3, capthick=1.0)
    ax.text(k, t["mV"] + t["U_mV"] + 25, f"{t['mV']:.0f} mV\n{t['kWh_kg']:.1f} kWh/kg\n₹{t['INR_kg_solar']:.0f}/kg\n"
            f"₹{t['INR_kg_grid']:.0f}/kg", ha="center", va="bottom", fontsize=6.5, color=pl.INK_2)
    rows.append({"step": "total", "bottom_mV": 0.0, "mV": t["mV"], "U_mV": t["U_mV"], "kWh_kg": t["kWh_kg"],
                 "INR_kg_solar": t["INR_kg_solar"], "INR_kg_grid": t["INR_kg_grid"], "points": 100.0})
    ax.set_xticks(range(k + 1), [s[1] for s in steps] + [r"Total, $V/\eta_{\mathrm{F}}$"])
    ax.tick_params(axis="x", length=0, labelcolor=pl.INK)
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="Voltage per cell (mV)", ylim=(0, 2550), xlim=(-0.55, k + 0.55))
    ax.set_title(f"D1 stack, 60 °C, 2 A cm$^{{-2}}$; costs at ₹{solar:.2f} and ₹{grid:.2f} per kWh", loc="left",
                 fontsize=8)
    pl.save(fig, "F-15_loss_ledger_waterfall", OUT, pd.DataFrame(rows))
    plt.close(fig)


FORM_PROTOCOL_COLOURS = {"2a": BLUE, "2b": ORANGE, "2c": AQUA}  # 2a and 2b as in F-12


def fig_f22() -> None:
    """WE-24a: the measured polarization resistance of D1 at 60 °C against the slope of the polarization curve, the
    Tafel line and the forms of WE-14; and the ohmic share of V - E_rev at 2 A/cm² against that of the rise in voltage
    above 0.2 A/cm², which an impedance breakdown integrated from there obtains."""
    pol, eis = pd.read_csv(PROCESSED / "D1_polarization.csv"), pd.read_csv(PROCESSED / "D1_impedance.csv")
    kin = kinetics.d1_kinetic_overpotential(pol, eis)
    b_tafel = kinetics.tafel_table(kin, "T_set_C", TAFEL_I_MAX).set_index("T_set_C")["b_V_dec"].to_dict()
    data, fits = impedance.form_fits(pol, eis)
    pts = impedance.dcac_points(pol, eis, b_tafel, (data, fits))
    c = 60
    fig, (a, b) = plt.subplots(1, 2, figsize=(pl.WIDTH_FULL, 3.0), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.32})
    g = pol[pol["T_set_C"] == c].sort_values("i_A_cm2")
    hfr = float(eis.loc[eis["T_set_C"] == c, "HFR_ohm_cm2"].mean())
    i_pts, v_pts = g["i_A_cm2"].to_numpy(), g["V_cell_V"].to_numpy()
    i_dc = 0.5 * (i_pts[1:] + i_pts[:-1])  # secants between consecutive points, at their midpoints
    dc = np.diff(v_pts) / np.diff(i_pts) - hfr
    rows = [{"T_set_C": c, "i_A_cm2": x, "dc_secant_minus_hfr_mohm_cm2": 1e3 * y} for x, y in zip(i_dc, dc)]
    grid = np.geomspace(0.15, 2.0, 60)
    a.plot(grid, 1e3 * b_tafel[c] / (impedance.LN10 * grid), color=pl.INK_MUTED, lw=1.0, linestyle=(0, (4, 2)),
           label=r"Tafel line of WE-06, $b/(i\ln 10)$")
    for form, colour in FORM_PROTOCOL_COLOURS.items():
        r_form = [impedance.form_polarization_resistance(fits[(form, c)], data, c, x) for x in grid]
        a.plot(grid, 1e3 * np.array(r_form), color=colour, lw=1.1, label=f"Form {form}")
        rows.extend({"T_set_C": c, "i_A_cm2": x, f"R_pol_{form}_mohm_cm2": 1e3 * y} for x, y in zip(grid[::6], r_form[::6]))
    a.plot(i_dc[i_dc > 0.14], 1e3 * dc[i_dc > 0.14], linestyle="none", marker="s", markersize=3.2,
           markerfacecolor=pl.SURFACE, markeredgecolor=pl.INK_2, markeredgewidth=0.8,
           label=r"Polarization curve, $\Delta V/\Delta i - R_{\mathrm{HF}}$")
    p = pts[pts["T_set_C"] == c]
    a.plot(p["i_A_cm2"], 1e3 * p["R_pol_ohm_cm2"], linestyle="none", marker="o", markersize=5.0, markerfacecolor=pl.INK,
           markeredgecolor=pl.SURFACE, markeredgewidth=0.8, label=r"Impedance, $R_{\mathrm{pol}}$", zorder=5)
    rows.extend({"T_set_C": c, "i_A_cm2": x, "R_pol_measured_mohm_cm2": 1e3 * y}
                for x, y in zip(p["i_A_cm2"], p["R_pol_ohm_cm2"]))
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
    a.set_yticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    a.xaxis.set_minor_formatter(NullFormatter())
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set(xlabel=r"Current density (A cm$^{-2}$)", ylabel=r"Polarization resistance (m$\Omega$ cm$^2$)",
          xlim=(0.15, 2.3), ylim=(8, 250))
    a.set_title("(a)  D1 stack, 60 °C", loc="left", fontsize=8)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, fontsize=6.2, handlelength=1.6, columnspacing=0.8)

    budget = pd.read_csv(RESULTS / "ID4_budget.csv").set_index(["curve", "i_A_cm2", "contribution"])
    shares = impedance.increment_shares(pol, eis).set_index("T_set_C")
    width = 0.36
    for k, t in enumerate((40, 50, 60)):
        s = shares.loc[t]
        bars = ((k - 0.2, 1e3 * budget.loc[(t, 2.0, "ohmic"), "value"], 1e3 * budget.loc[(t, 2.0, "act_mt"), "value"]),
                (k + 0.2, 1e3 * s["ohmic_dc_V"], 1e3 * (s["dV_V"] - s["ohmic_dc_V"])))
        for j, (x, ohm, rest) in enumerate(bars):
            b.bar(x, ohm, width=width, color=BLUE, edgecolor=pl.SURFACE, lw=0.8)
            b.bar(x, rest, width=width, bottom=ohm, color=ORANGE, edgecolor=pl.SURFACE, lw=0.8)
            b.text(x, ohm + rest + 12, f"{100 * ohm / (ohm + rest):.0f} %", ha="center", va="bottom", fontsize=6.5,
                   color=pl.INK_2)
            rows.append({"T_set_C": t, "basis": ("V - E_rev at 2 A/cm2", "V(i_end) - V(0.2 A/cm2)")[j],
                         "ohmic_mV": ohm, "hfr_free_mV": rest, "ohmic_share_pct": 100 * ohm / (ohm + rest)})
    b.set_xticks([k + d for k in range(3) for d in (-0.2, 0.2)], ["0–2", "0.2–2"] * 3, fontsize=6.5)
    for k, t in enumerate((40, 50, 60)):
        b.text(k, -0.12, f"{t} °C", transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=8,
               color=pl.INK_2)
    b.set_xlabel(r"Range of current density (A cm$^{-2}$)", labelpad=21, fontsize=7.5)
    b.tick_params(axis="x", length=0)
    b.grid(axis="x", visible=False)
    b.set(ylabel="Voltage per cell (mV)", ylim=(0, 920), xlim=(-0.6, 2.6))
    b.set_title("(b)  Ohmic share of the overpotential", loc="left", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    b.legend(handles, [r"Ohmic, $i R_{\mathrm{HF}}$", r"HFR-free, $\eta_{\mathrm{act}} + \eta_{\mathrm{mt}}$"],
             loc="upper center", bbox_to_anchor=(0.5, -0.34), ncols=2, fontsize=6.5, handlelength=1.2)
    pl.save(fig, "F-22_dc_ac_consistency", OUT, pd.DataFrame(rows))
    plt.close(fig)


D7 = ROOT / "data" / "digitized" / "D7"
PRESSURE_COLOURS = {3.0: pl.ORDINAL_BLUE[1], 5.0: pl.ORDINAL_BLUE[2]}


def fig_f19() -> None:
    """WE-12: change of the cell voltage of the FEMTO-ST stack at 60 °C when the cathode is pressurised from 1 to 3
    and 5 bar, against the Nernst shift; and the parts of the change at the impedance currents."""
    pol, hfr = datasets.load_d7(D7)
    T = celsius_to_kelvin(datasets.D7_PRESSURE_SERIES_T_C)
    eff = pressure.pressure_effect(pol, hfr)
    fig, axes = plt.subplots(1, 3, figsize=(pl.WIDTH_FULL, 2.9), gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.4})
    a = axes[0]
    ref = pol[pol["p_cat_bar"] == pressure.P_REFERENCE]
    grid = np.geomspace(pressure.I_ONSET, max(pressure.COMPARE_CURRENTS), 80)
    rows = []
    for p, colour in PRESSURE_COLOURS.items():
        g = pol[pol["p_cat_bar"] == p]
        dv = np.array([pressure.voltage_at(g, x) - pressure.voltage_at(ref, x) for x in grid])
        a.plot(grid, 1e3 * dv, color=colour, lw=1.3, label=f"{p:g} bar")
        a.axhline(1e3 * pressure.nernst_shift(T, p), color=colour, lw=0.9, linestyle=(0, (3, 1.5)))
        e = eff[eff["p_cat_bar"] == p]
        a.plot(e["i_A_cm2"], 1e3 * e["dV_V"], linestyle="none", color=colour, **pl.MARKER)
        rows.extend({"p_cat_bar": p, "i_A_cm2": x, "dV_mV": 1e3 * y} for x, y in zip(grid[::4], dv[::4]))
    a.axhline(0, color=pl.INK_2, lw=0.6)
    for p in PRESSURE_COLOURS:
        a.text(2.0, 1e3 * pressure.nernst_shift(T, p) + 0.7, f"Nernst shift, {p:g} bar", fontsize=6.2, color=pl.INK_2,
               va="bottom", ha="right")
    a.set_xscale("log")
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.set_xticks([0.04, 0.1, 0.3, 1, 2], ["0.04", "0.1", "0.3", "1", "2"])
    a.set(xlabel=r"Current density (A cm$^{-2}$)", ylabel=r"$V(p_{\mathrm{c}}) - V(1\ \mathrm{bar})$ (mV)",
          xlim=(0.035, 2.3), ylim=(-12, 34))
    a.set_title("(a)  Change of the cell voltage", loc="left", fontsize=8)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, fontsize=6.5)
    parts = (("dE_rev_V", r"$\Delta E_{\mathrm{rev}}$", pl.INK_MUTED), ("d_ohmic_V", r"$i\,\Delta R_{\mathrm{HF}}$", BLUE),
             ("d_rest_V", r"$\Delta(\eta_{\mathrm{act}} + \eta_{\mathrm{mt}})$", pl.SERIES[3]),
             ("dV_V", r"$\Delta V$ (sum)", pl.INK))
    currents = [x for x in pressure.COMPARE_CURRENTS if x > pressure.I_ONSET]
    width = 0.84 / len(parts)
    for ax, p in zip(axes[1:], PRESSURE_COLOURS):
        e = eff[eff["p_cat_bar"] == p].set_index("i_A_cm2")
        for k, x in enumerate(currents):
            for j, (key, label, colour) in enumerate(parts):
                pos = k + (j - (len(parts) - 1) / 2) * width
                ax.bar(pos, 1e3 * e.loc[x, key], width=width * 0.88, color=colour, label=label if k == 0 else None)
                rows.append({"p_cat_bar": p, "i_A_cm2": x, "part": key, "mV": 1e3 * e.loc[x, key]})
        ax.axhline(0, color=pl.AXIS, lw=0.8)
        ax.set_xticks(range(len(currents)), [f"{x:g}" for x in currents])
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set(xlabel=r"Current density (A cm$^{-2}$)", ylim=(-32, 32))
        ax.set_title(f"({'bc'[int(p == 5.0)]})  1 → {p:g} bar", loc="left", fontsize=8)
    axes[1].set_ylabel("Change (mV)")
    axes[2].tick_params(labelleft=False)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.66, -0.04), ncols=4, fontsize=6.5,
               handlelength=1.2, columnspacing=1.0)
    pl.save(fig, "F-19_pressure_tradeoff", OUT, pd.DataFrame(rows))
    plt.close(fig)


def fig_f21() -> None:
    """WE-26: the anode water temperatures during the 40 °C run of D1, and the additional heat the water takes up at
    the end of each step against the additional heat released (dry gases), from 0.4 A/cm² upwards."""
    steps = datasets.d1_step_ends(ROOT / "data" / "raw" / "D1")
    bal = heat_balance.balance(steps)
    frac = heat_balance.incremental_fraction(bal).set_index(["T_set_C", "control"])
    raw = pd.read_excel(ROOT / "data" / "raw" / "D1" / datasets.D1_TIME_SERIES_FILE, sheet_name=None, engine="openpyxl")
    run = next(r for k, r in raw.items() if "_40C_" in k).dropna(how="all")
    fig = plt.figure(figsize=(pl.WIDTH_FULL, 3.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 2.2], wspace=0.32, hspace=0.12)
    a0, a1, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    t = run["Time_s"].to_numpy() / 60.0
    a0.plot(t, run["Current_A"].to_numpy() / datasets.D1_AREA_CM2, color=pl.INK_2, lw=0.9)
    a0.set(ylabel="$i$ (A cm$^{-2}$)", ylim=(0, 2.2), xlim=(0, t[-1]))
    a0.tick_params(labelbottom=False)
    a0.set_title("(a)  D1 stack, 40 °C run", loc="left", fontsize=8)
    a1.plot(t, run["T_ain_C"], color=BLUE, lw=1.0, label="Anode inlet")
    a1.plot(t, run["T_aout_C"], color=ORANGE, lw=1.0, label="Anode outlet")
    a1.set(xlabel="Time (min)", ylabel="Water temperature (°C)", xlim=(0, t[-1]))
    a1.legend(loc="lower right", fontsize=6.5)
    rows = [{"time_min": x, "i_A_cm2": i_, "T_in_C": ti, "T_out_C": to}
            for x, i_, ti, to in zip(t[::50], run["Current_A"].to_numpy()[::50] / datasets.D1_AREA_CM2,
                                     run["T_ain_C"].to_numpy()[::50], run["T_aout_C"].to_numpy()[::50])]
    lim, low = 0.0, 0.0
    for k, (c, g) in enumerate(bal.groupby("T_set_C")):
        g = g[g["i_A_cm2"] >= heat_balance.I_MIN_SLOPE].sort_values("i_A_cm2")
        dq_pred = g["Q_pred_W"] - g["Q_pred_W"].iloc[0]
        dq_w = g["Q_w_W"] - g["Q_w_W"].iloc[0]
        slope = frac.loc[(c, "dry"), "slope"]
        b.plot(dq_pred, dq_w, color=pl.ORDINAL_BLUE[k], lw=1.2, label=f"{c} °C (slope {slope:.2f})", **pl.MARKER)
        lim, low = max(lim, dq_pred.max()), min(low, dq_w.min())
        rows.extend({"T_set_C": c, "i_A_cm2": x, "dQ_pred_W": p_, "dQ_water_W": w}
                    for x, p_, w in zip(g["i_A_cm2"], dq_pred, dq_w))
    b.plot([0, lim], [0, lim], color=pl.INK, lw=0.9, linestyle=(0, (3, 1.5)), label="All of it (steady state)")
    b.axhline(0, color=pl.INK_2, lw=0.6)
    b.set(xlabel="Additional heat released, dry gases (W)", ylabel="Additional heat in the anode water (W)",
          xlim=(0, 1.05 * lim), ylim=(low - 10, 1.05 * lim))
    b.set_aspect("equal", adjustable="box")
    b.set_title("(b)  Heat balance from 0.4 A cm$^{-2}$", loc="left", fontsize=8)
    b.legend(loc="upper left", fontsize=6.3)
    pl.save(fig, "F-21_heat_balance", OUT, pd.DataFrame(rows))
    plt.close(fig)


def main() -> None:
    pl.apply_style()
    for make in (fig_f02, fig_f03, fig_f04, fig_f05, fig_f06, fig_f07, fig_f08, fig_f09, fig_f10, fig_f11, fig_f12,
                 fig_f13, fig_f14, fig_f15, fig_f16, fig_f17, fig_f19, fig_f21, fig_f22):
        make()
        print(f"done: {make.__name__}")


if __name__ == "__main__":
    main()
