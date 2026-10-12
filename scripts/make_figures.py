"""Generate report figures from the package and the processed data.

Figure IDs follow report/figure_registry.md:

* F-02  E°_rev(T) and E_tn(T) at 1 bar, 0-1000 °C; error of shortcut formulas
* F-03  Pressure and wet-gas dependence of E_rev at 80 °C
* F-04  (preview of WE-17) measured D1 curves against E_rev and E_tn;
        model-free thermoneutral current densities
* F-05  Operating-regime map in the (T, V) plane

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
from matplotlib.ticker import FixedLocator, ScalarFormatter  # noqa: E402

from elyzer import plotting as pl  # noqa: E402
from elyzer import thermo  # noqa: E402
from elyzer.constants import celsius_to_kelvin, kelvin_to_celsius  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures" / "generated"
PROCESSED = ROOT / "data" / "processed"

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


def fig_f04() -> None:
    pol = pd.read_csv(PROCESSED / "D1_polarization.csv")
    summary = thermo.regime_summary(pol).set_index("condition")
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
        for i_tn, e in ((s["i_tn_A_cm2"], s["E_tn_V"]), (s["i_tn_sat_A_cm2"], s["E_tn_sat_V"])):
            if np.isfinite(i_tn):
                b.plot(i_tn, e, linestyle="none", color=color, marker="D", markersize=5,
                       markeredgecolor=pl.SURFACE, markeredgewidth=0.8, zorder=5)

    a.set(xlabel=r"Current density (A cm$^{-2}$)", ylabel="Cell voltage (V)", xlim=(0, 2.1),
          ylim=(1.1, 2.15))
    a.legend(title="D1 stack, 1 bar", loc="upper left", title_fontsize=7.5)
    a.set_title("(a)  Measured curves and heat regimes", loc="left", fontsize=8)

    b.axhline(e_tn, color=ORANGE, lw=1.2)
    b.text(0.445, e_tn - 0.002, r"$E_{\mathrm{tn}}$ (dry gases)", ha="right", va="top", fontsize=6.5,
           color=pl.INK_2)
    b.set(xlabel=r"Current density (A cm$^{-2}$)", xlim=(0, 0.45), ylim=(1.43, 1.60))
    b.legend(handles=[Line2D([0], [0], linestyle="none", marker="D", markersize=5, color=pl.INK_2,
                             markeredgecolor=pl.SURFACE, label="Thermoneutral crossing")],
             loc="lower right")
    b.set_title("(b)  Thermoneutral crossings at low current", loc="left", fontsize=8)
    pl.save(fig, "F-04_D1_regimes_preview", OUT, summary.reset_index())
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


def main() -> None:
    pl.apply_style()
    for make in (fig_f02, fig_f03, fig_f04, fig_f05):
        make()
        print(f"done: {make.__name__}")


if __name__ == "__main__":
    main()
