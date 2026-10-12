"""Shared style for the report figures (plan.md section 8.2).

Static print figures on a white surface: solid hairline grid, 1.5 pt lines,
markers with a surface-coloured ring, sans-serif text in ink colours (never in
series colours). Palettes were checked with the dataviz validator:

* ``SERIES``       categorical slots in fixed order (identity of quantities);
                   the first three pass all-pairs CVD and normal-vision checks.
* ``ORDINAL_BLUE`` one-hue ramp for ordered conditions such as 40/50/60 °C
                   (passes the ordinal checks; light end 2.44:1 on white).
* ``ENDO``/``EXO`` diverging pair for heat regimes: cool = heat absorbed,
                   warm = heat rejected, neutral grey = no electrolysis.

Every figure is saved as PDF (for LaTeX) and PNG (for previews), and the plotted
values are written to a CSV next to it so each figure has a table equivalent.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import pandas as pd

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948")
ORDINAL_BLUE = ("#6da7ec", "#256abf", "#0d366b")
ENDO = "#2a78d6"
EXO = "#e34948"
NEUTRAL = "#f0efec"
WASH_ALPHA = 0.10

WIDTH_FULL = 6.3  # in, A4 text width with 2.5 cm margins
WIDTH_SINGLE = 4.2  # in

MARKER = dict(marker="o", markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=0.8)


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.facecolor": SURFACE,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
    })


def save(fig, name: str, outdir: Path, data: pd.DataFrame | None = None) -> None:
    """Write ``name``.pdf, ``name``.png and (if given) ``name``.csv to ``outdir``."""
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf", metadata={"CreationDate": None})  # reproducible bytes
    fig.savefig(outdir / f"{name}.png", dpi=200)
    if data is not None:
        data.to_csv(outdir / f"{name}.csv", index=False, float_format="%.6g")
