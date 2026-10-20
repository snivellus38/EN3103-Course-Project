"""Extract dataset D7 from the vector figures of Zuo et al. (2025): the cathode-pressure series of the FEMTO-ST stack.

Source: J. Zuo, N. Yousfi Steiner, Z. Li, D. Hissel, "Quantitative investigation of internal polarization in a proton
exchange membrane water electrolyzer stack using distribution of relaxation times", Applied Energy 386 (2025) 125543,
doi:10.1016/j.apenergy.2025.125543; the author manuscript (20 pages) is read, from the FEMTO-ST publication server
(data/SOURCES.md). The stack is a commercial 1 kW PEM stack of 10 cells x 25 cm², the type of D1.

Figures 7 and 8 are matplotlib vector exports. Every series is a polyline with a marker at each vertex; the grid
lines lie at the major ticks; tick labels are text. For each panel the script

1. calibrates both axes twice, from the grid lines (A) and from the tick marks (B), each with the tick values read
   from the labels;
2. reads every point twice, from the vertex of its polyline (A) and from the centre of its marker (B);
3. writes one CSV per panel to data/digitized/D7/ and a summary of both differences, which measure the digitization
   uncertainty (data/digitized/D7/digitization_summary.csv).

Fig. 8 holds tests 1, 2 and 5 of the article (60 °C; cathode at 1, 5 and 3 bar, anode at atmospheric pressure),
Fig. 7 tests 3-5 (cathode at 3 bar; 40, 50 and 60 °C). Test 5 appears in both, which checks the extraction. Voltages
and resistances are those of the stack (ten cells). The PDF is parsed as data only. Usage::

    python -I scripts/digitize_zuo.py data/raw/D7/Zuo2025_manuscript.pdf
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "digitized" / "D7"

GRID = (0.69, 0.69, 0.69)  # matplotlib grid colour
BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)
C0, C1, C2 = (0.122, 0.467, 0.706), (1.0, 0.498, 0.055), (0.173, 0.627, 0.173)  # matplotlib tab10


def _colour(c) -> tuple | None:
    return tuple(round(v, 3) for v in c) if c else None


@dataclass(frozen=True)
class Panel:
    figure: str
    page: int  # 1-based
    near: tuple[float, float]  # a page point inside the axes
    x_ticks: tuple[float, ...]  # major tick values, left to right
    y_ticks: tuple[float, ...]  # major tick values, bottom to top
    series: dict  # colour -> series label
    quantity: str  # column name of the y values


PRESSURE = {C0: 1.0, C1: 3.0, C2: 5.0}  # cathode pressure in bar, from the legends of Fig. 8
TEMPERATURE = {C0: 40.0, C1: 50.0, C2: 60.0}  # °C, from the legends of Fig. 7 (cathode at 3 bar)
PANELS = {
    "8a": Panel("8a", 17, (230, 160), (0, 1, 2), (14, 15, 16, 17, 18, 19), PRESSURE, "V_stack_V"),
    "8f": Panel("8f", 17, (380, 420), (1.0, 1.5, 2.0), (1.58, 1.60, 1.62, 1.64), PRESSURE, "HFR_stack_ohm_cm2"),
    "7a": Panel("7a", 15, (250, 260), (0, 1, 2), (15, 16, 17, 18, 19), TEMPERATURE, "V_stack_V"),
    "7f": Panel("7f", 15, (380, 520), (1.0, 1.5, 2.0), (1.6, 1.7, 1.8, 1.9, 2.0), TEMPERATURE, "HFR_stack_ohm_cm2"),
}


def find_axes(drawings, near) -> fitz.Rect:
    """The white axes rectangle that contains ``near`` (the smallest, so that an inset is not taken)."""
    p = fitz.Point(*near)
    boxes = [fitz.Rect(d["rect"]) for d in drawings
             if d["type"] == "f" and _colour(d.get("fill")) == WHITE and d["rect"].contains(p) and 60 < d["rect"].width < 200]
    if not boxes:
        raise RuntimeError(f"no axes rectangle at {near}")
    return min(boxes, key=lambda r: r.get_area())


def grid_lines(drawings, axes: fitz.Rect) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the vertical (x) and horizontal (y) grid lines that span the axes."""
    xs, ys = [], []
    for d in drawings:
        if d["type"] != "s" or _colour(d.get("color")) != GRID:
            continue
        r = d["rect"]
        if r.width < 0.01 and axes.x0 - 0.5 <= r.x0 <= axes.x1 + 0.5 and abs(r.y0 - axes.y0) < 1 and abs(r.y1 - axes.y1) < 1:
            xs.append(r.x0)
        elif r.height < 0.01 and axes.y0 - 0.5 <= r.y0 <= axes.y1 + 0.5 and abs(r.x0 - axes.x0) < 1 and abs(r.x1 - axes.x1) < 1:
            ys.append(r.y0)
    return np.array(sorted(xs)), np.array(sorted(ys))


def tick_marks(drawings, axes: fitz.Rect) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the major tick marks: short black strokes outside the bottom and the left edge of the axes."""
    xs, ys = [], []
    for d in drawings:
        if _colour(d.get("color")) != BLACK or len(d["items"]) != 1 or d["items"][0][0] != "l":
            continue
        p, q = d["items"][0][1], d["items"][0][2]
        if abs(p.x - q.x) < 1e-6 and abs(min(p.y, q.y) - axes.y1) < 0.01 and axes.x0 - 0.5 <= p.x <= axes.x1 + 0.5:
            xs.append(p.x)
        elif abs(p.y - q.y) < 1e-6 and abs(max(p.x, q.x) - axes.x0) < 0.01 and axes.y0 - 0.5 <= p.y <= axes.y1 + 0.5:
            ys.append(p.y)
    return np.array(sorted(set(np.round(xs, 4)))), np.array(sorted(set(np.round(ys, 4))))


def tick_labels(page, axes: fitz.Rect) -> tuple[list[str], list[str]]:
    """Tick label text below the x axis (left to right) and left of the y axis (top to bottom)."""
    words = page.get_text("words")
    x = sorted((w for w in words if axes.y1 < w[1] < axes.y1 + 12 and axes.x0 - 8 < (w[0] + w[2]) / 2 < axes.x1 + 8
                and w[4].replace(".", "").isdigit()), key=lambda w: w[0])
    y = sorted((w for w in words if axes.x0 - 30 < w[0] < axes.x0 and axes.y0 - 6 < (w[1] + w[3]) / 2 < axes.y1 + 6
                and w[4].replace(".", "").isdigit()), key=lambda w: w[1])
    return [w[4] for w in x], [w[4] for w in y]


@dataclass(frozen=True)
class Calibration:
    a: float
    b: float
    max_residual: float  # in data units

    def __call__(self, p):
        return self.a + self.b * np.asarray(p, dtype=float)


def calibrate(positions: np.ndarray, values) -> Calibration:
    values = np.asarray(values, dtype=float)
    if len(positions) != len(values):
        raise RuntimeError(f"{len(positions)} marks for {len(values)} tick values")
    b, a = np.polyfit(positions, values, 1)
    return Calibration(a, b, float(np.max(np.abs(a + b * positions - values))))


def polylines(drawings, axes: fitz.Rect, colour) -> list[np.ndarray]:
    """Vertices of the plotted lines of one colour inside the axes (legend samples, which are horizontal, excluded)."""
    out = []
    for d in drawings:
        if d["type"] != "s" or _colour(d.get("color")) != colour or not axes.contains(d["rect"]):
            continue
        pts = [(q.x, q.y) for it in d["items"] if it[0] == "l" for q in it[1:3]]
        v = np.array([pts[0]] + [q for k, q in enumerate(pts[1:], 1) if q != pts[k - 1]])  # segments share their ends
        if len(v) > 2 and np.ptp(v[:, 1]) > 1e-6:
            out.append(v)
    return out


def marker_centres(drawings, axes: fitz.Rect, colour) -> np.ndarray:
    """Centres of the markers of one colour (circles and triangles are filled, crosses stroked)."""
    out = []
    for d in drawings:
        r = d["rect"]
        paint = _colour(d.get("fill")) or _colour(d.get("color"))
        if paint != colour or r.width > 8 or r.height > 8 or (d["type"] == "s" and len(d["items"]) < 2):
            continue
        c = ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        if axes.x0 - 4 <= c[0] <= axes.x1 + 4 and axes.y0 - 4 <= c[1] <= axes.y1 + 4:
            out.append(c)
    return np.array(out)


def digitize(doc, panel: Panel) -> tuple[pd.DataFrame, dict]:
    page = doc[panel.page - 1]
    drawings = page.get_drawings()
    axes = find_axes(drawings, panel.near)
    labels_x, labels_y = tick_labels(page, axes)
    if [float(v) for v in labels_x] != list(panel.x_ticks) or [float(v) for v in labels_y] != list(panel.y_ticks)[::-1]:
        raise RuntimeError(f"Fig {panel.figure}: tick labels {labels_x} / {labels_y} differ from the panel definition")
    gx, gy = grid_lines(drawings, axes)
    tx, ty = tick_marks(drawings, axes)
    cal = {"A": (calibrate(gx, panel.x_ticks), calibrate(gy, panel.y_ticks[::-1])),
           "B": (calibrate(tx, panel.x_ticks), calibrate(ty, panel.y_ticks[::-1]))}
    rows = []
    for colour, label in panel.series.items():
        lines = polylines(drawings, axes, colour)
        if len(lines) != 1:
            raise RuntimeError(f"Fig {panel.figure}, series {label}: {len(lines)} lines")
        marks = marker_centres(drawings, axes, colour)
        for x, y in lines[0]:
            d = np.hypot(marks[:, 0] - x, marks[:, 1] - y)
            k = int(np.argmin(d))
            if d[k] > 0.5:
                raise RuntimeError(f"Fig {panel.figure}, series {label}: no marker at vertex ({x:.2f}, {y:.2f})")
            mx, my = marks[k]
            rows.append({"series": label, "i_A_cm2": float(cal["A"][0](x)), panel.quantity: float(cal["A"][1](y)),
                         "i_B": float(cal["A"][0](mx)), "y_B": float(cal["A"][1](my)),
                         "i_calB": float(cal["B"][0](x)), "y_calB": float(cal["B"][1](y)), "x_page": x, "y_page": y})
    meta = {"grid_vs_tick_x_pt": float(np.max(np.abs(gx - tx))), "grid_vs_tick_y_pt": float(np.max(np.abs(gy - ty))),
            "x_tick_residual": cal["A"][0].max_residual, "y_tick_residual": cal["A"][1].max_residual}
    return pd.DataFrame(rows), meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args(argv)
    doc = fitz.open(args.pdf)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {"D7_fig8a_polarization_pressure": ("8a", "p_cat_bar"), "D7_fig8f_hfr_pressure": ("8f", "p_cat_bar"),
            "D7_fig7a_polarization_temperature": ("7a", "T_C"), "D7_fig7f_hfr_temperature": ("7f", "T_C")}
    summary = []
    for name, (key, series) in jobs.items():
        panel = PANELS[key]
        df, meta = digitize(doc, panel)
        df = df.rename(columns={"series": series}).sort_values([series, "i_A_cm2"]).reset_index(drop=True)
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.7g")
        q = panel.quantity
        summary.append({"file": f"{name}.csv", "points": len(df),
                        "max_abs_dy_line_vs_marker": float(np.max(np.abs(df[q] - df["y_B"]))),
                        "max_abs_dx_line_vs_marker": float(np.max(np.abs(df["i_A_cm2"] - df["i_B"]))),
                        "max_abs_dy_grid_vs_tick": float(np.max(np.abs(df[q] - df["y_calB"]))),
                        "max_abs_dx_grid_vs_tick": float(np.max(np.abs(df["i_A_cm2"] - df["i_calB"]))), **meta})
        print(f"{name}: {len(df)} points")
    pd.DataFrame(summary).to_csv(OUT / "digitization_summary.csv", index=False, float_format="%.3g")
    digest = hashlib.sha256(args.pdf.read_bytes()).hexdigest()
    (OUT / "SOURCE_SHA256").write_text(f"{digest}  {args.pdf.name}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
