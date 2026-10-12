"""Extract dataset D9 from the vector figures of Bühre et al. (2024).

Source: L. V. Bühre et al., "Analysis of Kinetic and Ohmic Resistances in PEM Water Electrolysis
through Reference Electrode Measurements", J. Electrochem. Soc. 171 (2024) 054518,
doi:10.1149/1945-7111/ad4b5d, licence CC BY 4.0. No data deposit exists, so the values are read
from the figures of the published PDF (data/SOURCES.md).

The figures are MATLAB vector exports. Every data point is drawn as an error bar and, in some
figures, a marker; the axis tick marks are thin grey shapes; tick labels are outlined glyphs, so
their values are entered below from the rendered figures. For each panel the script

1. calibrates both axes twice, from the tick marks on the bottom/left edges (A) and on the
   top/right edges (B), with a linear or logarithmic map;
2. reads every point twice from independent drawing elements: from its error bar (A) and from
   its marker or plotted line (B);
3. writes one CSV per figure to data/digitized/D9/ and a summary of both differences, which
   measure the digitization uncertainty (data/digitized/D9/digitization_summary.csv).

The PDF is parsed as data only. Usage::

    python -I scripts/digitize_d9.py data/raw/D9/Buhre2024_repository.pdf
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
OUT = ROOT / "data" / "digitized" / "D9"

GREY = (0.149, 0.149, 0.149)  # MATLAB axis colour
WHITE = (1.0, 1.0, 1.0)
BLUE = (0.0, 0.447, 0.741)  # single-series figures (10, 13, 14)
SERIES = {  # temperature in °C -> series colour, from the figure legends
    80: (1.0, 0.0, 0.0),
    70: (0.918, 0.729, 0.188),
    60: (0.282, 0.796, 0.525),
    50: (0.11, 0.667, 0.875),
    40: (0.263, 0.404, 0.992),
    30: (0.243, 0.149, 0.659),
}


def _colour(c) -> tuple | None:
    return tuple(round(v, 3) for v in c) if c else None


def _paint(d) -> tuple | None:
    """Colour of a drawing: its fill, or its stroke if it is not filled."""
    return _colour(d.get("fill")) or _colour(d.get("color"))


def _overlaps(r, box, tol=0.5) -> bool:
    """Overlap test that also works for zero-width rectangles (vertical strokes), which
    PyMuPDF treats as empty."""
    return r.x0 <= box.x1 + tol and r.x1 >= box.x0 - tol and r.y0 <= box.y1 + tol and r.y1 >= box.y0 - tol


def _centre_in(r, boxes, tol=0.0) -> bool:
    cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
    return any(b.x0 - tol <= cx <= b.x1 + tol and b.y0 - tol <= cy <= b.y1 + tol for b in boxes)


@dataclass(frozen=True)
class Panel:
    figure: str
    page: int  # 1-based
    near: tuple[float, float]  # a page point inside the axes
    x_ticks: tuple[float, ...]  # major tick values, left to right
    y_ticks: tuple[float, ...]  # major tick values, bottom to top
    x_log: bool = False
    y_log: bool = False


PANELS = {
    "6a": Panel("6a", 7, (180, 175), (0, 1, 2, 3, 4), (1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6)),
    "6b": Panel("6b", 7, (180, 430), (0, 1, 2, 3, 4), (-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2)),
    "7a": Panel("7a", 8, (210, 580), (0, 1, 2, 3, 4), (100, 150, 200, 250)),
    "7b": Panel("7b", 8, (400, 580), (0, 1, 2, 3, 4), tuple(range(10, 31, 2))),
    "10a": Panel("10a", 9, (445, 170), (30, 40, 50, 60, 70, 80), tuple(range(130, 201, 10))),
    "10b": Panel("10b", 9, (445, 400), (30, 40, 50, 60, 70, 80), (12.5, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5)),
    "11": Panel("11", 10, (175, 170), (0.01, 0.1), (0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32), x_log=True),
    "12": Panel("12", 10, (175, 460), (0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12),
                tuple(1e-3 * v for v in range(-12, 3, 2))),
    "13": Panel("13", 10, (440, 180), tuple(1e-3 * v for v in (2.8, 2.9, 3.0, 3.1, 3.2, 3.3)),
                tuple(1e-8 * v for v in (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5)), y_log=True),
    "14": Panel("14", 11, (175, 165), tuple(1e-3 * v for v in (2.8, 2.9, 3.0, 3.1, 3.2, 3.3)),
                (0.25, 0.30, 0.35, 0.40, 0.45), y_log=True),
}


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------


def _pieces(drawings):
    """Split drawings into (paint, kind, rect) pieces: rectangles and straight strokes."""
    out = []
    for d in drawings:
        paint = _paint(d)
        for it in d["items"]:
            if it[0] == "re":
                out.append((paint, d["type"], fitz.Rect(it[1])))
            elif it[0] == "l" and d["type"] == "s":
                p, q = it[1], it[2]
                out.append((paint, "s", fitz.Rect(min(p.x, q.x), min(p.y, q.y), max(p.x, q.x), max(p.y, q.y))))
    return out


def find_axes(drawings, near) -> fitz.Rect:
    """The white axes rectangle (not a legend box) that contains ``near``."""
    p = fitz.Point(*near)
    boxes = [fitz.Rect(d["rect"]) for d in drawings
             if _colour(d.get("fill")) == WHITE and d["rect"].contains(p) and d["rect"].width > 100]
    if not boxes:
        raise RuntimeError(f"no axes rectangle at {near}")
    return min(boxes, key=lambda r: r.get_area())


def legends(drawings, axes: fitz.Rect) -> list[fitz.Rect]:
    """White boxes inside the axes (legends), to be excluded from the data."""
    return [fitz.Rect(d["rect"]) for d in drawings
            if _colour(d.get("fill")) == WHITE and d["rect"] in axes and d["rect"].width < axes.width * 0.8]


def ticks(drawings, axes: fitz.Rect, edge: str) -> np.ndarray:
    """Positions of the major tick marks on one edge of the axes (sorted)."""
    tol = 0.6
    found = []
    for paint, kind, r in _pieces(drawings):
        if paint != GREY:
            continue
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if edge in ("bottom", "top"):
            y_edge = axes.y1 if edge == "bottom" else axes.y0
            vertical = r.width < 0.8 and 0.9 < r.height < 6
            touches = abs(r.y1 - y_edge) < tol if edge == "bottom" else abs(r.y0 - y_edge) < tol
            if vertical and touches and axes.x0 - tol <= cx <= axes.x1 + tol:
                found.append((cx, r.height))
        else:
            x_edge = axes.x0 if edge == "left" else axes.x1
            horizontal = r.height < 0.8 and 0.9 < r.width < 6
            touches = abs(r.x0 - x_edge) < tol if edge == "left" else abs(r.x1 - x_edge) < tol
            if horizontal and touches and axes.y0 - tol <= cy <= axes.y1 + tol:
                found.append((cy, r.width))
    if not found:
        return np.array([])
    length = max(f[1] for f in found)  # major ticks are the longest
    pos = sorted({round(f[0], 3) for f in found if f[1] > 0.8 * length})
    return np.array(pos)


@dataclass(frozen=True)
class Calibration:
    a: float
    b: float
    log: bool
    max_residual: float  # in data units (decades for a log axis)

    def __call__(self, p):
        v = self.a + self.b * np.asarray(p, dtype=float)
        return 10.0**v if self.log else v


def calibrate(positions: np.ndarray, values, log: bool) -> Calibration:
    values = np.asarray(values, dtype=float)
    if len(positions) != len(values):
        raise RuntimeError(f"{len(positions)} tick marks for {len(values)} tick values")
    v = np.log10(values) if log else values
    b, a = np.polyfit(positions, v, 1)
    return Calibration(a, b, log, float(np.max(np.abs(a + b * positions - v))))


def panel_calibrations(drawings, axes, panel: Panel):
    """(x, y) calibrations from bottom/left ticks (A) and from top/right ticks (B)."""
    y_values = panel.y_ticks[::-1]  # page y grows downwards; ticks come sorted top to bottom
    cal = {}
    for name, (xe, ye) in {"A": ("bottom", "left"), "B": ("top", "right")}.items():
        cal[name] = (calibrate(ticks(drawings, axes, xe), panel.x_ticks, panel.x_log),
                     calibrate(ticks(drawings, axes, ye), y_values, panel.y_log))
    return cal


# --------------------------------------------------------------------------
# Data elements
# --------------------------------------------------------------------------


def _pair_halves(pieces: list[fitz.Rect]) -> list[tuple[float, float, float]]:
    """Bars at one x from their pieces, as (y_data, y_top, y_bottom).

    A bar split at the data point consists of an upper and a lower half that meet at the data
    point; pieces of different bars at the same x may interleave, so halves are paired by their
    shared end (to 0.003 pt), with similar length as tie-breaker (halves differ on a logarithmic
    axis). Unpaired pieces are whole bars.
    """
    pieces = sorted(pieces, key=lambda r: r.y0)
    used = [False] * len(pieces)
    bars = []
    for i, upper in enumerate(pieces):
        if used[i]:
            continue
        used[i] = True
        candidates = [(abs(lower.y0 - upper.y1), abs(lower.height - upper.height), j)
                      for j, lower in enumerate(pieces)
                      if not used[j] and abs(lower.y0 - upper.y1) < 0.003]
        if candidates:
            j = min(candidates)[2]
            used[j] = True
            bars.append((upper.y1, upper.y0, pieces[j].y1))
        else:
            bars.append(((upper.y0 + upper.y1) / 2, upper.y0, upper.y1))
    return bars


def error_bars(drawings, axes, paint, exclude) -> list[tuple[float, float, float, float]]:
    """Error bars of one colour as (x, y_data, y_top, y_bottom) in page coordinates.

    Bars are thin vertical pieces (filled rectangles of the line width, or stroked vertical
    lines); caps are wider and are ignored. Pieces within ``x_tol`` of each other in x belong to
    one bar position (the halves of a bar can differ by ~0.01 pt); use only where the points
    of one colour are well separated in x.
    """
    narrow = []
    for p, kind, r in _pieces(drawings):
        if p != paint or not _overlaps(r, axes) or _centre_in(r, exclude):
            continue
        if kind == "s" and r.width < 1e-3:  # stroked vertical line
            narrow.append(fitz.Rect(r.x0, r.y0, r.x0, r.y1))
        elif kind == "f" and r.width < 4.0:
            narrow.append(r)
    if not narrow:
        return []
    width = min(round(r.width, 2) for r in narrow)  # bars are narrower than caps
    pieces = sorted([r for r in narrow if round(r.width, 2) <= width + 0.05], key=lambda r: r.x0 + r.x1)
    groups: list[list[fitz.Rect]] = []
    for r in pieces:
        if groups and (r.x0 + r.x1) / 2 - (groups[-1][-1].x0 + groups[-1][-1].x1) / 2 < 0.03:
            groups[-1].append(r)
        else:
            groups.append([r])
    bars = []
    for group in groups:
        x = float(np.mean([(r.x0 + r.x1) / 2 for r in group]))
        bars.extend((x, y, top, bottom) for y, top, bottom in _pair_halves(group))
    return bars


def markers(drawings, axes, paint, exclude) -> list[tuple[float, float]]:
    """Centres of round markers (paths of Bézier curves) of one colour."""
    out = []
    for d in drawings:
        if _paint(d) != paint or not _centre_in(d["rect"], [axes], tol=0.5):
            continue
        kinds = {it[0] for it in d["items"]}
        r = d["rect"]
        if "c" in kinds and abs(r.width - r.height) < 0.3 and 2.0 < r.width < 9.0:
            c = fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
            if not _centre_in(r, exclude) and all(abs(c.x - x) + abs(c.y - y) > 0.3 for x, y in out):
                out.append((c.x, c.y))  # fill and edge of one marker are drawn separately
    return out


def curves(drawings, axes, paint, exclude) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Plotted lines of one colour, each as a list of straight segments.

    Lines are filled stroke outlines (a closed path around the stroke), stroked centre lines,
    or, for dotted lines, many small closed dots in one drawing. Cubic Béziers are flattened.
    Error-bar pieces and caps (small drawings) and legend samples are excluded.
    """
    out = []
    for d in drawings:
        r = d["rect"]
        if _paint(d) != paint or not _overlaps(r, axes) or (r.width < 6 and r.height < 6):
            continue
        if _centre_in(r, exclude):
            continue
        segs = []
        for it in d["items"]:
            pts = [np.array(p) for p in it[1:] if isinstance(p, fitz.Point)]
            if it[0] == "c":
                t = np.linspace(0, 1, 9)[:, None]
                P = ((1 - t) ** 3 * pts[0] + 3 * (1 - t) ** 2 * t * pts[1]
                     + 3 * (1 - t) * t**2 * pts[2] + t**3 * pts[3])
                segs.extend(zip(P[:-1], P[1:]))
            elif it[0] == "l":
                segs.append((pts[0], pts[1]))
        if segs:
            out.append(segs)
    return out


def _centre_on_curve(segs, x: float, near_y: float) -> float:
    """Centre of one line at abscissa x: midpoint of the crossings that bracket ``near_y``,
    or, between the dots of a dotted line, a local least-squares line through the dot outlines."""
    ys = []
    for (x0, y0), (x1, y1) in segs:
        if x0 != x1 and min(x0, x1) <= x <= max(x0, x1):
            ys.append(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    ys = np.array(ys)
    above, below = ys[ys <= near_y], ys[ys >= near_y]
    if len(above) and len(below) and (below.min() - above.max()) < 6.0:
        return 0.5 * (above.max() + below.min())
    pts = np.array([p for seg in segs for p in seg])
    sel = pts[np.abs(pts[:, 0] - x) <= 2.5]
    if len(sel) < 4:
        return float("nan")
    b, a = np.polyfit(sel[:, 0] - x, sel[:, 1], 1)
    return float(a)


def line_y(lines, x: float, near_y: float, window: float) -> float:
    """Centre of the plotted line nearest to ``near_y`` at abscissa x (NaN if none within window)."""
    best = float("nan")
    for segs in lines:
        y = _centre_on_curve(segs, x, near_y)
        if np.isfinite(y) and abs(y - near_y) <= window and not (abs(best - near_y) <= abs(y - near_y)):
            best = y
    return best


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def _setup(doc, panel: Panel):
    drawings = doc[panel.page - 1].get_drawings()
    axes = find_axes(drawings, panel.near)
    exclude = legends(drawings, axes)
    cal = panel_calibrations(drawings, axes, panel)
    return drawings, axes, exclude, cal


def _rows_from_bars(bars, cal, extra):
    (cx, cy) = cal["A"]
    rows = []
    for x, y, top, bottom in bars:
        rows.append({**extra, "x": float(cx(x)), "y": float(cy(y)),
                     "y_err": float(abs(cy(top) - cy(bottom)) / 2), "x_page": x, "y_page": y})
    return rows


def series_blocks(drawings, axes, paint, exclude):
    """Plotted series of one colour in drawing order, as (line drawing, bar pieces).

    MATLAB writes each errorbar series as one block: the error-bar pieces, then the line, then
    the caps. Bars are therefore attached to the next line in drawing order.
    """
    blocks, pieces = [], []
    for d in drawings:
        r = d["rect"]
        if _paint(d) != paint or not _overlaps(r, axes) or _centre_in(r, exclude):
            continue
        single = len(d["items"]) == 1
        if not single and (r.width > 6 or r.height > 6):  # a plotted line (multi-segment path)
            blocks.append((d, pieces))
            pieces = []
        elif single and d["type"] == "s" and d["items"][0][0] == "l" and r.width < 1e-3:
            pieces.append(fitz.Rect(r.x0, r.y0, r.x0, r.y1))  # stroked vertical bar piece
        elif single and d["type"] == "f" and d["items"][0][0] == "re":
            pieces.append(fitz.Rect(d["items"][0][1]))
    # keep only the bar pieces (the narrowest width); caps follow their line and are wider
    out = []
    for line, ps in blocks:
        if ps:
            width = min(round(p.width, 2) for p in ps)
            ps = [p for p in ps if round(p.width, 2) <= width + 0.05]
        out.append((line, ps))
    return out


def curves_with_bars(doc, panel: Panel, names: tuple[str, ...], window: float):
    """Line figures (6, 7): error bars give A; the plotted line of the same series gives B.

    ``names`` lists the series of each colour from the top of the axes down (by mean height).
    """
    drawings, axes, exclude, cal = _setup(doc, panel)
    rows = []
    for T, paint in SERIES.items():
        blocks = [(line, ps) for line, ps in series_blocks(drawings, axes, paint, exclude) if ps]
        if len(blocks) != len(names):
            raise RuntimeError(f"Fig {panel.figure}, {T} °C: {len(blocks)} series, expected {len(names)}")
        blocks.sort(key=lambda b: np.mean([p.y0 for p in b[1]]))  # top of the page first
        for name, (line, ps) in zip(names, blocks):
            lines = curves([line], axes, paint, exclude)
            # the halves of one bar share x to within ~0.002 pt; distinct points are >= 0.01 apart
            groups: list[list[fitz.Rect]] = []
            for p in sorted(ps, key=lambda p: p.x0 + p.x1):
                if groups and abs((p.x0 + p.x1) / 2 - (groups[-1][-1].x0 + groups[-1][-1].x1) / 2) < 0.004:
                    groups[-1].append(p)
                else:
                    groups.append([p])
            for group in groups:
                x = float(np.mean([(p.x0 + p.x1) / 2 for p in group]))
                bars = _pair_halves(group)
                if len(bars) != 1:
                    raise RuntimeError(f"Fig {panel.figure}, {T} °C, {name}: {len(bars)} bars at x = {x}")
                y, top, bottom = bars[0]
                row = _rows_from_bars([(x, y, top, bottom)], cal, {"series": name, "T_C": T})[0]
                row["y_B"] = float(cal["A"][1](line_y(lines, x, y, window)))
                rows.append(row)
    return _finish(rows, cal)


def points_with_markers(doc, panel: Panel, paints: dict):
    """Marker figures (10-14): error bars give A; marker centres give B."""
    drawings, axes, exclude, cal = _setup(doc, panel)
    rows = []
    for label, paint in paints.items():
        bars = error_bars(drawings, axes, paint, exclude)
        marks = markers(drawings, axes, paint, exclude)
        if len(bars) != len(marks):
            raise RuntimeError(f"Fig {panel.figure}, {label}: {len(bars)} bars, {len(marks)} markers")
        for b in bars:
            m = min(marks, key=lambda m: (m[0] - b[0]) ** 2 + (m[1] - b[1]) ** 2)
            row = _rows_from_bars([b], cal, {"series": label})[0]
            row["y_B"] = float(cal["A"][1](m[1]))
            row["x_B"] = float(cal["A"][0](m[0]))
            rows.append(row)
    return _finish(rows, cal)


def fit_lines(doc, panel: Panel):
    """The authors' Tafel lines in Fig. 11 (straight on the log axis): slope and exchange current
    density of each temperature, from the vertices of the plotted line."""
    drawings, axes, exclude, cal = _setup(doc, panel)
    cx, cy = cal["A"]
    rows = []
    for T, paint in SERIES.items():
        lines = [d for d in drawings if d["type"] == "s" and _paint(d) == paint and len(d["items"]) > 1
                 and _overlaps(d["rect"], axes) and not _centre_in(d["rect"], exclude)]
        if len(lines) != 1:
            raise RuntimeError(f"Fig {panel.figure}, {T} °C: {len(lines)} fit lines")
        pts = np.array([[q.x, q.y] for it in lines[0]["items"] for q in it[1:] if isinstance(q, fitz.Point)])
        x, y = np.log10(cx(pts[:, 0])), cy(pts[:, 1])
        b, a = np.polyfit(x, y, 1)
        rows.append({"T_C": T, "b_V_dec": b, "i0_A_cm2": 10.0 ** (-a / b),
                     "max_deviation_V": float(np.max(np.abs(y - (a + b * x))))})
    return pd.DataFrame(rows).sort_values("T_C"), {}


def _finish(rows, cal):
    df = pd.DataFrame(rows).sort_values([c for c in ("series", "T_C", "x") if c in rows[0]]).reset_index(drop=True)
    # calibration B applied to the same page coordinates
    df["x_calB"] = cal["B"][0](df["x_page"])
    df["y_calB"] = cal["B"][1](df["y_page"])
    meta = {"x_tick_residual": cal["A"][0].max_residual, "y_tick_residual": cal["A"][1].max_residual}
    return df, meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args(argv)
    doc = fitz.open(args.pdf)
    OUT.mkdir(parents=True, exist_ok=True)
    temps = {f"{T} C": paint for T, paint in SERIES.items()}
    jobs = {
        "D9_fig6a_cell_anode_voltage": lambda: curves_with_bars(doc, PANELS["6a"], ("cell", "anode"), 1.6),
        "D9_fig6b_cathode_voltage": lambda: curves_with_bars(doc, PANELS["6b"], ("cathode",), 1.6),
        "D9_fig7a_hfr_cell_cathode": lambda: curves_with_bars(doc, PANELS["7a"], ("cell", "cathode"), 3.0),
        "D9_fig7b_hfr_anode": lambda: curves_with_bars(doc, PANELS["7b"], ("anode",), 3.0),
        "D9_fig10a_hfr_cathode_4A": lambda: points_with_markers(doc, PANELS["10a"], {"cathode": BLUE}),
        "D9_fig10b_hfr_anode_4A": lambda: points_with_markers(doc, PANELS["10b"], {"anode": BLUE}),
        "D9_fig11_oer_overpotential": lambda: points_with_markers(doc, PANELS["11"], temps),
        "D9_fig12_her_overpotential": lambda: points_with_markers(doc, PANELS["12"], temps),
        "D9_fig13_i0_oer": lambda: points_with_markers(doc, PANELS["13"], {"OER": BLUE}),
        "D9_fig14_i0_her": lambda: points_with_markers(doc, PANELS["14"], {"HER": BLUE}),
    }
    lines, _ = fit_lines(doc, PANELS["11"])
    lines.to_csv(OUT / "D9_fig11_tafel_lines.csv", index=False, float_format="%.6g")
    print(f"D9_fig11_tafel_lines: {len(lines)} lines")
    summary = []
    for name, job in jobs.items():
        df, meta = job()
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")
        rel = lambda a, b: np.nanmax(np.abs(a - b))  # noqa: E731
        summary.append({"file": f"{name}.csv", "points": len(df),
                        "max_abs_dy_A_vs_B": rel(df["y"], df["y_B"]),
                        "max_abs_dy_calA_vs_calB": rel(df["y"], df["y_calB"]),
                        "max_abs_dx_calA_vs_calB": rel(df["x"], df["x_calB"]),
                        **meta})
        print(f"{name}: {len(df)} points")
    pd.DataFrame(summary).to_csv(OUT / "digitization_summary.csv", index=False, float_format="%.3g")
    digest = hashlib.sha256(args.pdf.read_bytes()).hexdigest()
    (OUT / "SOURCE_SHA256").write_text(f"{digest}  {args.pdf.name}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
