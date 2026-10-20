# D7 digitization log

**Source.** J. Zuo, N. Yousfi Steiner, Z. Li, D. Hissel, *Quantitative investigation of internal polarization in a
proton exchange membrane water electrolyzer stack using distribution of relaxation times*, Applied Energy 386 (2025)
125543, doi:[10.1016/j.apenergy.2025.125543](https://doi.org/10.1016/j.apenergy.2025.125543). The author manuscript
(20 pages, "Preprint submitted to") was retrieved on 2026-10-20 from the FEMTO-ST publication server
(<https://publiweb.femto-st.fr/tntnet/entries/21335/documents/author/data>) by `python -I scripts/fetch_data.py D7`;
Semantic Scholar lists a CC BY copy of the same manuscript in HAL (hal-05042100). File: `data/raw/D7/Zuo2025_manuscript.pdf` (not
committed; SHA-256 in `data/raw/D7/SHA256SUMS` and `SOURCE_SHA256`). The publisher's version could not be retrieved
by script; the figures were not compared with it.

**Stack and tests** (manuscript Section 2, Table 1). A commercial 1 kW PEM stack of 10 cells × 25 cm², the type of
D1. After an activation of 8 h at 30 A, five tests were run in this order: test 1, 60 °C with the cathode at 1 bar;
test 2, 60 °C at 5 bar; tests 3–5, 3 bar at 40, 50 and 60 °C. Only the cathode is pressurised; the anode stays at
atmospheric pressure. Each polarization curve was recorded while the current density was ramped from 0 to
2 A cm⁻² in 8000 s; the impedance (and the HFR) was measured at 15, 25, 37.5 and 50 A (0.6, 1, 1.5 and 2 A cm⁻²).
The pressures are read as absolute: the same laboratory labels the D1 conditions "1bara", and the onset voltages
(see below) agree with the Nernst shifts for absolute, not gauge, pressures (`tests/test_pressure.py`).

## Method

The figures are matplotlib vector graphics. `scripts/digitize_zuo.py` reads them with PyMuPDF; no point was clicked
by hand.

1. **Axes.** Each panel is located by its white axes rectangle (the inset of Fig. 8a is smaller and is not used).
2. **Calibration.** Tick values are read from the tick-label text and checked against the panel definition. Each
   axis is calibrated twice, from the grey grid lines at the major ticks (A) and from the black tick marks (B).
3. **Points.** Each series is a polyline with a marker at every vertex. The vertex gives estimate A, the centre of
   the marker (circle, cross or triangle) estimate B. Legend samples (horizontal lines) are excluded.

| Panel | Content | x ticks | y ticks | Points |
|---|---|---|---|---|
| 8a | Stack voltage vs i; 60 °C; cathode 1, 3, 5 bar | 0–2 A cm⁻² (step 1) | 14–19 V (step 1) | 12 + 11 + 11 |
| 8f | Stack HFR vs i; 60 °C; cathode 1, 3, 5 bar | 1.0–2.0 A cm⁻² (step 0.5) | 1.58–1.64 Ω cm² (step 0.02) | 3 × 4 |
| 7a | Stack voltage vs i; 3 bar; 40, 50, 60 °C | 0–2 A cm⁻² | 15–19 V | 11 × 3 |
| 7f | Stack HFR vs i; 3 bar; 40, 50, 60 °C | 1.0–2.0 A cm⁻² | 1.6–2.0 Ω cm² (step 0.1) | 3 × 4 |

Values are those of the ten-cell stack: cell voltage = stack voltage / 10 and cell HFR = stack HFR / 10 (the
manuscript quotes "0.196 Ω.cm² per cell ... at 1 A.cm⁻²", the 40 °C value of Fig. 7f divided by ten). The 1 bar
curve has two points at 1.474 A cm⁻²; both are kept.

## Validation and uncertainty (from `digitization_summary.csv` and the checks below)

- **Calibration.** Grid lines and tick marks lie at the same positions to within 5 × 10⁻⁵ pt, and both calibrations
  give the same values to within 3 × 10⁻⁶ V and 10⁻⁶ A cm⁻².
- **Two estimates per point.** Vertex and marker centre agree to within 3 × 10⁻⁶ V (stack) and 2 × 10⁻⁶ A cm⁻² at all
  points.
- **Same test in two figures.** Test 5 (60 °C, 3 bar) is the 3 bar series of Fig. 8 and the 60 °C series of Fig. 7;
  the extracted voltages and HFRs agree to within 10⁻⁵ V and 10⁻⁶ Ω cm².
- **Published numbers.** The first points of Fig. 8a, 14.19, 14.41 and 14.48 V at 0.033–0.037 A cm⁻², are the onset
  voltages that the manuscript quotes as "approximately 14.2, 14.4, and 14.5 V" for 1, 3 and 5 bar; the 40 °C HFR of
  Fig. 7f at 1 A cm⁻², 1.9615 Ω cm², is the quoted 0.196 Ω cm² per cell.
- **Resulting uncertainty.** The digitization error is below 10⁻⁵ V per cell and 10⁻⁶ Ω cm², far below the
  measurement error, which the manuscript does not state. The duplicated 1 bar point (1.4736 and 1.4748 A cm⁻²)
  differs by 1.4 mV per cell after the slope of the curve is removed (`pressure.duplicate_scatter`), an indication of
  the repeatability of a point.
