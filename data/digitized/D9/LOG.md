# D9 digitization log

**Source.** L. V. Bühre et al., *Analysis of Kinetic and Ohmic Resistances in PEM Water
Electrolysis through Reference Electrode Measurements*, J. Electrochem. Soc. 171 (2024) 054518,
doi:[10.1149/1945-7111/ad4b5d](https://doi.org/10.1149/1945-7111/ad4b5d), licence CC BY 4.0.
The published version (IOP layout, 12 pages) was retrieved on 2026-10-12 from the institutional
repository of Leibniz Universität Hannover
(<https://repo.uni-hannover.de/handle/123456789/19950>), because the publisher's site blocks
scripted downloads. File: `data/raw/D9/Buhre2024_repository.pdf` (not committed; SHA-256 in
`data/raw/D9/SHA256SUMS` and `SOURCE_SHA256`).

## Method

The figures of the article are MATLAB vector graphics, so the plotted coordinates are stored in
the PDF itself. `scripts/digitize_d9.py` reads them with PyMuPDF and writes one CSV per figure.
No point was clicked by hand.

1. **Axes.** Each panel is located by its white axes rectangle; legends (white boxes inside the
   axes) are excluded.
2. **Calibration.** The tick labels are outlined glyphs, so the tick *values* were read from the
   rendered figures (table below). The tick *positions* come from the grey tick marks. Each axis
   is calibrated twice: from the ticks on the bottom/left edges (A) and on the top/right edges
   (B), with a linear map, or a logarithmic one for log axes.
3. **Points.** Every data point is drawn as an error bar, split at the data value into an upper
   and a lower half. The value is the shared end of the two halves (estimate A); the error is
   half the total bar length. The figure's markers (Figs. 10–14) or its plotted line (Figs. 6–7)
   give an independent second estimate (B). In Figs. 6 and 7 each series is written as one block
   (bars, line, caps), which assigns every bar to its curve without geometric guessing.

| Figure | Content | x ticks | y ticks | Points |
|---|---|---|---|---|
| 6a | U_cell and U_A-RE vs i, 30–80 °C | 0–4 A cm⁻² (step 1) | 1.2–2.6 V (step 0.2) | 636 |
| 6b | U_C-RE vs i | 0–4 A cm⁻² | −1.0–0.2 V (step 0.2) | 318 |
| 7a | HFR of the cell and C-RE vs i (every fourth point) | 0–4 A cm⁻² | 100–250 mΩ cm² (step 50) | 156 |
| 7b | HFR of A-RE vs i | 0–4 A cm⁻² | 10–30 mΩ cm² (step 2) | 78 |
| 10a | HFR of C-RE at 4 A cm⁻² vs T | 30–80 °C (step 10) | 130–200 mΩ cm² (step 10) | 6 |
| 10b | HFR of A-RE at 4 A cm⁻² vs T | 30–80 °C | 12.5–15.5 mΩ cm² (step 0.5) | 6 |
| 11 | OER kinetic overpotential vs i | 10⁻², 10⁻¹ A cm⁻² (log) | 0.20–0.32 V (step 0.02) | 60 |
| 12 | HER kinetic overpotential vs i | 0–0.12 A cm⁻² (step 0.02) | −12×10⁻³–2×10⁻³ V (step 2×10⁻³) | 84 |
| 13 | OER exchange current density vs 1/T | 2.8–3.3×10⁻³ K⁻¹ (step 0.1×10⁻³) | 1–5×10⁻⁸ A cm⁻² (log, step 0.5×10⁻⁸) | 6 |
| 14 | HER exchange current density vs 1/T | 2.8–3.3×10⁻³ K⁻¹ | 0.25–0.45 A cm⁻² (log, step 0.05) | 6 |

## Validation and uncertainty (from `digitization_summary.csv` and the checks below)

- **Calibration.** The tick marks lie on the fitted maps to within 0.1 % of a tick step in every
  panel, and calibrations A and B give identical values.
- **Two estimates per point.** In the marker figures (10–14), error bar and marker agree to
  better than 10⁻⁵ of the axis range. In Figs. 6 and 7, bar and line agree to a median of
  0.07 mV (Fig. 6a) and 0.003 mΩ cm² (Fig. 7a) on interior points. Larger differences of up to
  11 mV occur only at the first current steps and the curve ends, where the round end of the
  plotted line biases estimate B; estimate A is used throughout.
- **Physical identity.** The reference potential cancels in U_A-RE − U_C-RE, which must equal
  U_cell. For all 318 current steps the digitized values satisfy the identity to within 0.07 mV
  (rms 0.03 mV). This confirms both the values and the assignment of points to curves.
- **Published numbers.** The mean of the six digitized A-RE resistances at 4 A cm⁻² is
  14.10 mΩ cm², and the article reports 14.1 ± 0.7 mΩ cm².
- **Resulting uncertainty.**
  - Voltages: < 0.1 mV.
  - HFR: < 0.2 mΩ cm².
  - Kinetic overpotentials (Figs. 11–12): < 0.01 mV.
  - Exchange current densities: < 0.01 %.
  - Currents in Figs. 6–7 (linear axes): ± 0.0007 A cm⁻², which is significant only below
    0.02 A cm⁻². Low-current kinetics should use Figs. 11–12.

All of these are far below the measurement error bars of the article, which are standard
deviations of duplicated measurements.

## Deviation from the protocol

plan.md §7.4 asks for two independent manual digitizations by two members, whose difference sets
the uncertainty. That protocol targets raster figures. For vector figures the coordinates are
exact, and the uncertainty is set instead by the two independent drawing elements, the two
calibrations and the physical identity above. The decision is logged in `docs/decisions.md`.

## Conditions and caveats (from the article)

- **Cell and materials.** 4 cm² cell; commercial CCM with Nafion N115, 1 mg cm⁻² Pt/C (cathode)
  and 2 mg cm⁻² Ir (anode); Ti fibre PTL at the anode and carbon at the cathode.
- **Operation.** Ambient pressure; anode water feed of 80 ml min⁻¹.
- **Protocol.** Galvanostatic steps from 0.006 to 4 A cm⁻², 10 s each, with EIS at every step.
  Of three cycles the third was analysed, and the whole measurement was duplicated; the error
  bars are standard deviations of the duplicates.
- **Temperature.** The reported temperature is the cell inlet temperature, from 30 to 80 °C in
  10 K steps.
- **Reference electrode.** A salt-bridge Ag/AgCl reference sits at the anode. The authors
  corrected a potential shift of the reference in the half-cell voltages, using the intercept of
  the linear HER fit.
- **HFR.** Below 0.5 A cm⁻² the HFR values were extrapolated by the authors because of noise in
  the spectra. Fig. 7 shows every fourth measured point.
