# Decision log

Decisions taken after plan approval, newest first. Each entry gives the date, the decision,
the reason and who decided. Scope changes to plan.md are recorded here first.

| Date | Decision | Reason | By |
|---|---|---|---|
| 2026-10-12 | D1 Tafel fits use the six points below 0.21 A cm⁻² of the HFR-free overpotential, with the mean HFR of each temperature; fits up to 0.1 and 0.3 A cm⁻² are reported as sensitivity | three points (≤ 0.1) leave one degree of freedom; above 0.3 the overpotential rises faster than logarithmically | WS2 (slice 2b) |
| 2026-10-12 | D9 kinetics are reanalysed from the authors' published kinetic overpotentials (Figs. 11–12) with their fit choices (OER Tafel 0.01–0.1 A cm⁻²; HER linear with α_a + α_c = 1); the full-cell inference is tested on the sum of both | reproduces the published numbers, so differences from our own processing can be attributed later (M3) | WS2 (slice 2b) |
| 2026-10-12 | Symbols: E_a is the activation energy of the exchange current density; the activation energy of membrane conductivity becomes E_a,σ | one symbol per quantity (STYLE.md) | WS5 (slice 2b) |
| 2026-10-12 | D9 digitized by extracting the plotted coordinates from the vector figures of the published PDF (`scripts/digitize_d9.py`), instead of two independent manual digitizations; the uncertainty comes from two independent drawing elements per point, two axis calibrations and the identity V_cell = U_anode − U_cathode (≤ 0.07 mV at all 318 steps) | the figures are vector graphics, so the coordinates are exact and manual clicking would only add error | WS3 (slice 2b) |
| 2026-10-12 | Membrane conductivity from Springer et al. (1991) with λ = 22 (liquid-equilibrated) as the reference value and λ = 14 as the lower bound | standard correlation; liquid-fed cells; the correlation itself is fitted for λ ≤ 14, so the range is reported | WS2 (slice 2a) |
| 2026-10-12 | The HFR split assumes Springer's activation energy (10.54 kJ/mol) and a temperature-independent remainder; 9.9 and 15 kJ/mol are reported as sensitivity, and the free-E_a fit with its profile-likelihood interval as the identifiability result | with E_a free the split is not identifiable over 40–60 °C (\|r\| ≥ 0.9996) | WS2 (slice 2a) |
| 2026-10-12 | Nafion thicknesses: Chemours typical values at 23 °C, 50 % RH (NR212 50.8 µm from bulletin P-11; N115 127 µm and N117 183 µm from the product page); swelling not modelled | manufacturer data, verified on 2026-10-12 | WS2 (slice 2a) |
| 2026-10-12 | WE-08 compares hydrogen crossover only relatively (∝ 1/L); absolute crossover waits for a verified permeability value (WE-19) | no permeability value could be verified from an accessible primary source | WS2 (slice 2a) |
| 2026-10-12 | D1 `Rbf` is the polarization resistance R_LF − R_HF; this no longer needs the data authors | HFR + `Rbf` equals the local slope dV/di within 5 % at all 16 impedance points (`tests/test_datasets.py`) | data check |
| 2026-10-12 | D1 membrane: the data authors' model value (127 µm, nominal Nafion 115) is used only as a comparison in WE-10; no catalyst loadings are assumed | the release states no specification; only values traceable to a citable source are used | team lead |
| 2026-10-12 | The team lead cleared the four draft figures (F-02 – F-05) to proceed; the four-eyes sign-offs in `verification_log.md` remain open | review of the first slice | team lead |
| 2026-10-12 | Code hosted in the private GitHub repository `snivellus38/EN3103-Course-Project`; notebook outputs are stripped by an nbstripout git filter | plan.md §11 | team |
| 2026-10-12 | Report built with `scripts/build_report.py` (pdflatex → biber → pdflatex ×2) instead of latexmk | MiKTeX's latexmk needs Perl, which is not installed | setup |
| 2026-10-12 | Cell temperature for D1 = mean of anode inlet and outlet; inlet-only and outlet-only treated as uncertainty | plan.md §6; outlet is 1–2 K below inlet | setup |
| 2026-10-12 | D1 `Rbf` read as polarization resistance (to confirm with the data authors) | smaller than the HFR and decreasing with current | setup |
| 2026-10-12 | Two thermoneutral voltages are reported: dry gases (E_tn) and water-saturated gases (E_tn,sat) | the control-volume choice changes the D1 thermoneutral current density by a factor of 2–4 (DR-06) | setup |
| 2026-10-12 | D3 is downloaded manually; the Mendeley API lists no files for it | needed only at M5 | setup |
| 2026-10-12 | Shomate H₂O(g) extrapolated from 500 K down to 298.15 K; liquid water and H₂ down to 273.15 K | verified against NIST-JANAF in the tests (≤ 0.1 J mol⁻¹ K⁻¹ in entropy) | setup |
| 2026-10-12 | Plan v0.5 approved | — | team |
