# Decision log

Decisions taken after plan approval, newest first. Each entry gives the date, the decision,
the reason and who decided. Scope changes to plan.md are recorded here first.

| Date | Decision | Reason | By |
|---|---|---|---|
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
