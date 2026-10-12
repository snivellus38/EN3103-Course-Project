# Decision log

Decisions taken after plan approval, newest first. Each entry gives the date, the decision,
the reason and who decided. Scope changes to plan.md are recorded here first.

| Date | Decision | Reason | By |
|---|---|---|---|
| 2026-10-12 | Report built with `scripts/build_report.py` (pdflatex → biber → pdflatex ×2) instead of latexmk | MiKTeX's latexmk needs Perl, which is not installed | setup |
| 2026-10-12 | Cell temperature for D1 = mean of anode inlet and outlet; inlet-only and outlet-only treated as uncertainty | plan.md §6; outlet is 1–2 K below inlet | setup |
| 2026-10-12 | D1 `Rbf` read as polarization resistance (to confirm with the data authors) | smaller than the HFR and decreasing with current | setup |
| 2026-10-12 | Two thermoneutral voltages are reported: dry gases (E_tn) and water-saturated gases (E_tn,sat) | the control-volume choice changes the D1 thermoneutral current density by a factor of 2–4 (DR-06) | setup |
| 2026-10-12 | D3 is downloaded manually; the Mendeley API lists no files for it | needed only at M5 | setup |
| 2026-10-12 | Shomate H₂O(g) extrapolated from 500 K down to 298.15 K; liquid water and H₂ down to 273.15 K | verified against NIST-JANAF in the tests (≤ 0.1 J mol⁻¹ K⁻¹ in entropy) | setup |
| 2026-10-12 | Plan v0.5 approved | — | team |
