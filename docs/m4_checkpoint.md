# Core gate (M4): checkpoint with the instructor

*Where Do the Volts Go?*: the voltage of a PEM water electrolyzer, quantified on open data.
Status on 2026-10-19, thirteenth commit. The report (`report/build/main.pdf`, built by
`python scripts/build_report.py`) is the authoritative source; every number below is one of its values
(`report/results/results_macros.tex`).

## 1. Where the project stands

- **The core is complete.** All 13 core worked examples (WE-01 to 06, 08, 10, 11, 14, 15, 17 and 18)
  meet the Definition of Done of plan.md §14.1. Each has a derivation in Appendix A with symbolic
  checks, code with tests, a notebook and a formal version in Appendix D, registered figures and
  tables, stated uncertainty and an updated report section. The audit table is in
  `docs/verification_log.md`.
- **Checks:**
  - every unit and derivation test passes;
  - every notebook runs headless;
  - an automated audit confirms that every number quoted in a notebook appears in its outputs, and
    that the report contains no typed results (all come from scripts);
  - the report builds without undefined references or overfull boxes.
- **Still to do:** the secondary analyses (M5), the go/no-go of the deferred items (M6), and the
  introduction, the comparison with the literature, the conclusions and the back matter (M7).

## 2. Main findings so far

Data: a commercial ten-cell PEM stack at 40–60 °C with impedance (D1, FEMTO-ST/Zenodo), a
reference-electrode cell at 30–80 °C (D9, Bühre et al. 2024) and four single cells (D2).

1. **Decomposition with uncertainty (RQ1).** D1 at 60 °C and 2 A/cm², 95 % intervals:
   - reversible voltage 1195.9 ± 0.2 mV;
   - ohmic loss 360.0 ± 0.5 mV;
   - HFR-free overpotential (activation + transport) 392 ± 4 mV.

   Its split is not determined: activation 358 ± 65 mV and transport 32 ± 66 mV. The choice of model
   form carries 67–97 % of the variance.
2. **What polarization curves reveal (RQ2, the main methodological contribution).**
   - A fit of the curve alone does not determine the ohmic resistance. The common model places it
     21–25 mΩ cm² above the measured HFR, a more flexible one 27–54 mΩ cm² below, and in both cases
     the intervals exclude the measurement. The better fit gave the worse decomposition, and the
     information criterion could not tell.
   - The reference-electrode data show that a full-cell analysis books the cathode (8–13 % of the
     HFR-free overpotential at 1 A/cm², 24–27 % at 4 A/cm²) on the anode or as transport.
   - Minimal measurement set (table T-07):
     - polarization curve plus cell temperature: reversible voltage, consumption, efficiencies,
       thermoneutral current density;
     - plus HFR: ohmic loss and HFR-free overpotential (enough for the cost ledger);
     - plus half-cell curves against a reference electrode: the electrode split and, with an
       independent description of one electrode, activation vs transport;
     - plus gas analysis: the Faradaic efficiency at low current density.
3. **Energy, heat and cost (RQ3).**
   - **Energy:** at 60 °C and 2 A/cm² the stack needs 51.9 ± 0.2 kWh per kg of hydrogen (energy
     efficiency 75.9 % on the HHV basis, 64.2 % on the LHV basis; exergy efficiency 61.3 %).
   - **Cost:** at ₹2.48/kWh (CERC solar tariff) and ₹7.69/kWh (Assam HT-II industrial tariff):

     | | kWh/kg | ₹/kg at ₹2.48/kWh | ₹/kg at ₹7.69/kWh |
     |---|---|---|---|
     | Ohmic loss | 9.57 | 23.7 | 73.6 |
     | HFR-free overpotential | 10.42 | 25.8 | 80.1 |
     | All losses together | | 49.9 | 154.7 |
     | Total electricity cost | | 128.7 | 399.2 |

     Every 10 mV costs ₹0.66 or ₹2.04 per kg.
   - **Heat:** the thermoneutral current density at 60 °C is 0.078 ± 0.005 A/cm² for dry product
     gases but 0.299 ± 0.010 A/cm² if they leave saturated with vapour. The control volume changes it
     by a factor of 2.2–3.8, far more than its uncertainty.
   - **1 MW stack** at the same cell operating point: 25.7 m² of active area, 19.3 kg/h of hydrogen,
     and 242 kW of heat (202 kW to the coolant, 9.7 kg/s of water warming by 5 K).
4. **Temperature (RQ4).** From 40 to 60 °C at 2 A/cm² the cell voltage falls by 106 mV:
   - ohmic loss −70 ± 4 mV;
   - reversible voltage −18.1 ± 0.3 mV;
   - HFR-free overpotential −18 ± 6 mV.

   In D9, from 30 to 80 °C, the ohmic loss also changes most (−248 ± 21 mV at 4 A/cm²).

## 3. Decisions we would like from the instructor

1. **Figure selection** (plan.md §8.4). The draft has 16 generated figures and 28 generated tables;
   the registry `report/figure_registry.md` lists their proposed places. Which should stay in the main
   text, and which should move to Appendix F?
2. **Secondary scope (M5).** Proposed order, by data already in hand:
   - WE-26: measured stack heat balance (D1 inlet/outlet temperatures);
   - WE-24a: DC–AC consistency;
   - WE-20: DOE targets in F-17 and a voltage budget for 1.8 V at 3 A/cm²;
   - then WE-16/22 (D3, alkaline), WE-12 (pressure, digitization) and WE-21/25.

   Which matter most for the course?
3. **Deferred items (M6):** go or no-go for WE-07, 13, 19, 23 and 24b.
4. **Electricity prices.** Are ₹2.48/kWh (new solar, CERC order of 31 January 2025) and ₹7.69/kWh
   (industrial grid tariff, AERC order of 6 March 2026) acceptable reference prices, or is another
   tariff preferred? All costs scale linearly with the price.
5. **Report format.** The draft has 68 pages including appendices. Is there a length limit for the
   main text?

## 4. Limitations to keep in view

- **D1 membrane and catalyst loadings are not published.** The Faradaic efficiency is therefore
  bounded from literature gas permeation (Bernt et al. 2020) for the 127 µm membrane assumed by the
  data authors, not measured. The bound adds at most 0.5 % to the consumption at 2 A/cm² and 1.9 % at
  0.5 A/cm².
- **Calibration errors are not stated** for the current and impedance of D1. The in-silico study shows
  that they matter, but they are not in the budget.
- **Activation vs transport is open.** Their split rests on the choice of model form. Resolving it
  needs half-cell data for the same stack.
- **Cell temperature definition.** The cell temperature is the mean of the anode inlet and outlet; the
  alternatives are part of the uncertainty budget.
