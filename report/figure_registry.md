# Figure and table registry

Every candidate figure and table is listed here with the script that produces it and its
status. The final selection (main text, appendix or dropped) follows the instructor's guidance
(plan.md §8.4–8.5), so moving an item only means changing its status and its `\input` or
`\includegraphics` line.

**Status values:** `candidate` (planned) · `draft` (generated, under review) · `main` ·
`appendix` · `dropped`.

## Figures

| ID | Content | Script / output | Data / WE | Placement | Tier | Status |
|---|---|---|---|---|---|---|
| F-01 | Schematic of a PEM cell with the voltage ladder | diagram (TikZ), `figures/diagrams/` | — | §1 or §2 | Core | candidate |
| F-02 | E°rev(T) and Etn(T), 0–1000 °C at 1 bar; error of shortcut formulas | `make_figures.py` → `F-02_reversible_thermoneutral_vs_T` | NIST; WE-02 | §4.1 | Core | draft |
| F-03 | Erev vs pressure, balanced vs differential, dry vs wet gases (80 °C) | `make_figures.py` → `F-03_pressure_wet_gas` | NIST, IAPWS; WE-03 | §4.1 | Core | draft |
| F-04 | Operating-regime map (i, V) with D1 curves; thermoneutral crossings (dry and saturated gases), interpolated and from the model forms with 95 % intervals | `run_energy.py` → `make_figures.py` → `F-04_D1_regimes` | D1; WE-17 | §4.1 | Core (P2) | draft |
| F-05 | Operating-regime map (T, V), PEM to SOEC | `make_figures.py` → `F-05_regime_map_T_V` | NIST, D1; WE-04 | §4.1 | Core (P2) | draft |
| F-06 | D1 HFR vs T: membrane/remainder split, remainder vs assumed activation energy, equivalent membrane thickness vs λ | `make_figures.py` → `F-06_hfr_temperature` | D1; WE-10 (D9 after digitization) | §4.2 | Core | draft |
| F-07 | Tafel analysis: D1 HFR-free overpotential; D9 anode vs full cell at 80 °C; D9 Arrhenius plot of i0 | `make_figures.py` → `F-07_tafel_analysis` | D1, D9; WE-06 | §4.3 | Core | draft |
| F-08 | Error map: Tafel, asinh and linear forms vs Butler–Volmer | `make_figures.py` → `F-08_kinetic_approximations` | WE-05 | App. F | Core | draft |
| F-09 | Remainder after the Tafel extrapolation: D1 with the best shape class and prediction band; D9 at 80 °C split into cell, anode and cathode side; Akaike weights of the three shape classes | `make_figures.py` → `F-09_mass_transport_remainder` | D1, D9; WE-11 | §4.4 | Core | draft |
| F-10 | Overpotential breakdown of D1 vs i at 40/50/60 °C (ohmic, activation, transport) at the midpoint of the model forms, with the range of the forms for the activation/transport boundary and 95 % intervals | `run_budget.py` → `make_figures.py` → `F-10_loss_breakdown` | D1; WE-14, ID-4 | §4.5 | Core (P1) | draft |
| F-11 | Change of each contribution with temperature with 95 % intervals: D1 40 → 60 °C at 0.5/1/2 A cm⁻², D9 30 → 80 °C at 0.5/1/2/4 A cm⁻² (shares in D-WE14a) | `make_figures.py` → `F-11_temperature_effect` | D1, D9; WE-15 | §4.6 | Core | draft |
| F-12 | Profile likelihoods (R_Ω of 1a/1b, Tafel slope of 2a/2b) and correlation matrices (1b, 2b, 3a) of the fitting protocols, D1 | `make_figures.py` → `F-12_profiles_correlations` | D1; ID-3 | §4.7 | Core (P1) | draft |
| F-13 | Coverage of the 95 % intervals (colour class) and RMSE (numbers) of R_Ω, the anode, the total activation and the transport overpotential, per protocol (1a–3c, half-cells) and design (current range, point density, voltage noise only) | `run_insilico.py` → `make_figures.py` → `F-13_insilico_coverage` | synthetic; ID-2 | §4.7 | Core (P1) | draft |
| F-14 | Inferred vs measured: R_Ω from polarization-only fits vs the measured HFR (D1, D9; profile intervals); Tafel slope of full-cell fits vs the anode half-cell (D9) | `make_figures.py` → `F-14_inferred_vs_measured` | D1, D9; ID-3 | §4.7 | Core (P1) | draft |
| F-15 | Loss-ledger waterfall from E_rev to V/η_F at 2 A cm⁻² and 60 °C (one mV axis; labels in mV, kWh/kg and ₹/kg at both prices; activation/transport boundary as the range of the model forms) | `make_figures.py` → `F-15_loss_ledger_waterfall` | D1; WE-18 | §4.8 | Core (P3) | draft |
| F-16 | Heat flux by mechanism vs i at 60 °C (ohmic, HFR-free overpotential, reversible heat, latent heat of the vapour; net heat for dry and saturated gases) and the share of the power released as heat at 40/50/60 °C with the model-based thermoneutral current densities | `run_energy.py` → `make_figures.py` → `F-16_heat_partition` | D1; WE-17 | §4.8 | Core (P2) | draft |
| F-17 | SEC vs i at 40/50/60 °C and HHV, LHV and exergy efficiencies at 60 °C, from the cell voltage with the range allowed by the gas-permeation bound; DOE targets to be overlaid with WE-20 (M5) | `make_figures.py` → `F-17_sec_efficiency` | D1; WE-17 (WE-20) | §4.8 | Core/Secondary | draft (core part) |
| F-18 | Alkaline vs PEM breakdown; lab-to-stack scaling | — | D3; WE-16, 22 | §4.9 | Secondary | candidate |
| F-19 | Pressure trade-off: Nernst penalty vs mass-transport gain | — | D7; WE-12 | §4.9 | Secondary | candidate |
| F-20 | Sensitivity (tornado / Sobol) | — | WE-21 | §4.9 | Secondary | candidate |
| F-21 | Measured stack heat balance vs thermoneutral prediction | — | D1; WE-26 | §4.9 | Secondary | candidate |

Every generated figure also writes a CSV of the plotted values next to the PDF (its table
equivalent).

## Tables

| ID | Content | Script / output | Placement | Status |
|---|---|---|---|---|
| T-01 | Dataset provenance, conditions and licences | — | §3.1 | candidate |
| T-02 | Characteristic voltages vs NIST-JANAF | `make_tables.py` → `T-02_reference_values.tex` | §4.1 | draft |
| T-02b | Constants and reference states | `make_tables.py` → `T-constants.tex` | App. B | draft |
| T-03 | Terms, parameters, start values, bounds and protocols of the cell-voltage model | `make_tables.py` → `T-03_model_parameters.tex` | §3.5 | draft |
| T-04 | Identifiable parameter combinations with collinearity indices (ID-1) | `make_tables.py` → `T-04_identifiability.tex` | §4.7 | draft |
| T-05 | Fitted parameters with 95 % intervals: D1 protocols 1a–3e | `make_tables.py` → `T-05_protocols_d1.tex` | §4.7 | draft |
| T-05b | D9 ground truth: HFR range, R_Ω of 1a/1b (profile intervals), Tafel slopes of the anode half-cell and of 1a/2a/2b, cathode share at 1 and 4 A cm⁻² | `make_tables.py` → `T-05_protocols_d9.tex` | §4.7 | draft |
| T-05c | D2 cell-to-cell spread: protocol 1a per cell vs the authors' fits; SD, RMS standard error and Cochran's Q | `make_tables.py` → `T-05_protocols_d2.tex` | §4.7 | draft |
| T-06 | Loss ledger at 0.5/1/2 A cm⁻², 60 °C: mV ± U, kWh/kg, efficiency points, W/cm², ₹/kg at ₹2.48 and ₹7.69 per kWh | `make_tables.py` → `T-06_loss_ledger.tex` | §4.8 | draft |
| T-07 | Identifiability of each contribution from polarization curves alone, the minimal additional measurement and the uncertainty it reaches (ID-5) | `make_tables.py` → `T-07_minimal_measurements.tex` | §5.1 | draft |
| T-08 | Benchmarks as equivalent cell voltages | — | §4.9 | candidate |
| B-1 | Shomate coefficients | `make_tables.py` → `B-shomate_coefficients.tex` | App. B | draft |
| D-WE05 | Butler–Volmer vs Tafel, asinh and linear forms at 0.1/1/2 A cm⁻² (D9 parameters, 80 °C) | `make_tables.py` → `D-WE05_kinetic_approximations.tex` | App. D | draft |
| D-WE06a | Tafel fits of the D1 HFR-free overpotential for three fitted ranges | `make_tables.py` → `D-WE06_d1_tafel.tex` | App. D | draft |
| D-WE06b | D9 half-cell kinetics reanalysed vs published; full-cell fit | `make_tables.py` → `D-WE06_d9_kinetics.tex` | App. D | draft |
| D-WE08 | Membrane ASR and ohmic loss of NR212, N115, N117 (λ = 22, 60/80 °C, 2 A cm⁻²) | `make_tables.py` → `D-WE08_membranes.tex` | App. D | draft |
| D-WE11a | Shape classes fitted to the D1 remainder: parameters, RMS, AICc and BIC with weights | `make_tables.py` → `D-WE11_d1_forms.tex` | App. D | draft |
| D-WE11b | D1 remainder at 0.5/1/2 A cm⁻² with prediction intervals; sensitivity to the Tafel range and the HFR treatment | `make_tables.py` → `D-WE11_d1_values.tex` | App. D | draft |
| D-WE11c | D9 cell remainder, anode remainder and cathode side; HER bound at 4 A cm⁻² | `make_tables.py` → `D-WE11_d9.tex` | App. D | draft |
| D-WE14a | D1 decomposition at 0.5/1/2 A cm⁻² and 40/50/60 °C with 95 % intervals and loss shares | `make_tables.py` → `D-WE14_d1.tex` | App. D | draft |
| D-WE14b | D9 decomposition measured with the half-cells at 0.5/1/2/4 A cm⁻², 30–80 °C | `make_tables.py` → `D-WE14_d9.tex` | App. D | draft |
| D-WE15 | Change of each contribution with temperature (D1, D9) with 95 % intervals | `make_tables.py` → `D-WE15.tex` | App. D | draft |
| E-ID4a | Uncertainty budget at 60 °C by source | `make_tables.py` → `E-ID4_budget.tex` | App. E | draft |
| E-ID4b | Covariance, bootstrap and profile intervals of the contributions at 2 A cm⁻² | `make_tables.py` → `E-ID4_methods.tex` | App. E | draft |
| E-ID2a | Calibration of the covariance intervals: coverage per protocol and parameter with correctly specified models (ID-2, part A) | `make_tables.py` → `E-ID2_calibration.tex` | App. E | draft |
| E-ID2b | Bias, RMSE, mean half-width and coverage per protocol at the reference design (ID-2, part B) | `make_tables.py` → `E-ID2_reference.tex` | App. E | draft |
| D-WE17a | Energy, efficiency and heat of D1 at 0.5/1/2 A cm⁻² and 40/50/60 °C: V, η_F range, SEC, η_HHV, η_LHV, η_ex, q, q_sat with 95 % intervals | `make_tables.py` → `D-WE17_performance.tex` | App. D | draft |
| D-WE17b | Thermoneutral current density, dry and saturated gases: interpolated and from the model forms with the budget components | `run_energy.py` → `make_tables.py` → `D-WE17_thermoneutral.tex` | App. D | draft |
| D-WE17c | A 1 MW stack at the D1 operating points of 60 °C (1 and 2 A cm⁻²): area, hydrogen, water, heat, coolant | `make_tables.py` → `D-WE17_scale.tex` | App. D | draft |
| D-WE18 | Loss ledger at 40 and 50 °C (as T-06) | `make_tables.py` → `D-WE18_loss_ledger.tex` | App. D | draft |
