# Figure and table registry

Every candidate figure and table is listed here with the script that produces it and its
status. The final selection (main text, appendix or dropped) was made at the release
(2026-10-20, `docs/decisions.md`): without guidance from the instructor on figure selection, the main
text keeps the figures that carry the argument, and the appendix those that support it.

**Status values:** `candidate` (planned) · `draft` (generated, under review) · `main` ·
`appendix` · `dropped`.

## Figures

| ID | Content | Script / output | Data / WE | Placement | Tier | Status |
|---|---|---|---|---|---|---|
| F-01 | Schematic of a PEM cell and its voltage ladder, the ladder to scale for D1 at 60 °C and 2 A cm⁻² | TikZ, `figures/diagrams/F-01_voltage_ladder.tex` (values from the result macros) | D1; WE-14, WE-17 | §1 | Core | main |
| F-02 | E°rev(T) and Etn(T), 0–1000 °C at 1 bar; error of shortcut formulas | `make_figures.py` → `F-02_reversible_thermoneutral_vs_T` | NIST; WE-02 | §4.1 | Core | main |
| F-03 | Erev vs pressure, balanced vs differential, dry vs wet gases (80 °C) | `make_figures.py` → `F-03_pressure_wet_gas` | NIST, IAPWS; WE-03 | §4.1 | Core | main |
| F-04 | Operating-regime map (i, V) with D1 curves; thermoneutral crossings (dry and saturated gases), interpolated and from the model forms with 95 % intervals | `run_energy.py` → `make_figures.py` → `F-04_D1_regimes` | D1; WE-17 | §4.1 | Core (P2) | main |
| F-05 | Operating-regime map (T, V), PEM to SOEC | `make_figures.py` → `F-05_regime_map_T_V` | NIST, D1; WE-04 | §4.1 | Core (P2) | main |
| F-06 | D1 HFR vs T: membrane/remainder split, remainder vs assumed activation energy, equivalent membrane thickness vs λ | `make_figures.py` → `F-06_hfr_temperature` | D1; WE-10 | §4.2 | Core | main |
| F-07 | Tafel analysis: D1 HFR-free overpotential; D9 anode vs full cell at 80 °C; D9 Arrhenius plot of i0 | `make_figures.py` → `F-07_tafel_analysis` | D1, D9; WE-06 | §4.3 | Core | main |
| F-08 | Error map: Tafel, asinh and linear forms vs Butler–Volmer | `make_figures.py` → `F-08_kinetic_approximations` | WE-05 | App. F | Core | appendix |
| F-09 | Remainder after the Tafel extrapolation: D1 with the best shape class and prediction band; D9 at 80 °C split into cell, anode and cathode side; Akaike weights of the three shape classes | `make_figures.py` → `F-09_mass_transport_remainder` | D1, D9; WE-11 | §4.4 | Core | main |
| F-10 | Overpotential breakdown of D1 vs i at 40/50/60 °C (ohmic, activation, transport) at the midpoint of the model forms, with the range of the forms for the activation/transport boundary and 95 % intervals | `run_budget.py` → `make_figures.py` → `F-10_loss_breakdown` | D1; WE-14, ID-4 | §4.5 | Core (P1) | main |
| F-11 | Change of each contribution with temperature with 95 % intervals: D1 40 → 60 °C at 0.5/1/2 A cm⁻², D9 30 → 80 °C at 0.5/1/2/4 A cm⁻² (shares in D-WE14a) | `make_figures.py` → `F-11_temperature_effect` | D1, D9; WE-15 | §4.6 | Core | main |
| F-12 | Profile likelihoods (R_Ω of 1a/1b, Tafel slope of 2a/2b) and correlation matrices (1b, 2b, 3a) of the fitting protocols, D1 | `make_figures.py` → `F-12_profiles_correlations` | D1; ID-3 | App. F | Core (P1) | appendix |
| F-13 | Coverage of the 95 % intervals (colour class) and RMSE (numbers) of R_Ω, the anode, the total activation and the transport overpotential, per protocol (1a–3c, half-cells) and design (current range, point density, voltage noise only) | `run_insilico.py` → `make_figures.py` → `F-13_insilico_coverage` | synthetic; ID-2 | §4.7 | Core (P1) | main |
| F-14 | Inferred vs measured: R_Ω from polarization-only fits vs the measured HFR (D1, D9; profile intervals); Tafel slope of full-cell fits vs the anode half-cell (D9) | `make_figures.py` → `F-14_inferred_vs_measured` | D1, D9; ID-3 | §4.7 | Core (P1) | main |
| F-15 | Loss-ledger waterfall from E_rev to V/η_F at 2 A cm⁻² and 60 °C (one mV axis; labels in mV, kWh/kg and ₹/kg at both prices; activation/transport boundary as the range of the model forms) | `make_figures.py` → `F-15_loss_ledger_waterfall` | D1; WE-18 | §4.8 | Core (P3) | main |
| F-16 | Heat flux by mechanism vs i at 60 °C (ohmic, HFR-free overpotential, reversible heat, latent heat of the vapour; net heat for dry and saturated gases) and the share of the power released as heat at 40/50/60 °C with the model-based thermoneutral current densities | `run_energy.py` → `make_figures.py` → `F-16_heat_partition` | D1; WE-17 | §4.8 | Core (P2) | main |
| F-17 | SEC vs i at 40/50/60 °C and HHV, LHV and exergy efficiencies at 60 °C, from the cell voltage with the range allowed by the gas-permeation bound; DOE stack targets | `make_figures.py` → `F-17_sec_efficiency` | D1, DOE; WE-17, WE-20 | §4.8 | Core/Secondary | main |
| F-18 | Alkaline vs PEM breakdown; lab-to-stack scaling | — | D3; WE-16, 22 | — | Secondary | dropped (conditions of D3 not available; decision of 2026-10-20) |
| F-19 | Cathode pressure: change of the cell voltage from 1 bar against the Nernst shift; its split into ΔE_rev, i ΔHFR and the HFR-free overpotential | `make_figures.py` → `F-19_pressure_tradeoff` | D7; WE-12 | §4.9 | Secondary | main |
| F-20 | Sensitivity (tornado / Sobol) | — | WE-21 | — | Secondary | dropped (decision of 2026-10-20) |
| F-21 | Measured heat balance: water temperatures of the 40 °C run; heat taken up by the anode water against the heat released, from 0.4 A cm⁻² | `make_figures.py` → `F-21_heat_balance` | D1 (raw series); WE-26 | §4.9 | Secondary | main |
| F-22 | Impedance against the polarization curve at 60 °C (measured R_pol, DC slope, Tafel line, forms 2a–2c); ohmic share of V − E_rev and of the rise above 0.2 A cm⁻² | `make_figures.py` → `F-22_dc_ac_consistency` | D1; WE-24a | §4.9 | Secondary | main |

Every generated figure also writes a CSV of the plotted values next to the PDF (its table
equivalent).

## Tables

| ID | Content | Script / output | Placement | Status |
|---|---|---|---|---|
| T-01 | Datasets: content used, conditions, licence and access | `make_tables.py` → `T-01_datasets.tex` | §3.1 | main |
| T-02 | Characteristic voltages vs NIST-JANAF | `make_tables.py` → `T-02_reference_values.tex` | §4.1 | main |
| T-02b | Constants and reference states | `make_tables.py` → `T-constants.tex` | App. B | appendix |
| T-03 | Terms, parameters, start values, bounds and protocols of the cell-voltage model | `make_tables.py` → `T-03_model_parameters.tex` | §3.5 | main |
| T-04 | Identifiable parameter combinations with collinearity indices (ID-1) | `make_tables.py` → `T-04_identifiability.tex` | §4.7 | main |
| T-05 | Fitted parameters with 95 % intervals: D1 protocols 1a–3e | `make_tables.py` → `T-05_protocols_d1.tex` | §4.7 | main |
| T-05b | D9 ground truth: HFR range, R_Ω of 1a/1b (profile intervals), Tafel slopes of the anode half-cell and of 1a/2a/2b, cathode share at 1 and 4 A cm⁻² | `make_tables.py` → `T-05_protocols_d9.tex` | §4.7 | main |
| T-05c | D2 cell-to-cell spread: protocol 1a per cell vs the authors' fits; SD, RMS standard error and Cochran's Q | `make_tables.py` → `T-05_protocols_d2.tex` | §4.7 | main |
| T-06 | Loss ledger at 0.5/1/2 A cm⁻², 60 °C: mV ± U, kWh/kg, efficiency points, W/cm², ₹/kg at ₹2.48 and ₹7.69 per kWh | `make_tables.py` → `T-06_loss_ledger.tex` | §4.8 | main |
| T-07 | Identifiability of each contribution from polarization curves alone, the minimal additional measurement and the uncertainty it reaches (ID-5) | `make_tables.py` → `T-07_minimal_measurements.tex` | §5.1 | main |
| T-08 | DOE stack targets as equivalent cell voltages and the voltage budget of D1 at 60 °C | `make_tables.py` → `T-08_benchmarks.tex` | §4.9 | main |
| B-1 | Shomate coefficients | `make_tables.py` → `B-shomate_coefficients.tex` | App. B | appendix |
| D-WE05 | Butler–Volmer vs Tafel, asinh and linear forms at 0.1/1/2 A cm⁻² (D9 parameters, 80 °C) | `make_tables.py` → `D-WE05_kinetic_approximations.tex` | App. D | appendix |
| D-WE06a | Tafel fits of the D1 HFR-free overpotential for three fitted ranges | `make_tables.py` → `D-WE06_d1_tafel.tex` | App. D | appendix |
| D-WE06b | D9 half-cell kinetics reanalysed vs published; full-cell fit | `make_tables.py` → `D-WE06_d9_kinetics.tex` | App. D | appendix |
| D-WE08 | Membrane ASR and ohmic loss of NR212, N115, N117 (λ = 22, 60/80 °C, 2 A cm⁻²) | `make_tables.py` → `D-WE08_membranes.tex` | App. D | appendix |
| D-WE11a | Shape classes fitted to the D1 remainder: parameters, RMS, AICc and BIC with weights | `make_tables.py` → `D-WE11_d1_forms.tex` | App. D | appendix |
| D-WE11b | D1 remainder at 0.5/1/2 A cm⁻² with prediction intervals; sensitivity to the Tafel range and the HFR treatment | `make_tables.py` → `D-WE11_d1_values.tex` | App. D | appendix |
| D-WE11c | D9 cell remainder, anode remainder and cathode side; HER bound at 4 A cm⁻² | `make_tables.py` → `D-WE11_d9.tex` | App. D | appendix |
| D-WE12 | Change of the cell voltage with the cathode pressure and its parts (D7, 60 °C) | `make_tables.py` → `D-WE12_pressure.tex` | App. D | appendix |
| D-WE14a | D1 decomposition at 0.5/1/2 A cm⁻² and 40/50/60 °C with 95 % intervals and loss shares | `make_tables.py` → `D-WE14_d1.tex` | App. D | appendix |
| D-WE14b | D9 decomposition measured with the half-cells at 0.5/1/2/4 A cm⁻², 30–80 °C | `make_tables.py` → `D-WE14_d9.tex` | App. D | appendix |
| D-WE15 | Change of each contribution with temperature (D1, D9) with 95 % intervals | `make_tables.py` → `D-WE15.tex` | App. D | appendix |
| D-WE17a | Energy, efficiency and heat of D1 at 0.5/1/2 A cm⁻² and 40/50/60 °C: V, η_F range, SEC, η_HHV, η_LHV, η_ex, q, q_sat with 95 % intervals | `make_tables.py` → `D-WE17_performance.tex` | App. D | appendix |
| D-WE17b | Thermoneutral current density, dry and saturated gases: interpolated and from the model forms with the budget components | `run_energy.py` → `make_tables.py` → `D-WE17_thermoneutral.tex` | App. D | appendix |
| D-WE17c | A 1 MW stack at the D1 operating points of 60 °C (1 and 2 A cm⁻²): area, hydrogen, water, heat, coolant | `make_tables.py` → `D-WE17_scale.tex` | App. D | appendix |
| D-WE18 | Loss ledger at 40 and 50 °C (as T-06) | `make_tables.py` → `D-WE18_loss_ledger.tex` | App. D | appendix |
| D-WE24a | Every D1 impedance point against the slope of the polarization curve, the Tafel line and the forms 2a–2c | `make_tables.py` → `D-WE24a_dcac.tex` | App. D | appendix |
| D-WE25 | Nernst shift against isothermal and staged isentropic compression work (1→5 and 1→30 bar) | `make_tables.py` → `D-WE25_compression.tex` | App. D | appendix |
| E-ID4a | Uncertainty budget at 60 °C by source | `make_tables.py` → `E-ID4_budget.tex` | App. E | appendix |
| E-ID4b | Covariance, bootstrap and profile intervals of the contributions at 2 A cm⁻² | `make_tables.py` → `E-ID4_methods.tex` | App. E | appendix |
| E-ID2a | Calibration of the covariance intervals: coverage per protocol and parameter with correctly specified models (ID-2, part A) | `make_tables.py` → `E-ID2_calibration.tex` | App. E | appendix |
| E-ID2b | Bias, RMSE, mean half-width and coverage per protocol at the reference design (ID-2, part B) | `make_tables.py` → `E-ID2_reference.tex` | App. E | appendix |
