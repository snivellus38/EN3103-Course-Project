# Project Plan: "Where Do the Volts Go?"
### Reversible and thermoneutral voltage, plus the activation, ohmic and mass-transport overpotentials of water electrolyzers, with worked calculations on real data

> **Status:** Approved v0.5 (2026-10-12), amended 2026-10-18: the four-eyes review rule is replaced by a review that the author records, and costs are stated in rupees only (`docs/decisions.md`).
> **Completed 2026-10-20 (release v1.0):** M4 core gate passed (2026-10-19); M5 closed with WE-24a, WE-12, WE-25, WE-20 and WE-26 done and the explorer, WE-09, WE-16, WE-21 and WE-22 dropped; M6 no-go for all deferred items; M7: the final report `report/EN3103_HarshMishra_240151008_report.pdf`. The slides, formula sheet and problem set of §9 were not produced. Reasons and details in `docs/decisions.md`.
> **Where this lives:** `plan.md` at the repository root. Changes to scope or decisions are recorded in `docs/decisions.md`.
> **How to use this plan:** it is the reference for scope, priorities and milestones. Propose changes through a pull request.

**Decisions so far**
| Topic | Decision |
|---|---|
| Context | UG project at IIT Guwahati. Extensive, step-by-step derivations are expected |
| Team | 5+ members: four technical workstreams plus a report and integration lead (§11) |
| Technology scope | PEM-led, with alkaline as the comparison case. SOEC appears only for the thermoneutral discussion; the fuel-cell mirror is deferred |
| Primary contributions | **P1** identifiability and uncertainty of the individual loss contributions · **P2** the thermoneutral voltage as a design tool · **P3** translating each loss into specific electricity consumption, efficiency and heat (plus energy cost) |
| Scope rule | First complete and validate all three overpotentials on real data (**Core**). Then **Secondary**. **Deferred** items start only after the core is complete and data feasibility is confirmed. Nothing is deleted, only sequenced |
| Time | No fixed deadline. The schedule is gated by milestones and exit criteria, not dates (§13); ~12 weeks at a steady pace |
| Report length | No page limit. The main text stays focused on the research narrative; completeness comes from the appendices |
| Deliverables | LaTeX research-paper report · notebooks + Python package · interactive explorer · slides + formula sheet + problem set |
| Data | Open data and digitized literature only (no lab data). The FEMTO-ST stack data is openly available under CC BY 4.0 (§7) |
| Tools | Python. One private GitHub repository with the LaTeX report inside it, built locally with MiKTeX |
| Citations | Numeric biblatex (`numeric-comp`, order of first citation), with DOIs |
| Roles | The team assigns members to workstreams itself |

---

## 0. Context

- **Topic (as given):** "Reversible and thermoneutral voltage; activation, ohmic and mass-transport overpotentials; worked calculations on real data." The project is open-ended.
- **Interpretation:** the topic is the voltage anatomy of a water electrolyzer. The cell voltage is the reversible voltage plus three overpotentials, and the thermoneutral voltage decides whether the cell absorbs or rejects heat.
- **Setting:** an undergraduate team project (5+ members) at IIT Guwahati. The written output must read as a coherent, formal research study, not as a set of disconnected calculations.
- **Starting point:** the project folder is empty. Installed: Python 3.12 (numpy, scipy, pandas, matplotlib, openpyxl, JupyterLab), git, Node and MiKTeX (pdflatex).
- **Intended outcome:** a validated breakdown of the voltage of real PEM electrolyzers into thermodynamic and loss contributions, with quantified uncertainty, a thermal-regime analysis and an engineering translation. It is documented as a LaTeX research paper and backed by reproducible code.

---

## 1. Research framing

### 1.1 Working abstract (draft; revised as results arrive)
The cell voltage of a water electrolyzer is commonly expressed as the reversible voltage plus activation, ohmic and mass-transport overpotentials, while the thermoneutral voltage determines whether the cell absorbs or rejects heat. Although this decomposition is routinely applied to polarization curves, the uniqueness and uncertainty of the resulting loss contributions are seldom quantified. This study derives the governing relations from first principles and evaluates the reversible and thermoneutral voltages from thermochemical data. It then decomposes the measured polarization behaviour of a 10-cell proton-exchange-membrane water electrolysis stack at 40–60 °C, supported by reference-electrode and alkaline datasets. Structural and practical identifiability analyses establish which contributions can be inferred from polarization curves alone and which require high-frequency resistance or half-cell measurements. Each contribution is then expressed as specific electricity consumption, efficiency loss and heat generation, and the thermoneutral voltage is used to delineate endothermic and exothermic operating regimes.

### 1.2 The voltage model in one picture
```
V_cell(i, T, p) = E_rev(T, p) + η_act,an(i) + η_act,cat(i) + i·R_Ω + η_mt(i)

  V_cell ─┬─ η_mt        mass transport   bubbles, two-phase flow; grows at high i
          ├─ i·R_Ω       ohmic            membrane/electrolyte + contacts; linear in i
          ├─ η_act,cat   HER kinetics     small in PEM, significant in alkaline
          ├─ η_act,an    OER kinetics     logarithmic in i; dominant at low i
          └─ E_rev       ΔG/2F            1.229 V @ 25 °C → ≈1.18 V @ 80 °C (the floor)

  E_tn = ΔH/2F ≈ 1.48 V (liquid water). Heat flux q = (V − E_tn)·i = Σ η_k·i − (TΔS/2F)·i
  → the cell is thermoneutral when the total overpotential equals TΔS/2F ≈ 0.25–0.29 V (25–80 °C, dry-gas basis)
```

### 1.3 Research questions
| RQ | Question | Priority |
|---|---|---|
| RQ1 | Which loss contributions (anode and cathode activation, ohmic, mass transport) can be uniquely inferred from polarization curves alone? What does adding HFR, multi-temperature or half-cell data buy, and with what uncertainty? | P1 |
| RQ2 | How do E_rev and E_tn depend on temperature, pressure and water phase? Where are the endothermic/exothermic boundaries for real cells, and how is the generated heat split among the loss mechanisms? | P2 |
| RQ3 | What does each contribution cost in specific electricity consumption, efficiency and heat (and energy cost), with propagated uncertainty? | P3 |
| RQ4 | How do the contributions change between 40 and 60 °C (stack data) and between 30 and 80 °C (reference-electrode data)? | Core |
| RQ5 | Secondary: pressure effects, PEM vs alkaline, lab-to-stack scaling, benchmarks, sensitivity | Secondary |

### 1.4 How each primary contribution is delivered
| Priority | Delivered by | Key outputs |
|---|---|---|
| **P1** Identifiability and uncertainty | §4 (ID-1…ID-5), Module E; WE-06, 10, 11, 14, 15 | Table of identifiable parameter combinations; synthetic-recovery maps; polarization-only vs HFR-constrained vs global fits on D1; inferred anode/cathode split tested against reference-electrode data (D9); loss shares with 95 % intervals; a minimal-measurement recommendation |
| **P2** Thermoneutral voltage as a design tool | Module A, Module F; WE-01…04, WE-17 | E_rev and E_tn as functions of (T, p), fully derived; operating-regime maps with measured curves overlaid; thermoneutral current density of the real stack; heat split by loss mechanism; scaling of the heat duty |
| **P3** Engineering translation | Module F; WE-17, WE-18 | A "loss ledger": each contribution in mV, kWh/kg, efficiency points, W/cm² and ₹/kg, with uncertainty propagated from P1 |

**Secondary extensions (where suitable data exist):** electrochemical vs mechanical compression (WE-25); lab-to-stack comparison (WE-16); basic DC–AC/EIS consistency (WE-24a).

### 1.5 Scope tiers and gates
- **Core:** must meet the Definition of Done (§14.1) for all 13 core items at the **Core gate (milestone M4)**. Secondary work may be *prepared* earlier (data download, reading) but must not take effort away from the core.
- **Secondary:** starts after the Core gate (M5).
- **Deferred:** a go/no-go decision per item at M6, based on core completeness and data feasibility. With no fixed deadline, a "go" item can be done in full. A "no-go" item stays documented as an optional extension with the reason recorded.

---

## 2. Derivation programme

Every derivation follows the same six steps:
1. State the starting principles.
2. Show every algebraic step.
3. List the assumptions and the range where they hold.
4. Give the final result with an equation number.
5. Do a numerical sanity check.
6. Verify the algebra with SymPy where algebra is involved.

The report's main text carries the essential steps; **Appendix A carries the complete derivations.**

| # | Result | Starting point | Key assumptions | Used in |
|---|---|---|---|---|
| DR-01 | E_rev = ΔG/(nF); minimum electrical work = ΔG | First and second law for a steady-flow, isothermal, isobaric cell | Reversible operation | A, all |
| DR-02 | E_tn = ΔH/(nF); Q̇ = I·(E_tn − V) | Steady-flow energy balance on a defined control volume | Kinetic and potential energy neglected | A, F |
| DR-03 | ΔH(T), ΔS(T), ΔG(T) in closed Shomate form; dE_rev/dT | Kirchhoff's law and the entropy relation with Cp(T); Gibbs–Helmholtz | Ideal gases; no phase change within the range | A |
| DR-04 | Nernst equation with water activity and wet-gas partial pressures | Chemical potentials μ_i = μ°_i + RT ln a_i; Dalton's law | Ideal gases; saturated product gases, p_i = p − p_sat(T) | A |
| DR-05 | Liquid vs steam basis; HHV and LHV voltages (1.481 V and 1.253 V) | Hess's law with ΔH_vap | — | A, F |
| DR-06 | E_tn depends on the control volume (dry vs saturated product gases) | Energy balance including evaporation into the product gases | Saturation at the outlet temperature | A |
| DR-07 | Operating regimes; thermoneutral current density; heat partition q = Σ η_k·i − (TΔS/nF)·i | DR-02 combined with the voltage model | Steady state | A, F |
| DR-08 | Butler–Volmer equation; exchange current density | Transition-state theory: potential-dependent activation free energies, symmetry factor | Single-step, first-order kinetics; no transport limitation | B |
| DR-09 | Tafel (high η) and linear (low η, R_ct = RT/(nF·i₀)) limits; asinh form | DR-08 | asinh form exact when α_a = α_c | B, E |
| DR-10 | Tafel slopes from multi-step mechanisms (Volmer–Heyrovsky–Tafel; an OER scheme): 120/40/30 mV/dec; apparent α | Steady-state microkinetics with a rate-determining step | Quasi-equilibrium of the preceding steps; Langmuir coverage limits | B |
| DR-11 | Arrhenius i₀(T); b(T) = 2.303RT/(αF) | DR-08 with temperature-dependent rate constants | α independent of T | B, E |
| DR-12 | Ohmic ASR = Σ L_k/σ_k; HFR as the ω → ∞ limit of a Randles-type impedance | Ohm's law in a 1-D slab; impedance of R_Ω + (R_ct ∥ C_dl) | Uniform current; linear response | C, E |
| DR-13 | Effective conductivity of porous and bubbly media (Bruggeman, MacMullin); origin and limits of the Springer σ(λ, T) correlation | Effective-medium theory; empirical correlation | Random dispersion of inclusions | C |
| DR-14 | Concentration overpotential in three forms: reactant depletion, η = (RT/nF)·ln[i_L/(i_L − i)], with the kinetic (1 + 1/α) factor; product-gas supersaturation, η = (RT/nF)·ln(1 + i/i*); bubble coverage, i_eff = i/(1 − θ) | Fick's first law across a Nernst diffusion layer, with Nernst/Butler–Volmer at surface concentrations | Steady 1-D diffusion; linear concentration profile | D |
| DR-15 | Faraday's law; SEC = nFV/(M_H₂·η_F) = 26.59·V/η_F kWh/kg; Nm³ conversion | Charge balance | Ideal gas for Nm³ | F |
| DR-16 | Efficiency definitions (energy on HHV/LHV basis, voltage, Faradaic, exergy) and how they relate | First and second law | — | F |
| DR-17 | Structural identifiability: which parameter combinations V(i) can determine (for example, two Tafel terms collapse into one slope and one intercept) | Algebraic analysis of the voltage model | Noise-free data over a finite current range | E, §4 |
| DR-18 | Nonlinear least squares, Jacobian covariance, correlation matrix, profile likelihood, bootstrap; delta-method propagation to loss contributions, SEC and heat | Gauss–Newton linearisation; Fisher information | Locally linear model; independent Gaussian errors | E, §4, F |
| DR-19 *(secondary)* | Nernst pressure term = ideal isothermal compression work; comparison with adiabatic multistage compression | Ideal-gas work integrals | Ideal gas; isentropic stages | WE-25 |

---

## 3. Scientific modules

Each module follows the same path: theory → calculator (code) → worked examples (§5) → real-data application → figures.

### Module A: Reversible and thermoneutral voltage, heat balance and operating regimes (Core; serves P2)
- **Theory:** DR-01…07.
  - E_rev and E_tn as functions of T, p and water phase; HHV vs LHV basis.
  - Wet-gas correction: at 80 °C and 1 bar, E_rev falls by ≈15 mV.
  - E_tn depends on the control volume; KOH lowers water activity.
- **Calculator:** our own NIST Shomate implementation for H₂, O₂, H₂O(l) and H₂O(g), cross-checked against NIST-JANAF.
- **Design-tool analysis:**
  - The heat partition q = Σ η_k·i − (TΔS/nF)·i.
  - The thermoneutral current density i_tn(T) of the real stack, taken from the fitted D1 model. In D1, the cell voltage is already ≈1.44–1.48 V at 0.026 A/cm², so the stack is exothermic over almost its whole operating range.
  - A comparison with SOEC, where E_tn ≈ 1.29 V is reached at practical current densities.
- **Figures:**
  - E_rev(T) and E_tn(T) from 0 to 1000 °C, showing the phase step.
  - An (i, V) operating-regime map with the measured D1 curves and the E_rev and E_tn lines.
  - A (T, V) regime map.
  - Heat split by mechanism vs current density.
- **Secondary:** pressure (WE-12), compression (WE-25), a measured stack heat balance (WE-26).

### Module B: Activation overpotential (Core)
- **Theory:** DR-08…11. Exchange current density and its normalisation basis (geometric vs ECSA vs mass); what Tafel slopes say about mechanisms; why the OER dominates in PEM.
- **Real data:**
  - Tafel analysis on HFR-free low-current D1 data.
  - Electrode-resolved kinetics from the D9 half-cell (reference-electrode) curves at 30–80 °C.
  - Alkaline HER and OER from the D3 3-electrode data (secondary).
- **Figures:** Tafel plots with confidence bands; an error map of Butler–Volmer vs Tafel vs asinh; a catalyst comparison against literature.

### Module C: Ohmic overpotential (Core)
- **Theory:** DR-12…13.
  - PEM: Springer σ(λ, T) and membrane thickness; catalyst-layer proton resistance.
  - Alkaline (secondary): KOH conductivity (Gilliam), gap, diaphragm, bubble void fraction.
  - Measurement: HFR, and why the slope of a polarization curve is not R_Ω.
- **Real data:**
  - Measured D1 HFR per cell: 0.216, 0.196 and 0.180 Ω·cm² at 40, 50 and 60 °C, nearly independent of current.
  - D9 full-cell and half-cell HFR.
  - Inverse use of Springer gives an equivalent membrane thickness and a contact/electronic remainder, with stated caveats.
- **Figures:** HFR(T) model vs measured; ASR budget bars.

### Module D: Mass-transport overpotential (Core; bubbles deferred)
- **Theory:** DR-14. In liquid-fed electrolysis the dominant effects are on the gas side: supersaturation, bubble coverage, and two-phase flow in the porous transport layer.
- **Extraction method:**
  - Residual = V − E_rev − i·HFR − kinetic extrapolation.
  - Compare 2–3 functional forms by AIC/BIC.
  - Report the result as "mass transport + unassigned", with its uncertainty from §4.
- **Real data:** the high-current region of D1 (to 2 A/cm²) and D9 (to 4 A/cm²).
- **Secondary:** pressure trade-off (WE-12). **Deferred:** bubble modelling (WE-13).

### Module E: Integrated model and voltage-loss decomposition (Core; centerpiece; serves P1)
- **Model (per cell):** V = E_rev(T, p) + η_an(i) + η_cat(i) + i·R_Ω + η_mt(i).
  - Kinetic terms use Tafel, or Butler–Volmer/asinh where Tafel is not valid.
  - Crossover enters through Faradaic efficiency, η_F = 1 − i_x/i.
  - Stack voltage = N × cell voltage.
- **Decomposition protocol:**
  1. Polarization-curve-only fit.
  2. HFR-constrained fit.
  3. Global fit across 40–60 °C (D1) and 30–80 °C (D9), with Arrhenius i₀, a shared transfer coefficient and R_Ω(T).
- **Identifiability and uncertainty:** see §4.
- **Figures:** stacked loss plots with uncertainty bands, loss-share tables at 0.5, 1 and 2 A/cm², and a parameter table compared with literature.
- **Secondary:** lab-to-stack comparison with D3 (WE-16).

### Module F: Efficiency, energy, heat and cost (Core; serves P2 and P3)
- **Theory:** DR-15…16. Efficiency definitions side by side (HHV/LHV energy, voltage, Faradaic, exergy); SEC = 26.59·V/η_F kWh/kg.
- **Loss ledger:** each contribution in mV, kWh/kg, efficiency points, W/cm² of heat and ₹/kg at stated electricity prices, with the uncertainty from §4 propagated through.
- **Heat:** stack heat duty, coolant flow, thermoneutral current density, and scaling to 1 MW.
- **Secondary:** benchmarks (DOE targets, datasheets; WE-20). **Deferred:** partial-load crossover (WE-19).

### Module G: Sensitivity and technology comparison (Secondary)
- Local tornado and global Sobol sensitivity of V at 2 A/cm².
- PEM vs alkaline from real data (D3); AEM and SOEC from literature parameters.
- Inverse design: the voltage budget for 1.8 V @ 3 A/cm².

### Module H: Degradation and impedance (basic DC–AC check Secondary; the rest Deferred)
- **Secondary, WE-24a:** D1 HFR and polarization resistance (`Rbf`) compared with the local slope of the polarization curve.
- **Deferred, WE-24b:** equivalent-circuit and DRT fits; R_ct vs Tafel.
- **Deferred, WE-23:** degradation attribution over 1000 h with D2.

---

## 4. Identifiability and uncertainty study (P1, the methodological core)

| Step | What it does | Data | Output |
|---|---|---|---|
| **ID-1 Structural** (DR-17) | Analytic results. (a) Anode and cathode Tafel terms collapse to b_an·log i + b_cat·log i − const, so a full-cell curve only identifies the slope sum and one combined intercept; the split needs half-cell data. (b) In the Tafel regime only b and the intercept are identifiable, and the uncertainty of i₀ grows with the number of decades extrapolated. (c) Over a limited high-current range, a near-linear η_mt is confounded with R_Ω, and a measured HFR breaks this. (d) When i₀ ≫ i, kinetics reduce to i·R_ct, which is confounded with R_Ω | Model only | Table of identifiable combinations |
| **ID-2 In-silico** | Synthetic curves from known parameters with realistic noise (±1–2 mV, ±0.5 % current, ±0.5 K) and D1-like sampling. Vary current range (1, 2, 4 A/cm²), point density, and whether HFR, multi-temperature or half-cell data are included | Synthetic | Recovery-error and interval-coverage maps: "what each measurement buys" |
| **ID-3 Real-data tests with ground truth** | D1: R_Ω inferred from a polarization-only fit vs measured HFR, then HFR-constrained and global 40–60 °C fits. D9: anode/cathode split inferred from the full cell vs the reference-electrode half-cells. D2: spread across four nominally identical cells vs the fit uncertainty, and the authors' fitted parameters | D1, D9, D2 | Direct evidence of what polarization curves can and cannot reveal |
| **ID-4 Uncertainty budget** | Each contribution at 0.5, 1 and 2 A/cm² gets an uncertainty from three sources. Parameter: covariance, bootstrap, profile likelihood. Model form: alternative kinetic and mass-transport forms. Data: noise, cell-temperature definition (inlet vs outlet vs mean), digitization | All core data | Value ± 95 % interval per contribution, propagated to SEC and heat (P3) |
| **ID-5 Synthesis** | Classify each contribution as identifiable / conditionally identifiable / not identifiable from polarization curves alone, and state the minimal measurement set needed for a target accuracy | — | Recommendations; a key part of the Discussion |

---

## 5. Worked-calculation casebook

**Format:** in notebooks, Given → Find → Solution → Check → Insight. In the report (Appendix D), the formal form: Given → Method → Calculation → Result → Check.
**Numbering is unchanged from v0.2.** WE-24 is split into 24a/24b; WE-25 and WE-26 are new secondary items.

| # | Question | Data | Tier | Serves |
|---|---|---|---|---|
| WE-01 | Standard E_rev and E_tn (liquid and steam) from formation data | NIST | **Core** | P2 |
| WE-02 | E_rev(T) and E_tn(T) via Shomate integration; error of common linear shortcuts; wet-gas correction | NIST | **Core** | P2 |
| WE-03 | Pressure dependence of E_rev (Nernst) at 3, 5 and 30 bar, balanced vs differential | NIST | **Core** | P2 |
| WE-04 | SOEC at 800 °C: E_rev, E_tn, and heat demand at 1.1 V vs thermoneutral operation | NIST | **Core** | P2 |
| WE-05 | η_act at 0.1, 1 and 2 A/cm² from literature i₀ and b; Butler–Volmer vs Tafel vs asinh | literature | **Core** | — |
| WE-06 | Tafel slope and i₀ from HFR-free real data; anode vs cathode split | D1, D9 (D3 secondary) | **Core** | P1 |
| WE-07 | Kinetic penalty of 10× lower iridium loading | literature | Optional | — |
| WE-08 | Membrane ohmic loss, N117 vs N212, at 2 A/cm², 60 and 80 °C; crossover trade-off | Springer | **Core** | P3 |
| WE-09 | Alkaline ohmic budget: KOH, gap vs zero-gap, diaphragm, bubbles | Gilliam | Secondary | — |
| WE-10 | Predicted membrane ASR vs measured HFR, giving contact/electronic resistance and equivalent thickness | D1, D9 | **Core** | P1 |
| WE-11 | Mass-transport residual extraction and comparison of functional forms | D1, D9 | **Core** | P1 |
| WE-12 | Pressure trade-off at 1/3/5 bar: Nernst penalty vs mass-transport gain; reported onset voltages | D7 (Zuo et al. figures) | Secondary | — |
| WE-13 | Bubble-induced potential penalty vs pressure | D5 | Deferred | — |
| WE-14 | **Full voltage-loss breakdown with uncertainty at 0.5, 1 and 2 A/cm²** | D1 (+ D9, D2) | **Core** | P1 |
| WE-15 | Temperature effect (40–60 °C; 30–80 °C): which contribution changes most? | D1, D9 | **Core** | P1 |
| WE-16 | Lab to stack: 3-electrode → cell → 17-cell stack | D3 | Secondary | — |
| WE-17 | H₂ production, heat, efficiencies and thermoneutral current density of the real stack; scaled 1 MW stack | D1 + model | **Core** | P2, P3 |
| WE-18 | Loss ledger: each contribution in mV, kWh/kg, efficiency points, W/cm² and ₹/kg, with uncertainty | WE-14 | **Core** | P3 |
| WE-19 | Partial-load Faradaic efficiency from crossover; minimum safe load | literature | Deferred | — |
| WE-20 | Datasheets and DOE targets as equivalent cell voltages; the voltage budget for 1.8 V @ 3 A/cm² | DOE, datasheets | Secondary | P3 |
| WE-21 | Sensitivity of V at 2 A/cm² to the model parameters | model | Secondary | — |
| WE-22 | Technology comparison: PEM and alkaline from data, AEM and SOEC from literature | D3, literature | Secondary | — |
| WE-23 | Degradation attribution over 1000 h; effect of ripple frequency | D2 | Deferred | — |
| WE-24a | Basic DC–AC consistency: HFR and `Rbf` vs the local polarization-curve slope | D1 | Secondary | P1 |
| WE-24b | Advanced EIS: equivalent circuits and DRT; R_ct vs Tafel | D1, D4 | Deferred | — |
| WE-25 | Electrochemical vs mechanical compression (from WE-03) | NIST + compressor model | Secondary | — |
| WE-26 | Measured stack heat balance (D1 water temperatures) vs the thermoneutral prediction; exploratory | D1 | Secondary | P2 |

The 13 core items are exactly your priority list: WE-01…06, 08, 10, 11, 14, 15, 17, 18.

---

## 6. Modelling decisions
| Decision | Recommendation | Reason |
|---|---|---|
| Thermo properties | Our own Shomate implementation, checked against JANAF | Transparent, testable, and derivable in Appendix A |
| E_tn basis | HHV (liquid, 1.481 V) at low temperature; steam basis for SOEC; wet-gas and control-volume nuances shown separately | Avoids the most common confusion |
| Cell temperature | Mean of anode inlet and outlet; inlet-only and outlet-only treated as an uncertainty source | D1 outlet is 1–2 K below inlet (heat loss); D9's authors flag inlet-temperature bias |
| Kinetics | Tafel per electrode; Butler–Volmer/asinh where Tafel fails | That is what the data can support |
| Mass transport | Residual method + 2–3 candidate forms with model selection | Honest about what can be identified |
| Crossover | Through Faradaic efficiency | Affects output and efficiency, not voltage |
| Fitting | scipy.optimize.least_squares (bounds, robust loss) | Already installed |
| Uncertainty | Covariance + bootstrap + profile likelihood; model-form spread; 95 % intervals in GUM style | Error bars on every contribution |
| Tools | Python 3.12, numpy/scipy/pandas/matplotlib/openpyxl; add pytest, sympy, plotly (secondary: SALib, impedance.py) | Matches the installed environment |

---

## 7. Data plan

### 7.1 Experimental datasets
| ID | Dataset | Contents | License / access | Tier |
|---|---|---|---|---|
| **D1** | FEMTO-ST measurements on a 10-cell, 25 cm² PEM stack. Released in Z. Chen, *PEMWE-Temperature-Dependent-Hydration* v1.0.0, Zenodo doi:10.5281/zenodo.23079142 (GitHub folder `experiment_data/FEMTO_ST`). Same stack type as Zuo et al. (FEMTO-ST preprint, 2025); whether it is the same test campaign is to be confirmed | Step-averaged polarization curves, 19 points from 0.026 to 2.0 A/cm², at 40/50/60 °C, 1 bara, 1 L/min (cell voltage at 2 A/cm²: 2.047 / 1.997 / 1.946 V). HFR and polarization resistance (`Rbf`) per cell at 5–6 currents per temperature. Raw 10 Hz time series. Anode inlet/outlet and cathode outlet temperatures, flow, pressures, water conductivity. Membrane and catalyst loadings not stated | **CC BY 4.0, open.** Files inspected directly on 2026-10-12 | **Core, centerpiece** |
| **D9** | Bühre et al. 2024, *J. Electrochem. Soc.* 171, 054518: reference-electrode PEM cell, 4 cm², Nafion N115, 2 mg/cm² Ir anode, 1 mg/cm² Pt cathode | Full-cell and half-cell (anode and cathode vs reference) polarization curves to 4 A/cm² at 30–80 °C; full-cell and half-cell HFR; reported E_A (OER 29.5 ± 7.8, HER 9.9 ± 1.2 kJ/mol), electronic resistances and membrane parameter | Article is CC BY 4.0. No data deposit found, so the figures are digitized | **Core** (ground truth for P1) |
| D2 | Nguyen et al. 2026, Mendeley Data doi:10.17632/93jz2rgy4d.1 | 4 PEM cells, 9 IV curves each over 1000 h (DC vs ripple), plus the authors' fitted R_mem, α, i₀ and I_lim | CC BY 4.0, open | Core (cell-to-cell spread, fit benchmark); Deferred (degradation) |
| D3 | Prits et al. 2025, Mendeley Data doi:10.17632/tthzg5wf2f.1 (Raney-Ni, alkaline) | 3-electrode HER/OER curves + EIS; flow cells; 17-cell stack | CC BY-SA 4.0, open | Secondary |
| D4 | Brinker et al. 2024, KIT RADAR doi:10.35097/KUsZkubcrDwyvyjm | PEM impedance spectra (~490 MB) | CC BY-SA 4.0, open | Deferred |
| D4b | Brinker et al. 2026, KIT RADAR doi:10.35097/40ftt1bc5gdg2cz6 | PEM EIS/DRT under two-phase-flow conditions; txt per figure (~1.2 MB); contents to verify | CC BY-SA 4.0, open | Secondary/Deferred |
| D5 | Rox et al. 2026, HZDR RODARE doi:10.14278/rodare.4547 | Alkaline electrode potential vs pressure with bubble statistics (8.6 GB) | CC BY 4.0, open | Deferred |
| D6 | IEEE PHM 2014 Data Challenge (FCLAB), 1 kW PEM fuel-cell stacks | Polarization curves + EIS over 1000 h of ageing | Open mirror (Loughborough); license to check | Deferred |
| D7 | Digitized literature: Zuo et al. preprint (pressure series at 1/3/5 bar; reported onset voltages); Bernt & Gasteiger 2016 / Bernt et al. 2018 (PEM with HFR); NREL report 85254 (HFR-free curves); Ulleberg 2003 (alkaline, several temperatures) | IV curves (+ HFR) | Cite each source; log the digitization uncertainty | Secondary, validation |

### 7.2 Reference data and correlations
- **Thermochemistry:** NIST WebBook Shomate coefficients (H₂, O₂, H₂O liquid and gas); NIST-JANAF for cross-checks; water vapour pressure (Antoine/IAPWS).
- **Conductivity:** Springer et al. 1991 (Nafion), Gilliam et al. 2007 (KOH), Bruggeman relation.
- **Alkaline empirical model (Ulleberg form)** with two parameter sets: Ulleberg's PHOEBUS set (to verify against the original table), and Rizwan et al. 2021 as quoted in Cantisani et al. (arXiv:2311.09882).
- **Kinetics:** a literature table of i₀, b and E_A, with the normalisation basis stated for each entry.

### 7.3 Benchmarks
- **DOE PEM electrolysis targets:**
  - 2022 status: 2.0 A/cm² @ 1.9 V.
  - 2026 target: 3.0 A/cm² @ 1.8 V, 48 kWh/kg (69 % LHV), ≈2.3 mV/kh degradation.
  - Ultimate: 3.0 A/cm² @ 1.6 V.
- **Other sources:** IRENA 2020 KPIs, Buttler & Spliethoff 2018, and manufacturer datasheets, collected into `benchmarks.csv` with access dates.

### 7.4 Conventions and feasibility checks
- **Per-cell normalisation:** V_cell = V_stack/N, i in A/cm², resistances in Ω·cm². One processed schema: `i_A_cm2, V_cell_V, T_C, p_cat_bar, p_an_bar, HFR_ohm_cm2, source_id`.
- **Raw data handling:** raw downloads stay immutable in `data/raw/<ID>/`, with checksum, license and citation recorded in `data/SOURCES.md`. They are parsed as data only. Large datasets (D4, D5) are not committed; download scripts and checksums are committed instead.
- **Digitization protocol:** two members digitize each figure independently. The difference sets the digitization uncertainty, recorded in a log.
- **Licensing and attribution:**
  - CC BY sources need attribution.
  - CC BY-SA sources (D3, D4, D4b) require any *redistributed* derived data to carry the same license. This matters if the repository is ever made public.
  - Values digitized from published figures are used for analysis, with citation. Published figures themselves are never reproduced; every plot is regenerated from data.
- **M0 feasibility checks:**
  - D1: units, the meaning of `Rbf`, and the relation to Zuo et al.
  - D9: digitization quality of the half-cell figures.
  - D2: README.
  - D3 and D4b: file structure and conditions.

---

## 8. The report: a LaTeX research paper

### 8.1 Document architecture
The Results follow the order in which the decomposition is actually performed (thermodynamics → ohmic → kinetics on HFR-free voltage → mass transport as residual → integration). That way each result builds on the previous one, and the paper reads as one study.

| Part | Content |
|---|---|
| Front matter | Title; authors and affiliation (Department, IIT Guwahati); abstract (~250 words); keywords; optional highlights |
| Nomenclature | Symbols, Greek letters, subscripts, abbreviations. Single source: `notation.tex`, consistent with the code's variable names |
| 1 Introduction | Context; state of the art in voltage-loss analysis (HFR correction + Tafel + residual; EIS/DRT; reference electrodes); the gap (uniqueness and uncertainty seldom quantified; thermal regimes; engineering translation); objectives and contributions P1–P3; outline |
| 2 Theoretical framework | 2.1 Thermodynamics (E_rev, E_tn; T, p, phase) · 2.2 Energy balance and operating regimes · 2.3 Electrode kinetics · 2.4 Ohmic losses · 2.5 Mass transport · 2.6 Cell-voltage model · 2.7 Performance metrics. The main text carries the essential derivation steps; Appendix A has the complete ones |
| 3 Materials and methods | 3.1 Datasets: provenance, conditions, preprocessing, normalisation, temperature definition · 3.2 Thermochemical evaluation · 3.3 Parameter estimation · 3.4 Identifiability and uncertainty methodology · 3.5 Decomposition protocol · 3.6 Energy, efficiency and heat calculations · 3.7 Software, reproducibility, data availability |
| 4 Results | 4.1 Reversible and thermoneutral voltages and operating regimes · 4.2 Ohmic resistance · 4.3 Activation kinetics · 4.4 Mass transport · 4.5 Voltage-loss decomposition of the PEM stack · 4.6 Temperature dependence · 4.7 Identifiability and uncertainty of the contributions · 4.8 Energy consumption, efficiency and heat · 4.9 Secondary analyses, as they mature |
| 5 Discussion | What polarization curves can and cannot reveal (minimal-measurement recommendations); thermoneutral design implications; engineering implications; comparison with literature; limitations |
| 6 Conclusions | Findings against RQ1–RQ4; future work |
| Back matter | Author contributions (CRediT taxonomy); acknowledgements; data and code availability; references |
| Appendices | A Derivations (DR-01…19) · B Thermochemical data and correlations · C Dataset details, preprocessing and digitization · D Worked calculations · E Identifiability and UQ details · F Supplementary figures and tables |

### 8.2 Writing and presentation standards (team style guide, `report/STYLE.md`)
- **Tone:** formal, precise and objective. Use impersonal constructions ("This study…", "The results indicate…"). Use the past tense for methods and results, and the present tense for established knowledge and for what a figure shows.
- **Claims:** every non-trivial statement is backed by a citation, a derivation or a result. No conversational language, rhetorical questions or textbook-style digressions; background appears only where the study uses it.
- **Notation and units:**
  - One symbol per quantity throughout, defined in `notation.tex`.
  - SI units via `siunitx` (A cm⁻², Ω cm², mV).
  - Uncertainties written as value ± U (95 %) with consistent significant figures.
  - Abbreviations defined at first use (`acro`).
- **Equations, figures and tables:**
  - Equations are numbered by section and referenced with `\cref`.
  - Captions are self-contained: what is shown, the conditions and the data source.
  - Figures are vector PDF in one consistent style (fonts, single- and double-column sizes, colour-blind-safe palette), with units on every axis and uncertainty bands wherever uncertainty exists.
- **Citations:** numeric, in order of first citation, via biblatex/biber (`style=numeric-comp`, `sorting=none`), with DOIs. Stable keys (AuthorYearKeyword). Only peer-reviewed or authoritative sources (journals, NIST, JRC, DOE, IRENA); datasets are cited by DOI.

### 8.3 Source organisation (designed for easy revision)
```
report/
├── main.tex                 skeleton; \input's everything below
├── preamble.tex             amsmath, siunitx, booktabs, graphicx, subcaption, biblatex, cleveref, acro, hyperref
├── notation.tex             symbol macros (\Erev, \Etn, \etaact, …) used everywhere
├── sections/                01_introduction.tex … 06_conclusions.tex
├── appendices/              A_derivations.tex … F_supplementary.tex
├── figures/generated/       written only by scripts, never edited by hand
├── figures/diagrams/        schematics (TikZ or vector drawings)
├── tables/generated/        LaTeX tables written by scripts
├── results/results_macros.tex   auto-generated numbers, e.g. \newcommand{\HFRsixty}{0.180}, so the text never goes stale
├── bib/references.bib, bib/datasets.bib
├── figure_registry.md       every candidate figure/table: script, data, status = candidate / main / appendix / dropped
├── STYLE.md
└── build/                   output (git-ignored)
```
- **Build:** `latexmk -pdf`, or a fallback `scripts/build_report.py` that runs pdflatex → biber → pdflatex ×2. Checked at M0.
- **Regeneration:** `scripts/make_figures.py`, `make_tables.py` and `make_macros.py` rebuild every figure, table and number from the processed data, so the PDF updates whenever results change.

### 8.4 Living-document workflow
- **M0:** the full skeleton compiles, with every heading and appendix slot in place and `\todo{}` placeholders.
- **Progressive drafting:** Methods are drafted as each method is built, and Results are added as each result is validated. The Introduction and Discussion are finalised last.
- **Figure selection:** final selection follows the instructor's later guidance. Because the figure registry tracks status, moving items between the main text and the appendix needs no restructuring.
- **Review rounds:** a technical check of every equation and number, recorded in `docs/verification_log.md`, then a language and style pass by the report editor. Each review milestone is tagged in git.

### 8.5 Candidate figures and tables (seed for `figure_registry.md`)
This is a starting list so you have something concrete to steer. Every item begins with status *candidate*; you decide main text vs appendix vs drop later.

| ID | Candidate figure | Data / WE | Proposed place | Tier |
|---|---|---|---|---|
| F-01 | Schematic of a PEM cell with the voltage "ladder" (E_rev, E_tn, three overpotentials) | diagram | §1 or §2 | Core |
| F-02 | E_rev(T) and E_tn(T) from 0 to 1000 °C, liquid vs steam, with the phase step; inset: error of shortcut formulas | WE-02 | §4.1 | Core |
| F-03 | E_rev vs pressure (balanced vs differential) with the wet-gas correction | WE-03 | §4.1 | Core |
| F-04 | **Operating-regime map (i, V):** measured D1 curves at 40/50/60 °C, E_rev and E_tn lines, endothermic/exothermic regions, thermoneutral current density marked | D1, WE-17 | §4.1 | Core (P2) |
| F-05 | Operating-regime map (T, V) spanning PEM to SOEC | WE-04 | §4.1 | Core (P2) |
| F-06 | Measured HFR vs T (D1, D9) against the Springer prediction; contact/electronic remainder | WE-10 | §4.2 | Core |
| F-07 | Tafel plots: HFR-free D1 voltage and D9 half-cell potentials, with confidence bands | WE-06 | §4.3 | Core |
| F-08 | Error map: Butler–Volmer vs Tafel vs asinh | WE-05 | App. F | Core |
| F-09 | Mass-transport residual vs i with candidate fits and AIC weights | WE-11 | §4.4 | Core |
| F-10 | **Stacked voltage-loss breakdown vs i (D1) with uncertainty bands** | WE-14 | §4.5 | Core (P1) |
| F-11 | Loss shares at 0.5/1/2 A/cm² across 40/50/60 °C, with 95 % intervals | WE-15 | §4.6 | Core |
| F-12 | Correlation matrices and profile likelihoods: polarization-only vs HFR-constrained vs global fit | ID-1, ID-3 | §4.7 | Core (P1) |
| F-13 | Synthetic recovery and coverage heatmap: "what each measurement buys" | ID-2 | §4.7 | Core (P1) |
| F-14 | Inferred vs measured: R_Ω from a polarization-only fit vs HFR (D1); anode/cathode split vs half-cell data (D9) | ID-3 | §4.7 | Core (P1) |
| F-15 | **Loss-ledger waterfall** from E_rev to V at 2 A/cm², in mV and kWh/kg | WE-18 | §4.8 | Core (P3) |
| F-16 | Heat generation split by mechanism vs i, including reversible heat absorption | WE-17 | §4.8 | Core (P2) |
| F-17 | SEC and HHV/LHV efficiency vs i with uncertainty, DOE targets overlaid | WE-17, 20 | §4.8 | Core/Secondary |
| F-18 | Alkaline vs PEM loss breakdown; lab-to-stack scaling (D3) | WE-16, 22 | §4.9 | Secondary |
| F-19 | Pressure trade-off: Nernst penalty vs mass-transport gain | WE-12 | §4.9 | Secondary |
| F-20 | Sensitivity (tornado / Sobol indices) | WE-21 | §4.9 | Secondary |
| F-21 | Measured stack heat balance vs thermoneutral prediction | WE-26 | §4.9 | Secondary |

| ID | Candidate table | Place |
|---|---|---|
| T-01 | Dataset provenance, conditions and licenses | §3.1 |
| T-02 | Constants, thermochemical data and reference values | §3.2 / App. B |
| T-03 | Model equations, parameters and bounds | §2.6 / §3.3 |
| T-04 | Identifiable parameter combinations (ID-1) | §4.7 |
| T-05 | Fitted parameters with 95 % intervals vs literature (D1, D9, D2) | §4.5 |
| T-06 | Loss ledger at 0.5/1/2 A/cm² (mV, kWh/kg, efficiency points, W/cm², ₹/kg) | §4.8 |
| T-07 | Minimal-measurement recommendation (ID-5) | §5 |
| T-08 | Benchmarks (DOE, IRENA, datasheets) as equivalent cell voltages | §4.9 |

---

## 9. Other deliverables
1. **Notebooks:** numbered per module. Each holds its worked examples and SymPy checks of the derivations.
2. **Python package:** `src/elyzer/` with unit tests. It is the single source for every number in the report.
3. **Interactive explorer** (after the core): sliders for T, p, membrane, catalyst and current drive a live polarization curve with stacked losses, the E_tn line, efficiency and heat. Built as a single HTML page that can be shared as a private link. Its numbers are checked against the package.
4. **Slides:** 12–15, following the paper's narrative.
5. **Formula sheet** (2 pages) and **problem set** (10–15 problems with full solutions), drawn from the worked examples.

---

## 10. Repository layout
```
ajaysir/
├── plan.md  README.md  requirements.txt  .gitignore
├── data/            raw/<ID>/  processed/  digitized/  reference/  SOURCES.md
├── src/elyzer/      constants.py thermo.py kinetics.py ohmic.py mass_transport.py
│                    cell_model.py fitting.py identifiability.py efficiency.py datasets.py plotting.py
├── notebooks/       01_thermodynamics … 09_secondary
├── scripts/         fetch_data.py make_figures.py make_tables.py make_macros.py build_report.py
├── tests/
├── report/          (see §8.3)
├── app/             interactive explorer
├── slides/
└── docs/            decisions.md  verification_log.md  meeting_notes/
```

---

## 11. Team organisation (5+ members)
| Workstream | Scope | Derivations | Worked examples (core in bold) | Report sections |
|---|---|---|---|---|
| **WS1** Thermodynamics, heat and energy | Modules A, F | DR-01…07, 15, 16, 19 | **01–04, 17, 18**; 20, 25, 26; 19 | 2.1–2.2, 2.7, 3.2, 3.6, 4.1, 4.8 |
| **WS2** Kinetics and ohmic losses | Modules B, C | DR-08…13 | **05, 06, 08, 10**; 07, 09 | 2.3–2.4, 4.2–4.3 |
| **WS3** Mass transport and data pipeline | Module D; data acquisition, schema, digitization, SOURCES.md | DR-14 | **11**; 12, 16; 13 | 2.5, 3.1, 4.4, App. C |
| **WS4** Model, identifiability and UQ | Module E, §4, Module G | DR-17, 18 | **14, 15**; 21, 22, 24a; 23, 24b | 2.6, 3.3–3.5, 4.5–4.7, App. E |
| **WS5** Report, integration and communication | LaTeX skeleton, STYLE.md, bibliography, figure registry, results macros, explorer, slides, problem set | — | Compiles Appendix D | Front matter, appendices, Discussion coordination |

- **Staffing:** the team assigns members to workstreams itself. With 6 or more members, split WS5 into a report editor and an explorer/slides lead, or pair two members on WS4, which is the largest workstream.
- **Review rule** (amended 2026-10-18): every derivation, worked example and figure is reviewed with independent means (hand calculations, symbolic tests, published values, the number audit) and the review is logged in `docs/verification_log.md` by whoever does the work; the earlier four-eyes requirement was removed by the team lead.
- **Shared interfaces:** `constants.py`, `notation.tex` and the processed-data schema change only through pull requests.
- **Git workflow:** a private GitHub repository with a protected `main` branch, feature branches, and pull requests with at least one reviewer.
  - Notebook outputs are stripped before commit (nbstripout).
  - The environment is pinned in `requirements.txt`.
  - Optional: GitHub Actions running the tests, notebooks and LaTeX build.
- **Coordination:** a weekly 30-minute sync, a GitHub Projects board per milestone, and a decision log in `docs/decisions.md`.

---

## 12. First steps after approval (a small slice for review)
1. Save this plan as `ajaysir/plan.md`, initialise a local git repository, and create the skeleton (folders, README, .gitignore, requirements.txt). The team creates the GitHub remote.
2. Fetch D1, D2 and D3 into `data/raw/` with checksums, write `SOURCES.md`, and parse D1 into the per-cell schema.
3. Create the LaTeX skeleton (main, preamble, notation, all sections and appendices with placeholders), STYLE.md and the figure registry, and confirm the build works.
4. Implement `thermo.py`, its tests and notebook 01 (WE-01…04), plus the Appendix A thermodynamic derivations (DR-01…07).
5. Pause for your and the team's review.

---

## 13. Milestones and gates (completion-gated; no fixed deadline)
A milestone closes only when its exit criteria are met. The durations are indicative, about 12 weeks in total at a steady pace.

| Milestone | Work | Report | Exit criteria | Indicative |
|---|---|---|---|---|
| **M0** Kick-off and setup | Assign roles; create the repository; set up the environment and LaTeX toolchain; acquire D1, D2, D3; agree the D9 digitization protocol; feasibility checks | Skeleton compiles; STYLE.md; bibliography seeded | Data inventory with licenses; skeleton builds; protocols agreed | ~1 wk |
| **M1** Thermodynamics and thermal framework | Module A, DR-01…07, WE-01…04; D1 in the schema | §2.1–2.2, App. A (thermo), §3.1–3.2 | Reference tests pass within 1 mV; derivations reviewed | ~1 wk |
| **M2** Loss physics | Modules B–D, DR-08…14, WE-05, 06, 08, 10, 11; ID-1 | §2.3–2.5, §3.3 | Calculators tested; HFR, Tafel and residual extraction run on D1 and D9 | ~2 wk |
| **M3** Decomposition and identifiability | Module E (three protocols), ID-2…ID-4, WE-14, 15 | §3.4–3.5, §4.2–4.7 | Every contribution has a 95 % interval; ground-truth tests (D1 HFR, D9 half-cells) done | ~2 wk |
| **M4** Engineering translation = **Core gate** | Module F, WE-17, 18, ID-5 | §4.1, §4.8 | Definition of Done (§14.1) met for all 13 core items; **checkpoint with the instructor** | ~1 wk |
| **M5** Secondary | WE-09, 12, 16, 20–22, 24a, 25, 26; explorer | §4.9 | Each item done, or dropped with the reason recorded | ~2 wk |
| **M6** Deferred (go/no-go per item) | WE-13, 19, 23, 24b; WE-07 optional | Appendix or §4.9 | Decision logged in `docs/decisions.md`; "go" items done | as needed |
| **M7** Write-up and release | Full draft → instructor guidance on figure selection → revision; slides, formula sheet, problem set; final clean re-run | Final PDF | Success criteria (§14.2) met; tagged release | ~2 wk |

---

## 14. Verification

### 14.1 Definition of Done (each core item)
1. The derivation is complete in Appendix A form, SymPy-verified and reviewed.
2. The code lives in `src/elyzer/` with passing unit tests. Notebooks and the report contain no hard-coded results.
3. The worked example exists in both forms: notebook (Given → Find → Solution → Check → Insight) and formal Appendix D.
4. Figures and tables are generated by scripts and registered in `figure_registry.md`.
5. Uncertainty is stated wherever it applies.
6. The relevant report section is updated, with numbers drawn from `results_macros.tex`.
7. The review is logged in `docs/verification_log.md`.

### 14.2 Project-level success criteria
- **Decomposition:** all three overpotentials are quantified for D1 at 40/50/60 °C with 95 % intervals. The decomposition closes: the components sum to the measured voltage, the fit residuals show no systematic trend, and the RMSE per cell is reported.
- **Identifiability answers:** R_Ω from a polarization-only fit is compared with measured HFR, with the discrepancy explained. The anode/cathode split from full-cell inference is compared with the D9 half-cell data. Each contribution is classified (ID-5).
- **Thermal and energy results:** the thermoneutral current density and the heat partition are reported for the real stack with uncertainty, and the loss ledger is complete with uncertainty (P2, P3).
- **Quality checks:** reference tests pass within 1 mV; synthetic interval coverage is close to the nominal 95 %; the report builds cleanly and every number and figure traces to a script.

### 14.3 Checks
- **Reference values (unit tests):**
  - E_rev(25 °C) = 1.229 V, E_tn = 1.481 V; steam basis 1.185 V / 1.253 V.
  - At 800 °C: E_rev ≈ 0.98 V, E_tn ≈ 1.29 V.
  - Nernst: +52 mV for 30 bar H₂ at 80 °C. Wet-gas correction: ≈ −15 mV at 80 °C and 1 bar.
  - SEC at 1.8 V ≈ 47.9 kWh/kg; SEC at E_tn = HHV = 39.4 kWh/kg.
  - Springer σ(λ = 22, 80 °C) ≈ 0.20 S/cm; Gilliam σ(30 wt% KOH, 25 °C) ≈ 0.62 S/cm.
- **Derivations:** SymPy checks of every algebraic step and limit (Butler–Volmer → Tafel/linear, Shomate integrals, Nernst, the SEC constant), plus numerical spot checks.
- **D1 consistency:** per-cell normalisation (V_stack/10, i = I/25 cm²); HFR·i must stay below V − E_rev at every point; check that `Rbf` behaves like a polarization resistance (smaller than the HFR, falling with current).
- **Synthetic recovery and coverage (ID-2):** nominal 95 % intervals contain the true parameters in about 95 % of replicates.
- **Ground-truth tests (ID-3):** R_Ω from the polarization-only fit vs measured HFR (D1); the full-cell anode/cathode split vs half-cell data (D9).
- **Reproduce published numbers:** the D2 authors' fits; the D9 reported E_A, electronic resistances and membrane parameter.
- **Energy-balance closure:** per mol, nFV = ΔG + TΔS + Σ losses.
- **Report integrity:**
  - Every number in the text comes from `results_macros.tex`, and every figure from a registered script.
  - The LaTeX build has no undefined references or citations.
  - Bibliography entries carry DOIs where available.
- **End-to-end:** fetch → process → fit → figures/tables/macros → PDF runs from raw data; `pytest` passes; the notebooks execute headless.

---

## 15. Risks
| Risk | Mitigation |
|---|---|
| D9 is only available through digitization | Two independent digitizations; uncertainty propagated; the paper's reported parameters as a cross-check |
| D1 metadata gaps (membrane, loadings, campaign) | State assumptions; infer equivalent thickness with caveats; sensitivity analysis; contact the authors if needed |
| Ambiguous cell-temperature definition | Treat it as an uncertainty source in ID-4 |
| Pressure series missing from the open D1 release | Pressure work (secondary) uses digitized Zuo et al. figures and reported onset voltages, clearly flagged |
| Losses cannot be separated from polarization curves alone | Report this as a finding (P1); use HFR, multi-temperature and half-cell data |
| Coordinating 5+ people | Defined interfaces, PR reviews, weekly sync, decision log, review log |
| The report drifting into a list of calculations | Anchor the narrative on RQ1–RQ4; worked examples go in Appendix D; the editor role owns the narrative |
| Scope creep (more likely with no deadline) | Completion gates M4 and M6; Definition of Done; every addition recorded in the decision log |
| LaTeX toolchain on Windows (biber, latexmk) | Check at M0; fallback build script |

---

## 16. Open questions
None remain. Everything is recorded in the decisions table at the top. If the repository is ever made public, revisit the CC BY-SA share-alike terms (§7.4).

---

## 17. Starter bibliography
- **Textbooks:** O'Hayre, Cha, Colella, Prinz, *Fuel Cell Fundamentals*, 3rd ed. (Wiley 2016); Bard & Faulkner, *Electrochemical Methods*, 2nd ed. (Wiley 2001); Bessarabov et al. (eds.), *PEM Electrolysis for Hydrogen Production* (CRC 2016); Lasia, *Electrochemical Impedance Spectroscopy and its Applications* (Springer 2014).
- **Thermodynamics:** LeRoy, Bowen & LeRoy, J. Electrochem. Soc. 127 (1980) 1954; NIST Chemistry WebBook; NIST-JANAF Thermochemical Tables; Ursúa, Gandía & Sanchis, Proc. IEEE 100 (2012) 410.
- **Reviews:** Carmo et al., Int. J. Hydrogen Energy 38 (2013) 4901; Chatenet et al., Chem. Soc. Rev. 51 (2022) 4583; Buttler & Spliethoff, Renew. Sustain. Energy Rev. 82 (2018) 2440; Schmidt et al., IJHE 42 (2017) 30470; Hauch et al., Science 370 (2020) eaba6118.
- **Loss analysis:** Bernt & Gasteiger, J. Electrochem. Soc. 163 (2016) F3179; Bernt, Siebel & Gasteiger, J. Electrochem. Soc. 165 (2018) F305; Suermann, Schmidt & Büchi, Electrochim. Acta 211 (2016) 989; Bühre et al., J. Electrochem. Soc. 171 (2024) 054518; Shinagawa et al., Sci. Rep. 5 (2015) 13801; Schalenbach et al., IJHE 38 (2013) 14921; Zuo et al., DRT analysis of a 1 kW PEMWE stack (FEMTO-ST preprint, 2025).
- **Identifiability and uncertainty:** Bates & Watts, *Nonlinear Regression Analysis and Its Applications* (Wiley 1988); Raue et al., Bioinformatics 25 (2009) 1923; Efron & Tibshirani, *An Introduction to the Bootstrap* (Chapman & Hall 1993); JCGM 100:2008 (GUM).
- **Properties and models:** Springer, Zawodzinski & Gottesfeld, J. Electrochem. Soc. 138 (1991) 2334; Gilliam et al., IJHE 32 (2007) 359; Ulleberg, IJHE 28 (2003) 21; Rizwan et al., IJHE 46 (2021) 37120; Cantisani et al., arXiv:2311.09882.
- **Bubbles (deferred):** Angulo et al., Joule 4 (2020) 555.
- **Data:** Chen, Zenodo doi:10.5281/zenodo.23079142 (2026); Nguyen et al., doi:10.17632/93jz2rgy4d.1; Prits et al., doi:10.17632/tthzg5wf2f.1; Brinker et al., doi:10.35097/KUsZkubcrDwyvyjm and doi:10.35097/40ftt1bc5gdg2cz6; Rox et al., doi:10.14278/rodare.4547.
- **Protocols and targets:** JRC, *EU harmonised polarisation curve test method for low-temperature water electrolysis* (JRC104045); US DOE, *Technical Targets for PEM Electrolysis*; IRENA, *Green Hydrogen Cost Reduction* (2020).
