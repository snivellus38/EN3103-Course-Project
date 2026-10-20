# Data sources

Provenance, licence and access notes for every dataset (plan.md §7). Raw files in
`data/raw/<ID>/` are never edited; `SHA256SUMS` in each folder records their checksums.
Download with `python -I scripts/fetch_data.py [ID ...]`.

Licences: **CC BY 4.0** requires attribution. **CC BY-SA 4.0** also requires that any
*redistributed* derived data carry the same licence, which matters if the repository is ever
made public.

## Downloaded

### D1: FEMTO-ST 10-cell PEM stack (core, centerpiece)
- **Citation:** Z. Chen, *PEMWE-Temperature-Dependent-Hydration* v1.0.0, Zenodo (2026),
  doi:[10.5281/zenodo.23079142](https://doi.org/10.5281/zenodo.23079142). The files come from
  the GitHub tag v1.0.0, folder `experiment_data/FEMTO_ST`, i.e. the archived release.
- **Licence:** CC BY 4.0. Retrieved 2026-10-12.
- **Origin:** measurements at FEMTO-ST (Belfort) on a commercial 1 kW PEM stack, 10 cells ×
  25 cm². This is the stack type of Zuo, Yousfi Steiner, Li & Hissel (FEMTO-ST preprint, 2025),
  who state that their datasets are open-sourced. Cite both the release and the preprint.
- **Files:**
  - `Polarization_DataPoint_End10Mean.xlsx`: 3 sheets (40/50/60 °C, 1 bara, 1 L/min). 19
    current steps per sheet, 0.5–50 A (0.026–2.0 A/cm²); each row is the mean of the last 10
    samples of a step.
  - `EIS_Polarization_DataPoint_End10Mean.xlsx`: 3 sheets. Per-cell and per-stack
    high-frequency resistance (`Relec`) and `Rbf` at 5–6 currents per temperature.
  - `Polarization_Data.xlsx`: raw 10 Hz time series of the three polarization runs.
- **Processing:** `scripts/process_data.py` → `data/processed/D1_polarization.csv`,
  `D1_impedance.csv`. Cell voltage = stack voltage / 10; i = I / 25 cm²; cell temperature =
  mean of anode inlet and outlet.
- **Metadata questions (status 2026-10-12):**
  - **`Rbf` is the polarization resistance R_LF − R_HF** (French *résistance basse
    fréquence*). At steady state the low-frequency limit of the impedance equals the slope of
    the polarization curve, and HFR + `Rbf` matches the local slope dV/di within 5 % at all
    16 impedance points (ratio 0.97–1.02). Checked in `tests/test_datasets.py`.
  - **Membrane:** not stated with the data. The data authors' model of this stack
    (`model_core/build_Parameter_struct_LCWE_25_10.m` in the same release) uses a 127 µm
    membrane (the nominal thickness of Nafion 115), an equivalent weight of 1100 g/mol and
    10 µm catalyst layers. These are model inputs, not a measured specification; WE-10
    compares them with the equivalent thickness inferred from the HFR.
  - **Still open:** the catalyst loadings (absent from the release, including the model code)
    and whether D1 is the same test campaign as Zuo et al. (their temperature series is at
    3 bar; D1 is at 1 bara). Only the data authors or a publication can settle these. The core
    analysis needs neither, and values that cannot be traced to a citable source are not used.
  - The 3 and 5 bar runs are not in the release; pressure work uses the digitized Zuo et al.
    curves (plan.md §15).
- **Use of the raw time series:** `scripts/process_data.py` writes
  `data/processed/D1_point_noise.csv`, the scatter behind every averaged point (standard deviation
  of the last ten samples of each 30 s step and the standard error of their mean, per cell). The
  means of those samples reproduce the averaged points exactly. Used by the in-silico study (ID-2)
  and the uncertainty budget (ID-4).

### D2: Current-ripple PEM degradation study (core: cell-to-cell spread, fit benchmark; deferred: degradation)
- **Citation:** K. Nguyen, D. Sera, S. A. Gorji, J. Love, G. Walker, *Raw IV-curve and
  continuous-voltage measurements for current-ripple PEM electrolyser degradation study*,
  Mendeley Data V1 (2026), doi:[10.17632/93jz2rgy4d.1](https://doi.org/10.17632/93jz2rgy4d.1).
  Supports "Effect of current ripple frequency on the degradation of PEM electrolysers",
  J. Power Sources.
- **Licence:** CC BY 4.0. Retrieved 2026-10-12 (`Paper1_Data_Deposit_JPS.zip`, extracted to
  `extracted/`).
- **Content:** 4 single cells over 1000 h (PEM1 300 Hz, PEM2 DC, PEM3 600 Hz, PEM4 1200 Hz,
  all at 50 % ripple).
  - 9 IV curves per cell (`Initial`, `Cycle1`–`Cycle8`).
  - A ~1 Hz voltage log.
  - The authors' 4-parameter fits (`Paper1_fit_4param.csv`: R_mem [Ω], α, i₀ [A], I_lim [A],
    RMSE [V]).
- **Notes:**
  - Currents are in A; the active area is not stated in the deposit.
  - The README says to average per `step_index`, but in the IV files `step_index` behaves like
    a sample counter (~20 000 unique values per file, with restarts). Examined at M3 (slice 3c):
    the first block of each file is a stepped sweep from 3 A down with one sample per step;
    four further blocks hold 3, 2, 1 and 0.5 A for 1000 samples and then 0.01 A for 4000.
    `scripts/process_data.py` writes `data/processed/D2_sweeps.csv` (the 30 steps 3.0–0.1 A of
    every file), `D2_checks.csv` (go/no-go: step ladder and agreement of the sweep with the holds;
    all four initial sweeps pass) and `D2_author_fits.csv` (the authors' table, unchanged).
  - The authors' fits already show identifiability problems: `I_lim` sits at its 100 A bound
    in most cycles, and in PEM1 C8 α = 0.98 with i₀ = 4 × 10⁻¹³ A. This is useful evidence
    for ID-3.

### D3: Raney-Ni alkaline electrodes, lab to stack (secondary, M5)
- **Citation:** A.-V. Prits et al., *Raw data of electrochemical measurements for the article
  "Electrochemical Characterisation of Raney Nickel Electrodes for Alkaline Water Electrolysis:
  From Laboratory to Industrial Scale"*, Mendeley Data V1 (2025),
  doi:[10.17632/tthzg5wf2f.1](https://doi.org/10.17632/tthzg5wf2f.1).
- **Licence:** CC BY-SA 4.0. Downloaded by hand on 2026-10-12, because the public API lists
  no files: "Download All" on the dataset page saves one zip into `data/raw/D3/`. Then
  `python -I scripts/fetch_data.py D3` extracts it into `extracted/` (dropping its
  ~170-character top-level folder) and writes `SHA256SUMS`.
- **Content** (42 workbooks):
  - `Polarisation curve measurements/`
    - `... for the stack.xlsx`: current density (mA cm⁻²) vs voltage, 15 points up to
      1000 mA cm⁻². At 2.00 V for 1000 mA cm⁻² the voltage looks like a per-cell value (to
      confirm in the article).
    - `... for 2EM setup.xlsx` (7 sheets) and `... for 2EP setup.xlsx` (6 sheets):
      two-electrode cells, voltage (V) vs current (A).
    - `... for 3E-1/3E-2/3E-3 experiment.xlsx`: three-electrode sweeps for OER, HER and the
      full cell, with iR-corrected potential vs RHE, applied potential and current (A).
  - `Electrochemical impedance spectroscopy measurements/`: 13 two-electrode workbooks
    (galvanostatic EIS exports with instrument headers, one sheet per current density from 5
    to 750 mA cm⁻²) and 23 three-electrode workbooks in `3E data/` (HER, OER and full cell;
    Z′, −Z″, DC current and potential at ±5 to ±300 mA cm⁻²).
- **Not in the files:** temperature, KOH concentration, electrode areas (the instrument
  header says 1 cm², its default), the resistance used for the iR correction and the number
  of cells in the stack. They come from the article at M5.

## Not yet downloaded (secondary or deferred)

| ID | Dataset | Licence | Size | Needed at |
|---|---|---|---|---|
| D4 | Brinker et al. 2024, PEM impedance (inductive loops), KIT RADAR, doi:10.35097/KUsZkubcrDwyvyjm | CC BY-SA 4.0 | ~490 MB | deferred (WE-24b) |
| D4b | Brinker et al. 2026, PEM EIS/DRT under two-phase flow, KIT RADAR, doi:10.35097/40ftt1bc5gdg2cz6 | CC BY-SA 4.0 | ~1.2 MB | secondary; contents to verify |
| D5 | Rox et al. 2026, bubbles under pressure (alkaline), HZDR RODARE, doi:10.14278/rodare.4547 | CC BY 4.0 | 8.6 GB (Summary.csv small) | deferred (WE-13) |
| D6 | IEEE PHM 2014 Data Challenge (FCLAB), PEM fuel-cell stacks, Loughborough mirror | to check | ~9 MB | deferred (fuel-cell mirror) |

## Digitized

### D9: Reference-electrode PEM cell, 30–80 °C (core: ground truth for the anode/cathode split)
- **Citation:** L. V. Bühre et al., J. Electrochem. Soc. 171 (2024) 054518,
  doi:[10.1149/1945-7111/ad4b5d](https://doi.org/10.1149/1945-7111/ad4b5d). Licence CC BY 4.0.
- **Access:** no data deposit exists. The published PDF (from the Leibniz Universität Hannover
  repository, retrieved 2026-10-12) is in `data/raw/D9/` with its checksum; its figures are vector
  graphics, from which `python -I scripts/digitize_d9.py data/raw/D9/Buhre2024_repository.pdf`
  extracts the plotted values into `data/digitized/D9/`.
- **Content:** cell, anode-to-reference and cathode-to-reference voltages from 0.006 to
  4 A cm⁻² at 30–80 °C (Fig. 6); cell and half-cell HFR (Figs. 7 and 10); the authors' OER and
  HER kinetic overpotentials below 0.1 A cm⁻² (Figs. 11 and 12) and exchange current densities
  (Figs. 13 and 14).
- **Method, validation and conditions:** `data/digitized/D9/LOG.md`. The digitized voltages
  satisfy U_cell = U_A-RE − U_C-RE to within 0.07 mV at all 318 current steps.

### D7: pressure and temperature series of the FEMTO-ST stack type (secondary, WE-12)
- **Citation:** J. Zuo, N. Yousfi Steiner, Z. Li, D. Hissel, Applied Energy 386 (2025) 125543,
  doi:[10.1016/j.apenergy.2025.125543](https://doi.org/10.1016/j.apenergy.2025.125543).
- **Access:** the author manuscript (20 pages) from the FEMTO-ST publication server,
  <https://publiweb.femto-st.fr/tntnet/entries/21335/documents/author/data>, retrieved 2026-10-20 by
  `python -I scripts/fetch_data.py D7` into `data/raw/D7/` (not committed; checksum in `SHA256SUMS`). Semantic Scholar
  lists a CC BY copy of the same manuscript in HAL (hal-05042100); the publisher's version was not retrieved. Values
  read from the figures are used for analysis with citation; the figures are not reproduced.
- **Content:** Figs. 7a/7f and 8a/8f: stack voltage and stack HFR against current density, at 60 °C with the cathode at
  1, 3 and 5 bar (anode atmospheric) and at 40, 50 and 60 °C with the cathode at 3 bar.
  `python -I scripts/digitize_zuo.py data/raw/D7/Zuo2025_manuscript.pdf` writes `data/digitized/D7/`.
- **Method, validation and conditions:** `data/digitized/D7/LOG.md`.

### Not digitized
| ID | Source | Reason |
|---|---|---|
| D7 (rest) | Bernt & Gasteiger 2016 / Bernt et al. 2018; NREL report 85254; Ulleberg 2003 | not needed after M5 (decision of 2026-10-20) |

**Digitization protocol** (plan.md §7.4):
- Vector figures (like those of D9): extract the plotted coordinates from the PDF by script,
  with two independent estimates per point and a physical consistency check (see D9).
- Raster figures: use WebPlotDigitizer; two members digitize each figure independently, and
  their difference sets the digitization uncertainty.
- Record the figure, axis calibration and estimated ±mV / ±mA cm⁻² in a `LOG.md` next to the
  digitized files.
- Never reproduce the published figure itself.

## Reference values (Module F)

Single values taken from documents, not datasets. They live as constants in
`src/elyzer/efficiency.py`; the documents are not stored in the repository, so their checksums
are recorded here. All three were retrieved on 2026-10-19.

- **Gas permeation bound (Faradaic efficiency):** M. Bernt, J. Schröter, M. Möckl,
  H. A. Gasteiger, J. Electrochem. Soc. 167 (2020) 124502,
  doi:[10.1149/1945-7111/abaa68](https://doi.org/10.1149/1945-7111/abaa68), CC BY 4.0.
  PDF from `https://iopscience.iop.org/article/10.1149/1945-7111/abaa68/pdf`, SHA256
  `31b8674efbde720aa8f8eb9b1419cf297892898f249befdc19a8bc32356bf141`.
  - Nafion 117 "referenced to a dry thickness of ≈178 μm"; 80 °C; H2 permeation
    0.31 mA cm⁻² bar⁻¹ without current (article p. 4, Fig. 2c).
  - "the H2 permeation rate at a pressure of 1 bar reaches a value of 3.3 mA cm⁻² at a current
    density of 5 A cm⁻², which is ≈15 times higher than the expected value at this H2 partial
    pressure that is measured at 0 A cm⁻²" (p. 5).
  - O2 permeation: "iO2 in PFSA membranes is very similar to iH2 at equal partial pressures of O2
    and H2", and it rises with current density as well (p. 8, with their Eq. 6 for the Faradaic
    efficiency).
- **Solar tariff, ₹2.48/kWh:** Central Electricity Regulatory Commission, order of
  31 January 2025 in Petition No. 346/AT/2024 (SECI, 450 MW ISTS-connected solar PV,
  Tranche XVI), paragraph 23, p. 15: adopted tariff 2.48 INR/kWh for both successful bidders.
  `https://cercind.gov.in/2025/orders/346-AT-2024.pdf`, SHA256
  `31c04887386ac76e76ee32f8908172423336b5bb5d04178c0b1ffbf4206d1f8b`. The trading margin
  (₹0.07/kWh) and transmission charges are not included.
- **Industrial grid tariff, ₹7.69/kWh:** Assam Electricity Regulatory Commission, tariff order
  of 6 March 2026 (Petition No. 20/2025, tariff for FY 2026-27, effective 1 April 2026), tariff
  schedule HT Category V(C), HT-II Industries above 150 kVA, Option 2: energy charge
  Rs. 7.69/kWh for all consumption, fixed charge Rs. 360/kVA/month, no time-of-day tariff
  (order p. 251, PDF p. 269). The schedule lists full-cost tariffs without taxes or duties.
  Copy published by APDCL: `https://www.apdcl.org/website/docs/acts_and_rules/TariffOrderMarch26.pdf`,
  SHA256 `db6b0e319ec1b7b87e2b55b92dc630b9cc4cc12e6030e18a531ea67997e1f5e0`.

## Reference values (M5)

Read on 2026-10-20; constants in the modules named.

- **DOE stack targets** (`src/elyzer/benchmarks.py`): U.S. Department of Energy, Hydrogen and Fuel Cell Technologies
  Office, *Technical Targets for Proton Exchange Membrane Electrolysis*,
  <https://www.energy.gov/eere/fuelcells/technical-targets-proton-exchange-membrane-electrolysis> (web page, no date
  stated). Stack table: performance 2.0 A/cm² at 1.9 V/cell (2022 status), 3.0 at 1.8 (2026 target), 3.0 at 1.6
  (ultimate); electrical efficiency 51 kWh/kg (65 % LHV), 48 (69 %), 43 (77 %); the efficiencies are on the LHV basis and
  allow a 2.5 % loss to hydrogen crossover. No temperature or pressure is stated.
- **Zuo et al. (2025), impedance breakdown** (`src/elyzer/impedance.py`): integrated from 0.2 to 2 A/cm² at 40 °C and
  3 bar, the HFR "contributes 79.4% to the overall overpotential losses" and charge transfer 16.4 % (manuscript
  Section 4.1; source as D7).
- **IAPWS-IF97 region 1** (`src/elyzer/thermo.py`): coefficients of Table 2 and verification values of Table 5 of the
  Revised Release R7-97(2012), <https://iapws.org/technical-guidance/release/IF97-Rev>, PDF SHA256
  `c92f887e989cbf074af1fa982083dc54195d57691eab4fbc950ef6098d4cf1f4`.
- **IRENA (2020)**, *Green Hydrogen Cost Reduction*, ISBN 978-92-9260-295-6: "Electricity is the dominant cost for on-site
  production of green hydrogen" (p. 17), cited in the introduction. PDF SHA256
  `30902c65b176e78aa62119e6937d41f8cfb45c49b32e05dcafbf7f9e7f9f4d70`.
