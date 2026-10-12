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
- **Open questions:**
  - The meaning of `Rbf` (read as the polarization resistance R_LF − R_HF, since it is smaller
    than the HFR and falls with current).
  - Whether this is the same test campaign as Zuo et al. (their temperature series is at
    3 bar; D1 is at 1 bara).
  - Membrane and catalyst loadings are not stated.
  - The 3 and 5 bar runs are not included.
- **Possible use of the raw time series:** estimating measurement noise for the in-silico
  study (ID-2).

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
    a sample counter (~20 000 unique values per file, with restarts). Examine at M3 before use.
  - The authors' fits already show identifiability problems: `I_lim` sits at its 100 A bound
    in most cycles, and in PEM1 C8 α = 0.98 with i₀ = 4 × 10⁻¹³ A. This is useful evidence
    for ID-3.

## To download manually

### D3: Raney-Ni alkaline electrodes, lab to stack (secondary, M5)
- **Citation:** A.-V. Prits et al., *Raw data of electrochemical measurements for the article
  "Electrochemical Characterisation of Raney Nickel Electrodes for Alkaline Water Electrolysis:
  From Laboratory to Industrial Scale"*, Mendeley Data V1 (2025),
  doi:[10.17632/tthzg5wf2f.1](https://doi.org/10.17632/tthzg5wf2f.1).
- **Licence:** CC BY-SA 4.0.
- **Access:** the public API lists no files, so `fetch_data.py D3` fails. Download with
  "Download All" on the dataset page into `data/raw/D3/`, then run
  `python -I -c "import sys; sys.path.insert(0, 'scripts'); import fetch_data as f; f.write_manifest(f.RAW / 'D3')"`.

## Not yet downloaded (secondary or deferred)

| ID | Dataset | Licence | Size | Needed at |
|---|---|---|---|---|
| D4 | Brinker et al. 2024, PEM impedance (inductive loops), KIT RADAR, doi:10.35097/KUsZkubcrDwyvyjm | CC BY-SA 4.0 | ~490 MB | deferred (WE-24b) |
| D4b | Brinker et al. 2026, PEM EIS/DRT under two-phase flow, KIT RADAR, doi:10.35097/40ftt1bc5gdg2cz6 | CC BY-SA 4.0 | ~1.2 MB | secondary; contents to verify |
| D5 | Rox et al. 2026, bubbles under pressure (alkaline), HZDR RODARE, doi:10.14278/rodare.4547 | CC BY 4.0 | 8.6 GB (Summary.csv small) | deferred (WE-13) |
| D6 | IEEE PHM 2014 Data Challenge (FCLAB), PEM fuel-cell stacks, Loughborough mirror | to check | ~9 MB | deferred (fuel-cell mirror) |

## Digitized (to be produced)

| ID | Source | Licence of source | Purpose |
|---|---|---|---|
| D9 | Bühre et al., J. Electrochem. Soc. 171 (2024) 054518: full-cell and half-cell curves and HFR, 30–80 °C | article CC BY 4.0 | core: ground truth for the anode/cathode split (ID-3) |
| D7 | Zuo et al. preprint (1/3/5 bar curves, onset voltages); Bernt & Gasteiger 2016 / Bernt et al. 2018; NREL report 85254; Ulleberg 2003 | cite each | secondary, validation |

**Digitization protocol** (plan.md §7.4):
- Use WebPlotDigitizer.
- Two members digitize each figure independently; their difference sets the digitization
  uncertainty.
- Record the figure, axis calibration points and estimated ±mV / ±mA cm⁻² in
  `data/digitized/LOG.md`.
- Never reproduce the published figure itself.
