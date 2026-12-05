# Raw data

Raw files are kept exactly as downloaded and are committed to the repo (the ignore rules in `.gitignore` are commented out).
Record every file in `data/DATA_SOURCES.md`.

## `eia/`: AEO tables (.xlsx), manual download
- Baseline (`cb2026`, Counterfactual Baseline): `aeotab5.xlsx`, `aeotab8.xlsx`, `aeotab9.xlsx`, `aeotab16.xlsx` (AEO2026 tables 5, 8, 9, 16) directly in `eia/`, e.g. from `https://www.eia.gov/outlooks/aeo/excel/aeotab16.xlsx`.
- Side cases: the same four files in `eia/high/` (High Economic Growth, `hm2026`) and `eia/low/` (Low Economic Growth, `lm2026`).
- Row keys, folders and scenario ids are set in `config.yaml` under `eia.aeo_xlsx`. Each case's `scenario_key` must equal the Scenario id in cell D4 of its workbooks: a file from another case stops the run with an error.
- `aeotab16 highogs.xlsx` (High Oil and Gas Supply) is not used.

### `eia/retrospective/`: AEO Retrospective 2025
`dashappdata_allcases.csv` and `retrospective_charts.xlsx` from https://www.eia.gov/outlooks/aeo/retrospective/ (past AEO projections vs actuals). For the backtest, not read by the pipeline yet.

### API (backtest vintages, not wired in yet)
1. Get a free API key at https://www.eia.gov/opendata/.
2. `cp .env.example .env`, then set `EIA_API_KEY=...`.
3. `fetch_eia_table` is still a stub; `python main.py --stage ingest` does not call the API.

## `iea/`: manual download
1. Download the IEA *Energy and AI* data annex (.xlsx) from the IEA website. This needs a free IEA account.
2. Save it here unmodified as `data/raw/iea/Data_annex_Energy_and_AI.xlsx` (name set in `config.yaml` → `iea.file`).
3. Write the file name, URL, date and licence in `data/DATA_SOURCES.md`.

## `iea_weo/`: manual download
Currently here: the *World Energy Outlook 2026 Free Dataset* (`WEO2026_AnnexA_Free_Dataset_Regions.csv`, `WEO2026_Free_Dataset.xlsx`).

- Source page: https://www.iea.org/data-and-statistics/data-product/world-energy-outlook-2026-free-dataset-2 (free IEA account, CC BY-NC-SA 4.0 IGO).
- Used: electricity generation (`Electricity generation` / `Total`, TWh) for `Europe` (IEA aggregate) and `China`, Historical 2024–2025 and STEPS / CPS 2035. Labels and years are set in `config.yaml` → `iea_weo` and were checked against this CSV.
- The free dataset has electrical capacity for **World only**. With `iea_weo.capacity.required: false` the loader logs one INFO line and loads generation only; Europe and China are then demand-only (no reserve margin, no erosion). Regional capacity by technology is in the paid *WEO 2026 Extended Dataset* (https://www.iea.org/data-and-statistics/data-product/world-energy-outlook-2026-extended-dataset-2); if it is ever added, its capacity labels in `config.yaml` must be checked first.
- Every file matching `config.yaml` → `iea_weo.file_glob` (`*.csv`) is read; the .xlsx is not.
- A wrong label stops the run with an error. If no matching file is here, the loader skips WEO with a warning (no generation data for Europe, China).
