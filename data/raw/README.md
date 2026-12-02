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

- The free dataset has electricity generation for the US, Europe and China but electrical capacity for **World only**. The loader needs `Electrical capacity` by technology per region, so with this file the run stops with `WEO: no capacity rows`.
- Regional capacity by technology is in the paid *WEO 2026 Extended Dataset*: https://www.iea.org/data-and-statistics/data-product/world-energy-outlook-2026-extended-dataset-2
- Every file matching `config.yaml` → `iea_weo.file_glob` (`*.csv`) is read; the .xlsx is not.
- After replacing the file, check the column names and the scenario / region / flow / product labels and years against `config.yaml` → `iea_weo` (still written for the 2025 edition) and fix them there. A wrong label stops the run with an error.
- If no matching file is here, the loader skips WEO with a warning (no grid data for Europe, China, US-2024).
