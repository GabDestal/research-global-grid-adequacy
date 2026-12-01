# Raw data (not versioned)

Everything in here except this README and the `.gitkeep` files is gitignored. Raw files are kept exactly as downloaded.

## `eia/`: AEO tables (.xlsx), manual download
Save `aeotab5.xlsx`, `aeotab8.xlsx` and `aeotab9.xlsx` (AEO2026 tables 5, 8, 9) here unmodified.
Row keys and the sheet name are set in `config.yaml` under `eia.aeo_xlsx`.
AEO side cases (High / Low Economic Growth): same three files in `eia/high_economic_growth/` and `eia/low_economic_growth/`, then set each case's `scenario_key` in `config.yaml` (`eia.aeo_xlsx.cases`) to the Scenario id in cell D4.

### API (backtest vintages, not wired in yet)
1. Get a free API key at https://www.eia.gov/opendata/.
2. `cp .env.example .env`, then set `EIA_API_KEY=...`.
3. `python main.py --stage ingest`. Responses are cached here as JSON. Pass `--refresh` to re-download them.

## `iea/`: manual download
1. Download the IEA *Energy and AI* data annex (.xlsx) from the IEA website. This needs a free IEA account.
2. Save it here unmodified as `data/raw/iea/Data_annex_Energy_and_AI.xlsx` (name set in `config.yaml` → `iea.file`).
3. Write the file name, URL, date and licence in `data/DATA_SOURCES.md`.
