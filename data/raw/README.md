# Raw data (not versioned)

Everything in here except this README and the `.gitkeep` files is gitignored. Raw files are kept exactly as downloaded.

## `eia/`: fetched automatically
1. Get a free API key at https://www.eia.gov/opendata/.
2. `cp .env.example .env`, then set `EIA_API_KEY=...`.
3. `python main.py --stage ingest`. Responses are cached here as JSON. Pass `--refresh` to re-download them.

## `iea/`: manual download
1. Download the IEA *Energy and AI* dataset (CSV) from the IEA website. This needs a free IEA account.
2. Save it here unmodified, e.g. `data/raw/iea/energy_and_ai.csv`.
3. Write the file name, URL, date and licence in `data/DATA_SOURCES.md`.
