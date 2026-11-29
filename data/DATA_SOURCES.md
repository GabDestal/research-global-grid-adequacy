# Data sources

One entry per raw file. Fill in the retrieval date when the file is downloaded or fetched.
`main.py` also records API retrieval timestamps automatically in `data/raw/<src>/_retrieval.json`,
and copies them into `outputs/run_metadata.json`.

| File (under `data/raw/`) | Source | URL | Retrieved | Licence | Units (raw → tidy) | Notes |
|---|---|---|---|---|---|---|
| `eia/aeo{release}_capacity.json` | EIA Annual Energy Outlook, Table 9 (Electricity generating capacity) | https://www.eia.gov/opendata/ (API v2, `aeo` route) | _TODO_ | US Gov public domain (verify EIA terms of use) | GW → GW | One file per AEO release |
| `eia/aeo{release}_sales.json` | EIA AEO, Table 8 (Electricity supply, disposition, prices) | as above | _TODO_ | as above | billion kWh → TWh | Sales to ultimate customers |
| `eia/aeo{release}_commercial_dc.json` | EIA AEO, Table 5 (Commercial sector energy consumption) | as above | _TODO_ | as above | _TODO_ → TWh | DC / computing series: confirm the exact series id |
| `iea/<file>.csv` | IEA, *Energy and AI* dataset | _TODO: exact download page_ | _TODO_ | _TODO: check IEA terms (often CC BY 4.0 or IEA-specific)_ | _TODO_ → TWh | Manual download. Years 2023, 2024, 2030, 2035. Scenarios: Base, Lift-Off, High Efficiency, Headwinds |
| AEO archive vintages | EIA AEO archive (past releases) | _TODO: confirm archive URL / API availability per vintage_ | _TODO_ | as EIA | as above | Used only for backtesting (`validation.py`) |

## Test fixtures

`tests/fixtures/dummy_tidy.csv` is **synthetic** (regions `DUMMY_*`, source `DUMMY_FIXTURE`).
It is not real data.
