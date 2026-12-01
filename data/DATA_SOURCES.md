# Data sources

One entry per raw file. Fill in the retrieval date when the file is downloaded or fetched.
`main.py` also records API retrieval timestamps automatically in `data/raw/<src>/_retrieval.json`,
and copies them into `outputs/run_metadata.json`.

| File (under `data/raw/`) | Source | URL | Retrieved | Licence | Units (raw → tidy) | Notes |
|---|---|---|---|---|---|---|
| `eia/aeotab9.xlsx` | EIA AEO2026, Table 9 (Electricity generating capacity), sheet `cb2026.d021826b` | https://www.eia.gov/outlooks/aeo/ (table browser, _TODO: confirm exact URL_) | 2026-12-01 | US Gov public domain (verify EIA terms of use) | GW (net summer) → GW | Rows `EGC000:ga_TotalElectric` → `total_capacity_gw`; `EGC000:ba_*` (Power Only) and `EGC000:ca_*` (CHP) → `capacity_<block>_<tech>_gw`; ba_Total + ca_Total = ga_TotalElectric checked (±0.5 GW). Workbook scenario `cb2026`, labelled **Counterfactual Baseline (formerly Reference)** |
| `eia/aeotab8.xlsx` | EIA AEO2026, Table 8 (Electricity supply, disposition, prices) | as above | 2026-12-01 | as above | billion kWh → TWh (×1) | Rows `ESD000:ia_Total` (sales to ultimate customers) → `total_sales_twh`; `ESD000:ga_TotalElectric` (total net generation, incl. end-use sectors) → `total_generation_twh` |
| `eia/aeotab5.xlsx` | EIA AEO2026, Table 5 (Commercial sector key indicators and consumption) | as above | 2026-12-01 | as above | quad Btu → TWh (×293.07) | Row `CKI000:ga_DataCtrServ` (electricity, data center servers) → `dc_servers`. Not `oa_DataCtrServ`, which includes generation losses |
| `eia/aeotab16.xlsx` | EIA AEO2026, Table 16 (Renewable energy generating capacity and generation), sheet `cb2026.d021826b` | https://www.eia.gov/outlooks/aeo/excel/aeotab16.xlsx | 2026-12-01 | as above | GW → GW | Electric power sector capacity `REN000:ba_*` by type → `capacity_electric_power_<tech>_gw`, replacing the Table 9 RenewableSour rows; split checked against `EGC000:ba_RenewableSour + ca_RenewableSour` and `REN000:ba_Total` (±0.5 GW) |
| `iea_weo/*.csv` | IEA, *World Energy Outlook 2025* Free Dataset | https://www.iea.org/data-and-statistics/data-product/world-energy-outlook-2025-free-dataset | _not downloaded yet_ | CC BY-NC-SA 4.0 IGO (non-commercial) | TWh, GW → TWh, GW | Electricity generation and electrical capacity by technology; US, Europe, China; STEPS + CPS; 2023, 2024, 2035 (2030 interpolated). Column / label names in `config.yaml` → `iea_weo` are **unverified** until the file is downloaded |
| (config only) Observed peak demand | US: EIA *Today in Energy*, 15 Jul 2024 (Lower 48, 745.0 GW); US 2025: 759.2 GW (_TODO: citation_); China: NEA 2024 (1451 GW); Europe: ENTSO-E Transparency 2024 max hourly load (_TODO_) | _TODO: exact URLs_ | 2026-12-01 | — | GW | `config.yaml` → `load_factor.observed_peaks`, used to calibrate the LF |
| (config only) PJM ELCC class ratings | PJM, 2028/2029 BRA ELCC Class Ratings | https://www.pjm.com/-/media/DotCom/planning/res-adeq/elcc/28-29-bra-elcc-class-ratings.pdf | 2026-12-01 | PJM terms of use | fraction | Derating factors in `config.yaml` → `capacity_derating.classes` |
| `eia/high_economic_growth/aeotab{5,8,9}.xlsx`, `eia/low_economic_growth/...` | EIA AEO2026 side cases (High / Low Economic Growth), same layout | as above | _not downloaded yet_ | as above | as above | Optional; set `scenario_key` in config from cell D4 after download |
| `iea/Data_annex_Energy_and_AI.xlsx` | IEA, *Energy and AI* (2025), data annex | https://www.iea.org/reports/energy-and-ai (_TODO: confirm_) | 2026-12-01 | _TODO: check IEA terms_ | GW, TWh, PUE (ratio), load factor (%) | `World Data`: 4 scenarios, 2020/2023/2024 history + 2030, `2035*` (exploratory). `Regional Data`: Base case only, 2020/2023/2024/2030; US, Europe, China kept |
| `eia/aeo{release}_capacity.json` | EIA Annual Energy Outlook, Table 9 (Electricity generating capacity) | https://www.eia.gov/opendata/ (API v2, `aeo` route) | _TODO_ | US Gov public domain (verify EIA terms of use) | GW → GW | One file per AEO release |
| `eia/aeo{release}_sales.json` | EIA AEO, Table 8 (Electricity supply, disposition, prices) | as above | _TODO_ | as above | billion kWh → TWh | Sales to ultimate customers |
| `eia/aeo{release}_commercial_dc.json` | EIA AEO, Table 5 (Commercial sector energy consumption) | as above | _TODO_ | as above | _TODO_ → TWh | DC / computing series: confirm the exact series id |
| `iea/<file>.csv` | IEA, *Energy and AI* dataset | _TODO: exact download page_ | _TODO_ | _TODO: check IEA terms (often CC BY 4.0 or IEA-specific)_ | _TODO_ → TWh | Manual download. Years 2023, 2024, 2030, 2035. Scenarios: Base, Lift-Off, High Efficiency, Headwinds |
| AEO archive vintages | EIA AEO archive (past releases) | _TODO: confirm archive URL / API availability per vintage_ | _TODO_ | as EIA | as above | Used only for backtesting (`validation.py`) |

## Test fixtures

`tests/fixtures/dummy_tidy.csv` is **synthetic** (regions `DUMMY_*`, source `DUMMY_FIXTURE`).
It is not real data.
