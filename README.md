# dc-grid-adequacy

**Impact of Data Center Expansion on Grid Adequacy (US, Europe, China), 2021–2035**

Research & Emerging Topics in Data Science Project. Role: Climate Data Scientist.
Deliverable: an automated, reproducible and modular pipeline.

> Status: all six stages run with `python main.py --stage all`. `validate` backtests the AEO Reference case (2018–2022 editions) against MER actuals and writes `backtest_errors.csv` and `backtest_coverage.csv` (leave-one-edition-out coverage); `plot` writes `irm_bands`, `dc_share`, `margin_erosion` and `backtest` to `outputs/figures/`.
>
## Research question

How much of the grid's adequacy buffer does data center (DC) demand growth use up between 2024 and 2035 in the US, Europe and China, and how sensitive is that answer to the load factor and DC growth assumptions?

## Scope

| Region | Grid side | Metrics | `scope` |
|---|---|---|---|
| US | EIA AEO2026: Counterfactual Baseline, High and Low Economic Growth (capacity by technology, generation) | IRM nameplate and derated, DC share, DC peak band as % of system peak, margin erosion, Monte Carlo | `full` |
| Europe, China | IEA WEO 2026 Free Dataset: electricity generation only (STEPS, CPS) | DC share, DC peak band as % of system peak, Monte Carlo of both | `demand_only` |

Europe and China have **no reserve margin and no erosion**: regional installed capacity is only in the paid IEA WEO Extended Dataset. Their capacity-based columns are left NaN and the rows carry `scope = demand_only`; no value is filled in. DC data for all three regions come from the IEA *Energy and AI* report. "Europe" is the IEA Europe aggregate, the same perimeter in the WEO and Energy and AI data, not the EU-27.

### Metrics
| Metric | Formula |
|---|---|
| Peak demand | P(y) [GW] = D(y) [TWh] / (8.76 × LF); D = generation (default) or sales, config `demand_basis` |
| Load factor | calibrated per region and grid case: LF = D(y_c) / (8.76 × observed peak(y_c)), y_c = 2024 (2025 for AEO); observed peaks in `config.yaml` → `load_factor.observed_peaks`. Without a usable observed peak (Europe): assumed LF = `load_factor.baseline` (0.60). Column `lf_method` = `calibrated` or `assumed` |
| Installed reserve margin | IRM(y) % = (C(y) − P(y)) / P(y) × 100, reported twice: nameplate C and derated firm capacity F = Σ C_tech × ELCC(class), PJM 2028/29 BRA class ratings. With the generation basis, AEO end-use capacity (EGC000:ha_*) is included |
| DC load share | DC_TWh(y) / D(y) × 100 |
| DC peak band | low = DC TWh / 8.76 (average load); high = IEA installed DC GW (full coincidence) |
| DC peak % of system peak | DCpeak_low(y) / P(y) × 100 and DCpeak_high(y) / P(y) × 100 |
| Margin erosion (`full` rows) | E(y) % = (DCpeak(y) − DCpeak(2024)) / (F − P)(m) × 100 for y = 2030, 2035, low and high band; m = 2025 for the AEO grid cases (AEO2026 starts in 2025) |

## Setup

```bash
python -m venv .venv            # Python 3.11+
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # EIA_API_KEY: only for the API path (backtest vintages, not wired in yet)
```

Inputs are manually downloaded files, committed under `data/raw/` (see [`data/raw/README.md`](data/raw/README.md)):
- `eia/`: AEO2026 tables 5, 8, 9, 16 (.xlsx), baseline in `eia/`, High / Low Economic Growth in `eia/high/` and `eia/low/`; AEO Retrospective 2025 in `eia/retrospective/`
- `iea/`: IEA *Energy and AI* data annex (.xlsx)
- `iea_weo/`: IEA World Energy Outlook 2026 Free Dataset (electricity generation for Europe and China)

## Run

```bash
python main.py --stage all                 # full pipeline
python main.py --stage ingest --refresh    # (API path, not wired in yet) re-fetch the EIA API
python main.py --stage all --offline       # no network (all current inputs are local files)
python main.py --stage model --input tests/fixtures/dummy_tidy.csv   # smoke test on dummy data
pytest
```

Stages: `ingest`, `process`, `model`, `uncertainty`, `validate`, `plot`, `all`.
Every parameter (LF, years, scenarios, MC draws, seed, paths) lives in [`config.yaml`](config.yaml).

## Pipeline

```mermaid
flowchart LR
    EIA[(EIA AEO2026 .xlsx<br/>Tables 5, 8, 9, 16<br/>3 cases)] --> ING[ingest]
    IEA[(IEA Energy and AI<br/>data annex .xlsx)] --> ING
    WEO[(IEA WEO 2026 Free<br/>generation only<br/>Europe, China)] --> ING
    ING --> PROC[process<br/>units → TWh/GW<br/>tidy long table,<br/>regional DC 2035 scaling]
    PROC --> TIDY[(data/processed/tidy.parquet)]
    TIDY --> MOD[model<br/>full: P, IRM, DC share, erosion<br/>demand_only: P, DC share,<br/>DC peak % of P]
    TIDY --> UNC[uncertainty<br/>Monte Carlo, derating sensitivity<br/>TODO: LF sweep, CAGR vs official,<br/>scenario bands]
    TIDY --> VAL[validate — TODO<br/>AEO vintage backtest,<br/>interval coverage]
    MOD --> PLOT[plot]
    UNC --> PLOT
    VAL --> PLOT
    PLOT --> OUT[(outputs/figures<br/>outputs/tables)]
```

Tidy schema: `region, year, scenario, source, variable, value, unit`.

## Repository layout

```
main.py              single entry point
config.yaml          all parameters
src/                 data_ingestion, data_processing, model, uncertainty, validation, visualization, utils
data/raw/{eia,iea,iea_weo}/  untouched inputs (committed as downloaded)
data/processed/      tidy table
data/DATA_SOURCES.md provenance of every raw file
outputs/             figures/, tables/, run.log, run_metadata.json
prompts/             versioned LLM prompts and outputs (if an LLM step is added)
notebooks/           EDA only
tests/               unit tests and dummy fixtures
```

## Outputs

- `outputs/tables/irm_summary.csv`: region, year, scenario (IEA DC), grid_case (AEO case or WEO scenario), `scope` (`full`, `demand_only` or `no_grid`), `lf_method` (`calibrated` or `assumed`), margin_year, then, all in %:
  - irm_nameplate, irm_derated, erosion_low, erosion_high: `full` rows only (NaN for `demand_only`)
  - dc_share: every row with demand and DC data
  - dc_peak_low_pct_peak, dc_peak_high_pct_peak (DC peak band as % of system peak P): every row with an LF, demand and DC data (comparable across the three regions; check `lf_method`)
  - NaN also where an input is missing, e.g. no DC data for the year
- `outputs/tables/erosion_intervals.csv`: Monte Carlo p5 / p50 / p95 by `metric`, with `scope` and `lf_method`; `share_valid` = share of draws with a finite value. LF draws: U(calibrated LF ± 0.03) where `lf_method = calibrated`, U(0.55, 0.65) (`load_factor.range`) where `lf_method = assumed`
  - `full` rows: irm_derated (all years) and erosion (2030, 2035), over LF, DC peak ~ U(low, high) and the wind/solar ELCC multiplier ~ U(0.75, 1.25)
  - `demand_only` rows: dc_peak_pct_peak (DC peak / P × 100, LF and DC-peak draws) and dc_share (no sampled input, so p5 = p50 = p95)
- `outputs/tables/derating_sensitivity.csv`: irm_summary rerun one assumption at a time (`case`): wind/solar ELCC × 0.75 and × 1.25, conventional hydro ELCC 0.35 and 0.85 (affects `full` rows only)
- `outputs/tables/model_metrics.csv`: the same panel with every intermediate column (P, F, DC peak band, LF, `scope`, ...)
- `outputs/figures/`: IRM bands, DC share, margin erosion, backtest (.png and .svg)
- `outputs/tables/backtest_errors.csv`, `backtest_coverage.csv`: AEO Reference forecast error by edition and lead time; hold-out interval coverage
- `outputs/tables/lf_sensitivity.csv`: deterministic LF sweep, calibrated LF ± `monte_carlo.load_factor.half_width` (assumed-LF regions: `load_factor.range`)
- `outputs/run.log`: run log
- `outputs/run_metadata.json`: config snapshot, git hash, timestamp, data retrieval dates

## Limitations (to be expanded)

- No reserve margin, firm capacity or margin erosion for Europe and China: regional installed capacity by technology is only in the paid IEA WEO Extended Dataset, and the free dataset has electrical capacity for World only. Those regions are demand-side only (`scope = demand_only`).
- Europe is the IEA "Europe" aggregate (broader than the EU-27, includes e.g. the UK, Norway, Türkiye, Ukraine). There is no observed 2024 peak on that perimeter: the ENTSO-E peak load 2024 (Statistical Factsheet 2024, sum of member TSOs) covers a smaller area, and dividing IEA Europe generation by it gives a load factor above 1. Europe's observed peak is therefore left empty and Europe uses an **assumed** load factor, `load_factor.baseline` = 0.60 (`lf_method = assumed`), drawn from U(0.55, 0.65) in the Monte Carlo. Europe's peak-based metrics (DC peak % of system peak) rest on that assumption, not on an observed peak, and are less robust than the calibrated US and China values; DC share does not use the LF.
- A single annual load factor is a crude stand-in for peak demand. Real peaks depend on hourly shape, weather and demand response.
- Derated IRM applies PJM ELCC class ratings to the US as a whole, although they are specific to PJM's 2028/29 risk profile. Some technologies have no PJM class and use a proxy (marked in `config.yaml`). Transmission limits and imports are ignored.
- The LF is calibrated on one year and held constant; the US observed peak is Lower 48 while AEO covers the 50 states. Conventional hydro uses a 0.75 placeholder (no PJM class).
- WEO 2030 is interpolated linearly between 2024 and 2035 (`interpolated` flag). Regional DC 2035 is regional 2030 scaled by the World 2035/2030 ratio (`exploratory` flag); regional DC for non-Base IEA scenarios is Base × World scenario / World Base (`derived_from_world_ratio` flag).
- Europe (the IEA aggregate, broader than the EU-27) and China are treated as single copper-plate regions.
- DC consumption in EIA Table 5 is a proxy and needs to be checked against how the AEO defines it.
- Scenario values are projections, not forecasts. The backtest measures past AEO bias, which may not carry over to DC demand.
