# dc-grid-adequacy

**Impact of Data Center Expansion on Grid Adequacy (US, Europe, China), 2021–2035**

Research & Emerging Topics in Data Science Project. Role: Climate Data Scientist.
Deliverable: an automated, reproducible and modular pipeline.

> Status: scaffold. `model.py` and the tidy-table checks are implemented and tested. The other stages are documented stubs.

## Research question

How much of the grid's adequacy buffer does data center (DC) demand growth use up between 2023 and 2035 in the US, Europe and China, and how sensitive is that answer to the load factor and DC growth assumptions?

### Metrics
| Metric | Formula |
|---|---|
| Peak demand | P(y) [GW] = Sales(y) [TWh] / (8.76 × LF), LF baseline 0.60 |
| Installed reserve margin | IRM(y) % = (C(y) − P(y)) / P(y) × 100, reported twice: nameplate C and derated firm capacity F = Σ C_tech × factor_tech |
| DC load share | DC_TWh(y) / Sales(y) × 100 |
| DC peak band | low = DC TWh / 8.76 (average load); high = IEA installed DC GW (full coincidence) |
| Margin erosion | E(y) % = (DCpeak(y) − DCpeak(2023)) / (F − P)(2023) × 100 for y = 2030, 2035, low and high band |

## Setup

```bash
python -m venv .venv            # Python 3.11+
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then set EIA_API_KEY
```

Manual step: download the IEA *Energy and AI* CSV into `data/raw/iea/` (see [`data/raw/README.md`](data/raw/README.md)).

## Run

```bash
python main.py --stage all                 # full pipeline
python main.py --stage ingest --refresh    # re-fetch the EIA API, ignoring the cache
python main.py --stage all --offline       # cached raw data only, no network
python main.py --stage model --input tests/fixtures/dummy_tidy.csv   # smoke test on dummy data
pytest
```

Stages: `ingest`, `process`, `model`, `uncertainty`, `validate`, `plot`, `all`.
Every parameter (LF, years, scenarios, MC draws, seed, paths) lives in [`config.yaml`](config.yaml).

## Pipeline

```mermaid
flowchart LR
    EIA[(EIA AEO API v2<br/>Tables 5, 8, 9)] -->|cached JSON| ING[ingest]
    IEA[(IEA Energy and AI CSV<br/>manual download)] --> ING
    ING --> PROC[process<br/>units → TWh/GW<br/>tidy long table]
    PROC --> TIDY[(data/processed/tidy.parquet)]
    TIDY --> MOD[model<br/>P, IRM, DC share, erosion]
    TIDY --> UNC[uncertainty<br/>LF sweep, Monte Carlo,<br/>CAGR vs official, scenario bands]
    TIDY --> VAL[validate<br/>AEO vintage backtest,<br/>interval coverage]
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
data/raw/{eia,iea}/  untouched inputs (gitignored)
data/processed/      tidy table
data/DATA_SOURCES.md provenance of every raw file
outputs/             figures/, tables/, run.log, run_metadata.json
prompts/             versioned LLM prompts and outputs (if an LLM step is added)
notebooks/           EDA only
tests/               unit tests and dummy fixtures
```

## Outputs

- `outputs/tables/irm_summary.csv`: region, year, scenario (IEA DC), grid_case (AEO case), irm_nameplate, irm_derated, dc_share, erosion_low, erosion_high (all %)
- `outputs/tables/model_metrics.csv`: the same panel with every intermediate column (P, F, DC peak band, ...)
- `outputs/figures/`: IRM bands, DC share, margin erosion, backtest *(TODO)*
- `outputs/run.log`: run log
- `outputs/run_metadata.json`: config snapshot, git hash, timestamp, data retrieval dates

## Limitations (to be expanded)

- A single annual load factor is a crude stand-in for peak demand. Real peaks depend on hourly shape, weather and demand response.
- Derated IRM uses one placeholder factor per technology (config `capacity_derating`, TODO: source them). Transmission limits and imports are ignored.
- Europe (the IEA aggregate, broader than the EU-27) and China are treated as single copper-plate regions.
- IEA data covers only 2023, 2024, 2030 and 2035, so the years in between are interpolated.
- DC consumption in EIA Table 5 is a proxy and needs to be checked against how the AEO defines it.
- Scenario values are projections, not forecasts. The backtest measures past AEO bias, which may not carry over to DC demand.
