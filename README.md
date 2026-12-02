# dc-grid-adequacy

**Impact of Data Center Expansion on Grid Adequacy (US, Europe, China), 2021–2035**

Research & Emerging Topics in Data Science Project. Role: Climate Data Scientist.
Deliverable: an automated, reproducible and modular pipeline.

> Status: `ingest`, `process` and `model` are implemented and tested; `uncertainty` runs the Monte Carlo and the derating sensitivity. `validate` (AEO backtest) and `plot` are still stubs and are skipped with a warning.
>
> Known data gap: the WEO 2026 *Free* Dataset in `data/raw/iea_weo/` has electricity generation for the US, Europe and China but **no regional electrical capacity**, so the WEO loader stops the run. Regional capacity by technology is only in the paid WEO Extended Dataset. Until it is available, Europe and China have no grid-side metrics (see [`data/raw/README.md`](data/raw/README.md)).

## Research question

How much of the grid's adequacy buffer does data center (DC) demand growth use up between 2024 and 2035 in the US, Europe and China, and how sensitive is that answer to the load factor and DC growth assumptions?

### Metrics
| Metric | Formula |
|---|---|
| Peak demand | P(y) [GW] = D(y) [TWh] / (8.76 × LF); D = generation (default) or sales, config `demand_basis` |
| Load factor | calibrated per region and grid case: LF = D(y_c) / (8.76 × observed peak(y_c)), y_c = 2024 (2025 for AEO); observed peaks in `config.yaml` → `load_factor.observed_peaks` |
| Installed reserve margin | IRM(y) % = (C(y) − P(y)) / P(y) × 100, reported twice: nameplate C and derated firm capacity F = Σ C_tech × ELCC(class), PJM 2028/29 BRA class ratings. With the generation basis, AEO end-use capacity (EGC000:ha_*) is included |
| DC load share | DC_TWh(y) / D(y) × 100 |
| DC peak band | low = DC TWh / 8.76 (average load); high = IEA installed DC GW (full coincidence) |
| Margin erosion | E(y) % = (DCpeak(y) − DCpeak(2024)) / (F − P)(m) × 100 for y = 2030, 2035, low and high band; m = 2024 (WEO grid cases), 2025 for the AEO robustness variant |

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
- `iea_weo/`: IEA World Energy Outlook dataset (grid side for Europe, China and the US 2024)

## Run

```bash
python main.py --stage all                 # full pipeline
python main.py --stage ingest --refresh    # (API path, not wired in yet) re-fetch the EIA API
python main.py --stage all --offline       # (API path, not wired in yet) cached raw data only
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
    WEO[(IEA WEO dataset<br/>generation + capacity)] --> ING
    ING --> PROC[process<br/>units → TWh/GW<br/>tidy long table,<br/>regional DC 2035 scaling]
    PROC --> TIDY[(data/processed/tidy.parquet)]
    TIDY --> MOD[model<br/>P, IRM, DC share, erosion]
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

- `outputs/tables/irm_summary.csv`: region, year, scenario (IEA DC), grid_case (AEO case or WEO scenario), margin_year, irm_nameplate, irm_derated, dc_share, erosion_low, erosion_high (all %)
- `outputs/tables/erosion_intervals.csv`: Monte Carlo p5 / p50 / p95 of irm_derated (all years) and erosion (2030, 2035) over LF ~ U(calibrated LF ± 0.03), DC peak ~ U(low, high) and the wind/solar ELCC multiplier ~ U(0.75, 1.25); `share_valid` = share of draws with a positive buffer
- `outputs/tables/derating_sensitivity.csv`: irm_summary rerun one assumption at a time (`case`): wind/solar ELCC × 0.75 and × 1.25, conventional hydro ELCC 0.35 and 0.85
- `outputs/tables/model_metrics.csv`: the same panel with every intermediate column (P, F, DC peak band, ...)
- `outputs/figures/`: IRM bands, DC share, margin erosion, backtest *(TODO)*
- `outputs/run.log`: run log
- `outputs/run_metadata.json`: config snapshot, git hash, timestamp, data retrieval dates

## Limitations (to be expanded)

- A single annual load factor is a crude stand-in for peak demand. Real peaks depend on hourly shape, weather and demand response.
- Derated IRM applies PJM ELCC class ratings to every region (US-wide, Europe, China), although they are specific to PJM's 2028/29 risk profile. Some technologies have no PJM class and use a proxy (marked in `config.yaml`). Transmission limits and imports are ignored.
- The LF is calibrated on one year and held constant; the US observed peak is Lower 48 while AEO covers the 50 states. Conventional hydro uses a 0.75 placeholder (no PJM class).
- WEO 2030 is interpolated linearly between 2024 and 2035 (`interpolated` flag). Regional DC 2035 is regional 2030 scaled by the World 2035/2030 ratio (`exploratory` flag); regional DC for non-Base IEA scenarios is Base × World scenario / World Base (`derived_from_world_ratio` flag).
- Europe (the IEA aggregate, broader than the EU-27) and China are treated as single copper-plate regions.
- DC consumption in EIA Table 5 is a proxy and needs to be checked against how the AEO defines it.
- Scenario values are projections, not forecasts. The backtest measures past AEO bias, which may not carry over to DC demand.
