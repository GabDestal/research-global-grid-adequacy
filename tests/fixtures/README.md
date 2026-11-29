# Test fixtures — DUMMY DATA ONLY

`dummy_tidy.csv` contains **made-up round numbers** for two fictitious regions
(`DUMMY_A`, `DUMMY_B`), source `DUMMY_FIXTURE`. They are **not** EIA or IEA values and must
never be used in an analysis or a figure.

Values were picked so the expected outputs are easy to check by hand:

- `DUMMY_A`: DC grows by 87.6 TWh → 10 GW at LF = 1.0; capacity grows by 40 GW → erosion of additions = 25 %.
- `DUMMY_B`: capacity stays flat (ΔC = 0) → erosion of additions is undefined (NaN), which exercises the edge case.
