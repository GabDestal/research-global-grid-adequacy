# Test fixtures — DUMMY DATA ONLY

`dummy_tidy.csv` contains **made-up round numbers** for two fictitious regions
(`DUMMY_A`, `DUMMY_B`), source `DUMMY_FIXTURE`. They are **not** EIA or IEA values and must
never be used in an analysis or a figure.

Values were picked so the expected outputs are easy to check by hand. Tests use
`demand_basis: sales` and LF = 0.6 (so peak = sales / 5.256) and their own derating factors,
coal 0.8, renewables 0.2, combined_cycle 1.0 (not the config placeholders).

`DUMMY_A`

| year | sales TWh | peak GW | capacity GW (coal + ren + CHP CC) | firm GW | DC TWh → low GW | DC high GW |
|---|---|---|---|---|---|---|
| 2023 | 525.6 | 100 | 260 (150 + 100 + 10) | 150 | 43.8 → 5 | 10 |
| 2030 | 578.16 | 110 | 280 (140 + 130 + 10) | 148 | 87.6 → 10 | 20 |
| 2035 | 630.72 | 120 | 300 (130 + 160 + 10) | 146 | 131.4 → 15 | 30 |

- IRM 2023: nameplate 160 %, derated 50 %. Buffer F − P in 2023 = 50 GW.
- Erosion 2030: low (10 − 5) / 50 = 10 %, high (20 − 10) / 50 = 20 %.
- Erosion 2035: low 20 %, high 40 %.

`DUMMY_B`: coal only, capacity 100 GW, firm 80 GW, peak 100 GW. The derated buffer is
negative, so erosion is NaN, which exercises that edge case. IRM nameplate 0 %, derated −20 %.
