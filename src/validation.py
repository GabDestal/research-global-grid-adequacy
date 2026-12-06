"""Backtesting: older AEO vintages vs realised values.

Idea: each AEO vintage in cfg['eia']['backtest_vintages'] projected sales,
capacity and commercial consumption for years that have since been realised.
Compare those projections with the realised series (EIA AEO Retrospective MER
actuals, latest AEO historical rows, or EIA electricity data) to measure forecast
error and bias, and check whether our uncertainty intervals would have covered
the realised values.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_processing import OPTIONAL_COLUMNS, TIDY_COLUMNS
from src.utils import get_logger, resolve_path

log = get_logger("validation")

_AEO_SOURCE_RE = re.compile(r"^EIA_AEO(\d{4})$")
_RETROSPECTIVE_REL_PATH = "retrospective/dashappdata_allcases.csv"

# Series codes in EIA AEO Retrospective (dashappdata_allcases.csv) -> canonical tidy variable & unit
_RETRO_SERIES_MAP: dict[str, tuple[str, str]] = {
    "CNSM_NA_ELEP_NA_ELS_NA_USA_BLNKWH": ("sales", "TWh"),
}


def _vintage_source(vintage: int | str) -> str:
    s = str(vintage).strip()
    return s if s.startswith("EIA_AEO") else f"EIA_AEO{s}"


def _parse_vintage_year(vintage: int | str) -> int:
    s = str(vintage).strip()
    m = _AEO_SOURCE_RE.match(s)
    return int(m.group(1)) if m else int(s)


def _retrospective_path(cfg: dict[str, Any]) -> Path:
    raw_eia = resolve_path(cfg.get("paths", {}).get("raw_eia", "data/raw/eia"))
    return raw_eia / _RETROSPECTIVE_REL_PATH


def _load_retrospective(cfg: dict[str, Any]) -> pd.DataFrame | None:
    """Load `eia/retrospective/dashappdata_allcases.csv` if present on disk.

    Normalises columns flexibly (`edition`, `case_name`, `product`, `series_id` /
    `msn`, `year`, `value`) into:
        product | vintage | scenario | region | variable | year | value | unit | source
    """
    path = _retrospective_path(cfg)
    if not path.exists():
        return None

    raw = pd.read_csv(path, low_memory=False)
    # EIA ships the retrospective file WIDE (one column per series code). Melt it
    # to long (series_id, value) so the loader below handles both layouts.
    wide_series = [c for c in raw.columns if c in _RETRO_SERIES_MAP]
    if wide_series and not {"series_id", "msn", "value"} & {c.lower() for c in raw.columns}:
        id_cols = [c for c in raw.columns if c.lower() in ("edition", "case_name", "product", "year")]
        raw = raw.melt(id_vars=id_cols, value_vars=wide_series, var_name="series_id", value_name="value")
    cols = {c.lower().strip(): c for c in raw.columns}

    # Locate series identifier column (EIA retrospective files typically use 'msn' or 'series_id')
    series_col = next((cols[k] for k in ("msn", "series_id", "series", "variable") if k in cols), None)
    year_col = next((cols[k] for k in ("year", "yr") if k in cols), None)
    val_col = next((cols[k] for k in ("value", "val", "data_value") if k in cols), None)
    prod_col = cols.get("product")
    ed_col = next((cols[k] for k in ("edition", "vintage", "aeo_year") if k in cols), None)
    case_col = next((cols[k] for k in ("case_name", "case", "scenario") if k in cols), None)

    if not all([series_col, year_col, val_col, prod_col]):
        log.warning("Retrospective CSV %s missing expected columns (have %s)", path, list(raw.columns))
        return None

    df = raw.copy()
    df["_series"] = df[series_col].astype(str).str.strip()
    df = df[df["_series"].isin(_RETRO_SERIES_MAP)].copy()
    if df.empty:
        return None

    df["variable"] = df["_series"].map(lambda s: _RETRO_SERIES_MAP[s][0])
    df["unit"] = df["_series"].map(lambda s: _RETRO_SERIES_MAP[s][1])
    df["product"] = df[prod_col].astype(str).str.strip().str.upper()
    df["year"] = pd.to_numeric(df[year_col], errors="coerce")
    df["value"] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=["year", "value"]).copy()
    df["year"] = df["year"].astype("int64")
    df["value"] = df["value"].astype(float)
    df["region"] = cfg.get("eia", {}).get("aeo_xlsx", {}).get("region", "US")

    if ed_col is not None:
        ed_digits = df[ed_col].astype(str).str.extract(r"(\d{4})", expand=False)
        df["vintage"] = pd.to_numeric(ed_digits, errors="coerce")
    else:
        df["vintage"] = np.nan

    if case_col is not None:
        df["scenario"] = df[case_col].fillna("Reference").astype(str).str.strip()
    else:
        df["scenario"] = "Reference"

    df["source"] = np.where(
        df["product"] == "MER",
        "EIA_MER_RETROSPECTIVE",
        df["vintage"].map(lambda v: f"EIA_AEO{int(v)}" if pd.notna(v) else "EIA_AEO_RETROSPECTIVE"),
    )
    return df[["product", "vintage", "scenario", "region", "variable", "year", "value", "unit", "source"]]


def _latest_aeo_source(tidy: pd.DataFrame, cfg: dict[str, Any]) -> str | None:
    """Return the latest AEO `source` present in `tidy`, preferring `current_release`."""
    sources = sorted(tidy["source"].dropna().astype(str).unique())
    aeo_sources: list[tuple[int, str]] = []
    for src in sources:
        m = _AEO_SOURCE_RE.match(src)
        if m:
            aeo_sources.append((int(m.group(1)), src))
    if not aeo_sources:
        return None

    current_rel = cfg.get("eia", {}).get("current_release")
    if current_rel is not None:
        target_src = _vintage_source(current_rel)
        for _, src in aeo_sources:
            if src == target_src:
                return src

    aeo_sources.sort(key=lambda item: item[0])
    return aeo_sources[-1][1]


def _backtest_variables(df: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    """Core energy/capacity variables present in `df` for backtesting."""
    v = cfg.get("variables", {})
    candidates = [
        v.get("sales", "sales"),
        v.get("capacity", "capacity"),
        v.get("generation", "generation"),
        v.get("end_use_capacity", "end_use_capacity"),
    ]
    present = set(df["variable"].dropna().astype(str).unique())
    return [var for var in candidates if var and var in present]


def realised_series(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Extract realised (historical) values per region/variable/year.

    Priority:
    1. EIA Monthly Energy Review (`product == 'MER'`) actuals from
       `data/raw/eia/retrospective/dashappdata_allcases.csv` when available.
    2. Historical rows (up to the release year) of the latest AEO release in
       `tidy`, excluding `exploratory` and `interpolated` rows.
    """
    out_cols = ["region", "variable", "year", "value", "unit", "source"]

    retro = _load_retrospective(cfg)
    if retro is not None:
        mer = retro[retro["product"] == "MER"]
        if not mer.empty:
            realised = (
                mer.groupby(["region", "variable", "year", "unit", "source"], as_index=False)["value"]
                .median()
            )
            log.info("realised_series: loaded %d MER actual rows from retrospective CSV", len(realised))
            return realised[out_cols].sort_values(["region", "variable", "year"]).reset_index(drop=True)

    if tidy.empty:
        log.warning("realised_series: tidy table is empty")
        return pd.DataFrame(columns=out_cols)

    df = tidy.copy()
    for flag in ("exploratory", "interpolated"):
        if flag in df.columns and flag in OPTIONAL_COLUMNS:
            df = df[~df[flag].astype(bool)]

    vars_present = _backtest_variables(df, cfg)
    if vars_present:
        df = df[df["variable"].isin(vars_present)]

    latest_src = _latest_aeo_source(df, cfg)
    if latest_src is not None:
        m = _AEO_SOURCE_RE.match(latest_src)
        cutoff_year = int(m.group(1)) if m else int(df["year"].max())
        sub = df[(df["source"] == latest_src) & (df["year"] <= cutoff_year)]
        if sub.empty:
            sub = df[df["source"] == latest_src]
        log.info("realised_series: using %s up to year %d (%d raw rows)", latest_src, cutoff_year, len(sub))
    else:
        sub = df
        log.info("realised_series: no EIA_AEO* source found; using %d rows", len(sub))

    if sub.empty:
        return pd.DataFrame(columns=out_cols)

    realised = (
        sub.groupby(["region", "variable", "year", "unit", "source"], as_index=False)["value"]
        .median()
    )
    realised["year"] = realised["year"].astype("int64")
    realised["value"] = realised["value"].astype(float)
    return realised[out_cols].sort_values(["region", "variable", "year"]).reset_index(drop=True)


def _vintage_projections(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Extract AEO vintage projections matching `cfg['eia']['backtest_vintages']`
    from `dashappdata_allcases.csv` if present, otherwise from `tidy`.
    """
    out_cols = ["vintage", "region", "scenario", "variable", "year", "value", "unit", "source"]
    vintages_cfg = cfg.get("eia", {}).get("backtest_vintages") or []
    target_years = {_parse_vintage_year(v) for v in vintages_cfg}

    retro = _load_retrospective(cfg)
    if retro is not None:
        aeo = retro[(retro["product"] == "AEO") & retro["vintage"].notna()].copy()
        aeo["vintage"] = aeo["vintage"].astype("int64")
        if target_years:
            aeo = aeo[aeo["vintage"].isin(target_years)]
        # Backtest the Reference case only: the side cases (macro, price, oil-and-gas)
        # are alternative scenarios, not forecasts, and pooling them biases error stats.
        case = str(cfg.get("eia", {}).get("backtest_case", "REFERENCE")).upper()
        is_ref = aeo["scenario"].str.upper().eq(case)
        if is_ref.any():
            aeo = aeo[is_ref]
        # Keep projection years (year >= vintage)
        aeo = aeo[aeo["year"] >= aeo["vintage"]]
        if not aeo.empty:
            return aeo[out_cols].reset_index(drop=True)

    missing_cols = [c for c in TIDY_COLUMNS if c not in tidy.columns]
    if missing_cols or tidy.empty:
        return pd.DataFrame(columns=out_cols)

    vintage_map = {_vintage_source(v): _parse_vintage_year(v) for v in vintages_cfg}
    df = tidy.copy()
    df["vintage"] = df["source"].map(vintage_map)
    df = df[df["vintage"].notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    df["vintage"] = df["vintage"].astype("int64")
    df["year"] = df["year"].astype("int64")
    df["value"] = df["value"].astype(float)

    vars_present = _backtest_variables(df, cfg)
    if vars_present:
        df = df[df["variable"].isin(vars_present)]

    return df[out_cols].reset_index(drop=True)


def backtest_errors(tidy: pd.DataFrame, realised: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Per vintage x region x scenario x variable x lead time: error, % error, MAPE, bias.

    `lead_time = year - vintage`.
    - `error` = projected - realised
    - `pct_error` = error / |realised| * 100 (NaN when |realised| == 0)
    - `abs_pct_error` = |error| / |realised| * 100
    """
    cols = [
        "vintage", "region", "scenario", "variable", "lead_time", "n_obs",
        "error", "pct_error", "abs_error", "abs_pct_error", "mape", "bias",
    ]
    proj = _vintage_projections(tidy, cfg)
    if proj.empty or realised.empty:
        log.info("backtest_errors: no overlapping vintage projections and realised observations")
        return pd.DataFrame(columns=cols)

    merged = proj.merge(
        realised[["region", "variable", "year", "value"]].rename(columns={"value": "realised_value"}),
        on=["region", "variable", "year"],
        how="inner",
    )
    if merged.empty:
        log.info("backtest_errors: empty join between vintage projections and realised series")
        return pd.DataFrame(columns=cols)

    merged["lead_time"] = merged["year"].astype("int64") - merged["vintage"].astype("int64")
    merged["error"] = merged["value"] - merged["realised_value"]
    merged["abs_error"] = merged["error"].abs()

    denom = merged["realised_value"].abs()
    merged["pct_error"] = np.where(denom > 0, merged["error"] / denom * 100.0, np.nan)
    merged["abs_pct_error"] = np.where(denom > 0, merged["abs_error"] / denom * 100.0, np.nan)

    grouped = (
        merged.groupby(["vintage", "region", "scenario", "variable", "lead_time"], as_index=False)
        .agg(
            n_obs=("error", "count"),
            error=("error", "mean"),
            pct_error=("pct_error", "mean"),
            abs_error=("abs_error", "mean"),
            abs_pct_error=("abs_pct_error", "mean"),
            mape=("abs_pct_error", "mean"),
            bias=("error", "mean"),
        )
    )
    return grouped[cols].sort_values(["vintage", "region", "scenario", "variable", "lead_time"]).reset_index(drop=True)


def _central_levels(quantiles: list[float]) -> list[tuple[float, float, float]]:
    """Return `(nominal_level, q_low, q_high)` pairs from symmetric quantiles around 0.5."""
    qs = sorted(float(q) for q in quantiles)
    levels: list[tuple[float, float, float]] = []
    n = len(qs)
    for i in range(n // 2):
        q_lo = qs[i]
        q_hi = qs[n - 1 - i]
        if q_lo < 0.5 < q_hi:
            levels.append((round(q_hi - q_lo, 6), q_lo, q_hi))
    return levels


def _interval_hit_rate(pred: pd.DataFrame, realised: pd.DataFrame) -> float:
    """Share of `realised` rows falling inside `[lower, upper]` aligned on `(region, year, variable)`."""
    aligned = realised.merge(
        pred[["region", "year", "variable", "lower", "upper"]].drop_duplicates(
            subset=["region", "year", "variable"]
        ),
        on=["region", "year", "variable"],
        how="inner",
    )
    if aligned.empty:
        return float("nan")
    inside = (aligned["value"] >= aligned["lower"]) & (aligned["value"] <= aligned["upper"])
    return float(inside.mean())


def backtest_coverage(tidy: pd.DataFrame, realised: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Hold-out coverage of error-based intervals, leave-one-vintage-out.

    For each vintage v and each central level implied by cfg['monte_carlo']['quantiles']:
    the interval for v's projection at lead time h is
    [proj + q_lo(errors at h, other vintages), proj + q_hi(errors at h, other vintages)].
    Empirical coverage = share of v's realised values inside it. Using only the
    OTHER vintages keeps the check out-of-sample (in-sample quantiles would cover
    their own errors by construction). Lead times with fewer than 2 errors from
    other vintages are skipped. Also returns a pooled row (vintage = 0).
    """
    cols = ["vintage", "variable", "nominal_coverage", "empirical_coverage", "n_obs"]
    proj = _vintage_projections(tidy, cfg)
    if proj.empty or realised.empty:
        return pd.DataFrame(columns=cols)

    merged = proj.merge(
        realised[["region", "year", "variable", "value"]].rename(columns={"value": "realised_value"}),
        on=["region", "variable", "year"],
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame(columns=cols)

    merged["lead_time"] = merged["year"].astype("int64") - merged["vintage"].astype("int64")
    merged["error"] = merged["value"] - merged["realised_value"]

    quantiles = cfg.get("monte_carlo", {}).get("quantiles", [0.05, 0.50, 0.95])
    levels = _central_levels(quantiles)
    if not levels:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, Any]] = []
    for variable, var_df in merged.groupby("variable"):
        for nominal, q_lo, q_hi in levels:
            hits_all: list[bool] = []
            for vintage, v_df in var_df.groupby("vintage"):
                others = var_df[var_df["vintage"] != vintage]
                by_lt = others.groupby("lead_time")["error"]
                n_by_lt = by_lt.size()
                ok_lt = n_by_lt[n_by_lt >= 2].index
                test = v_df[v_df["lead_time"].isin(ok_lt)]
                if test.empty:
                    continue
                lo = test["value"] + test["lead_time"].map(by_lt.quantile(q_lo))
                hi = test["value"] + test["lead_time"].map(by_lt.quantile(q_hi))
                hits = ((test["realised_value"] >= lo) & (test["realised_value"] <= hi)).tolist()
                hits_all.extend(hits)
                rows.append({"vintage": int(vintage), "variable": variable, "nominal_coverage": float(nominal),
                             "empirical_coverage": float(np.mean(hits)), "n_obs": len(hits)})
            if hits_all:
                rows.append({"vintage": 0, "variable": variable, "nominal_coverage": float(nominal),
                             "empirical_coverage": float(np.mean(hits_all)), "n_obs": len(hits_all)})

    return pd.DataFrame(rows, columns=cols).sort_values(["vintage", "variable", "nominal_coverage"]).reset_index(drop=True)


def run_validation(tidy: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Entry point for the `validate` stage."""
    realised = realised_series(tidy, cfg)
    return {
        "realised": realised,
        "errors": backtest_errors(tidy, realised, cfg),
        "coverage": backtest_coverage(tidy, realised, cfg),
    }