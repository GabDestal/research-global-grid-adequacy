"""Uncertainty quantification.

All parameters (LF range, number of draws, distributions, quantiles, seed)
come from config.yaml. Every random draw uses np.random.default_rng(cfg['seed']).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src import model
from src.data_processing import TIDY_COLUMNS
INTERVAL_COLUMNS = ["region", "year", "scenario", "grid_case", "scope", "lf_method", "margin_year", "metric"]


def _qname(q: float) -> str:
    return f"p{round(q * 100):d}"


def monte_carlo(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Monte Carlo over system LF, DC peak and the variable-renewable derating
    multiplier -> quantiles of irm_derated (every year) and erosion (horizon years).

    Draw k (independent uniforms, cfg['monte_carlo']):
      LF_k = LF_row + h * (2 v_k - 1), v_k ~ U(0, 1), h = load_factor.half_width
             (LF_row = calibrated LF of the region / grid case; one v per draw for all rows)
             rows with lf_method = assumed: LF_k = lo + v_k * (hi - lo), [lo, hi] = load_factor.range
      u_k  ~ U(0, 1);  DCpeak_k(y) = low(y) + u_k * (high(y) - low(y))
             (one u per draw for every year: the DC peak sits at the same
             position in its band at the base and horizon years)
      m_k  ~ U(mult.low, mult.high);  F_k = F_nonVRE + m_k * F_VRE
             (linear: no VRE class reaches the cap of 1 within the range)
    P_k = D / (8.76 LF_k). Erosion draws with a non-positive buffer are NaN and
    excluded from the quantiles; `share_valid` reports the fraction kept.
    Grid and DC inputs are otherwise held at their scenario values.

    Metrics by scope (model.grid_scope):
      full        -> irm_derated (every year), erosion (horizon years)
      demand_only -> dc_share (no sampled input: p5 = p50 = p95 = deterministic value)
                     and dc_peak_pct_peak = DCpeak_k / P_k * 100 (LF and DC-peak draws)
    no_grid rows are not reported.

    Returns long rows: INTERVAL_COLUMNS + p<q> for cfg quantiles + share_valid.
    """
    mc = cfg["monte_carlo"]
    n = int(mc["n_draws"])
    rng = np.random.default_rng(cfg["seed"])
    v = rng.uniform(0.0, 1.0, n)
    u = rng.uniform(0.0, 1.0, n)
    mult = rng.uniform(mc["renewable_derating_multiplier"]["low"], mc["renewable_derating_multiplier"]["high"], n)

    met = model.run_model(tidy, cfg)["metrics"]
    met = met[met["region"].isin(cfg["regions"])].reset_index(drop=True)

    hw = float(mc["load_factor"]["half_width"])
    lf = met["load_factor"].to_numpy(float)[:, None] + hw * (2.0 * v[None, :] - 1.0)
    # Assumed LF (no usable observed peak): LF ~ U(load_factor.range), same v draws.
    r_lo, r_hi = (float(x) for x in cfg["load_factor"]["range"])
    assumed = (met["lf_method"] == model.LF_ASSUMED).to_numpy()
    lf = np.where(assumed[:, None], r_lo + (r_hi - r_lo) * v[None, :], lf)
    finite = lf[np.isfinite(lf)]
    if len(finite):
        model._check_lf(finite)
    peak = met["demand_twh"].to_numpy(float)[:, None] / (model.HOURS_PER_YEAR_THOUSANDS * lf)
    firm = (met["firm_non_vre_gw"].to_numpy(float)[:, None]
            + met["firm_vre_gw"].to_numpy(float)[:, None] * mult[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        irm = np.where(peak > 0, (firm - peak) / peak * 100.0, np.nan)
    lo, hi = met["dc_peak_low_gw"].to_numpy(float), met["dc_peak_high_gw"].to_numpy(float)
    dcp = lo[:, None] + u[None, :] * (hi - lo)[:, None]

    ero = np.full_like(irm, np.nan)
    y0 = cfg["years"]["base_year"]
    horizons = set(cfg["erosion"]["horizon_years"])
    for _, g in met.groupby(model.GROUP):
        ym = int(g["margin_year"].iat[0])
        idx = dict(zip(g["year"], g.index))
        if y0 not in idx or ym not in idx:
            continue
        b, mg = idx[y0], idx[ym]
        buffer = firm[mg] - peak[mg]
        for y, i in idx.items():
            if y in horizons:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ero[i] = np.where(buffer > 0, (dcp[i] - dcp[b]) / buffer * 100.0, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        dc_pct = np.where(peak > 0, dcp / peak * 100.0, np.nan)
    dc_share = np.broadcast_to(met["dc_share"].to_numpy(float)[:, None], irm.shape)

    scope = met["scope"].to_numpy()
    full = scope == model.SCOPE_FULL
    demand_only = scope == model.SCOPE_DEMAND_ONLY
    qs = mc["quantiles"]
    rows = []
    for metric, arr, mask in (("irm_derated", irm, full),
                              ("erosion", ero, full & met["year"].isin(horizons).to_numpy()),
                              ("dc_share", dc_share, demand_only),
                              ("dc_peak_pct_peak", dc_pct, demand_only)):
        for i in np.flatnonzero(mask):
            valid = arr[i][np.isfinite(arr[i])]
            r = met.loc[i]
            rec = {"region": r["region"], "year": int(r["year"]), "scenario": r["scenario"],
                   "grid_case": r["grid_case"], "scope": r["scope"], "lf_method": r["lf_method"], "margin_year": int(r["margin_year"]),
                   "metric": metric}
            quant = np.quantile(valid, qs) if len(valid) else [np.nan] * len(qs)
            rec.update({_qname(q): float(v) for q, v in zip(qs, quant)})
            rec["share_valid"] = len(valid) / n
            rows.append(rec)
    cols = [*INTERVAL_COLUMNS, *[_qname(q) for q in qs], "share_valid"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["metric", "region", "scenario", "grid_case", "year"]).reset_index(drop=True)


def derating_sensitivity(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Deterministic one-at-a-time derating sensitivities, as irm_summary rows with
    leading columns case, vre_multiplier, class_override:
      - reference (multiplier 1, config classes);
      - wind/solar ELCC classes x each of capacity_derating.renewable_multipliers;
      - each class in capacity_derating.class_sensitivities set to each listed value.
    """
    d = cfg["capacity_derating"]
    runs = [("reference", 1.0, None)]
    runs += [(f"vre_x{m:g}", float(m), None) for m in d["renewable_multipliers"]]
    for cls, values in (d.get("class_sensitivities") or {}).items():
        runs += [(f"{cls}={val:g}", 1.0, {cls: float(val)}) for val in values]
    frames = []
    for case, mult, over in runs:
        summary = model.run_model(tidy, cfg, vre_multiplier=mult, class_overrides=over)["summary"]
        label = "" if not over else ", ".join(f"{k}={v:g}" for k, v in over.items())
        frames.append(summary.assign(case=case, vre_multiplier=mult, class_override=label))
    out = pd.concat(frames, ignore_index=True)
    return out[["case", "vre_multiplier", "class_override", *model.SUMMARY_COLUMNS]]


def lf_sensitivity(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Deterministic LF sweep -> IRM band, centred on each row's own LF.

    The model is run once with the configured LF method. Each row is then swept
    over cfg['load_factor']['sensitivity_steps'] evenly spaced LF values:
      - lf_method = calibrated: LF_row +/- monte_carlo.load_factor.half_width
        (the same band the Monte Carlo draws from);
      - lf_method = assumed (no observed peak, e.g. Europe): cfg['load_factor']['range'].
    Peak = D / (8.76 * LF) and IRM = (F - P) / P * 100 are recomputed for each value,
    so the band always contains the baseline IRM. Rows without firm capacity
    (demand_only scope) stay NaN. Returns per (region, scenario, year), median
    across grid cases: irm_min, irm_baseline, irm_max.
    """
    cols = ["region", "scenario", "year", "irm_min", "irm_baseline", "irm_max"]
    lf_cfg = cfg["load_factor"]
    steps = int(lf_cfg["sensitivity_steps"])
    hw = float(cfg["monte_carlo"]["load_factor"]["half_width"])
    r_lo, r_hi = (float(x) for x in lf_cfg["range"])

    met = model.run_model(tidy, cfg)["metrics"]
    if met.empty:
        return pd.DataFrame(columns=cols)
    lf0 = met["load_factor"].to_numpy(float)
    assumed = (met["lf_method"] == "assumed").to_numpy()
    t = np.linspace(0.0, 1.0, steps)[None, :]
    lf_grid = np.where(assumed[:, None], r_lo + t * (r_hi - r_lo), (lf0 - hw)[:, None] + t * (2.0 * hw))

    demand = met["demand_twh"].to_numpy(float)[:, None]
    firm = met["firm_capacity_gw"].to_numpy(float)[:, None]
    peak = demand / (8.76 * lf_grid)
    with np.errstate(invalid="ignore", divide="ignore"):
        irm = (firm - peak) / peak * 100.0

    sweep = met[["region", "scenario", "year"]].copy()
    grid_irm = pd.DataFrame(np.where(np.isfinite(irm), irm, np.nan))
    sweep["irm_min"] = grid_irm.min(axis=1).to_numpy()  # NaN rows (demand_only) stay NaN
    sweep["irm_max"] = grid_irm.max(axis=1).to_numpy()
    sweep["irm_baseline"] = met["irm_derated"].to_numpy(float)
    out = sweep.groupby(["region", "scenario", "year"], as_index=False)[["irm_min", "irm_baseline", "irm_max"]].median()
    return out[cols].sort_values(["region", "scenario", "year"]).reset_index(drop=True)


def project_dc_cagr(history: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Model 1: simple trend — CAGR fitted on historical DC TWh, extrapolated to
    cfg['years']['end']. Return tidy rows with source='model_cagr'.

    Also records residual spread (std of log-ratio / TWh residuals) in
    `out.attrs["residual_std"]`.
    """
    dc_var = cfg["variables"]["dc_consumption"]
    unit = cfg["units"]["energy"]
    end_year = int(cfg["years"]["end"])

    if history is None or history.empty:
        out = pd.DataFrame(columns=TIDY_COLUMNS)
        out.attrs["residual_std"] = 0.0
        return out

    sub = history[history["variable"] == dc_var].copy()
    if sub.empty:
        out = pd.DataFrame(columns=TIDY_COLUMNS)
        out.attrs["residual_std"] = 0.0
        return out

    rows: list[dict[str, Any]] = []
    residuals: list[float] = []

    for (region, scenario), g in sub.groupby(["region", "scenario"]):
        g = g.sort_values("year")
        years = g["year"].to_numpy(dtype=float)
        vals = g["value"].to_numpy(dtype=float)
        valid = (vals > 0) & np.isfinite(vals) & np.isfinite(years)
        years, vals = years[valid], vals[valid]
        if len(years) < 2:
            continue

        y_start, y_end = years[0], years[-1]
        span = y_end - y_start
        if span <= 0:
            continue

        cagr = (vals[-1] / vals[0]) ** (1.0 / span) - 1.0
        fitted = vals[0] * ((1.0 + cagr) ** (years - y_start))
        residuals.extend((vals - fitted).tolist())

        target_years = np.arange(int(y_start), end_year + 1, dtype=int)
        for ty in target_years:
            proj_val = float(vals[-1] * ((1.0 + cagr) ** (ty - y_end))) if ty > y_end else float(
                vals[0] * ((1.0 + cagr) ** (ty - y_start))
            )
            rows.append({
                "region": region,
                "year": int(ty),
                "scenario": scenario,
                "source": "model_cagr",
                "variable": dc_var,
                "value": proj_val,
                "unit": unit,
            })

    out = pd.DataFrame(rows, columns=TIDY_COLUMNS)
    if not out.empty:
        out["year"] = out["year"].astype("int64")
        out["value"] = out["value"].astype(float)
        out = out.sort_values(["region", "scenario", "year"]).reset_index(drop=True)
    out.attrs["residual_std"] = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0
    return out


def project_dc_official(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Model 2: official scenario values (IEA scenarios / AEO case), interpolated
    to annual resolution between published years. Return tidy rows with
    source='model_official'.

    Choice: log-linear interpolation is used when both bounding points are
    strictly positive (preserving constant compound growth rates between
    published scenario milestones), with linear interpolation fallback otherwise.
    """
    v = cfg["variables"]
    dc_vars = [v["dc_consumption"], v["dc_capacity"]]
    start_year = int(cfg["years"]["start"])
    end_year = int(cfg["years"]["end"])

    if tidy is None or tidy.empty:
        return pd.DataFrame(columns=TIDY_COLUMNS)

    sub = tidy[tidy["variable"].isin(dc_vars)].copy()
    if sub.empty:
        return pd.DataFrame(columns=TIDY_COLUMNS)

    rows: list[dict[str, Any]] = []
    for (region, scenario, variable, unit), g in sub.groupby(["region", "scenario", "variable", "unit"]):
        g_yr = g.groupby("year", as_index=False)["value"].median().sort_values("year")
        pub_years = g_yr["year"].to_numpy(dtype=float)
        pub_vals = g_yr["value"].to_numpy(dtype=float)
        if len(pub_years) == 0:
            continue

        lo_y = max(start_year, int(pub_years.min()))
        hi_y = min(end_year, int(pub_years.max()))
        if lo_y > hi_y:
            continue

        annual_years = np.arange(lo_y, hi_y + 1, dtype=float)
        if len(pub_years) == 1:
            interp_vals = np.full_like(annual_years, pub_vals[0], dtype=float)
        elif np.all(pub_vals > 0):
            interp_vals = np.exp(np.interp(annual_years, pub_years, np.log(pub_vals)))
        else:
            interp_vals = np.interp(annual_years, pub_years, pub_vals)

        for yr, val in zip(annual_years.astype(int), interp_vals.astype(float)):
            rows.append({
                "region": region,
                "year": int(yr),
                "scenario": scenario,
                "source": "model_official",
                "variable": variable,
                "value": float(val),
                "unit": unit,
            })

    out = pd.DataFrame(rows, columns=TIDY_COLUMNS)
    if not out.empty:
        out["year"] = out["year"].astype("int64")
        out["value"] = out["value"].astype(float)
        out = out.sort_values(["region", "scenario", "variable", "year"]).reset_index(drop=True)
    return out


def scenario_bands(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Envelope across cfg['scenarios']['iea'] per region/year (min/max/Base) for
    IRM and DC share.
    """
    iea_scens = list(cfg.get("scenarios", {}).get("iea") or [])
    base_scen = str(cfg.get("scenarios", {}).get("default", iea_scens[0] if iea_scens else "Base"))
    regions = list(cfg.get("regions") or [])

    met = model.run_model(tidy, cfg)["metrics"]
    if regions:
        met = met[met["region"].isin(regions)]
    if iea_scens:
        met = met[met["scenario"].isin(iea_scens)]
    if met.empty:
        return pd.DataFrame(
            columns=[
                "region", "year", "metric",
                "min_value", "max_value", "base_value",
            ]
        )

    out_rows: list[dict[str, Any]] = []
    for metric_col in ("irm_derated", "dc_share"):
        sub = met[met[metric_col].notna()]
        if sub.empty:
            continue
        env = (
            sub.groupby(["region", "year"], as_index=False)[metric_col]
            .agg(min_value="min", max_value="max")
        )
        base_df = (
            sub[sub["scenario"] == base_scen]
            .groupby(["region", "year"], as_index=False)[metric_col]
            .median()
            .rename(columns={metric_col: "base_value"})
        )
        merged = env.merge(base_df, on=["region", "year"], how="left")
        merged["metric"] = metric_col
        out_rows.append(merged[["region", "year", "metric", "min_value", "max_value", "base_value"]])

    if not out_rows:
        return pd.DataFrame(
            columns=["region", "year", "metric", "min_value", "max_value", "base_value"]
        )

    out = pd.concat(out_rows, ignore_index=True)
    return out.sort_values(["metric", "region", "year"]).reset_index(drop=True)


def interval_coverage(predicted: pd.DataFrame, realised: pd.DataFrame, level: float) -> float:
    """Empirical coverage: share of realised values inside the `level` interval.

    Expected input columns: predicted[lower, upper] aligned on (region, year,
    variable) with realised[value]. Nominal vs empirical coverage goes in the
    validation report.
    """
    if not (0.0 < float(level) < 1.0):
        raise ValueError(f"Interval level must be in (0, 1), got {level!r}")

    req_pred = {"region", "year", "variable", "lower", "upper"}
    req_real = {"region", "year", "variable", "value"}
    missing_pred = req_pred - set(predicted.columns)
    missing_real = req_real - set(realised.columns)
    if missing_pred:
        raise KeyError(f"predicted missing required columns: {sorted(missing_pred)}")
    if missing_real:
        raise KeyError(f"realised missing required columns: {sorted(missing_real)}")

    if predicted.empty or realised.empty:
        return float("nan")

    pred_dedup = predicted[["region", "year", "variable", "lower", "upper"]].drop_duplicates(
        subset=["region", "year", "variable"]
    )
    aligned = realised.merge(pred_dedup, on=["region", "year", "variable"], how="inner")
    if aligned.empty:
        return float("nan")

    valid = aligned["value"].notna() & aligned["lower"].notna() & aligned["upper"].notna()
    if not valid.any():
        return float("nan")

    inside = (
        (aligned.loc[valid, "value"] >= aligned.loc[valid, "lower"])
        & (aligned.loc[valid, "value"] <= aligned.loc[valid, "upper"])
    )
    return float(inside.mean())


def run_uncertainty(tidy: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Entry point for the `uncertainty` stage."""
    return {
        "erosion_intervals": monte_carlo(tidy, cfg),
        "derating_sensitivity": derating_sensitivity(tidy, cfg),
        "lf_sensitivity": lf_sensitivity(tidy, cfg),
        "scenario_bands": scenario_bands(tidy, cfg),
    }