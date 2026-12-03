"""Uncertainty quantification.

All parameters (LF range, number of draws, distributions, quantiles, seed)
come from config.yaml. Every random draw uses np.random.default_rng(cfg['seed']).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src import model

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
    """Deterministic LF sweep -> IRM band.

    Evaluate model.run_model on an evenly spaced grid of
    cfg['load_factor']['sensitivity_steps'] values over cfg['load_factor']['range']
    (0.55-0.65). Return per (region, scenario, year): irm_min, irm_baseline, irm_max.

    Note: higher LF -> lower peak -> higher IRM, so the band edges come from the
    range endpoints; still compute the full grid for plotting.

    TODO: implement.
    """
    raise NotImplementedError("lf_sensitivity: TODO")


def project_dc_cagr(history: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Model 1: simple trend — CAGR fitted on historical DC TWh, extrapolated to
    cfg['years']['end']. Return tidy rows with source='model_cagr'.

    TODO: implement; also return the fit residual spread for intervals.
    """
    raise NotImplementedError("project_dc_cagr: TODO")


def project_dc_official(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Model 2: official scenario values (IEA scenarios / AEO case), interpolated
    to annual resolution between published years. Return tidy rows with
    source='model_official'.

    TODO: implement (linear or log-linear interpolation — document choice).
    """
    raise NotImplementedError("project_dc_official: TODO")


def scenario_bands(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Envelope across cfg['scenarios']['iea'] per region/year (min/max/Base) for
    IRM and DC share.

    TODO: implement.
    """
    raise NotImplementedError("scenario_bands: TODO")


def interval_coverage(predicted: pd.DataFrame, realised: pd.DataFrame, level: float) -> float:
    """Empirical coverage: share of realised values inside the `level` interval.

    Expected input columns: predicted[lower, upper] aligned on (region, year,
    variable) with realised[value]. Nominal vs empirical coverage goes in the
    validation report.

    TODO: implement.
    """
    raise NotImplementedError("interval_coverage: TODO")


def run_uncertainty(tidy: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Entry point for the `uncertainty` stage (lf_sensitivity / scenario_bands still TODO)."""
    return {
        "erosion_intervals": monte_carlo(tidy, cfg),
        "derating_sensitivity": derating_sensitivity(tidy, cfg),
    }
