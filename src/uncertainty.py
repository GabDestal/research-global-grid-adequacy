"""Uncertainty quantification hooks.

All parameters (LF range, number of draws, distributions, interval levels, seed)
come from config.yaml. Every random draw uses np.random.default_rng(cfg['seed']).
"""
from __future__ import annotations

from typing import Any

import pandas as pd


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


def monte_carlo(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Monte Carlo over system LF and DC demand growth -> predictive intervals.

    For n = cfg['monte_carlo']['n_draws'] draws:
      - LF ~ cfg['monte_carlo']['load_factor'] distribution
      - DC growth multiplier ~ cfg['monte_carlo']['dc_growth'] (applied to DC ΔTWh
        relative to base_year; non-DC sales held at scenario values)
    Recompute peak, IRM, DC share and margin erosion per draw.
    Return quantiles at cfg['monte_carlo']['interval_levels'] (+ median), not just
    point estimates.

    TODO: implement; consider correlation between LF and DC share (flat DC load
    raises system LF as DC share grows) — document the assumption either way.
    """
    raise NotImplementedError("monte_carlo: TODO")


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
    """Entry point for the `uncertainty` stage."""
    return {
        "lf_sensitivity": lf_sensitivity(tidy, cfg),
        "monte_carlo": monte_carlo(tidy, cfg),
        "scenario_bands": scenario_bands(tidy, cfg),
    }
