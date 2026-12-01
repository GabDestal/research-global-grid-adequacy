"""Backtesting: older AEO vintages vs realised values.

Idea: each AEO vintage in cfg['eia']['backtest_vintages'] projected sales,
capacity and commercial consumption for years that have since been realised.
Compare those projections with the realised series (latest AEO historical
rows or EIA electricity data) to measure forecast error and bias, and check
whether our uncertainty intervals would have covered the realised values.
"""
from __future__ import annotations

from typing import Any

import pandas as pd


def realised_series(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Extract realised (historical) values per variable/year.

    TODO: decide the ground-truth source (historical rows of the latest AEO vs
    EIA-861 / Electric Power Annual) and document it in DATA_SOURCES.md.
    """
    raise NotImplementedError("realised_series: TODO")


def backtest_errors(tidy: pd.DataFrame, realised: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Per vintage x variable x lead time: error, % error, MAPE, bias.

    TODO: implement; lead time = target_year - vintage.
    """
    raise NotImplementedError("backtest_errors: TODO")


def backtest_coverage(tidy: pd.DataFrame, realised: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Nominal vs empirical coverage of intervals (uses uncertainty.interval_coverage)
    for each level in the central intervals implied by cfg['monte_carlo']['quantiles'].

    TODO: implement.
    """
    raise NotImplementedError("backtest_coverage: TODO")


def run_validation(tidy: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Entry point for the `validate` stage."""
    realised = realised_series(tidy, cfg)
    return {
        "errors": backtest_errors(tidy, realised, cfg),
        "coverage": backtest_coverage(tidy, realised, cfg),
    }
