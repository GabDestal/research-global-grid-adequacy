"""Figures (always with uncertainty bands where available). Saved to paths.figures."""
from __future__ import annotations

from typing import Any

import pandas as pd


def plot_irm_bands(metrics: pd.DataFrame, bands: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """IRM(y) per region: baseline line + LF-sensitivity band + MC predictive interval.

    TODO: implement with matplotlib (Agg backend), one panel per region,
    save PNG + SVG to cfg['paths']['figures'].
    """
    raise NotImplementedError("plot_irm_bands: TODO")


def plot_dc_share(metrics: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """DC load share % by region and scenario (scenario envelope shaded).

    TODO: implement.
    """
    raise NotImplementedError("plot_dc_share: TODO")


def plot_margin_erosion(erosion: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Bar chart: DC ΔGW vs capacity ΔGW 2023->2035 per region/scenario, with
    erosion % annotated and MC interval as error bars.

    TODO: implement.
    """
    raise NotImplementedError("plot_margin_erosion: TODO")


def plot_backtest(errors: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Past AEO vintages vs realised values (fan of vintages + realised line).

    TODO: implement.
    """
    raise NotImplementedError("plot_backtest: TODO")


def run_plots(results: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Entry point for the `plot` stage."""
    raise NotImplementedError("run_plots: TODO")
