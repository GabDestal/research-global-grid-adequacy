"""Core grid-adequacy metrics.

Formulas
--------
Peak demand        P(y) [GW]  = Sales(y) [TWh] / (8.76 * LF)
Reserve margin     IRM(y) [%] = (C(y) - P(y)) / P(y) * 100
DC load share      DC(y)  [%] = DC_TWh(y) / Sales(y) * 100
Margin erosion     share of new capacity (and of the base-year IRM buffer)
                   absorbed by DC demand growth between base and horizon year,
                   with DC ΔTWh -> ΔGW at LF_dc ~ 1.0 (flat load).

8.76 = 8760 h / 1000, i.e. converts TWh/yr to average GW.
All scalar functions also accept numpy arrays / pandas Series (vectorised).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

HOURS_PER_YEAR_THOUSANDS = 8.76  # TWh/yr -> GW average


def _check_lf(lf) -> None:
    arr = np.asarray(lf, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0) or np.any(arr > 1):
        raise ValueError(f"Load factor must be in (0, 1], got {lf!r}")


def twh_to_gw(energy_twh, lf):
    """Convert annual energy [TWh] to power [GW] at load factor `lf`."""
    _check_lf(lf)
    return energy_twh / (HOURS_PER_YEAR_THOUSANDS * lf)


def peak_demand_gw(sales_twh, lf):
    """P(y) = Sales / (8.76 * LF)  [GW]."""
    return twh_to_gw(sales_twh, lf)


def reserve_margin_pct(capacity_gw, peak_gw):
    """IRM(y) = (C - P) / P * 100  [%]."""
    peak = np.asarray(peak_gw, dtype=float)
    if np.any(peak <= 0):
        raise ValueError("Peak demand must be strictly positive")
    return (capacity_gw - peak_gw) / peak_gw * 100.0


def dc_share_pct(dc_twh, sales_twh):
    """DC load share = DC_TWh / Sales * 100  [%]."""
    sales = np.asarray(sales_twh, dtype=float)
    if np.any(sales <= 0):
        raise ValueError("Sales must be strictly positive")
    return dc_twh / sales_twh * 100.0


def margin_erosion(
    dc_twh_start: float,
    dc_twh_end: float,
    capacity_gw_start: float,
    capacity_gw_end: float,
    sales_twh_start: float,
    lf_system: float,
    lf_dc: float = 1.0,
) -> dict[str, float]:
    """How much of the adequacy buffer DC growth consumes between two years.

    Returns
    -------
    dict with
      dc_delta_gw              DC ΔTWh converted to GW at `lf_dc`
      capacity_delta_gw        C_end - C_start
      buffer_start_gw          C_start - P_start (headroom in the base year)
      erosion_of_additions_pct dc_delta_gw / capacity_delta_gw * 100
                               (>100 % => DC growth alone outpaces all new capacity;
                               NaN if capacity_delta_gw == 0)
      erosion_of_buffer_pct    dc_delta_gw / buffer_start_gw * 100
                               (NaN if buffer_start_gw <= 0)
    """
    dc_delta_gw = float(twh_to_gw(dc_twh_end - dc_twh_start, lf_dc))
    capacity_delta_gw = float(capacity_gw_end - capacity_gw_start)
    peak_start = float(peak_demand_gw(sales_twh_start, lf_system))
    buffer_start_gw = float(capacity_gw_start - peak_start)

    of_additions = dc_delta_gw / capacity_delta_gw * 100.0 if capacity_delta_gw != 0 else np.nan
    of_buffer = dc_delta_gw / buffer_start_gw * 100.0 if buffer_start_gw > 0 else np.nan

    return {
        "dc_delta_gw": dc_delta_gw,
        "capacity_delta_gw": capacity_delta_gw,
        "buffer_start_gw": buffer_start_gw,
        "erosion_of_additions_pct": float(of_additions),
        "erosion_of_buffer_pct": float(of_buffer),
    }


# ---------------------------------------------------------------------------
# Table-level runners (operate on the tidy long table)
# ---------------------------------------------------------------------------

KEYS = ["region", "scenario", "year"]


def to_wide(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Pivot the tidy table to one row per (region, scenario, year).

    Columns are renamed to `sales_twh`, `capacity_gw`, `dc_twh`. If several
    sources report the same cell, that is an error (resolve in processing).
    """
    v = cfg["variables"]
    rename = {v["sales"]: "sales_twh", v["capacity"]: "capacity_gw", v["dc_consumption"]: "dc_twh"}
    sub = tidy[tidy["variable"].isin(rename)]
    dupes = sub.duplicated(KEYS + ["variable"], keep=False)
    if dupes.any():
        raise ValueError(
            "Duplicate (region, scenario, year, variable) rows — pick one source in processing:\n"
            f"{sub[dupes]}"
        )
    wide = sub.pivot_table(index=KEYS, columns="variable", values="value", aggfunc="first")
    wide = wide.rename(columns=rename).reset_index()
    wide.columns.name = None
    for col in rename.values():
        if col not in wide:
            wide[col] = np.nan
    return wide


def compute_metrics(wide: pd.DataFrame, lf: float) -> pd.DataFrame:
    """Add peak_demand_gw, irm_pct, dc_share_pct columns (NaN where inputs missing)."""
    out = wide.copy()
    out["load_factor"] = lf
    out["peak_demand_gw"] = peak_demand_gw(out["sales_twh"], lf)
    valid_peak = out["peak_demand_gw"] > 0
    out["irm_pct"] = np.where(
        valid_peak,
        (out["capacity_gw"] - out["peak_demand_gw"]) / out["peak_demand_gw"].where(valid_peak) * 100.0,
        np.nan,
    )
    valid_sales = out["sales_twh"] > 0
    out["dc_share_pct"] = np.where(
        valid_sales, out["dc_twh"] / out["sales_twh"].where(valid_sales) * 100.0, np.nan
    )
    return out


def compute_erosion(wide: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Margin erosion per (region, scenario) between base_year and horizon_year."""
    y0, y1 = cfg["years"]["base_year"], cfg["years"]["horizon_year"]
    lf_sys = cfg["load_factor"]["baseline"]
    lf_dc = cfg["load_factor"]["data_center"]

    rows = []
    for (region, scenario), g in wide.groupby(["region", "scenario"]):
        g = g.set_index("year")
        if y0 not in g.index or y1 not in g.index:
            continue
        a, b = g.loc[y0], g.loc[y1]
        needed = [a["dc_twh"], b["dc_twh"], a["capacity_gw"], b["capacity_gw"], a["sales_twh"]]
        if any(pd.isna(x) for x in needed):
            continue
        res = margin_erosion(
            dc_twh_start=a["dc_twh"], dc_twh_end=b["dc_twh"],
            capacity_gw_start=a["capacity_gw"], capacity_gw_end=b["capacity_gw"],
            sales_twh_start=a["sales_twh"], lf_system=lf_sys, lf_dc=lf_dc,
        )
        rows.append({"region": region, "scenario": scenario, "base_year": y0, "horizon_year": y1, **res})
    return pd.DataFrame(rows)


def run_model(tidy: pd.DataFrame, cfg: dict[str, Any], lf: float | None = None) -> dict[str, pd.DataFrame]:
    """Full deterministic model at a single LF (defaults to config baseline)."""
    lf = cfg["load_factor"]["baseline"] if lf is None else lf
    _check_lf(lf)
    wide = to_wide(tidy, cfg)
    return {"metrics": compute_metrics(wide, lf), "erosion": compute_erosion(wide, cfg)}
