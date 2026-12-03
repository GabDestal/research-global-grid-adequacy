"""Core grid-adequacy metrics.

Formulas
--------
Peak demand          P(y) [GW]   = D(y) [TWh] / (8.76 * LF)
                     D = generation or sales (config demand_basis)
Load factor          LF = D(y_c) / (8.76 * observed_peak(y_c)), calibrated once per
                     (region, grid case) at the first configured year y_c with data;
                     without a usable observed peak, LF = load_factor.baseline (assumed)
Perimeter            demand_basis == generation: AEO end-use capacity (EGC000:ha_*)
                     is added to nameplate and firm capacity
Firm capacity        F(y) [GW]   = sum_tech C_tech(y) * ELCC(class(tech))
                                   (PJM 2028/29 class ratings; variable-renewable
                                   classes optionally scaled by a multiplier m)
Reserve margin       IRM_nameplate(y) [%] = (C(y) - P(y)) / P(y) * 100
                     IRM_derated(y)   [%] = (F(y) - P(y)) / P(y) * 100
DC load share        DC(y) [%]   = DC_TWh(y) / D(y) * 100
DC peak band         low  = DC_TWh / 8.76            (average load)
                     high = IEA installed DC GW      (full coincidence)
Margin erosion       E(y) [%]    = (DCpeak(y) - DCpeak(y0)) / (F(m) - P(m)) * 100
                     y0 = base year, m = margin year (per grid source); NaN if F(m) <= P(m).
DC peak % of peak    DCpeak_band(y) / P(y) * 100, band = low / high  (every scope)

Scope (per region / grid case): full = capacity data (all metrics); demand_only =
demand but no capacity (IRM, firm capacity and erosion stay NaN); no_grid = neither.

8.76 = 8760 h / 1000, i.e. converts TWh/yr to average GW.
All scalar functions also accept numpy arrays / pandas Series (vectorised).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils import get_logger

log = get_logger("model")
_WARNED: set[tuple[str, ...]] = set()  # log each missing-peak warning once per process

HOURS_PER_YEAR_THOUSANDS = 8.76  # TWh/yr -> GW average


def _check_lf(lf) -> None:
    arr = np.asarray(lf, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0) or np.any(arr > 1):
        raise ValueError(f"Load factor must be in (0, 1], got {lf!r}")


def twh_to_gw(energy_twh, lf):
    """Convert annual energy [TWh] to power [GW] at load factor `lf`."""
    _check_lf(lf)
    return energy_twh / (HOURS_PER_YEAR_THOUSANDS * lf)


def peak_demand_gw(demand_twh, lf):
    """P(y) = D / (8.76 * LF)  [GW]."""
    return twh_to_gw(demand_twh, lf)


def reserve_margin_pct(capacity_gw, peak_gw):
    """IRM(y) = (C - P) / P * 100  [%]. Works for nameplate or firm capacity."""
    peak = np.asarray(peak_gw, dtype=float)
    if np.any(peak <= 0):
        raise ValueError("Peak demand must be strictly positive")
    return (capacity_gw - peak_gw) / peak_gw * 100.0


def dc_share_pct(dc_twh, demand_twh):
    """DC load share = DC_TWh / D * 100  [%]."""
    demand = np.asarray(demand_twh, dtype=float)
    if np.any(demand <= 0):
        raise ValueError("Demand must be strictly positive")
    return dc_twh / demand_twh * 100.0


def dc_peak_low_gw(dc_twh):
    """Lower bound of the DC peak contribution: average load, DC_TWh / 8.76 [GW]."""
    return twh_to_gw(dc_twh, 1.0)


def erosion_pct(dc_peak_start_gw, dc_peak_end_gw, firm_capacity_gw_, peak_demand_gw_):
    """Share of the firm-capacity buffer (F - P at the margin year) used by DC peak growth [%].

    NaN where the buffer is <= 0 (no headroom to erode) or an input is NaN.
    """
    buffer = np.asarray(firm_capacity_gw_, dtype=float) - np.asarray(peak_demand_gw_, dtype=float)
    delta = np.asarray(dc_peak_end_gw, dtype=float) - np.asarray(dc_peak_start_gw, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(buffer > 0, delta / np.where(buffer > 0, buffer, np.nan) * 100.0, np.nan)
    return out if out.ndim else float(out)


# ---------------------------------------------------------------------------
# Derating
# ---------------------------------------------------------------------------

def tech_factors(cfg: dict[str, Any], vre_multiplier: float = 1.0,
                 class_overrides: dict[str, float] | None = None) -> dict[str, float]:
    """{tech: ELCC factor} from capacity_derating.classes and tech_class.

    `class_overrides` replaces class values (sensitivities). Variable-renewable
    classes are then multiplied by `vre_multiplier` (capped at 1).
    """
    d = cfg["capacity_derating"]
    classes = {**d["classes"], **(class_overrides or {})}
    unknown = set(class_overrides or {}) - set(d["classes"])
    if unknown:
        raise KeyError(f"class_overrides: unknown classes {sorted(unknown)}")
    vre = set(d["variable_renewable_classes"])
    out = {}
    for tech, cls in d["tech_class"].items():
        if cls not in classes:
            raise KeyError(f"capacity_derating.tech_class[{tech!r}] = {cls!r} is not a class")
        f = classes[cls]
        out[tech] = min(f * vre_multiplier, 1.0) if cls in vre else f
    return out


def vre_techs(cfg: dict[str, Any]) -> set[str]:
    """Technologies whose class is a variable-renewable class."""
    d = cfg["capacity_derating"]
    return {t for t, c in d["tech_class"].items() if c in d["variable_renewable_classes"]}


def tech_columns(columns, factors: dict[str, float]) -> dict[str, str]:
    """Map capacity_<block>_<tech>_gw columns to their tech key in `factors`.

    Raises if a capacity_*_gw column has no matching tech (no silent factor of 1).
    """
    out = {}
    for col in columns:
        if not (isinstance(col, str) and col.startswith("capacity_") and col.endswith("_gw")):
            continue
        matches = [t for t in factors if col.endswith(f"_{t}_gw")]
        if not matches:
            raise KeyError(f"No derating factor for capacity column {col!r}")
        out[col] = max(matches, key=len)
    return out


def firm_capacity_gw(wide: pd.DataFrame, factors: dict[str, float], techs: set[str] | None = None) -> pd.Series:
    """F = sum(tech_gw * factor) over capacity_<block>_<tech>_gw columns
    (restricted to `techs` if given). NaN for rows with no technology data."""
    cols = {c: t for c, t in tech_columns(wide.columns, factors).items() if techs is None or t in techs}
    if not cols:
        return pd.Series(np.nan, index=wide.index)
    weighted = pd.DataFrame({c: wide[c] * factors[t] for c, t in cols.items()}, index=wide.index)
    return weighted.sum(axis=1, min_count=1)


def nameplate_from_techs_gw(wide: pd.DataFrame, factors: dict[str, float]) -> pd.Series:
    """Sum of capacity_<block>_<tech>_gw columns (NaN for rows with no technology data)."""
    cols = list(tech_columns(wide.columns, factors))
    if not cols:
        return pd.Series(np.nan, index=wide.index)
    return wide[cols].sum(axis=1, min_count=1)


# ---------------------------------------------------------------------------
# Table-level runners (operate on the tidy long table)
# ---------------------------------------------------------------------------

KEYS = ["region", "scenario", "grid_case", "year"]
GROUP = ["region", "scenario", "grid_case"]
NO_CASE = "none"  # scenario / grid_case label when a region has no DC / grid data

SCOPE_FULL = "full"                # capacity + demand: every metric
SCOPE_DEMAND_ONLY = "demand_only"  # demand, no capacity: no IRM / firm capacity / erosion
SCOPE_NO_GRID = "no_grid"          # neither

# lf_method values. calibrated / assumed come from load_factor.method = calibrated
# (assumed = load_factor.baseline for grid cases without a usable observed peak);
# fixed = load_factor.method fixed; override = scalar lf passed to run_model.
LF_CALIBRATED, LF_ASSUMED, LF_FIXED, LF_OVERRIDE = "calibrated", "assumed", "fixed", "override"

SUMMARY_COLUMNS = [
    "region", "year", "scenario", "grid_case", "scope", "lf_method", "margin_year",
    "irm_nameplate", "irm_derated", "dc_share", "dc_peak_low_pct_peak", "dc_peak_high_pct_peak",
    "erosion_low", "erosion_high",
]


def demand_variable(cfg: dict[str, Any]) -> str:
    basis = cfg.get("demand_basis", "sales")
    if basis not in ("generation", "sales"):
        raise ValueError(f"demand_basis must be generation or sales, got {basis!r}")
    return cfg["variables"][basis]


def _pivot(sub: pd.DataFrame, key: str) -> pd.DataFrame:
    idx = ["region", "scenario", "year"]
    dupes = sub.duplicated(idx + ["variable"], keep=False)
    if dupes.any():
        raise ValueError(
            "Duplicate (region, scenario, year, variable) rows — pick one source in processing:\n"
            f"{sub[dupes]}"
        )
    wide = sub.pivot_table(index=idx, columns="variable", values="value", aggfunc="first").reset_index()
    wide.columns.name = None
    return wide.rename(columns={"scenario": key})


def assemble_panel(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """One row per (region, scenario, grid_case, year).

    Grid variables (generation, sales, capacity, capacity by tech) come from the
    grid case (AEO case or WEO scenario); DC variables (dc_consumption,
    dc_capacity) come from the DC scenario (IEA). Every DC scenario of a region
    is paired with every grid case of that region; a side with no data is
    labelled 'none'. `grid_source` is the source of the grid case's rows.
    Years outside cfg['years'] start..end are dropped.
    """
    v = cfg["variables"]
    grid_vars = [v["sales"], v["generation"], v["capacity"], v["end_use_capacity"]]
    is_tech = tidy["variable"].str.match(r"^capacity_.+_gw$")
    grid = tidy[tidy["variable"].isin(grid_vars) | is_tech]
    dc = tidy[tidy["variable"].isin([v["dc_consumption"], v["dc_capacity"]])]
    g = _pivot(grid, "grid_case") if len(grid) else pd.DataFrame(columns=["region", "grid_case", "year"])
    d = _pivot(dc, "scenario") if len(dc) else pd.DataFrame(columns=["region", "scenario", "year"])

    src = grid.groupby(["region", "scenario"])["source"].unique()
    multi = src[src.map(len) > 1]
    if len(multi):
        raise ValueError(f"Grid cases with rows from several sources: {multi.to_dict()}")
    grid_source = {k: s[0] for k, s in src.items()}

    pairs = []
    for region in sorted(set(g["region"]) | set(d["region"])):
        cases = sorted(set(g.loc[g["region"] == region, "grid_case"])) or [NO_CASE]
        scens = sorted(set(d.loc[d["region"] == region, "scenario"])) or [NO_CASE]
        pairs += [(region, s, c) for s in scens for c in cases]
    pairs = pd.DataFrame(pairs, columns=GROUP)
    pairs["grid_source"] = [grid_source.get((r, c), NO_CASE) for r, c in zip(pairs["region"], pairs["grid_case"])]

    left = pairs.merge(g, on=["region", "grid_case"], how="inner")
    right = pairs.merge(d, on=["region", "scenario"], how="inner")
    panel = left.merge(right, on=[*KEYS, "grid_source"], how="outer")
    panel["year"] = panel["year"].astype("int64")
    for col in (*grid_vars, v["dc_consumption"], v["dc_capacity"]):
        if col not in panel:
            panel[col] = np.nan
    panel = panel[panel["year"].between(cfg["years"]["start"], cfg["years"]["end"])]
    return panel.sort_values(KEYS).reset_index(drop=True)


def end_use_prefix(cfg: dict[str, Any]) -> str | None:
    """Column prefix of the AEO end-use capacity block (capacity_end_use_), if configured."""
    eu = cfg["eia"]["aeo_xlsx"]["tables"].get("aeotab9.xlsx", {}).get("end_use")
    return f"capacity_{eu['block']}_" if eu else None


def grid_scope(panel: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    """Scope of each row, set per (region, grid_case): full if the grid case has any
    total-capacity value, demand_only if it has demand but no capacity, else no_grid."""
    g = panel.groupby(["region", "grid_case"])
    has_cap = g[cfg["variables"]["capacity"]].transform(lambda s: s.notna().any()).astype(bool)
    has_dem = g[demand_variable(cfg)].transform(lambda s: s.notna().any()).astype(bool)
    return pd.Series(np.select([has_cap, has_dem], [SCOPE_FULL, SCOPE_DEMAND_ONLY], SCOPE_NO_GRID),
                     index=panel.index)


def calibrate_load_factors(panel: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """One LF per (region, grid_case): LF = D(y) / (8.76 * observed_peak(y)) for the first
    entry of cfg['load_factor']['observed_peaks'][region] whose year has demand data.

    Returns columns region, grid_case, load_factor, lf_year, lf_peak_gw, lf_method.
    Grid cases without a usable entry fall back to the assumed LF load_factor.baseline
    (lf_method = assumed, one warning); the others have lf_method = calibrated.
    """
    peaks = cfg["load_factor"].get("observed_peaks") or {}
    assumed = float(cfg["load_factor"]["baseline"])
    _check_lf(assumed)
    dv = demand_variable(cfg)
    missing = tuple(r for r in cfg["regions"] if not peaks.get(r))
    if missing and missing not in _WARNED:
        _WARNED.add(missing)
        log.warning("LF calibration: no observed peak in config for %s; using the assumed LF %.2f "
                    "(load_factor.baseline, lf_method = assumed)", list(missing), assumed)
    rows = []
    for (region, case), g in panel.groupby(["region", "grid_case"]):
        if case == NO_CASE:
            continue
        demand = g.dropna(subset=[dv]).groupby("year")[dv].first()
        hit = next((e for e in peaks.get(region) or [] if e["year"] in demand.index), None)
        if hit is None:
            if (region, case) not in _WARNED and peaks.get(region):  # regions with no peak at all: warned above
                _WARNED.add((region, case))
                log.warning("LF calibration: no observed peak with %s data for %s / %r (have years %s); "
                            "using the assumed LF %.2f", dv, region, case,
                            [e["year"] for e in peaks.get(region) or []], assumed)
            rows.append((region, case, assumed, np.nan, np.nan, LF_ASSUMED))
            continue
        lf = demand[hit["year"]] / (HOURS_PER_YEAR_THOUSANDS * hit["peak_gw"])
        _check_lf(lf)
        log.info("LF calibration %s / %r: %s %d = %.1f TWh, peak %.1f GW -> LF %.4f",
                 region, case, dv, hit["year"], demand[hit["year"]], hit["peak_gw"], lf)
        rows.append((region, case, lf, hit["year"], hit["peak_gw"], LF_CALIBRATED))
    return pd.DataFrame(rows, columns=["region", "grid_case", "load_factor", "lf_year", "lf_peak_gw", "lf_method"])


def compute_metrics(panel: pd.DataFrame, cfg: dict[str, Any], lf: float | None = None,
                    vre_multiplier: float = 1.0,
                    class_overrides: dict[str, float] | None = None) -> pd.DataFrame:
    """Add LF, peak demand, firm capacity (split VRE / non-VRE), nameplate and derated
    IRM, DC share and the DC peak band.

    lf: scalar LF for every row; None -> config (load_factor.method calibrated or fixed).
    Column lf_method: calibrated / assumed (calibrated method), fixed, or override (scalar lf).
    """
    v = cfg["variables"]
    factors = tech_factors(cfg, vre_multiplier, class_overrides)
    vre = vre_techs(cfg)
    tol = cfg["capacity_derating"]["sum_tolerance_gw"]
    method = cfg["dc_load"]["dc_peak_method"]
    if method not in ("low", "high", "both"):
        raise ValueError(f"dc_load.dc_peak_method must be low, high or both, got {method!r}")

    out = panel.copy()
    if lf is not None:
        _check_lf(lf)
        out["load_factor"] = float(lf)
        out["lf_method"] = LF_OVERRIDE
    elif cfg["load_factor"].get("method", "fixed") == "calibrated":
        out = out.merge(calibrate_load_factors(out, cfg), on=["region", "grid_case"], how="left")
    elif cfg["load_factor"]["method"] == "fixed":
        out["load_factor"] = float(cfg["load_factor"]["baseline"])
        out["lf_method"] = LF_FIXED
    else:
        raise ValueError(f"load_factor.method must be calibrated or fixed, got {cfg['load_factor']['method']!r}")
    lfs = out["load_factor"].dropna()
    if len(lfs):
        _check_lf(lfs.to_numpy())

    # perimeter: end-use capacity only with the generation basis
    prefix = end_use_prefix(cfg)
    eu_cols = [c for c in out.columns if prefix and c.startswith(prefix)]
    include_eu = cfg.get("demand_basis") == "generation"
    if not include_eu:
        out = out.drop(columns=eu_cols)
    techs_main = out.drop(columns=eu_cols, errors="ignore")
    tech_sum = nameplate_from_techs_gw(techs_main, factors)
    cap_main = out[v["capacity"]]
    bad = (tech_sum - cap_main).abs() > tol
    if bad.any():
        raise ValueError(
            f"Sum of capacity by technology differs from total capacity by > {tol} GW:\n"
            f"{out.loc[bad, KEYS].assign(tech_sum=tech_sum[bad], capacity=cap_main[bad])}"
        )
    cap = cap_main + out[v["end_use_capacity"]].fillna(0.0) if include_eu else cap_main

    demand = out[demand_variable(cfg)]
    out["demand_twh"] = demand
    out["nameplate_capacity_gw"] = cap
    out["peak_demand_gw"] = demand / (HOURS_PER_YEAR_THOUSANDS * out["load_factor"])
    out["firm_capacity_gw"] = firm_capacity_gw(out, factors)
    all_techs = set(factors)
    out["firm_vre_gw"] = firm_capacity_gw(out, factors, vre).fillna(0.0).where(out["firm_capacity_gw"].notna())
    out["firm_non_vre_gw"] = firm_capacity_gw(out, factors, all_techs - vre).fillna(0.0).where(
        out["firm_capacity_gw"].notna())

    peak = out["peak_demand_gw"].where(out["peak_demand_gw"] > 0)
    out["irm_nameplate"] = (cap - peak) / peak * 100.0
    out["irm_derated"] = (out["firm_capacity_gw"] - peak) / peak * 100.0
    out["dc_share"] = out[v["dc_consumption"]] / demand.where(demand > 0) * 100.0
    out["dc_peak_low_gw"] = dc_peak_low_gw(out[v["dc_consumption"]]) if method in ("low", "both") else np.nan
    out["dc_peak_high_gw"] = out[v["dc_capacity"]] if method in ("high", "both") else np.nan

    # DC peak band as a share of system peak (every scope; NaN without LF or demand).
    out["scope"] = grid_scope(out, cfg)
    for band in ("low", "high"):
        out[f"dc_peak_{band}_pct_peak"] = out[f"dc_peak_{band}_gw"] / peak * 100.0
    return out


def sanity_checks(metrics: pd.DataFrame, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate cfg['sanity_checks'] on the metrics panel and log each (WARNING if it fails).
    Never raises: these are plausibility checks on real data, not unit tests."""
    results = []
    for chk in cfg.get("sanity_checks") or []:
        m = (metrics["region"] == chk["region"]) & (metrics["year"] == chk["year"])
        if chk.get("grid_source"):
            m &= metrics["grid_source"] == chk["grid_source"]
        vals = metrics.loc[m, chk["metric"]].dropna()
        ok = bool(len(vals)) and bool((vals >= chk["min"]).all())
        res = {**chk, "n": int(len(vals)), "min_value": float(vals.min()) if len(vals) else np.nan, "ok": ok}
        (log.info if ok else log.warning)(
            "sanity check %s: %s %s %d %s >= %s -> %s (min %.2f over %d rows)",
            "PASS" if ok else "FAIL", chk["region"], chk.get("grid_source", ""), chk["year"], chk["metric"],
            chk["min"], chk.get("note", ""), res["min_value"], res["n"])
        results.append(res)
    return results


def margin_year_for(grid_source: str, cfg: dict[str, Any]) -> int:
    """Margin year for a grid source: erosion.margin_year_by_grid_source, else
    erosion.margin_year, else years.base_year."""
    e = cfg["erosion"]
    by_src = e.get("margin_year_by_grid_source") or {}
    return int(by_src.get(grid_source) or e.get("margin_year") or cfg["years"]["base_year"])


def compute_erosion(metrics: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Add erosion_low / erosion_high [%] on the horizon-year rows (NaN elsewhere).

    E(y) = (DCpeak(y) - DCpeak(base)) / (F - P)(margin year) * 100, per
    (region, scenario, grid_case). Missing inputs give NaN.
    """
    y0 = cfg["years"]["base_year"]
    horizons = cfg["erosion"]["horizon_years"]

    out = metrics.copy()
    out["erosion_low"] = np.nan
    out["erosion_high"] = np.nan
    out["erosion_base_year"] = y0
    out["margin_year"] = out["grid_source"].map(lambda s: margin_year_for(s, cfg)).astype("int64")
    for _, g in out.groupby(GROUP):
        ym = int(g["margin_year"].iat[0])
        by_year = g.set_index("year")
        if y0 not in by_year.index or ym not in by_year.index:
            continue
        base, margin = by_year.loc[y0], by_year.loc[ym]
        for y in horizons:
            if y not in by_year.index:
                continue
            idx = g.index[g["year"] == y]
            for band in ("low", "high"):
                col = f"dc_peak_{band}_gw"
                out.loc[idx, f"erosion_{band}"] = erosion_pct(
                    base[col], by_year.loc[y, col], margin["firm_capacity_gw"], margin["peak_demand_gw"]
                )
    return out


def irm_summary(metrics: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Rows for cfg['regions'] with the reported columns (SUMMARY_COLUMNS).

    Units: irm_* and dc_share and erosion_* are percentages.
    """
    out = metrics[metrics["region"].isin(cfg["regions"])][SUMMARY_COLUMNS]
    return out.sort_values(["region", "scenario", "grid_case", "year"]).reset_index(drop=True)


def run_model(tidy: pd.DataFrame, cfg: dict[str, Any], lf: float | None = None,
              vre_multiplier: float = 1.0,
              class_overrides: dict[str, float] | None = None) -> dict[str, pd.DataFrame]:
    """Full deterministic model. LF: scalar override, else config (calibrated per
    region / grid case, or fixed baseline). vre_multiplier and class_overrides
    change the derating (sensitivities).

    Returns {'metrics': full panel with intermediate columns, 'summary': irm_summary rows}.
    """
    panel = assemble_panel(tidy, cfg)
    metrics = compute_erosion(compute_metrics(panel, cfg, lf, vre_multiplier, class_overrides), cfg)
    return {"metrics": metrics, "summary": irm_summary(metrics, cfg)}
