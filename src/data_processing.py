"""Cleaning, unit harmonisation and assembly of the single tidy long table.

Target schema (one row per observation):
    region | year | scenario | source | variable | value | unit
Units after harmonisation: energy in TWh, power in GW.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import get_logger, resolve_path

log = get_logger("processing")

TIDY_COLUMNS = ["region", "year", "scenario", "source", "variable", "value", "unit"]
# Optional trailing flag columns, in this order:
#   exploratory  True for IEA '2035*' values and values derived from them
#   interpolated True for years filled by linear interpolation (WEO 2030)
OPTIONAL_COLUMNS = ["exploratory", "interpolated"]

# Multiplicative factors to the canonical unit
UNIT_FACTORS: dict[str, tuple[str, float]] = {
    "TWh": ("TWh", 1.0),
    "GWh": ("TWh", 1e-3),
    "MWh": ("TWh", 1e-6),
    "billion kWh": ("TWh", 1.0),   # EIA AEO convention
    "GW": ("GW", 1.0),
    "MW": ("GW", 1e-3),
    "%": ("%", 1.0),           # IEA DC load factor
    "ratio": ("ratio", 1.0),   # IEA PUE
}


def harmonise_units(df: pd.DataFrame) -> pd.DataFrame:
    """Convert `value`/`unit` to canonical TWh / GW. Unknown units raise."""
    unknown = set(df["unit"].unique()) - set(UNIT_FACTORS)
    if unknown:
        raise ValueError(f"Unknown units: {sorted(unknown)}")
    out = df.copy()
    factors = out["unit"].map(lambda u: UNIT_FACTORS[u][1])
    out["value"] = out["value"] * factors
    out["unit"] = out["unit"].map(lambda u: UNIT_FACTORS[u][0])
    return out


def validate_tidy(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Schema and unit checks on the tidy table. Returns df unchanged or raises ValueError.

    Checks: exact columns, dtypes, no nulls in keys, finite non-negative values,
    canonical units per variable, no duplicate keys.
    """
    errors: list[str] = []

    cols = list(df.columns)
    allowed = [TIDY_COLUMNS + OPTIONAL_COLUMNS[:i] for i in range(len(OPTIONAL_COLUMNS) + 1)]
    if cols not in allowed:
        raise ValueError(f"Columns must be {TIDY_COLUMNS} (+ optional {OPTIONAL_COLUMNS}), got {cols}")

    if df[TIDY_COLUMNS].isna().any().any():
        errors.append("null values present")
    if not pd.api.types.is_integer_dtype(df["year"]):
        errors.append("year must be integer")
    if not pd.api.types.is_numeric_dtype(df["value"]):
        errors.append("value must be numeric")
    elif (df["value"] < 0).any():
        errors.append("negative values present")

    if cfg is not None:
        v = cfg["variables"]
        expected_unit = {
            v["sales"]: cfg["units"]["energy"],
            v["generation"]: cfg["units"]["energy"],
            v["dc_consumption"]: cfg["units"]["energy"],
            v["capacity"]: cfg["units"]["power"],
            v["dc_capacity"]: cfg["units"]["power"],
        }
        for var, unit in expected_unit.items():
            bad = df[(df["variable"] == var) & (df["unit"] != unit)]
            if not bad.empty:
                errors.append(f"variable '{var}' must be in {unit}, found {sorted(bad['unit'].unique())}")

    key = ["region", "year", "scenario", "source", "variable"]
    if df.duplicated(key).any():
        errors.append("duplicate (region, year, scenario, source, variable) rows")

    if errors:
        raise ValueError("Tidy table validation failed: " + "; ".join(errors))
    return df


def load_tidy(path) -> pd.DataFrame:
    """Read a tidy table from .parquet or .csv and coerce dtypes."""
    path = resolve_path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    df["year"] = df["year"].astype("int64")
    df["value"] = df["value"].astype(float)
    present = [c for c in OPTIONAL_COLUMNS if c in df]
    for c in present:
        df[c] = df[c].astype(bool)
    return df[TIDY_COLUMNS + present]


def _to_canonical(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Rename loader variables to canonical names (cfg['variables']['from_loaders'])."""
    out = df.copy()
    out["variable"] = out["variable"].replace(cfg["variables"]["from_loaders"])
    return out


def process_eia(raw: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Loader output (`load_eia_aeo`) -> tidy rows with canonical names:
    total_sales_twh -> sales, total_capacity_gw -> capacity. Capacity by
    technology (capacity_<block>_<tech>_gw) and other rows pass through.
    """
    return _to_canonical(raw, cfg)


def process_iea(raw: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Loader output (`load_iea_annex`) -> tidy rows with canonical names:
    dc_consumption_total -> dc_consumption, dc_capacity_total -> dc_capacity.
    World and regional rows, and the `exploratory` flag, are kept.
    """
    return _to_canonical(raw, cfg)


def process_weo(raw: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Loader output (`load_iea_weo`) -> tidy rows: total_generation_twh -> generation,
    total_capacity_gw -> capacity; capacity_weo_<tech>_gw pass through."""
    return _to_canonical(raw, cfg)


def scale_regional_dc(tidy: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Derive regional DC values for the target year (2035) from the anchor year (2030):

        regional(target) = regional(anchor) * World(target) / World(anchor)

    per IEA scenario and variable, for every (region, scenario) that has an
    anchor value but no target value and whose World ratio is available.
    New rows get source=cfg['dc_2035_scaling']['source'] and exploratory=True.
    Returns only the new rows.
    """
    sc = cfg["dc_2035_scaling"]
    ty, ay, world = sc["target_year"], sc["anchor_year"], sc["world_region"]
    d = tidy[tidy["variable"].isin(sc["variables"])]
    w = d[d["region"] == world].set_index(["scenario", "variable", "year"])["value"]
    if w.index.duplicated().any():
        raise ValueError(f"dc_2035_scaling: several {world} rows per (scenario, variable, year)")
    reg = d[d["region"] != world]
    have_target = set(map(tuple, reg.loc[reg["year"] == ty, ["region", "scenario", "variable"]].to_numpy()))
    rows = []
    for _, r in reg[reg["year"] == ay].iterrows():
        if (r["region"], r["scenario"], r["variable"]) in have_target:
            continue
        try:
            ratio = w[(r["scenario"], r["variable"], ty)] / w[(r["scenario"], r["variable"], ay)]
        except KeyError:
            log.warning("dc_2035_scaling: no %s %s ratio for scenario %r", world, r["variable"], r["scenario"])
            continue
        rows.append({**r.to_dict(), "year": ty, "value": r["value"] * ratio, "source": sc["source"],
                     "exploratory": True, "interpolated": False})
    out = pd.DataFrame(rows, columns=TIDY_COLUMNS + OPTIONAL_COLUMNS)
    log.info("dc_2035_scaling: %d derived %d rows (exploratory)", len(out), ty)
    return out


def build_tidy_table(raw: dict[str, Any], cfg: dict[str, Any]) -> pd.DataFrame:
    """Concatenate EIA + IEA (+ WEO) tidy frames, harmonise units, add derived regional
    DC 2035 rows, validate, write to paths.tidy_table."""
    frames = [process_eia(raw["eia"], cfg), process_iea(raw["iea"], cfg)]
    if raw.get("weo") is not None:
        frames.append(process_weo(raw["weo"], cfg))
    tidy = harmonise_units(pd.concat(frames, ignore_index=True))
    for c in OPTIONAL_COLUMNS:
        tidy[c] = tidy[c].fillna(False).astype(bool) if c in tidy else False
    tidy = tidy[TIDY_COLUMNS + OPTIONAL_COLUMNS]
    tidy = pd.concat([tidy, scale_regional_dc(tidy, cfg)], ignore_index=True)
    tidy["year"] = tidy["year"].astype("int64")
    for c in OPTIONAL_COLUMNS:
        tidy[c] = tidy[c].astype(bool)
    validate_tidy(tidy, cfg)
    out = resolve_path(cfg["paths"]["tidy_table"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tidy.to_parquet(out, index=False)
    log.info("Wrote tidy table (%d rows) to %s", len(tidy), out)
    return tidy
