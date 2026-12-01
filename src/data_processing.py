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
# Optional trailing column: True for IEA '2035*' (exploratory) values.
OPTIONAL_COLUMNS = ["exploratory"]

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
    if cols != TIDY_COLUMNS and cols != TIDY_COLUMNS + OPTIONAL_COLUMNS:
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
    if "exploratory" in df:
        df["exploratory"] = df["exploratory"].astype(bool)
        return df[TIDY_COLUMNS + OPTIONAL_COLUMNS]
    return df[TIDY_COLUMNS]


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


def build_tidy_table(raw: dict[str, Any], cfg: dict[str, Any]) -> pd.DataFrame:
    """Concatenate EIA + IEA tidy frames, harmonise units, validate, write to paths.tidy_table."""
    frames = [process_eia(raw["eia"], cfg), process_iea(raw["iea"], cfg)]
    tidy = harmonise_units(pd.concat(frames, ignore_index=True))[TIDY_COLUMNS + OPTIONAL_COLUMNS]
    tidy["year"] = tidy["year"].astype("int64")
    tidy["exploratory"] = tidy["exploratory"].astype(bool)
    validate_tidy(tidy, cfg)
    out = resolve_path(cfg["paths"]["tidy_table"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tidy.to_parquet(out, index=False)
    log.info("Wrote tidy table (%d rows) to %s", len(tidy), out)
    return tidy
