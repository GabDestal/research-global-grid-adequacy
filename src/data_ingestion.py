"""Raw data acquisition.

- EIA Annual Energy Outlook tables downloaded as .xlsx into data/raw/eia/ (`load_eia_aeo`).
- IEA "Energy and AI" data annex .xlsx, downloaded manually into data/raw/iea/ (`load_iea_annex`).
- EIA AEO API v2 (key from `.env`: EIA_API_KEY), cached on disk: for backtest
  vintages, not wired in yet (`ingest_eia`).

Idempotency contract
--------------------
Every API response is saved to data/raw/eia/<name>.json. If that file exists the
fetch is skipped, unless `refresh=True`. With `offline=True` nothing is fetched
and a missing cache file is an error. Each saved file's retrieval time is
recorded in data/raw/<src>/_retrieval.json (picked up by run_metadata.json).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.data_processing import TIDY_COLUMNS
from src.utils import get_logger, resolve_path

log = get_logger("ingestion")


class OfflineCacheMiss(FileNotFoundError):
    """Raised in --offline mode when a required raw file is not cached."""


def _record_retrieval(raw_dir: Path, filename: str) -> None:
    manifest = raw_dir / "_retrieval.json"
    data = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    data[filename] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def cached_json(
    cache_file: Path,
    fetch: Callable[[], Any],
    *,
    refresh: bool = False,
    offline: bool = False,
) -> Any:
    """Return JSON from `cache_file`, calling `fetch()` and saving only when needed."""
    if cache_file.exists() and not refresh:
        log.info("cache hit: %s", cache_file.name)
        return json.loads(cache_file.read_text(encoding="utf-8"))
    if offline:
        raise OfflineCacheMiss(f"--offline set and no cached file at {cache_file}")
    log.info("fetching -> %s", cache_file.name)
    payload = fetch()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _record_retrieval(cache_file.parent, cache_file.name)
    return payload


def get_eia_api_key(cfg: dict[str, Any]) -> str:
    """Read the EIA key from the environment (loaded from .env by main.py)."""
    key = os.getenv(cfg["eia"]["api_key_env"])
    if not key:
        raise RuntimeError(
            f"{cfg['eia']['api_key_env']} not set. Copy .env.example to .env and add your key."
        )
    return key


def fetch_eia_table(table: str, release: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """Call EIA API v2 for one AEO table / release and return the raw JSON.

    TODO:
      - Build the route under cfg['eia']['api_base_url'] for `release`
        (confirm facet names for table id, scenario and region via the API's
        metadata endpoint before hard-wiring anything; put them in config.yaml).
      - Handle pagination (`offset`/`length`) and HTTP errors with retries.
      - Use requests with timeout=cfg['eia']['request_timeout_s'].
    """
    raise NotImplementedError("fetch_eia_table: TODO")


def ingest_eia(cfg: dict[str, Any], *, refresh: bool = False, offline: bool = False) -> dict[str, Any]:
    """Fetch (or load from cache) capacity, sales and commercial/DC tables for the
    current AEO release and every backtest vintage. Returns {name: raw_json}.

    Cache filenames: aeo{release}_{table_key}.json
    """
    raw_dir = resolve_path(cfg["paths"]["raw_eia"])
    releases = [cfg["eia"]["current_release"], *cfg["eia"]["backtest_vintages"]]
    out: dict[str, Any] = {}
    for release in releases:
        for key, table in cfg["eia"]["tables"].items():
            name = f"aeo{release}_{key}"
            out[name] = cached_json(
                raw_dir / f"{name}.json",
                lambda t=table, r=release: fetch_eia_table(t, r, cfg),
                refresh=refresh,
                offline=offline,
            )
    return out


# ---------------------------------------------------------------------------
# Manually downloaded spreadsheets (AEO .xlsx tables, IEA data annex)
#
# Loaders return the tidy schema (TIDY_COLUMNS) plus a boolean `exploratory`
# column (True for IEA '2035*' values, False everywhere else).
# ---------------------------------------------------------------------------

LOADER_COLUMNS = [*TIDY_COLUMNS, "exploratory"]


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing raw file {path}. See data/raw/README.md for the manual download step."
        )
    return path


def _read_sheet(path: Path, sheet: str) -> pd.DataFrame:
    """Whole sheet as an object frame, no header inference (0-based row/col positions)."""
    return pd.read_excel(_require(path), sheet_name=sheet, header=None, dtype=object)


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and not v.strip())


def convert_units(values: Any, raw_unit: str, unit: str, cfg: dict[str, Any]) -> Any:
    """Scale `values` from `raw_unit` to `unit` using cfg['units']['conversions']."""
    if raw_unit == unit:
        return values
    key = f"{raw_unit} -> {unit}"
    try:
        factor = cfg["units"]["conversions"][key]
    except KeyError:
        raise KeyError(f"No unit conversion '{key}' in config units.conversions") from None
    return values * factor


def quad_to_twh(quads: Any, cfg: dict[str, Any]) -> Any:
    """Quadrillion Btu -> TWh (factor from config, 293.07)."""
    return convert_units(quads, "quad Btu", "TWh", cfg)


# --- EIA AEO ---------------------------------------------------------------

def aeo_metadata(raw: pd.DataFrame, header_row: int) -> dict[str, str]:
    """Read Report / Scenario / Datekey labels from the block above the header row.

    Each label cell is followed on its row by its value(s); for 'Scenario' the
    first value is the id (e.g. 'cb2026') and the second its name.
    """
    meta: dict[str, str] = {}
    for _, row in raw.iloc[: header_row - 1].iterrows():
        cells = [c for c in row.tolist() if not _blank(c)]
        if len(cells) >= 2 and cells[0] in ("Report", "Scenario", "Datekey", "Release Date"):
            meta[cells[0]] = str(cells[1]).strip()
            if cells[0] == "Scenario" and len(cells) >= 3:
                meta["Scenario name"] = str(cells[2]).strip()
    return meta


def parse_aeo_sheet(raw: pd.DataFrame, header_row: int) -> pd.DataFrame:
    """Raw AEO sheet -> frame indexed by column-A key, one int column per year.

    `header_row` is the 1-based Excel row holding the years in cols C onward.
    The last header column (average annual change, e.g. '2025-2050') is dropped.
    Rows without a key (titles, notes, blank lines) are discarded.
    """
    header = raw.iloc[header_row - 1, 2:]
    header = header[~header.map(_blank)]
    year_cols = header.index[:-1]  # drop trailing CAGR column
    years = header.iloc[:-1]
    bad = [y for y in years if not (isinstance(y, (int, float)) and float(y).is_integer())]
    if bad or len(years) == 0:
        raise ValueError(f"AEO header row {header_row}: expected integer years in cols C.., got {bad}")

    body = raw.iloc[header_row:]
    keys = body.iloc[:, 0]
    body = body[~keys.map(_blank)]
    out = body.loc[:, year_cols].apply(pd.to_numeric, errors="coerce")
    out.columns = [int(y) for y in years]
    out.index = pd.Index(body.iloc[:, 0].astype(str).str.strip(), name="key")
    dupes = out.index[out.index.duplicated()].unique().tolist()
    if dupes:
        raise ValueError(f"Duplicate AEO row keys: {dupes}")
    return out


def select_aeo_rows(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Exact match on the column-A key. Missing keys or non-numeric cells raise."""
    missing = [k for k in keys if k not in table.index]
    if missing:
        raise KeyError(f"AEO row key(s) not found: {missing}")
    sel = table.loc[keys]
    if sel.isna().any().any():
        raise ValueError(f"Non-numeric values in AEO rows: {sel.index[sel.isna().any(axis=1)].tolist()}")
    return sel


def _aeo_to_tidy(values: pd.Series, *, region, scenario, source, variable, unit) -> pd.DataFrame:
    return pd.DataFrame({
        "region": region,
        "year": values.index.astype("int64"),
        "scenario": scenario,
        "source": source,
        "variable": variable,
        "value": values.to_numpy(dtype=float),
        "unit": unit,
        "exploratory": False,
    })


def load_eia_aeo(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load the AEO .xlsx tables listed in cfg['eia']['aeo_xlsx'] into tidy rows.

    `scenario` is the scenario name written in the workbook (not assumed), and
    `source` is 'EIA_AEO<year>' from the workbook's Report cell.
    """
    spec = cfg["eia"]["aeo_xlsx"]
    raw_dir = resolve_path(cfg["paths"]["raw_eia"])
    frames: list[pd.DataFrame] = []
    seen_meta: set[tuple[str, str]] = set()

    for filename, tspec in spec["tables"].items():
        raw = _read_sheet(raw_dir / filename, spec["sheet"])
        meta = aeo_metadata(raw, spec["header_row"])
        report = meta.get("Report", "")
        release = report.rsplit(" ", 1)[-1]
        if not release.isdigit():
            raise ValueError(f"{filename}: cannot read AEO release year from Report cell {report!r}")
        scenario = meta.get("Scenario name") or meta.get("Scenario")
        if not scenario:
            raise ValueError(f"{filename}: no Scenario cell above header row")
        seen_meta.add((release, scenario))
        source = f"EIA_AEO{release}"

        table = parse_aeo_sheet(raw, spec["header_row"])
        common = dict(region=spec["region"], scenario=scenario, source=source)

        rows = tspec.get("rows", {})
        for key, r in select_aeo_rows(table, list(rows)).iterrows():
            vals = convert_units(r, rows[key]["raw_unit"], rows[key]["unit"], cfg)
            frames.append(_aeo_to_tidy(vals, variable=rows[key]["variable"], unit=rows[key]["unit"], **common))

        breakdown = tspec.get("breakdown", {})
        if breakdown:
            prefix = list(breakdown)[0].split("_", 1)[0] + "_"
            unmapped = [k for k in table.index if k.startswith(prefix) and not k.endswith("_Total")
                        and k not in breakdown]
            if unmapped:
                log.warning("%s: %s rows not in breakdown config: %s", filename, prefix, unmapped)
            for key, r in select_aeo_rows(table, list(breakdown)).iterrows():
                frames.append(_aeo_to_tidy(r, variable=f"capacity_{breakdown[key]}_gw", unit="GW", **common))

        log.info("loaded %s (%s, scenario=%r, datekey=%s)", filename, source, scenario, meta.get("Datekey"))

    if len(seen_meta) > 1:
        raise ValueError(f"AEO files come from different releases/scenarios: {sorted(seen_meta)}")
    expected = cfg["scenarios"]["eia"]
    for _, scenario in seen_meta:
        if scenario not in expected:
            log.warning("AEO scenario %r is not in config scenarios.eia %s", scenario, expected)

    return pd.concat(frames, ignore_index=True)[LOADER_COLUMNS]


# --- IEA Energy and AI data annex -----------------------------------------

def _parse_year(v: Any) -> tuple[int, bool] | None:
    """2030 -> (2030, False); '2035*' -> (2035, True); anything else -> None."""
    year, star = None, False
    if isinstance(v, (int, float)) and not isinstance(v, bool) and not _blank(v) and float(v).is_integer():
        year = int(v)
    elif isinstance(v, str):
        s = v.strip()
        star = s.endswith("*")
        s = s.rstrip("*").strip()
        if s.isdigit():
            year = int(s)
    if year is not None and 1990 <= year <= 2100:
        return year, star
    return None


def _to_float(v: Any, where: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ValueError(f"Non-numeric value {v!r} at {where}") from None


def parse_iea_world(raw: pd.DataFrame, cfg: dict[str, Any], source: str) -> pd.DataFrame:
    """'World Data' sheet -> tidy rows (region='World').

    Scenario names sit on the row above the year row and span their year columns.
    Year columns left of the first scenario are history and are repeated under
    every scenario, so each scenario has its own base-year values.
    """
    icfg = cfg["iea"]
    scen_names = set(cfg["scenarios"]["iea"])

    scen_row = next(i for i in range(len(raw)) if scen_names & set(raw.iloc[i].dropna().astype(str)))
    year_row = scen_row + 1

    current: str | None = None
    columns: dict[int, tuple[int, bool, str | None]] = {}  # col -> (year, exploratory, scenario|None)
    for c in range(raw.shape[1]):
        s = raw.iat[scen_row, c]
        if not _blank(s):
            current = str(s).strip()
            if current not in scen_names:
                raise ValueError(f"Unknown IEA scenario {current!r} in World Data")
        y = _parse_year(raw.iat[year_row, c])
        if y is not None:
            columns[c] = (y[0], y[1], current)
    found = {sc for *_, sc in columns.values() if sc}
    if found != scen_names:
        raise ValueError(f"World Data scenarios {sorted(found)} != config {sorted(scen_names)}")

    label_col = min(columns) - 1
    records = []
    block = None
    it_prefix = ""
    for i in range(year_row + 1, len(raw)):
        label = raw.iat[i, label_col]
        if _blank(label):
            continue
        label = str(label).strip()
        has_values = any(not _blank(raw.iat[i, c]) for c in columns)
        if label in icfg["world_blocks"]:
            block, it_prefix = icfg["world_blocks"][label], ""
            continue
        if not has_values:
            continue  # footnote
        if block is None:
            raise ValueError(f"World Data row {i + 1} ({label!r}) before any block header")
        if label == "IT":
            it_prefix, seg = "it_", "total"
        elif label in icfg["segments"]:
            seg = icfg["segments"][label]
        else:
            raise ValueError(f"Unknown World Data row label {label!r} (row {i + 1})")
        variable = f"{block['stem']}_{it_prefix}{seg}"
        for c, (year, expl, scen) in columns.items():
            value = _to_float(raw.iat[i, c], f"World Data row {i + 1} col {c + 1}")
            for sc in ([scen] if scen else sorted(scen_names)):
                records.append(("World", year, sc, source, variable, value, block["unit"], expl))
    return pd.DataFrame(records, columns=LOADER_COLUMNS)


def parse_iea_regional(raw: pd.DataFrame, cfg: dict[str, Any], source: str) -> pd.DataFrame:
    """'Regional Data' sheet -> tidy rows for cfg['iea']['regions'] (Base case only).

    Each section repeats its scenario and year header rows. Only columns with a
    year in the latest year row are read, which drops the 0 / #REF! spacer column.
    """
    icfg = cfg["iea"]
    aliases = icfg.get("scenario_aliases", {})
    records = []
    columns: dict[int, int] = {}
    scenario = None
    block = None
    for i in range(len(raw)):
        row = raw.iloc[i]
        if _blank(row.iat[1]):  # year header rows have no label in col B
            years = {c: _parse_year(v) for c, v in row.items() if c > 1}
            years = {c: y for c, y in years.items() if y is not None}
            if len(years) >= 2:
                columns = {c: y for c, (y, _) in years.items()}
                continue
        cells = [str(v).strip() for v in row.tolist() if not _blank(v)]
        if not cells:
            continue
        if len(cells) == 1 and cells[0] in aliases:
            scenario = aliases[cells[0]]
            continue
        label = str(row.iat[1]).strip() if not _blank(row.iat[1]) else None
        if label in icfg["regional_blocks"]:
            block = icfg["regional_blocks"][label]
            continue
        if label not in icfg["regions"]:
            continue  # other regions, section titles
        if block is None or scenario is None or not columns:
            raise ValueError(f"Regional Data row {i + 1} ({label!r}) before its block/scenario/year headers")
        for c, year in columns.items():
            value = _to_float(row.iat[c], f"Regional Data row {i + 1} col {c + 1}")
            records.append((icfg["regions"][label], year, scenario, source, block["variable"],
                            value, block["unit"], False))
    return pd.DataFrame(records, columns=LOADER_COLUMNS)


def load_iea_annex(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load the IEA 'Energy and AI' data annex (World + Regional sheets) into tidy rows."""
    icfg = cfg["iea"]
    path = resolve_path(cfg["paths"]["raw_iea"]) / icfg["file"]
    world = parse_iea_world(_read_sheet(path, icfg["world_sheet"]), cfg, icfg["source_id"])
    regional = parse_iea_regional(_read_sheet(path, icfg["regional_sheet"]), cfg, icfg["source_id"])
    missing = set(icfg["regions"].values()) - set(regional["region"])
    if missing:
        raise ValueError(f"Regional Data: no rows for regions {sorted(missing)}")
    out = pd.concat([world, regional], ignore_index=True)
    out["year"] = out["year"].astype("int64")
    log.info("loaded %s: %d world rows, %d regional rows", icfg["file"], len(world), len(regional))
    return out


def ingest_all(cfg: dict[str, Any], *, refresh: bool = False, offline: bool = False) -> dict[str, Any]:
    """Entry point for the `ingest` stage: tidy frames from the downloaded spreadsheets.

    `refresh` / `offline` only matter for the API path (`ingest_eia`, backtest
    vintages), which is not wired in yet.
    """
    return {"eia": load_eia_aeo(cfg), "iea": load_iea_annex(cfg)}
