"""Raw data acquisition.

- EIA Annual Energy Outlook tables downloaded as .xlsx into data/raw/eia/ (`load_eia_aeo`).
- IEA "Energy and AI" data annex .xlsx, downloaded manually into data/raw/iea/ (`load_iea_annex`).
- IEA World Energy Outlook 2025 free dataset, downloaded manually into data/raw/iea_weo/ (`load_iea_weo`).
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


def _read_sheet(path: Path, sheet: str | None) -> pd.DataFrame:
    """Whole sheet as an object frame, no header inference (0-based row/col positions).

    `sheet=None` reads the workbook's only sheet (raises if there are several).
    """
    if sheet is None:
        names = pd.ExcelFile(_require(path)).sheet_names
        if len(names) != 1:
            raise ValueError(f"{path.name}: sheet not set in config and workbook has sheets {names}")
        sheet = names[0]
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


def check_capacity_totals(table: pd.DataFrame, tspec: dict[str, Any], tol: float, where: str) -> None:
    """Raise if block totals do not add up to the sector total, or a block's tech
    rows do not add up to its block total (|diff| > tol GW in any year)."""
    chk = tspec.get("total_check")
    if chk:
        total = select_aeo_rows(table, [chk["total"]]).iloc[0]
        parts = select_aeo_rows(table, chk["parts"]).sum()
        diff = (parts - total).abs()
        if (diff > tol).any():
            raise ValueError(
                f"{where}: {' + '.join(chk['parts'])} != {chk['total']} "
                f"(max |diff| {diff.max():.3f} GW in {int(diff.idxmax())}, tol {tol})"
            )
    bd = tspec.get("breakdown")
    if bd:
        for code, block in bd["blocks"].items():
            total_key = f"{bd['key_prefix']}{code}_Total"
            if total_key not in table.index:
                continue
            keys = [k for k in _breakdown_keys(bd, code) if k in table.index]
            diff = (select_aeo_rows(table, keys).sum() - table.loc[total_key]).abs()
            if (diff > tol).any():
                raise ValueError(
                    f"{where}: {block} tech rows do not sum to {total_key} "
                    f"(max |diff| {diff.max():.3f} GW, tol {tol}); a technology row is missing from config"
                )


def _breakdown_keys(bd: dict[str, Any], code: str) -> dict[str, str]:
    """{row key: tech} for one block code (e.g. 'ba')."""
    return {f"{bd['key_prefix']}{code}_{suffix}": tech for suffix, tech in bd["techs"].items()}


def load_aeo_case(case: dict[str, Any], cfg: dict[str, Any]) -> pd.DataFrame | None:
    """Load one AEO case (all tables) into tidy rows. Returns None if an optional
    case's files are absent.

    `scenario` is the case label from config; the workbook's own Scenario id must
    match `case['scenario_key']`. `source` is 'EIA_AEO<year>' from the Report cell.
    """
    spec = cfg["eia"]["aeo_xlsx"]
    case_dir = resolve_path(cfg["paths"]["raw_eia"]) / case["dir"]
    files = list(spec["tables"])
    missing = [f for f in files if not (case_dir / f).exists()]
    if missing:
        if case.get("required", False):
            raise FileNotFoundError(f"AEO case {case['label']!r}: missing {missing} in {case_dir}")
        log.warning("AEO case %r skipped: files not found in %s", case["label"], case_dir)
        return None

    tol = cfg["capacity_derating"]["sum_tolerance_gw"]
    frames: list[pd.DataFrame] = []
    releases: set[str] = set()
    tables: dict[str, pd.DataFrame] = {}
    for filename, tspec in spec["tables"].items():
        where = f"{case['dir']}/{filename}"
        raw = _read_sheet(case_dir / filename, case.get("sheet"))
        meta = aeo_metadata(raw, spec["header_row"])
        found_key = meta.get("Scenario")
        if case.get("scenario_key") is None:
            raise ValueError(
                f"AEO case {case['label']!r}: set scenario_key in config (workbook {where} says {found_key!r})"
            )
        if found_key != case["scenario_key"]:
            raise ValueError(
                f"{where}: workbook scenario {found_key!r} != config scenario_key {case['scenario_key']!r} "
                f"for case {case['label']!r}"
            )
        report = meta.get("Report", "")
        release = report.rsplit(" ", 1)[-1]
        if not release.isdigit():
            raise ValueError(f"{where}: cannot read AEO release year from Report cell {report!r}")
        releases.add(release)

        table = parse_aeo_sheet(raw, spec["header_row"])
        tables[filename] = table
        check_capacity_totals(table, tspec, tol, where)
        common = dict(region=spec["region"], scenario=case["label"], source=f"EIA_AEO{release}")

        rows = tspec.get("rows", {})
        for key, r in select_aeo_rows(table, list(rows)).iterrows():
            vals = convert_units(r, rows[key]["raw_unit"], rows[key]["unit"], cfg)
            frames.append(_aeo_to_tidy(vals, variable=rows[key]["variable"], unit=rows[key]["unit"], **common))

        bd = tspec.get("breakdown")
        if bd:
            for code, block in bd["blocks"].items():
                keys = _breakdown_keys(bd, code)
                present = [k for k in keys if k in table.index]
                block_prefix = f"{bd['key_prefix']}{code}_"
                unmapped = [k for k in table.index if k.startswith(block_prefix)
                            and not k.endswith("_Total") and k not in keys]
                if unmapped:
                    log.warning("%s: %s rows not in breakdown config: %s", where, block, unmapped)
                if not present:
                    raise KeyError(f"{where}: no {block} technology rows found ({block_prefix}*)")
                for key, r in select_aeo_rows(table, present).iterrows():
                    frames.append(_aeo_to_tidy(r, variable=f"capacity_{block}_{keys[key]}_gw", unit="GW", **common))

        eu = tspec.get("end_use")
        if eu:
            frames += end_use_frames(table, eu, common, tol, where)

        log.info("loaded %s (AEO%s, case=%r, scenario=%s %r)", where, release, case["label"],
                 found_key, meta.get("Scenario name"))

    if len(releases) > 1:
        raise ValueError(f"AEO case {case['label']!r}: files from different releases {sorted(releases)}")
    for filename, tspec in spec["tables"].items():
        for rs in tspec.get("renewable_split") or []:
            frames = apply_renewable_split(frames, tables, filename, rs, common, tol, f"{case['dir']}/{filename}")
    return pd.concat(frames, ignore_index=True)[LOADER_COLUMNS]


def end_use_frames(table: pd.DataFrame, eu: dict[str, Any], common: dict[str, Any], tol: float,
                   where: str) -> list[pd.DataFrame]:
    """End-use sector capacity (Table 9 EGC000:ha_*): capacity_<block>_<tech>_gw rows plus
    the block total as eu['variable']. Tech rows must sum to the total (|diff| <= tol GW)."""
    keys = {f"{eu['key_prefix']}{suffix}": tech for suffix, tech in eu["techs"].items()}
    techs = select_aeo_rows(table, list(keys))
    total = select_aeo_rows(table, [eu["total"]]).iloc[0]
    unmapped = [k for k in table.index if k.startswith(eu["key_prefix"]) and k != eu["total"] and k not in keys]
    if unmapped:
        log.warning("%s: end-use rows not in config: %s", where, unmapped)
    diff = (techs.sum() - total).abs()
    if (diff > tol).any():
        raise ValueError(f"{where}: end-use tech rows do not sum to {eu['total']} "
                         f"(max |diff| {diff.max():.3f} GW, tol {tol})")
    out = [_aeo_to_tidy(r, variable=f"capacity_{eu['block']}_{keys[k]}_gw", unit="GW", **common)
           for k, r in techs.iterrows()]
    out.append(_aeo_to_tidy(total, variable=eu["variable"], unit="GW", **common))
    return out


def apply_renewable_split(
    frames: list[pd.DataFrame],
    tables: dict[str, pd.DataFrame],
    filename: str,
    rs: dict[str, Any],
    common: dict[str, Any],
    tol: float,
    where: str,
) -> list[pd.DataFrame]:
    """Replace aggregate renewables capacity rows (Table 9) by the split by type (Table 16).

    Checks, every year, |diff| <= tol GW:
      - split rows sum to the Table 16 total (no type missing from config);
      - split rows sum to the Table 9 rows they replace (same perimeter).
    Emits capacity_<rs.block>_<tech>_gw and drops the rs.replaces.variables rows.
    """
    t16 = tables[filename]
    keys = {f"{rs['key_prefix']}{suffix}": tech for suffix, tech in rs["techs"].items()}
    split = select_aeo_rows(t16, list(keys))
    unmapped = [k for k in t16.index if k.startswith(rs["key_prefix"]) and k != rs["total"] and k not in keys]
    if unmapped:
        log.warning("%s: renewable rows not in config: %s", where, unmapped)

    rep = rs["replaces"]
    t9 = tables[rep["table"]]
    if list(t9.columns) != list(t16.columns):
        raise ValueError(f"{where}: years differ from {rep['table']}")
    split_sum = split.sum()
    checks = {
        rs["total"]: select_aeo_rows(t16, [rs["total"]]).iloc[0],
        " + ".join(rep["keys"]): select_aeo_rows(t9, rep["keys"]).sum(),
    }
    for label, ref in checks.items():
        diff = (split_sum - ref).abs()
        if (diff > tol).any():
            raise ValueError(
                f"{where}: renewables split sums to {split_sum[diff.idxmax()]:.3f} GW, {label} = "
                f"{ref[diff.idxmax()]:.3f} GW in {int(diff.idxmax())} (tol {tol})"
            )

    drop = set(rep["variables"])
    kept = [f for f in frames if f["variable"].iat[0] not in drop]
    for key, r in split.iterrows():
        kept.append(_aeo_to_tidy(r, variable=f"capacity_{rs['block']}_{keys[key]}_gw", unit="GW", **common))
    return kept


def load_eia_aeo(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load every configured AEO case (cfg['eia']['aeo_xlsx']['cases']) into tidy rows."""
    frames = [f for case in cfg["eia"]["aeo_xlsx"]["cases"] if (f := load_aeo_case(case, cfg)) is not None]
    out = pd.concat(frames, ignore_index=True)
    unknown = set(out["scenario"]) - set(cfg["scenarios"]["eia"])
    if unknown:
        log.warning("AEO case labels %s are not in config scenarios.eia", sorted(unknown))
    return out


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


# --- IEA World Energy Outlook free dataset ---------------------------------

WEO_COLUMNS = [*LOADER_COLUMNS, "interpolated"]


def interpolate_years(df: pd.DataFrame, targets: dict[int, tuple[int, int]]) -> pd.DataFrame:
    """Add linearly interpolated rows for missing target years, flagged interpolated=True.

    For each (region, scenario, source, variable, unit) series that has both
    anchor years y0 and y1 but not the target t:
        v(t) = v(y0) + (v(y1) - v(y0)) * (t - y0) / (y1 - y0)
    Existing target-year values are kept as published. `exploratory` is True if
    either anchor is exploratory.
    """
    out = df.copy()
    if "interpolated" not in out:
        out["interpolated"] = False
    key = ["region", "scenario", "source", "variable", "unit"]
    new = []
    for t, (y0, y1) in targets.items():
        t, y0, y1 = int(t), int(y0), int(y1)
        if not y0 < t < y1:
            raise ValueError(f"interpolation target {t} must lie strictly between {y0} and {y1}")
        for k, g in out.groupby(key, sort=False):
            by_year = g.set_index("year")
            if t in by_year.index or y0 not in by_year.index or y1 not in by_year.index:
                continue
            a, b = by_year.loc[y0], by_year.loc[y1]
            value = a["value"] + (b["value"] - a["value"]) * (t - y0) / (y1 - y0)
            new.append({**dict(zip(key, k)), "year": t, "value": value,
                        "exploratory": bool(a["exploratory"] or b["exploratory"]), "interpolated": True})
    if new:
        out = pd.concat([out, pd.DataFrame(new)], ignore_index=True)
    out["year"] = out["year"].astype("int64")
    out["interpolated"] = out["interpolated"].astype(bool)
    return out[WEO_COLUMNS]


def _weo_match(d: pd.DataFrame, match: dict[str, str]) -> pd.DataFrame:
    m = pd.Series(True, index=d.index)
    for col, val in match.items():
        m &= d[col] == val
    return d[m]


def _weo_check_unit(rows: pd.DataFrame, raw_unit: str, what: str) -> None:
    units = set(rows["unit"])
    if units - {raw_unit}:
        raise ValueError(f"WEO {what}: expected unit {raw_unit!r}, found {sorted(units)}")


def parse_weo(raw: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """WEO free dataset (long format) -> tidy rows: total_generation_twh,
    total_capacity_gw and capacity_weo_<tech>_gw, for the configured regions,
    scenarios and years, plus interpolated years. Column `interpolated` added.

    Capacity products are checked against the WEO Total (within
    total_tolerance_pct); total_capacity_gw is the sum of the mapped products
    (so the model's tech-sum check is exact), including those reported outside Total.
    If the file has no capacity rows and capacity.required is false, only
    generation is returned (demand-only scope in the model).
    """
    w = cfg["iea_weo"]
    cols = w["columns"]
    missing = [c for c in cols.values() if c not in raw.columns]
    if missing:
        raise KeyError(f"WEO file: missing columns {missing} (have {list(raw.columns)})")
    d = raw.rename(columns={v: k for k, v in cols.items()})[list(cols)].copy()
    for c in ("scenario", "category", "product", "flow", "unit", "region"):
        d[c] = d[c].astype(str).str.strip()
    d["year"] = pd.to_numeric(d["year"], errors="coerce")
    d["value"] = pd.to_numeric(d["value"], errors="coerce")

    d = d[d["region"].isin(w["regions"]) & d["year"].isin(w["years"])]
    d = d.assign(region=d["region"].map(w["regions"]))
    scen_map = w["scenarios"]
    hist = d[d["scenario"].isin(w.get("history_scenarios") or [])]
    proj = d[d["scenario"].isin(scen_map)]
    proj = proj.assign(scenario=proj["scenario"].map(scen_map))
    d = pd.concat([proj, *[hist.assign(scenario=s) for s in scen_map.values()]], ignore_index=True)
    if d.empty:
        raise ValueError("WEO file: no rows for the configured regions / scenarios / years (check labels)")
    d["year"] = d["year"].astype("int64")

    key = ["region", "scenario", "year"]
    records: list[pd.DataFrame] = []

    gspec = w["generation"]
    gen = _weo_match(d, gspec["match"])
    if gen.empty:
        raise ValueError(f"WEO: no generation rows for {gspec['match']}")
    _weo_check_unit(gen, gspec["raw_unit"], "generation")
    if gen.duplicated(key).any():
        raise ValueError(f"WEO generation: duplicate rows for {gspec['match']}:\n{gen[gen.duplicated(key, keep=False)]}")
    records.append(gen.assign(variable=gspec["variable"],
                              value=convert_units(gen["value"], gspec["raw_unit"], "TWh", cfg), unit="TWh"))

    cspec = w["capacity"]
    cap = _weo_match(d, cspec["match"])
    if cap.empty:
        if cspec.get("required", True):
            raise ValueError(f"WEO: no capacity rows for {cspec['match']}")
        log.info("WEO: no %s rows in the file; loading generation only (demand-only scope for %s)",
                 cspec["match"], sorted(set(d["region"])))
    else:
        records += _weo_capacity_records(cap, cspec, key, cfg)

    out = pd.concat(records, ignore_index=True)
    if out["value"].isna().any():
        raise ValueError(f"WEO: non-numeric values:\n{out[out['value'].isna()]}")
    out = out.assign(source=w["source_id"], exploratory=False, interpolated=False)[WEO_COLUMNS]
    targets = {int(t): tuple(v) for t, v in (w.get("interpolate") or {}).items()}
    return interpolate_years(out, targets)


def _weo_capacity_records(cap: pd.DataFrame, cspec: dict[str, Any], key: list[str],
                          cfg: dict[str, Any]) -> list[pd.DataFrame]:
    """WEO capacity rows -> capacity_weo_<tech>_gw and total_capacity_gw frames, after
    checking the mapped products against the WEO Total (total_tolerance_pct)."""
    _weo_check_unit(cap, cspec["raw_unit"], "capacity")
    total = cap[cap["product"] == cspec["total_product"]]
    if total.empty:
        raise ValueError(f"WEO capacity: no {cspec['total_product']!r} rows")
    total = convert_units(total.set_index(key)["value"], cspec["raw_unit"], "GW", cfg)
    parts = cap[cap["product"].isin(cspec["products"])].copy()
    if parts.duplicated([*key, "product"]).any():
        raise ValueError("WEO capacity: duplicate (region, scenario, year, product) rows")
    parts["tech"] = parts["product"].map(cspec["products"])
    parts["value"] = convert_units(parts["value"], cspec["raw_unit"], "GW", cfg)
    inside = parts[~parts["product"].isin(cspec.get("outside_total") or [])].groupby(key)["value"].sum()
    cmp = pd.concat({"total": total, "parts": inside}, axis=1)
    diff_pct = (cmp["parts"] - cmp["total"]).abs() / cmp["total"] * 100
    bad = diff_pct.isna() | (diff_pct > cspec["total_tolerance_pct"])
    if bad.any():
        raise ValueError(
            "WEO capacity: mapped products do not add up to the Total "
            f"(tol {cspec['total_tolerance_pct']} %); a product is missing from config:\n{cmp[bad]}"
        )
    return [parts.assign(variable="capacity_weo_" + parts["tech"] + "_gw", unit="GW"),
            parts.groupby(key, as_index=False)["value"].sum().assign(variable="total_capacity_gw", unit="GW")]


def load_iea_weo(cfg: dict[str, Any]) -> pd.DataFrame | None:
    """Read every cfg['iea_weo']['file_glob'] file in paths.raw_iea_weo and parse it.

    Returns None (with a warning) when no file is present and the dataset is optional.
    """
    w = cfg["iea_weo"]
    folder = resolve_path(cfg["paths"]["raw_iea_weo"])
    files = sorted(folder.glob(w["file_glob"])) if folder.exists() else []
    if not files:
        if w.get("required", False):
            raise FileNotFoundError(f"No WEO files matching {w['file_glob']!r} in {folder}")
        log.warning("WEO dataset skipped: no %s in %s (no generation data for Europe / CN)",
                    w["file_glob"], folder)
        return None
    raw = pd.concat(
        [pd.read_excel(f, dtype=object) if f.suffix in (".xlsx", ".xls") else pd.read_csv(f, low_memory=False)
         for f in files],
        ignore_index=True,
    )
    out = parse_weo(raw, cfg)
    log.info("loaded WEO (%s): %d rows from %s", w["source_id"], len(out), [f.name for f in files])
    return out


def ingest_all(cfg: dict[str, Any], *, refresh: bool = False, offline: bool = False) -> dict[str, Any]:
    """Entry point for the `ingest` stage: tidy frames from the downloaded spreadsheets.

    `refresh` / `offline` only matter for the API path (`ingest_eia`, backtest
    vintages), which is not wired in yet. `weo` is None until the WEO files are downloaded.
    """
    return {"eia": load_eia_aeo(cfg), "iea": load_iea_annex(cfg), "weo": load_iea_weo(cfg)}
