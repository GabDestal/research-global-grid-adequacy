"""Raw data acquisition.

- EIA Annual Energy Outlook via API v2 (key from `.env`: EIA_API_KEY), cached on disk.
- IEA "Energy and AI" CSV, downloaded manually into data/raw/iea/.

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


def load_iea_csv(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load the manually downloaded IEA Energy and AI CSV(s) from data/raw/iea/.

    TODO:
      - Decide how to handle multiple files (concat vs. pick latest).
      - Record file mtime as retrieval date in _retrieval.json if not present.
    """
    raw_dir = resolve_path(cfg["paths"]["raw_iea"])
    files = sorted(raw_dir.glob(cfg["iea"]["file_glob"]))
    if not files:
        raise FileNotFoundError(
            f"No IEA CSV in {raw_dir}. See data/raw/README.md for the manual download step."
        )
    raise NotImplementedError("load_iea_csv: TODO parse IEA file layout")


def ingest_all(cfg: dict[str, Any], *, refresh: bool = False, offline: bool = False) -> dict[str, Any]:
    """Entry point for the `ingest` stage."""
    return {"eia": ingest_eia(cfg, refresh=refresh, offline=offline), "iea": load_iea_csv(cfg)}
