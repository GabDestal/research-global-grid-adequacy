"""Shared helpers: project paths, config loading, logging, run metadata."""
from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"

LOGGER_NAME = "dcga"


def resolve_path(p: str | Path) -> Path:
    """Return an absolute path; relative paths are taken from the project root."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load the YAML config into a dict."""
    with open(resolve_path(path), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")


def setup_logging(log_file: str | Path, level: int = logging.INFO) -> logging.Logger:
    """Log to console and to `log_file` (appending). Safe to call more than once."""
    log_path = resolve_path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = get_logger()
    logger.setLevel(level)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def git_hash() -> str | None:
    """Current commit hash, or None if not in a repo / no commits yet."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_is_dirty() -> bool | None:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
        )
        return bool(out.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def collect_retrieval_dates(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read `_retrieval.json` manifests written by data_ingestion in each raw dir.

    Each manifest maps file name -> ISO retrieval timestamp. Missing manifests are
    reported as empty dicts so the metadata file always has the same shape.
    """
    dates: dict[str, Any] = {}
    for key in ("raw_eia", "raw_iea"):
        manifest = resolve_path(cfg["paths"][key]) / "_retrieval.json"
        if manifest.exists():
            dates[key] = json.loads(manifest.read_text(encoding="utf-8"))
        else:
            dates[key] = {}
    return dates


def write_run_metadata(cfg: dict[str, Any], stages: list[str], extra: dict[str, Any] | None = None) -> Path:
    """Write outputs/run_metadata.json: config, git hash, timestamp, data retrieval dates."""
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_hash": git_hash(),
        "git_dirty": git_is_dirty(),
        "stages": stages,
        "config": cfg,
        "data_retrieval_dates": collect_retrieval_dates(cfg),
    }
    if extra:
        meta.update(extra)
    out = resolve_path(cfg["paths"]["run_metadata"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out
