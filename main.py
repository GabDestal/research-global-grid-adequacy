"""Single entry point for the dc-grid-adequacy pipeline.

Examples
--------
python main.py --stage all
python main.py --stage ingest --refresh
python main.py --stage model --offline
python main.py --stage model --input tests/fixtures/dummy_tidy.csv
"""
from __future__ import annotations

import argparse
import sys
from typing import Any

from dotenv import load_dotenv

from src import data_ingestion, data_processing, model, uncertainty, validation, visualization
from src.utils import DEFAULT_CONFIG, PROJECT_ROOT, load_config, resolve_path, setup_logging, write_run_metadata

STAGES = ["ingest", "process", "model", "uncertainty", "validate", "plot"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Data center expansion vs grid adequacy pipeline")
    p.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    p.add_argument("--offline", action="store_true", help="use cached raw data only, no network")
    p.add_argument("--refresh", action="store_true", help="re-fetch API data even if cached")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to config.yaml")
    p.add_argument("--input", default=None,
                   help="override tidy table path (.parquet/.csv) for model+ stages")
    args = p.parse_args(argv)
    if args.offline and args.refresh:
        p.error("--offline and --refresh are mutually exclusive")
    return args


def _tidy(ctx: dict[str, Any]):
    if "tidy" not in ctx:
        path = ctx["args"].input or ctx["cfg"]["paths"]["tidy_table"]
        ctx["log"].info("loading tidy table from %s", path)
        tidy = data_processing.load_tidy(path)
        ctx["tidy"] = data_processing.validate_tidy(tidy, ctx["cfg"])
    return ctx["tidy"]


def stage_ingest(ctx):
    a = ctx["args"]
    ctx["raw"] = data_ingestion.ingest_all(ctx["cfg"], refresh=a.refresh, offline=a.offline)


def stage_process(ctx):
    raw = ctx.get("raw") or data_ingestion.ingest_all(ctx["cfg"], offline=True)
    ctx["tidy"] = data_processing.build_tidy_table(raw, ctx["cfg"])


def stage_model(ctx):
    cfg = ctx["cfg"]
    res = model.run_model(_tidy(ctx), cfg)
    model.sanity_checks(res["metrics"], cfg)
    out_dir = resolve_path(cfg["paths"]["tables"])
    out_dir.mkdir(parents=True, exist_ok=True)
    res["metrics"].to_csv(out_dir / "model_metrics.csv", index=False)
    summary_path = resolve_path(cfg["paths"]["irm_summary"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    res["summary"].to_csv(summary_path, index=False)
    ctx["model"] = res
    ctx["log"].info("model: %d metric rows, %d summary rows -> %s",
                    len(res["metrics"]), len(res["summary"]), summary_path)


def stage_uncertainty(ctx):
    cfg = ctx["cfg"]
    res = uncertainty.run_uncertainty(_tidy(ctx), cfg)
    for name, df in res.items():
        path = resolve_path(cfg["paths"][name])
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        ctx["log"].info("uncertainty: %s (%d rows) -> %s", name, len(df), path)
    ctx["uncertainty"] = res


def stage_validate(ctx):
    cfg = ctx["cfg"]
    res = validation.run_validation(_tidy(ctx), cfg)
    out_dir = resolve_path(cfg["paths"]["tables"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("errors", "coverage"):
        df = res.get(name)
        if df is not None:
            path = out_dir / f"backtest_{name}.csv"
            df.to_csv(path, index=False)
            ctx["log"].info("validate: %s (%d rows) -> %s", name, len(df), path)
    ctx["validation"] = res


def stage_plot(ctx):
    visualization.run_plots(ctx, ctx["cfg"])


RUNNERS = {
    "ingest": stage_ingest,
    "process": stage_process,
    "model": stage_model,
    "uncertainty": stage_uncertainty,
    "validate": stage_validate,
    "plot": stage_plot,
}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv(PROJECT_ROOT / ".env")
    cfg = load_config(args.config)
    log = setup_logging(cfg["paths"]["log_file"])

    stages = STAGES if args.stage == "all" else [args.stage]
    log.info("run start: stages=%s offline=%s refresh=%s", stages, args.offline, args.refresh)
    ctx: dict[str, Any] = {"args": args, "cfg": cfg, "log": log}
    status: dict[str, str] = {}

    for stage in stages:
        log.info("=== stage: %s ===", stage)
        try:
            RUNNERS[stage](ctx)
            status[stage] = "ok"
        except NotImplementedError as exc:
            status[stage] = f"stub: {exc}"
            log.warning("stage '%s' not implemented yet (%s) — skipped", stage, exc)
        except Exception:
            status[stage] = "failed"
            log.exception("stage '%s' failed", stage)
            write_run_metadata(cfg, stages, {"stage_status": status, "input_override": args.input})
            return 1

    meta = write_run_metadata(cfg, stages, {"stage_status": status, "input_override": args.input})
    log.info("run done: %s | metadata -> %s", status, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
