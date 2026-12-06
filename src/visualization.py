"""Figures (always with uncertainty bands where available). Saved to paths.figures."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import get_logger, resolve_path

log = get_logger("visualization")


def _non_empty_df(obj: Any) -> pd.DataFrame | None:
    if isinstance(obj, pd.DataFrame) and not obj.empty:
        return obj
    return None


def _fig_dir(cfg: dict[str, Any]) -> Path:
    out = resolve_path(cfg.get("paths", {}).get("figures", "outputs/figures"))
    out.mkdir(parents=True, exist_ok=True)
    return out


def _save_fig(fig: plt.Figure, stem: str, cfg: dict[str, Any]) -> list[Path]:
    """Save `fig` as `<stem>.png` and `<stem>.svg` in `paths.figures`."""
    out_dir = _fig_dir(cfg)
    saved: list[Path] = []
    for ext in ("png", "svg"):
        target = out_dir / f"{stem}.{ext}"
        fig.savefig(target, dpi=200, bbox_inches="tight")
        saved.append(target)
    plt.close(fig)
    log.info("saved figure %s (.png/.svg) -> %s", stem, out_dir)
    return saved


def _regions_to_plot(df: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    if df is None or df.empty or "region" not in df.columns:
        return []
    present = list(dict.fromkeys(df["region"].dropna().astype(str).tolist()))
    configured = [str(r) for r in (cfg.get("regions") or []) if str(r) in present]
    return configured if configured else present


def _extract_mc_irm_band(mc_df: pd.DataFrame | None, region: str) -> pd.DataFrame | None:
    """Return per-year lowest/highest quantile band for `irm_derated` if present."""
    if mc_df is None or mc_df.empty or "metric" not in mc_df.columns:
        return None
    sub = mc_df[(mc_df["region"] == region) & (mc_df["metric"] == "irm_derated")].copy()
    if sub.empty:
        return None
    q_cols = sorted(
        [c for c in sub.columns if c.startswith("p") and c[1:].isdigit()],
        key=lambda c: int(c[1:]),
    )
    if len(q_cols) < 2:
        return None
    lo_col, hi_col = q_cols[0], q_cols[-1]
    return (
        sub.groupby("year", as_index=False)
        .agg(mc_lo=(lo_col, "min"), mc_hi=(hi_col, "max"))
        .sort_values("year")
    )


def plot_irm_bands(
    metrics: pd.DataFrame,
    bands: pd.DataFrame,
    cfg: dict[str, Any],
    mc_intervals: pd.DataFrame | None = None,
) -> None:
    """IRM(y) per region: baseline line + LF-sensitivity band + MC predictive interval.

    Saves `irm_bands.png` and `irm_bands.svg` with one subplot per region.
    """
    m_df = _non_empty_df(metrics)
    if m_df is None or "irm_derated" not in m_df.columns:
        log.warning("plot_irm_bands: missing metrics or 'irm_derated' column; skipping")
        return

    regions = _regions_to_plot(m_df, cfg)
    if not regions:
        return

    b_df = _non_empty_df(bands)
    mc_df = _non_empty_df(mc_intervals)
    default_scen = cfg.get("scenarios", {}).get("default", "Base")

    fig, axes = plt.subplots(
        nrows=len(regions),
        ncols=1,
        figsize=(9, max(3.5, 3.2 * len(regions))),
        squeeze=False,
        sharex=False,
    )

    for ax, region in zip(axes[:, 0], regions):
        sub = m_df[(m_df["region"] == region) & m_df["irm_derated"].notna()].copy()
        if sub.empty:
            ax.set_title(f"{region} — no derated IRM data")
            ax.set_visible(False)
            continue

        base_sub = sub[sub["scenario"] == default_scen] if "scenario" in sub.columns else sub
        if base_sub.empty:
            base_sub = sub

        line_df = (
            base_sub.groupby("year", as_index=False)["irm_derated"]
            .median()
            .sort_values("year")
        )

        if b_df is not None and "region" in b_df.columns:
            r_bands = b_df[b_df["region"] == region]
            if {"year", "irm_min", "irm_max"}.issubset(r_bands.columns) and not r_bands.empty:
                b_yr = (
                    r_bands.groupby("year", as_index=False)
                    .agg(irm_min=("irm_min", "min"), irm_max=("irm_max", "max"))
                    .sort_values("year")
                )
                ax.fill_between(
                    b_yr["year"],
                    b_yr["irm_min"],
                    b_yr["irm_max"],
                    alpha=0.22,
                    color="#1f77b4",
                    label="LF sensitivity band",
                )

        mc_band = _extract_mc_irm_band(mc_df if mc_df is not None else b_df, region)
        if mc_band is not None and not mc_band.empty:
            ax.fill_between(
                mc_band["year"],
                mc_band["mc_lo"],
                mc_band["mc_hi"],
                alpha=0.14,
                color="#ff7f0e",
                label="MC interval",
            )

        ax.plot(
            line_df["year"],
            line_df["irm_derated"],
            marker="o",
            linewidth=2.0,
            color="#1f77b4",
            label=f"Derated IRM ({default_scen})",
        )
        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
        ax.set_title(f"{region} — Derated Reserve Margin (IRM)")
        ax.set_ylabel("IRM (%)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    axes[-1, 0].set_xlabel("Year")
    fig.tight_layout()
    _save_fig(fig, "irm_bands", cfg)


def plot_dc_share(metrics: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """DC load share % by region and scenario (scenario envelope shaded).

    Saves `dc_share.png` and `dc_share.svg`.
    """
    m_df = _non_empty_df(metrics)
    if m_df is None or "dc_share" not in m_df.columns:
        log.warning("plot_dc_share: missing metrics or 'dc_share' column; skipping")
        return

    regions = _regions_to_plot(m_df, cfg)
    if not regions:
        return

    default_scen = cfg.get("scenarios", {}).get("default", "Base")
    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(regions),
        figsize=(4.8 * len(regions), 4.2),
        squeeze=False,
        sharey=False,
    )

    for ax, region in zip(axes[0], regions):
        sub = m_df[(m_df["region"] == region) & m_df["dc_share"].notna()].copy()
        if sub.empty:
            ax.set_title(f"{region} — no DC share data")
            ax.set_visible(False)
            continue

        if "scenario" in sub.columns:
            env = (
                sub.groupby("year", as_index=False)["dc_share"]
                .agg(dc_min="min", dc_max="max")
                .sort_values("year")
            )
            ax.fill_between(
                env["year"],
                env["dc_min"],
                env["dc_max"],
                alpha=0.22,
                color="#2ca02c",
                label="Scenario envelope",
            )
            for scen, s_df in sub.groupby("scenario"):
                s_yr = s_df.groupby("year", as_index=False)["dc_share"].median().sort_values("year")
                is_base = str(scen) == str(default_scen)
                ax.plot(
                    s_yr["year"],
                    s_yr["dc_share"],
                    marker="o" if is_base else None,
                    linewidth=2.2 if is_base else 1.2,
                    linestyle="-" if is_base else "--",
                    label=str(scen),
                )
        else:
            s_yr = sub.groupby("year", as_index=False)["dc_share"].median().sort_values("year")
            ax.plot(s_yr["year"], s_yr["dc_share"], marker="o", linewidth=2.0, color="#2ca02c", label="DC share")

        ax.set_title(f"{region} — DC Share of Demand")
        ax.set_xlabel("Year")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    axes[0, 0].set_ylabel("DC Share (%)")
    fig.tight_layout()
    _save_fig(fig, "dc_share", cfg)


def plot_margin_erosion(erosion: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Bar chart: DC ΔGW vs capacity ΔGW across horizon per region/scenario, with
    erosion % annotated and MC interval as error bars when available.

    Saves `margin_erosion.png` and `margin_erosion.svg`.
    """
    e_df = _non_empty_df(erosion)
    if e_df is None:
        log.warning("plot_margin_erosion: erosion DataFrame is empty; skipping")
        return

    df = e_df.copy()
    if "metric" in df.columns:
        df = df[df["metric"] == "erosion"]
        if df.empty:
            log.warning("plot_margin_erosion: no rows with metric == 'erosion'; skipping")
            return

    has_deltas = {"dc_delta_gw", "cap_delta_gw"}.issubset(df.columns)
    has_ero_cols = any(c in df.columns for c in ("erosion_low", "erosion_high", "p50"))
    if not has_deltas and not has_ero_cols:
        log.warning("plot_margin_erosion: no delta or erosion columns available; skipping")
        return

    if "year" in df.columns and df["year"].notna().any():
        horizon_years = cfg.get("erosion", {}).get("horizon_years") or []
        if horizon_years:
            present_h = [int(y) for y in horizon_years if int(y) in set(df["year"].dropna().astype(int))]
            if present_h:
                df = df[df["year"].isin([max(present_h)])]
        else:
            df = df[df["year"] == df["year"].max()]

    if df.empty:
        return

    group_cols = [c for c in ("region", "scenario", "grid_case") if c in df.columns]
    if not group_cols:
        return

    agg_spec: dict[str, tuple[str, str]] = {}
    for col in ("dc_delta_gw", "cap_delta_gw", "erosion_low", "erosion_high", "p5", "p50", "p95"):
        if col in df.columns:
            agg_spec[col] = (col, "median")

    summary = df.groupby(group_cols, as_index=False).agg(**agg_spec)
    short = {"Counterfactual Baseline (formerly Reference)": "AEO baseline",
             "High Economic Growth": "AEO high growth", "Low Economic Growth": "AEO low growth"}
    label_cols = [c for c in group_cols if c != "region" or summary["region"].nunique() > 1]
    labels = (summary[label_cols].astype(str).apply(lambda col: col.map(lambda v: short.get(v, v)))
              .agg("\n".join, axis=1).tolist())
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(7.0, 0.85 * len(labels) + 2.0), 4.2))

    ero_col = (
        "p50"
        if "p50" in summary.columns
        else ("erosion_low" if "erosion_low" in summary.columns else "erosion_high")
    )
    ero_vals = (
        summary[ero_col].fillna(0.0).to_numpy(float)
        if ero_col in summary.columns
        else np.zeros(len(summary), dtype=float)
    )
    ero_series = pd.Series(ero_vals, index=summary.index, dtype=float)

    if has_deltas:
        dc_vals = summary["dc_delta_gw"].fillna(0.0).to_numpy(float)
        cap_vals = summary["cap_delta_gw"].fillna(0.0).to_numpy(float)
        ax.bar(x - width / 2, dc_vals, width, label="DC ΔGW", color="#d62728", alpha=0.85)
        ax.bar(x + width / 2, cap_vals, width, label="Capacity ΔGW", color="#1f77b4", alpha=0.85)
        ax.set_ylabel("Change (GW)")
    else:
        yerr = None
        if {"p5", "p95"}.issubset(summary.columns):
            lo = np.maximum(0.0, ero_vals - summary["p5"].fillna(ero_series).to_numpy(float))
            hi = np.maximum(0.0, summary["p95"].fillna(ero_series).to_numpy(float) - ero_vals)
            yerr = np.vstack([lo, hi])
        ax.bar(
            x,
            ero_vals,
            width * 1.4,
            yerr=yerr,
            capsize=4,
            label="Margin Erosion (%)",
            color="#ff7f0e",
            alpha=0.85,
        )
        ax.set_ylabel("Margin Erosion (%)")

    ero_annot = None
    for cand in ("p50", "erosion_low", "erosion_high"):
        if cand in summary.columns and summary[cand].notna().any():
            ero_annot = summary[cand].to_numpy(float)
            break

    if ero_annot is not None:
        top_ref = (
            np.maximum(
                summary.get("dc_delta_gw", pd.Series(0.0, index=summary.index)).fillna(0.0).to_numpy(float),
                summary.get("cap_delta_gw", pd.Series(0.0, index=summary.index)).fillna(0.0).to_numpy(float),
            )
            if has_deltas
            else summary.get("p95", ero_series).fillna(ero_series).to_numpy(float)
        )
        for idx, val in enumerate(ero_annot):
            if np.isfinite(val):
                y_pos = top_ref[idx]
                ax.annotate(
                    f"{val:.1f}%",
                    xy=(x[idx], y_pos),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )

    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
    if not has_deltas:
        ax.axhline(100.0, color="#d62728", linestyle="--", linewidth=1.0, label="Buffer fully used (100%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8)
    year_txt = f" ({int(df['year'].max())})" if "year" in df.columns and df["year"].notna().any() else ""
    region_txt = f"{summary['region'].iloc[0]} " if "region" in summary.columns and summary["region"].nunique() == 1 else ""
    ax.set_title(f"{region_txt}Margin Erosion{year_txt}: DC peak growth as % of the firm buffer"
                 if not has_deltas else "Margin Erosion & Capacity vs. DC Growth")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    _save_fig(fig, "margin_erosion", cfg)


def plot_backtest(errors: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Past AEO vintages vs realised values (fan of vintages + realised/error curve).

    Saves `backtest.png` and `backtest.svg`.
    """
    e_df = _non_empty_df(errors)
    if e_df is None:
        log.warning("plot_backtest: errors DataFrame is empty; skipping")
        return

    df = e_df.copy()
    metric_col = "pct_error" if "pct_error" in df.columns and df["pct_error"].notna().any() else "error"
    if metric_col not in df.columns or "lead_time" not in df.columns:
        log.warning("plot_backtest: required columns ('lead_time', error metric) missing; skipping")
        return

    vintages = sorted(df["vintage"].dropna().unique()) if "vintage" in df.columns else [None]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))

    for vint in vintages:
        sub = df[df["vintage"] == vint] if vint is not None else df
        curve = (
            sub.groupby("lead_time", as_index=False)[metric_col]
            .mean()
            .sort_values("lead_time")
        )
        ax.plot(
            curve["lead_time"],
            curve[metric_col],
            marker="o",
            linewidth=1.5,
            label=f"AEO {int(vint)}" if vint is not None else "Vintage",
        )

    fan = (
        df.groupby("lead_time", as_index=False)[metric_col]
        .agg(q_lo=lambda s: np.nanpercentile(s, 10), q_hi=lambda s: np.nanpercentile(s, 90))
        .sort_values("lead_time")
    )
    ax.fill_between(
        fan["lead_time"],
        fan["q_lo"],
        fan["q_hi"],
        alpha=0.15,
        color="#444444",
        label="Vintage error fan (P10–P90)",
    )
    ax.axhline(0.0, color="#111111", linestyle="-", linewidth=1.0, label="Realised (zero error)")
    ax.set_title("AEO Backtest Forecast Error by Lead Time")
    ax.set_xlabel("Lead Time (Target Year − Vintage Year)")
    ax.set_ylabel("Forecast Error (%)" if metric_col == "pct_error" else "Forecast Error")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    _save_fig(fig, "backtest", cfg)

def _first_non_empty(*candidates: Any) -> pd.DataFrame | None:
    for cand in candidates:
        df = _non_empty_df(cand)
        if df is not None:
            return df
    return None

def run_plots(results: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Entry point for the `plot` stage.

    Accepts either `ctx` (from `main.py`, with keys `model`, `uncertainty`,
    `validation`) or a flat results dict with `metrics`, `bands`/`erosion_intervals`,
    and `errors`.
    """
    if not results:
        log.warning("run_plots: empty results dict; skipping")
        return

    model_res = results.get("model") if isinstance(results.get("model"), dict) else {}
    unc_res = results.get("uncertainty") if isinstance(results.get("uncertainty"), dict) else {}
    val_res = results.get("validation") if isinstance(results.get("validation"), dict) else {}

    metrics = _first_non_empty(
        model_res.get("metrics"),
        model_res.get("summary"),
        results.get("metrics"),
        results.get("summary"),
    )
    lf_bands = _first_non_empty(
        unc_res.get("lf_sensitivity"),
        results.get("bands"),
    )
    mc_intervals = _first_non_empty(
        unc_res.get("erosion_intervals"),
        results.get("erosion_intervals"),
    )
    erosion = _first_non_empty(
        unc_res.get("erosion_intervals"),
        results.get("erosion"),
        results.get("erosion_intervals"),
        metrics,
    )
    errors = _first_non_empty(
        val_res.get("errors"),
        results.get("errors"),
    )

    if metrics is not None:
        plot_irm_bands(metrics, lf_bands if lf_bands is not None else pd.DataFrame(), cfg, mc_intervals=mc_intervals)
        plot_dc_share(metrics, cfg)
    else:
        log.info("run_plots: no metrics DataFrame available; skipping IRM and DC share plots")

    if erosion is not None:
        plot_margin_erosion(erosion, cfg)
    else:
        log.info("run_plots: no erosion DataFrame available; skipping margin erosion plot")

    if errors is not None:
        plot_backtest(errors, cfg)
    else:
        log.info("run_plots: no backtest errors DataFrame available; skipping backtest plot")