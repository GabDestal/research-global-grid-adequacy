"""Demand-only scope: a grid case with demand (generation / sales) but no capacity data
(Europe and China from the WEO free dataset). No crash, IRM / firm capacity / erosion
stay NaN, rows are flagged scope = demand_only, and the DC peak band is reported as a
share of system peak. Synthetic data, plus one check on the real WEO 2026 file."""
import copy
import logging
import math

import pandas as pd
import pytest

from src import model, uncertainty
from src.data_ingestion import load_iea_weo, parse_weo
from src.data_processing import load_tidy
from src.utils import PROJECT_ROOT, load_config, resolve_path

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "dummy_tidy.csv"


@pytest.fixture(scope="module")
def base_cfg():
    return load_config()


# --- WEO loader without capacity rows ------------------------------------------

def _weo_generation_only():
    rows = []
    for sc, years in (("Historical", [2024, 2025]),
                      ("Stated Policies Scenario", [2035, 2050]),
                      ("Current Policies Scenario", [2035])):
        for y in years:
            for region, v in (("Europe", 4000.0), ("China", 10000.0), ("European Union", 3000.0)):
                rows.append(dict(PUBLICATION="World Energy Outlook 2026", SCENARIO=sc, CATEGORY="Energy",
                                 PRODUCT="Total", FLOW="Electricity generation", UNIT="TWh", REGION=region,
                                 YEAR=y, VALUE=v * (1.5 if y >= 2035 else 1.0)))
            rows.append(dict(PUBLICATION="World Energy Outlook 2026", SCENARIO=sc, CATEGORY="Energy",
                             PRODUCT="Total", FLOW="Refining capacity", UNIT="Million barrels per day",
                             REGION="Europe", YEAR=y, VALUE=12.0))  # not electrical capacity
    return pd.DataFrame(rows)


def test_weo_without_capacity_loads_generation_only(base_cfg, caplog):
    with caplog.at_level(logging.INFO, logger="dcga"):
        df = parse_weo(_weo_generation_only(), base_cfg)
    assert set(df["variable"]) == {"total_generation_twh"}
    assert set(df["region"]) == {"Europe", "CN"}                 # "European Union" not mapped
    assert set(df["year"]) == {2024, 2025, 2030, 2035}
    assert df[df["year"] == 2030]["interpolated"].all()
    assert not df[df["year"] != 2030]["interpolated"].any()
    info = [r for r in caplog.records if "loading generation only" in r.getMessage()]
    assert len(info) == 1 and info[0].levelno == logging.INFO


def test_weo_capacity_required_still_raises(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["iea_weo"]["capacity"]["required"] = True
    with pytest.raises(ValueError, match="no capacity rows"):
        parse_weo(_weo_generation_only(), cfg)


def test_load_weo_generation_only_csv(tmp_path, base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["paths"]["raw_iea_weo"] = str(tmp_path)
    _weo_generation_only().to_csv(tmp_path / "weo.csv", index=False)
    assert set(load_iea_weo(cfg)["variable"]) == {"total_generation_twh"}


def test_real_weo_2026_file_labels(base_cfg):
    folder = resolve_path(base_cfg["paths"]["raw_iea_weo"])
    if not list(folder.glob(base_cfg["iea_weo"]["file_glob"])):
        pytest.skip("WEO file not downloaded")
    df = load_iea_weo(base_cfg)
    assert set(df["variable"]) == {"total_generation_twh"}
    assert set(df["region"]) == {"Europe", "CN"}
    assert set(df["scenario"]) == {"WEO-2026 STEPS", "WEO-2026 CPS"}
    assert set(df["year"]) == {2024, 2025, 2030, 2035}
    # every (region, scenario) has all four years
    assert (df.groupby(["region", "scenario"])["year"].nunique() == 4).all()


# --- model ---------------------------------------------------------------------

@pytest.fixture
def cfg(base_cfg):
    c = copy.deepcopy(base_cfg)
    c["regions"] = ["DUMMY_A", "DUMMY_B"]
    c["load_factor"]["method"] = "fixed"
    c["load_factor"]["baseline"] = 0.6
    factors = {"coal": 0.8, "renewables": 0.2, "combined_cycle": 1.0}
    c["capacity_derating"]["classes"] = dict(factors)
    c["capacity_derating"]["tech_class"] = {t: t for t in factors}
    c["capacity_derating"]["variable_renewable_classes"] = ["renewables"]
    c["demand_basis"] = "sales"
    c["years"]["base_year"] = 2023
    c["erosion"] = {"horizon_years": [2030, 2035], "margin_year": None, "margin_year_by_grid_source": {}}
    c["dc_load"]["dc_peak_method"] = "both"
    c["monte_carlo"]["n_draws"] = 4000
    return c


@pytest.fixture
def tidy():
    """DUMMY_A without any capacity rows (demand-only); DUMMY_B unchanged (full)."""
    t = load_tidy(FIXTURE)
    no_cap = (t["region"] == "DUMMY_A") & t["variable"].str.match(r"^capacity(_.+_gw)?$")
    return t[~no_cap].reset_index(drop=True)


def _row(df, region, year, **keys):
    m = (df["region"] == region) & (df["year"] == year)
    for k, v in keys.items():
        m &= df[k] == v
    assert m.sum() == 1, df[m]
    return df[m].iloc[0]


def test_demand_only_no_crash_irm_nan_and_flag(tidy, cfg):
    s = model.run_model(tidy, cfg)["summary"]
    a = s[s["region"] == "DUMMY_A"]
    assert len(a) and set(a["scope"]) == {model.SCOPE_DEMAND_ONLY}
    assert a[["irm_nameplate", "irm_derated", "erosion_low", "erosion_high"]].isna().all().all()
    assert a["dc_share"].notna().all()


def test_demand_only_dc_peak_share_of_system_peak(tidy, cfg):
    s = model.run_model(tidy, cfg)["summary"]
    # 2023: P = 525.6 / (8.76 * 0.6) = 100 GW; low = 43.8 / 8.76 = 5 GW; high = 10 GW
    a23 = _row(s, "DUMMY_A", 2023)
    assert a23.dc_peak_low_pct_peak == pytest.approx(5.0)
    assert a23.dc_peak_high_pct_peak == pytest.approx(10.0)
    assert a23.dc_share == pytest.approx(43.8 / 525.6 * 100)
    # 2030: P = 578.16 / (8.76 * 0.6) = 110 GW; low = 10 GW; high = 20 GW
    a30 = _row(s, "DUMMY_A", 2030)
    assert a30.dc_peak_low_pct_peak == pytest.approx(10 / 110 * 100)
    assert a30.dc_peak_high_pct_peak == pytest.approx(20 / 110 * 100)


def test_full_scope_unchanged_and_has_dc_peak_share(tidy, cfg):
    s = model.run_model(tidy, cfg)["summary"]
    b = s[s["region"] == "DUMMY_B"]
    assert set(b["scope"]) == {model.SCOPE_FULL}
    m = model.run_model(tidy, cfg)["metrics"]
    b23 = _row(m[m["region"] == "DUMMY_B"], "DUMMY_B", 2023)
    assert b23.dc_peak_low_pct_peak == pytest.approx(b23.dc_peak_low_gw / b23.peak_demand_gw * 100)
    assert b23.dc_peak_high_pct_peak == pytest.approx(b23.dc_peak_high_gw / b23.peak_demand_gw * 100)
    full = model.run_model(load_tidy(FIXTURE), cfg)["summary"]
    cols = ["irm_nameplate", "irm_derated", "dc_share", "erosion_low", "erosion_high"]
    pd.testing.assert_frame_equal(b[cols].reset_index(drop=True),
                                  full[full["region"] == "DUMMY_B"][cols].reset_index(drop=True))


def test_region_without_any_grid_data_is_no_grid(cfg):
    t = load_tidy(FIXTURE)
    dc_only = t[t["variable"].isin(["dc_consumption", "dc_capacity"])]
    s = model.run_model(dc_only, cfg)["summary"]
    assert set(s["scope"]) == {model.SCOPE_NO_GRID}
    assert s[["dc_share", "dc_peak_low_pct_peak", "dc_peak_high_pct_peak"]].isna().all().all()


# --- Monte Carlo ---------------------------------------------------------------

def test_mc_metrics_by_scope(tidy, cfg):
    mc = uncertainty.monte_carlo(tidy, cfg)
    by_scope = mc.groupby("scope")["metric"].unique().map(set).to_dict()
    assert by_scope[model.SCOPE_DEMAND_ONLY] == {"dc_share", "dc_peak_pct_peak"}
    assert by_scope[model.SCOPE_FULL] == {"irm_derated", "erosion"}
    assert set(mc.loc[mc["scope"] == model.SCOPE_DEMAND_ONLY, "region"]) == {"DUMMY_A"}


def test_mc_demand_only_intervals(tidy, cfg):
    cfg["monte_carlo"]["load_factor"] = {"half_width": 0.0}
    mc = uncertainty.monte_carlo(tidy, cfg)
    sel = lambda y, m: _row(mc, "DUMMY_A", y, metric=m)
    share = sel(2023, "dc_share")   # no sampled input: degenerate interval
    assert share["p5"] == share["p50"] == share["p95"] == pytest.approx(43.8 / 525.6 * 100)
    # LF fixed -> DC peak % ~ U(low, high) = U(10/110, 20/110) * 100 in 2030
    r = sel(2030, "dc_peak_pct_peak")
    lo, hi = 10 / 110 * 100, 20 / 110 * 100
    assert r["p5"] == pytest.approx(lo + 0.05 * (hi - lo), abs=0.15)
    assert r["p50"] == pytest.approx((lo + hi) / 2, abs=0.3)
    assert r["p95"] == pytest.approx(lo + 0.95 * (hi - lo), abs=0.15)
    assert r["share_valid"] == 1.0


def test_mc_demand_only_lf_draws_widen_peak_share(tidy, cfg):
    cfg["monte_carlo"]["load_factor"] = {"half_width": 0.05}
    r = _row(uncertainty.monte_carlo(tidy, cfg), "DUMMY_A", 2023, metric="dc_peak_pct_peak")
    # LF in [0.55, 0.65] -> P = 525.6 / (8.76 LF) = 60 / LF GW; DC peak in [5, 10] GW
    lo, hi = 5 / (60 / 0.55) * 100, 10 / (60 / 0.65) * 100
    assert lo <= r["p5"] < r["p95"] <= hi
    assert not math.isnan(r["p50"])
