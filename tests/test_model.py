"""Unit tests for src/model.py: known inputs -> known outputs.

Table-level tests use tests/fixtures/dummy_tidy.csv (see its README for the
hand-computed expected values) and their own derating factors.
"""
import copy
import math

import numpy as np
import pandas as pd
import pytest

from src import model
from src.data_processing import load_tidy
from src.utils import PROJECT_ROOT, load_config

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "dummy_tidy.csv"
TEST_FACTORS = {"coal": 0.8, "renewables": 0.2, "combined_cycle": 1.0}


@pytest.fixture(scope="module")
def base_cfg():
    return load_config()


@pytest.fixture
def cfg(base_cfg):
    c = copy.deepcopy(base_cfg)
    c["regions"] = ["DUMMY_A", "DUMMY_B"]
    c["load_factor"]["method"] = "fixed"
    c["load_factor"]["baseline"] = 0.6
    c["capacity_derating"]["classes"] = dict(TEST_FACTORS)
    c["capacity_derating"]["tech_class"] = {t: t for t in TEST_FACTORS}
    c["capacity_derating"]["variable_renewable_classes"] = ["renewables"]
    c["demand_basis"] = "sales"
    c["years"]["base_year"] = 2023
    c["erosion"] = {"horizon_years": [2030, 2035], "margin_year": None, "margin_year_by_grid_source": {}}
    c["dc_load"]["dc_peak_method"] = "both"
    return c


@pytest.fixture
def tidy():
    return load_tidy(FIXTURE)


def _row(df, region, year, **keys):
    m = (df["region"] == region) & (df["year"] == year)
    for k, v in keys.items():
        m &= df[k] == v
    assert m.sum() == 1, df[m]
    return df[m].iloc[0]


# --- scalar formulas -------------------------------------------------------

def test_peak_demand_simple():
    # 8.76 TWh at LF=1 is exactly 1 GW average
    assert model.peak_demand_gw(8.76, 1.0) == pytest.approx(1.0)
    # 5.256 TWh at LF=0.6 -> 1 GW peak
    assert model.peak_demand_gw(5.256, 0.6) == pytest.approx(1.0)


def test_peak_demand_vectorised():
    out = model.peak_demand_gw(np.array([5.256, 10.512]), 0.6)
    np.testing.assert_allclose(out, [1.0, 2.0])


def test_peak_demand_lower_lf_raises_peak():
    assert model.peak_demand_gw(1000, 0.55) > model.peak_demand_gw(1000, 0.65)


@pytest.mark.parametrize("bad_lf", [0, -0.1, 1.5, float("nan")])
def test_invalid_load_factor(bad_lf):
    with pytest.raises(ValueError):
        model.peak_demand_gw(100, bad_lf)


def test_reserve_margin():
    assert model.reserve_margin_pct(125, 100) == pytest.approx(25.0)
    assert model.reserve_margin_pct(100, 100) == pytest.approx(0.0)
    assert model.reserve_margin_pct(90, 100) == pytest.approx(-10.0)


def test_reserve_margin_rejects_nonpositive_peak():
    with pytest.raises(ValueError):
        model.reserve_margin_pct(100, 0)


def test_dc_share():
    assert model.dc_share_pct(200, 4000) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        model.dc_share_pct(1, 0)


def test_dc_peak_low_is_average_load():
    assert model.dc_peak_low_gw(8.76) == pytest.approx(1.0)
    assert model.dc_peak_low_gw(426.0) == pytest.approx(426.0 / 8.76)


# --- erosion formula -------------------------------------------------------

def test_erosion_known_values():
    # ΔDC peak = 10 - 5 = 5 GW; buffer F - P = 150 - 100 = 50 GW -> 10 %
    assert model.erosion_pct(5, 10, 150, 100) == pytest.approx(10.0)
    # DC peak growth larger than the buffer -> > 100 %
    assert model.erosion_pct(0, 75, 150, 100) == pytest.approx(150.0)
    # DC peak falls -> negative erosion (buffer recovered)
    assert model.erosion_pct(10, 5, 150, 100) == pytest.approx(-10.0)


@pytest.mark.parametrize("firm,peak", [(100, 100), (80, 100)])
def test_erosion_nonpositive_buffer_is_nan(firm, peak):
    assert math.isnan(model.erosion_pct(5, 10, firm, peak))


def test_erosion_nan_input_is_nan():
    assert math.isnan(model.erosion_pct(np.nan, 10, 150, 100))


def test_erosion_vectorised():
    out = model.erosion_pct(np.array([5, 5, 5]), np.array([10, 15, 10]), np.array([150, 150, 90]), 100)
    np.testing.assert_allclose(out, [10.0, 20.0, np.nan])


# --- derating --------------------------------------------------------------

def test_firm_capacity_is_weighted_sum_over_both_blocks():
    wide = pd.DataFrame({
        "capacity_power_only_coal_gw": [150.0],
        "capacity_power_only_renewables_gw": [100.0],
        "capacity_chp_coal_gw": [10.0],          # same tech, other block -> same factor
        "capacity_chp_combined_cycle_gw": [10.0],
        "sales": [525.6],                         # non-capacity columns ignored
    })
    firm = model.firm_capacity_gw(wide, TEST_FACTORS)
    assert firm.iloc[0] == pytest.approx(150 * 0.8 + 100 * 0.2 + 10 * 0.8 + 10 * 1.0)
    assert model.nameplate_from_techs_gw(wide, TEST_FACTORS).iloc[0] == pytest.approx(270.0)


def test_firm_capacity_all_nan_row_is_nan():
    wide = pd.DataFrame({"capacity_power_only_coal_gw": [np.nan, 10.0]})
    firm = model.firm_capacity_gw(wide, TEST_FACTORS)
    assert math.isnan(firm.iloc[0]) and firm.iloc[1] == pytest.approx(8.0)


def test_unknown_technology_raises():
    wide = pd.DataFrame({"capacity_power_only_geothermal_gw": [1.0]})
    with pytest.raises(KeyError, match="geothermal"):
        model.firm_capacity_gw(wide, TEST_FACTORS)


def test_tech_match_prefers_longest_key():
    cols = model.tech_columns(["capacity_power_only_fossil_steam_gw"], {"steam": 0.1, "fossil_steam": 0.9})
    assert cols == {"capacity_power_only_fossil_steam_gw": "fossil_steam"}


def test_tech_sum_must_match_total_capacity(tidy, cfg):
    bad = tidy.copy()
    m = (bad["region"] == "DUMMY_A") & (bad["year"] == 2030) & (bad["variable"] == "capacity")
    bad.loc[m, "value"] += 1.0  # > 0.5 GW tolerance
    with pytest.raises(ValueError, match="by technology"):
        model.run_model(bad, cfg)
    ok = tidy.copy()
    ok.loc[m, "value"] += 0.4  # within tolerance
    model.run_model(ok, cfg)


# --- table-level runners ---------------------------------------------------

def test_run_model_irm_and_share_on_fixture(tidy, cfg):
    s = model.run_model(tidy, cfg)["summary"]
    assert list(s.columns) == model.SUMMARY_COLUMNS
    a23 = _row(s, "DUMMY_A", 2023)
    assert a23.irm_nameplate == pytest.approx(160.0)
    assert a23.irm_derated == pytest.approx(50.0)
    assert a23.dc_share == pytest.approx(43.8 / 525.6 * 100)
    a30 = _row(s, "DUMMY_A", 2030)
    assert a30.irm_nameplate == pytest.approx((280 - 110) / 110 * 100)
    assert a30.irm_derated == pytest.approx((148 - 110) / 110 * 100)
    b23 = _row(s, "DUMMY_B", 2023)
    assert b23.irm_nameplate == pytest.approx(0.0)
    assert b23.irm_derated == pytest.approx(-20.0)


def test_run_model_erosion_on_fixture(tidy, cfg):
    s = model.run_model(tidy, cfg)["summary"]
    assert _row(s, "DUMMY_A", 2030).erosion_low == pytest.approx(10.0)
    assert _row(s, "DUMMY_A", 2030).erosion_high == pytest.approx(20.0)
    assert _row(s, "DUMMY_A", 2035).erosion_low == pytest.approx(20.0)
    assert _row(s, "DUMMY_A", 2035).erosion_high == pytest.approx(40.0)
    # base year is not a horizon year
    assert math.isnan(_row(s, "DUMMY_A", 2023).erosion_low)
    # DUMMY_B: negative derated buffer -> NaN
    assert math.isnan(_row(s, "DUMMY_B", 2030).erosion_low)
    assert math.isnan(_row(s, "DUMMY_B", 2030).erosion_high)


def test_margin_year_override(tidy, cfg):
    cfg["erosion"]["margin_year"] = 2030  # buffer = 148 - 110 = 38 GW
    s = model.run_model(tidy, cfg)["summary"]
    assert _row(s, "DUMMY_A", 2030).erosion_low == pytest.approx(5 / 38 * 100)


def test_missing_base_year_gives_nan_erosion(tidy, cfg):
    s = model.run_model(tidy[tidy["year"] != 2023], cfg)["summary"]
    assert s["erosion_low"].isna().all() and s["erosion_high"].isna().all()


@pytest.mark.parametrize("method,low_nan,high_nan", [("low", False, True), ("high", True, False), ("both", False, False)])
def test_dc_peak_method(tidy, cfg, method, low_nan, high_nan):
    cfg["dc_load"]["dc_peak_method"] = method
    r = _row(model.run_model(tidy, cfg)["summary"], "DUMMY_A", 2030)
    assert math.isnan(r.erosion_low) == low_nan
    assert math.isnan(r.erosion_high) == high_nan


def test_invalid_dc_peak_method(tidy, cfg):
    cfg["dc_load"]["dc_peak_method"] = "max"
    with pytest.raises(ValueError, match="dc_peak_method"):
        model.run_model(tidy, cfg)


def test_grid_cases_paired_with_dc_scenarios(tidy, cfg):
    a = tidy[tidy["region"] == "DUMMY_A"]
    grid = a["variable"].isin(["sales", "capacity"]) | a["variable"].str.startswith("capacity_")
    g = a[grid]
    two_cases = pd.concat([
        g.assign(scenario="Case 1"),
        g.assign(scenario="Case 2"),
        a[~grid],  # DC rows stay under scenario 'Base'
    ], ignore_index=True)
    s = model.run_model(two_cases, cfg)["summary"]
    assert set(s["scenario"]) == {"Base"}
    assert set(s["grid_case"]) == {"Case 1", "Case 2"}
    assert not s.duplicated(["region", "year", "scenario", "grid_case"]).any()
    for case in ("Case 1", "Case 2"):
        assert _row(s, "DUMMY_A", 2030, grid_case=case).erosion_low == pytest.approx(10.0)


def test_region_without_grid_data_has_nan_metrics(tidy, cfg):
    dc_only = tidy[tidy["variable"].isin(["dc_consumption", "dc_capacity"])]
    s = model.run_model(dc_only, cfg)["summary"]
    assert set(s["grid_case"]) == {model.NO_CASE}
    assert s[["irm_nameplate", "irm_derated", "dc_share", "erosion_low"]].isna().all().all()


def test_summary_keeps_only_config_regions(tidy, cfg):
    cfg["regions"] = ["DUMMY_A"]
    res = model.run_model(tidy, cfg)
    assert set(res["summary"]["region"]) == {"DUMMY_A"}
    assert {"DUMMY_A", "DUMMY_B"} <= set(res["metrics"]["region"])


def test_run_model_lf_override(tidy, cfg):
    lo = model.run_model(tidy, cfg, lf=0.55)["summary"]["irm_nameplate"]
    hi = model.run_model(tidy, cfg, lf=0.65)["summary"]["irm_nameplate"]
    assert (hi > lo).all()


def test_duplicate_sources_rejected(tidy, cfg):
    dup = tidy.iloc[[0]].assign(source="OTHER")
    with pytest.raises(ValueError, match="Duplicate"):
        model.run_model(pd.concat([tidy, dup]), cfg)


# --- demand basis, margin year per grid source, VRE multiplier ------------

def test_generation_demand_basis(tidy, cfg):
    gen = tidy[tidy["variable"] == "sales"].assign(variable="generation", value=lambda d: d["value"] * 1.1)
    cfg["demand_basis"] = "generation"
    s = model.run_model(pd.concat([tidy, gen], ignore_index=True), cfg)["summary"]
    a23 = _row(s, "DUMMY_A", 2023)
    assert a23.irm_derated == pytest.approx((150 - 110) / 110 * 100)   # peak = 1.1 * 100 GW
    assert a23.dc_share == pytest.approx(43.8 / (525.6 * 1.1) * 100)


def test_missing_demand_variable_gives_nan(tidy, cfg):
    cfg["demand_basis"] = "generation"   # fixture has sales only
    s = model.run_model(tidy, cfg)["summary"]
    assert s["irm_derated"].isna().all()


def test_invalid_demand_basis(tidy, cfg):
    cfg["demand_basis"] = "consumption"
    with pytest.raises(ValueError, match="demand_basis"):
        model.run_model(tidy, cfg)


def test_margin_year_by_grid_source(tidy, cfg):
    cfg["erosion"]["margin_year"] = 2023
    cfg["erosion"]["margin_year_by_grid_source"] = {"DUMMY_FIXTURE": 2030}
    s = model.run_model(tidy, cfg)["summary"]
    r = _row(s, "DUMMY_A", 2030)
    assert r.margin_year == 2030
    assert r.erosion_low == pytest.approx(5 / 38 * 100)   # buffer measured in 2030


def test_vre_multiplier_scales_only_renewables(tidy, cfg):
    base = _row(model.run_model(tidy, cfg)["metrics"], "DUMMY_A", 2023)
    hi = _row(model.run_model(tidy, cfg, vre_multiplier=1.25)["metrics"], "DUMMY_A", 2023)
    assert hi.firm_capacity_gw - base.firm_capacity_gw == pytest.approx(100 * 0.2 * 0.25)
    assert hi.firm_non_vre_gw == pytest.approx(base.firm_non_vre_gw)


def test_tech_factors_from_classes(base_cfg):
    f = model.tech_factors(base_cfg)
    assert f["combined_cycle"] == 0.78 and f["pumped_storage"] == 0.68 and f["solar"] == 0.10
    assert f["hydro"] == 0.75 and model.tech_factors(base_cfg, class_overrides={"hydro_conventional": 0.35})["hydro"] == 0.35
    f2 = model.tech_factors(base_cfg, vre_multiplier=1.25)
    assert f2["onshore_wind"] == pytest.approx(0.34 * 1.25) and f2["nuclear"] == 0.96


# --- calibrated load factor ------------------------------------------------

def test_calibrated_lf_reproduces_fixed_case(tidy, cfg):
    # DUMMY_A 2023: 525.6 TWh / (8.76 * 100 GW) = 0.6 -> same results as the fixed LF 0.6
    cfg["load_factor"]["method"] = "calibrated"
    cfg["load_factor"]["observed_peaks"] = {"DUMMY_A": [{"year": 2023, "peak_gw": 100.0, "source": "test"}]}
    m = model.run_model(tidy, cfg)["metrics"]
    a = m[m["region"] == "DUMMY_A"]
    assert a["load_factor"].unique() == pytest.approx([0.6])
    assert set(a["lf_year"]) == {2023}
    assert _row(m, "DUMMY_A", 2030).peak_demand_gw == pytest.approx(110.0)
    assert _row(model.run_model(tidy, cfg)["summary"], "DUMMY_A", 2030).erosion_low == pytest.approx(10.0)
    assert set(a["lf_method"]) == {model.LF_CALIBRATED}


def test_no_observed_peak_falls_back_to_assumed_lf(tidy, cfg):
    cfg["load_factor"]["method"] = "calibrated"
    cfg["load_factor"]["baseline"] = 0.6
    cfg["load_factor"]["observed_peaks"] = {"DUMMY_A": [{"year": 2023, "peak_gw": 100.0, "source": "test"}]}
    res = model.run_model(tidy, cfg)
    m, s = res["metrics"], res["summary"]
    b = m[m["region"] == "DUMMY_B"]
    # DUMMY_B has no observed peak -> assumed LF = baseline, flagged, metrics computed
    assert set(b["lf_method"]) == {model.LF_ASSUMED}
    assert (b["load_factor"] == 0.6).all() and b["lf_year"].isna().all()
    assert set(s.loc[s["region"] == "DUMMY_B", "lf_method"]) == {model.LF_ASSUMED}
    assert set(s.loc[s["region"] == "DUMMY_A", "lf_method"]) == {model.LF_CALIBRATED}
    # same numbers as the fixed method at LF 0.6
    cfg_fixed = copy.deepcopy(cfg)
    cfg_fixed["load_factor"]["method"] = "fixed"
    fixed = model.run_model(tidy, cfg_fixed)["summary"]
    cols = ["irm_nameplate", "irm_derated", "dc_share", "dc_peak_low_pct_peak", "erosion_low"]
    pd.testing.assert_frame_equal(s.loc[s["region"] == "DUMMY_B", cols].reset_index(drop=True),
                                  fixed.loc[fixed["region"] == "DUMMY_B", cols].reset_index(drop=True))


def test_lf_method_for_fixed_and_override(tidy, cfg):
    assert set(model.run_model(tidy, cfg)["summary"]["lf_method"]) == {model.LF_FIXED}
    assert set(model.run_model(tidy, cfg, lf=0.6)["summary"]["lf_method"]) == {model.LF_OVERRIDE}


def test_calibration_uses_first_year_with_data(tidy, cfg):
    cfg["load_factor"]["method"] = "calibrated"
    cfg["load_factor"]["observed_peaks"] = {"DUMMY_A": [
        {"year": 2024, "peak_gw": 1.0, "source": "no 2024 data in fixture"},
        {"year": 2030, "peak_gw": 120.0, "source": "test"}]}
    m = model.run_model(tidy, cfg)["metrics"]
    r = _row(m, "DUMMY_A", 2030)
    assert r.lf_year == 2030 and r.load_factor == pytest.approx(578.16 / (8.76 * 120))
    assert r.peak_demand_gw == pytest.approx(120.0)


def test_calibrated_lf_out_of_range_raises(tidy, cfg):
    cfg["load_factor"]["method"] = "calibrated"
    cfg["load_factor"]["observed_peaks"] = {"DUMMY_A": [{"year": 2023, "peak_gw": 50.0, "source": "x"}]}  # LF 1.2
    with pytest.raises(ValueError, match="Load factor"):
        model.run_model(tidy, cfg)


def test_scalar_lf_overrides_calibration(tidy, cfg):
    cfg["load_factor"]["method"] = "calibrated"
    cfg["load_factor"]["observed_peaks"] = {}
    m = model.run_model(tidy, cfg, lf=0.6)["metrics"]
    assert (m["load_factor"] == 0.6).all()


# --- end-use perimeter ------------------------------------------------------

def _with_end_use(tidy):
    a = tidy[(tidy["region"] == "DUMMY_A") & (tidy["variable"] == "capacity")]
    eu = pd.concat([a.assign(variable="end_use_capacity", value=20.0),
                    a.assign(variable="capacity_end_use_coal_gw", value=10.0),
                    a.assign(variable="capacity_end_use_renewables_gw", value=10.0)], ignore_index=True)
    gen = tidy[tidy["variable"] == "sales"].assign(variable="generation")
    return pd.concat([tidy, eu, gen], ignore_index=True)


def test_end_use_capacity_added_with_generation_basis(tidy, cfg):
    cfg["demand_basis"] = "generation"
    r = _row(model.run_model(_with_end_use(tidy), cfg)["metrics"], "DUMMY_A", 2023)
    assert r.nameplate_capacity_gw == pytest.approx(280.0)              # 260 + 20
    assert r.firm_capacity_gw == pytest.approx(150 + 10 * 0.8 + 10 * 0.2)
    assert r.irm_derated == pytest.approx(60.0)


def test_end_use_capacity_ignored_with_sales_basis(tidy, cfg):
    cfg["demand_basis"] = "sales"
    r = _row(model.run_model(_with_end_use(tidy), cfg)["metrics"], "DUMMY_A", 2023)
    assert r.nameplate_capacity_gw == pytest.approx(260.0)
    assert r.firm_capacity_gw == pytest.approx(150.0)


# --- sanity checks (logged, never raised) -----------------------------------

def test_sanity_checks_log_without_raising(tidy, cfg, caplog):
    cfg["sanity_checks"] = [
        {"region": "DUMMY_A", "year": 2023, "metric": "irm_derated", "min": 0.0},
        {"region": "DUMMY_B", "year": 2023, "metric": "irm_derated", "min": 0.0, "grid_source": "DUMMY_FIXTURE"},
    ]
    m = model.run_model(tidy, cfg)["metrics"]
    res = model.sanity_checks(m, cfg)
    assert [r["ok"] for r in res] == [True, False]
    assert res[1]["min_value"] == pytest.approx(-20.0)
