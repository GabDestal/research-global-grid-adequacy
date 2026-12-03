"""Monte Carlo intervals and derating sensitivity on the dummy fixture
(see tests/fixtures/README.md for the hand-computed deterministic values)."""
import copy

import numpy as np
import pandas as pd
import pytest

from src import model, uncertainty
from src.data_processing import load_tidy
from src.utils import PROJECT_ROOT, load_config

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "dummy_tidy.csv"


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    c["regions"] = ["DUMMY_A", "DUMMY_B"]
    c["demand_basis"] = "sales"
    c["load_factor"]["method"] = "fixed"
    c["load_factor"]["baseline"] = 0.6
    c["capacity_derating"]["classes"] = {"coal": 0.8, "renewables": 0.2, "combined_cycle": 1.0}
    c["capacity_derating"]["tech_class"] = {t: t for t in ("coal", "renewables", "combined_cycle")}
    c["capacity_derating"]["variable_renewable_classes"] = ["renewables"]
    c["capacity_derating"]["renewable_multipliers"] = [0.75, 1.25]
    c["years"]["base_year"] = 2023
    c["erosion"] = {"horizon_years": [2030, 2035], "margin_year": None, "margin_year_by_grid_source": {}}
    c["monte_carlo"]["n_draws"] = 4000
    c["monte_carlo"]["load_factor"] = {"half_width": 0.05}   # LF in [0.55, 0.65]
    c["capacity_derating"]["class_sensitivities"] = {"coal": [0.5]}
    return c


@pytest.fixture
def tidy():
    return load_tidy(FIXTURE)


def _degenerate(cfg):
    mc = cfg["monte_carlo"]
    mc["load_factor"] = {"half_width": 0.0}
    mc["renewable_derating_multiplier"] = {"low": 1.0, "high": 1.0}


def _get(df, region, year, metric):
    m = (df["region"] == region) & (df["year"] == year) & (df["metric"] == metric)
    assert m.sum() == 1
    return df[m].iloc[0]


def test_columns_and_reproducible(tidy, cfg):
    a = uncertainty.monte_carlo(tidy, cfg)
    b = uncertainty.monte_carlo(tidy, cfg)
    assert list(a.columns) == [*uncertainty.INTERVAL_COLUMNS, "p5", "p50", "p95", "share_valid"]
    pd.testing.assert_frame_equal(a, b)
    ok = a.dropna(subset=["p5"])
    assert (ok["p5"] <= ok["p50"]).all() and (ok["p50"] <= ok["p95"]).all()
    assert set(a.loc[a["metric"] == "erosion", "year"]) == {2030, 2035}


def test_degenerate_draws_reproduce_deterministic_irm(tidy, cfg):
    _degenerate(cfg)
    mc = uncertainty.monte_carlo(tidy, cfg)
    r = _get(mc, "DUMMY_A", 2023, "irm_derated")
    assert r["p5"] == pytest.approx(50.0) and r["p95"] == pytest.approx(50.0)


def test_dc_peak_uniform_between_low_and_high(tidy, cfg):
    _degenerate(cfg)
    # DUMMY_A 2030: erosion is 10 % at the low band and 20 % at the high band -> U(10, 20)
    r = _get(uncertainty.monte_carlo(tidy, cfg), "DUMMY_A", 2030, "erosion")
    assert r["p5"] == pytest.approx(10.5, abs=0.15)
    assert r["p50"] == pytest.approx(15.0, abs=0.3)
    assert r["p95"] == pytest.approx(19.5, abs=0.15)
    assert r["share_valid"] == 1.0


def test_negative_buffer_gives_no_valid_erosion(tidy, cfg):
    r = _get(uncertainty.monte_carlo(tidy, cfg), "DUMMY_B", 2030, "erosion")
    assert r["share_valid"] == 0.0 and np.isnan(r["p50"])


def test_lf_and_multiplier_widen_irm(tidy, cfg):
    r = _get(uncertainty.monte_carlo(tidy, cfg), "DUMMY_A", 2023, "irm_derated")
    # LF in [0.55, 0.65] -> peak in [92.3, 109.1] GW; m in [0.75, 1.25] -> F in [145, 155] GW
    lo = (145 - 100 * 0.6 / 0.55) / (100 * 0.6 / 0.55) * 100
    hi = (155 - 100 * 0.6 / 0.65) / (100 * 0.6 / 0.65) * 100
    assert lo < r["p5"] < 50.0 < r["p95"] < hi


def test_firm_split_into_vre_and_non_vre(tidy, cfg):
    m = model.run_model(tidy, cfg)["metrics"]
    a = m[(m["region"] == "DUMMY_A") & (m["year"] == 2023)].iloc[0]
    assert a["firm_vre_gw"] == pytest.approx(20.0)        # 100 GW renewables * 0.2
    assert a["firm_non_vre_gw"] == pytest.approx(130.0)   # 150 * 0.8 + 10 * 1.0
    assert a["firm_vre_gw"] + a["firm_non_vre_gw"] == pytest.approx(a["firm_capacity_gw"])


def test_derating_sensitivity(tidy, cfg):
    s = uncertainty.derating_sensitivity(tidy, cfg)
    assert list(s.columns) == ["case", "vre_multiplier", "class_override", *model.SUMMARY_COLUMNS]
    assert list(s["case"].unique()) == ["reference", "vre_x0.75", "vre_x1.25", "coal=0.5"]
    irm = s[(s["region"] == "DUMMY_A") & (s["year"] == 2023)].set_index("case")["irm_derated"]
    assert irm["reference"] == pytest.approx(50.0)
    assert irm["vre_x0.75"] == pytest.approx(45.0)   # F = 130 + 15
    assert irm["vre_x1.25"] == pytest.approx(55.0)   # F = 130 + 25
    assert irm["coal=0.5"] == pytest.approx(5.0)     # F = 150*0.5 + 20 + 10 = 105


def test_mc_lf_centred_on_row_lf(tidy, cfg):
    cfg["monte_carlo"]["load_factor"] = {"half_width": 0.03}
    cfg["monte_carlo"]["renewable_derating_multiplier"] = {"low": 1.0, "high": 1.0}
    r = _get(uncertainty.monte_carlo(tidy, cfg), "DUMMY_A", 2023, "irm_derated")
    # LF in [0.57, 0.63] -> peak in [95.2, 105.3] GW, F = 150
    assert (150 - 100 * 0.6 / 0.57) / (100 * 0.6 / 0.57) * 100 <= r["p5"]
    assert r["p95"] <= (150 - 100 * 0.6 / 0.63) / (100 * 0.6 / 0.63) * 100
    assert r["p50"] == pytest.approx(50.0, abs=1.0)


def test_assumed_lf_drawn_from_range(tidy, cfg):
    # DUMMY_A calibrated (peak 100 GW -> LF 0.6), DUMMY_B without observed peak -> assumed LF
    cfg["load_factor"]["method"] = "calibrated"
    cfg["load_factor"]["baseline"] = 0.6
    cfg["load_factor"]["range"] = [0.55, 0.65]
    cfg["load_factor"]["observed_peaks"] = {"DUMMY_A": [{"year": 2023, "peak_gw": 100.0, "source": "test"}]}
    _degenerate(cfg)   # calibrated rows: half-width 0 -> no LF spread; multiplier fixed at 1
    mc = uncertainty.monte_carlo(tidy, cfg)
    a = _get(mc, "DUMMY_A", 2023, "irm_derated")
    assert a["lf_method"] == model.LF_CALIBRATED
    assert a["p5"] == pytest.approx(50.0) and a["p95"] == pytest.approx(50.0)
    b = _get(mc, "DUMMY_B", 2023, "irm_derated")
    assert b["lf_method"] == model.LF_ASSUMED
    # DUMMY_B 2023: F = 80 GW, P = 100 * 0.6 / LF with LF ~ U(0.55, 0.65)
    irm = lambda lf: (80 - 100 * 0.6 / lf) / (100 * 0.6 / lf) * 100
    assert irm(0.55) <= b["p5"] < b["p50"] < b["p95"] <= irm(0.65)
    assert b["p50"] == pytest.approx(irm(0.60), abs=0.5)
