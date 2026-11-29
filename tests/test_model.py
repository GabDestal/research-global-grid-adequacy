"""Unit tests for src/model.py: known inputs -> known outputs."""
import math

import numpy as np
import pandas as pd
import pytest

from src import model
from src.data_processing import load_tidy
from src.utils import PROJECT_ROOT, load_config

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "dummy_tidy.csv"


@pytest.fixture(scope="module")
def cfg():
    return load_config()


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


def test_margin_erosion_known_values():
    # ΔDC = 87.6 TWh at LF=1 -> 10 GW; ΔC = 40 GW -> 25 %
    # P0 = 1000 / 5.256 ; buffer0 = 250 - P0
    res = model.margin_erosion(
        dc_twh_start=50, dc_twh_end=137.6,
        capacity_gw_start=250, capacity_gw_end=290,
        sales_twh_start=1000, lf_system=0.6, lf_dc=1.0,
    )
    p0 = 1000 / 5.256
    assert res["dc_delta_gw"] == pytest.approx(10.0)
    assert res["capacity_delta_gw"] == pytest.approx(40.0)
    assert res["erosion_of_additions_pct"] == pytest.approx(25.0)
    assert res["buffer_start_gw"] == pytest.approx(250 - p0)
    assert res["erosion_of_buffer_pct"] == pytest.approx(10.0 / (250 - p0) * 100)


def test_margin_erosion_no_capacity_additions_is_nan():
    res = model.margin_erosion(10, 53.8, 110, 110, 500, 0.6)
    assert math.isnan(res["erosion_of_additions_pct"])
    assert res["dc_delta_gw"] == pytest.approx(5.0)


def test_margin_erosion_negative_buffer_is_nan():
    # capacity below peak in base year -> no buffer to erode
    res = model.margin_erosion(0, 8.76, 50, 60, 1000, 0.6)
    assert res["buffer_start_gw"] < 0
    assert math.isnan(res["erosion_of_buffer_pct"])


# --- table-level runners ---------------------------------------------------

def test_run_model_on_fixture(cfg):
    res = model.run_model(load_tidy(FIXTURE), cfg)
    m = res["metrics"].set_index(["region", "year"])

    # DUMMY_A 2023: IRM = 250 * 5.256 / 1000 - 1 = 31.4 %
    assert m.loc[("DUMMY_A", 2023), "irm_pct"] == pytest.approx(31.4)
    assert m.loc[("DUMMY_A", 2023), "dc_share_pct"] == pytest.approx(5.0)
    # DUMMY_A 2035: IRM = 290 * 5.256 / 1200 - 1 = 27.02 %
    assert m.loc[("DUMMY_A", 2035), "irm_pct"] == pytest.approx(27.02)
    assert (m["load_factor"] == cfg["load_factor"]["baseline"]).all()

    e = res["erosion"].set_index("region")
    assert e.loc["DUMMY_A", "erosion_of_additions_pct"] == pytest.approx(25.0)
    assert math.isnan(e.loc["DUMMY_B", "erosion_of_additions_pct"])


def test_run_model_lf_override(cfg):
    tidy = load_tidy(FIXTURE)
    lo = model.run_model(tidy, cfg, lf=0.55)["metrics"]["irm_pct"]
    hi = model.run_model(tidy, cfg, lf=0.65)["metrics"]["irm_pct"]
    assert (hi > lo).all()


def test_to_wide_rejects_duplicate_sources(cfg):
    tidy = load_tidy(FIXTURE)
    dup = tidy.iloc[[0]].assign(source="OTHER")
    with pytest.raises(ValueError, match="Duplicate"):
        model.to_wide(pd.concat([tidy, dup]), cfg)


def test_missing_variable_gives_nan(cfg):
    tidy = load_tidy(FIXTURE)
    tidy = tidy[tidy["variable"] != "dc_consumption"]
    res = model.run_model(tidy, cfg)
    assert res["metrics"]["dc_share_pct"].isna().all()
    assert res["erosion"].empty
