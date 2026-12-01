"""WEO loader (synthetic long-format file), year interpolation and the regional
DC 2035 scaling. Synthetic data only; labels follow config iea_weo."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.data_ingestion import WEO_COLUMNS, interpolate_years, load_iea_weo, parse_weo
from src.data_processing import OPTIONAL_COLUMNS, TIDY_COLUMNS, scale_regional_dc
from src.utils import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


# --- interpolation ---------------------------------------------------------

def _series(values: dict[int, float], **kw) -> pd.DataFrame:
    base = dict(region="R", scenario="S", source="X", variable="v", unit="GW", exploratory=False)
    base.update(kw)
    return pd.DataFrame([{**base, "year": y, "value": v} for y, v in values.items()])


def test_interpolation_linear_and_flagged():
    out = interpolate_years(_series({2024: 100.0, 2035: 210.0}), {2030: (2024, 2035)})
    assert list(out.columns) == WEO_COLUMNS
    r = out[out["year"] == 2030].iloc[0]
    assert r["value"] == pytest.approx(100 + 110 * 6 / 11)  # = 160
    assert r["interpolated"] and not r["exploratory"]
    assert not out[out["year"] != 2030]["interpolated"].any()


def test_interpolation_keeps_published_value():
    out = interpolate_years(_series({2024: 100.0, 2030: 999.0, 2035: 210.0}), {2030: (2024, 2035)})
    assert out[out["year"] == 2030]["value"].tolist() == [999.0]
    assert not out["interpolated"].any()


def test_interpolation_needs_both_anchors_and_is_per_series():
    df = pd.concat([_series({2024: 0.0, 2035: 11.0}), _series({2024: 5.0}, region="Q")])
    out = interpolate_years(df, {2030: (2024, 2035)})
    assert out[out["year"] == 2030][["region", "value"]].values.tolist() == [["R", 6.0]]


def test_interpolation_propagates_exploratory():
    df = _series({2024: 0.0, 2035: 11.0})
    df.loc[df["year"] == 2035, "exploratory"] = True
    assert interpolate_years(df, {2030: (2024, 2035)}).set_index("year").loc[2030, "exploratory"]


def test_interpolation_target_outside_anchors_raises():
    with pytest.raises(ValueError, match="strictly between"):
        interpolate_years(_series({2024: 0.0, 2035: 1.0}), {2040: (2024, 2035)})


# --- WEO parsing -----------------------------------------------------------

CAP = {"Unabated coal": 100.0, "Unabated natural gas": 200.0, "Oil": 10.0, "Fossil fuels with CCUS": 0.0,
       "Nuclear": 50.0, "Hydro": 80.0, "Bioenergy": 10.0, "Wind": 150.0, "Solar PV": 200.0,
       "Geothermal": 2.0, "Concentrating solar power": 1.0, "Marine": 0.0, "Hydrogen and ammonia": 0.0}
CAP_TOTAL = sum(CAP.values())  # 803


def _weo_raw(scale35=1.5, total_override=None, history_label="Historical"):
    rows = []
    for sc, years in ((history_label, [2023, 2024]),
                      ("Stated Policies Scenario", [2035, 2050]),
                      ("Current Policies Scenario", [2035])):
        for y in years:
            f = scale35 if y >= 2035 else (1.0 if y == 2024 else 0.9)
            for region in ("Europe", "Japan"):
                common = dict(PUBLICATION="WEO 2025", SCENARIO=sc, CATEGORY="Energy", REGION=region, YEAR=y)
                rows.append({**common, "PRODUCT": "Total", "FLOW": "Electricity generation", "UNIT": "TWh",
                             "VALUE": 4000.0 * f})
                for p, v in CAP.items():
                    rows.append({**common, "PRODUCT": p, "FLOW": "Electrical capacity", "UNIT": "GW",
                                 "VALUE": v * f})
                rows.append({**common, "PRODUCT": "Renewables", "FLOW": "Electrical capacity", "UNIT": "GW",
                             "VALUE": 999.0})  # aggregate: ignored
                rows.append({**common, "PRODUCT": "Battery storage", "FLOW": "Electrical capacity", "UNIT": "GW",
                             "VALUE": 20.0 * f})
                rows.append({**common, "PRODUCT": "Total", "FLOW": "Electrical capacity", "UNIT": "GW",
                             "VALUE": (total_override or CAP_TOTAL) * f})
    return pd.DataFrame(rows)


def _val(df, scenario, variable, year):
    m = (df["scenario"] == scenario) & (df["variable"] == variable) & (df["year"] == year)
    assert m.sum() == 1, df[m]
    return df[m].iloc[0]


def test_parse_weo_variables_scenarios_years(cfg):
    df = parse_weo(_weo_raw(), cfg)
    assert list(df.columns) == WEO_COLUMNS
    assert set(df["region"]) == {"Europe"}                       # Japan not configured
    assert set(df["scenario"]) == {"WEO-2025 STEPS", "WEO-2025 CPS"}
    assert set(df["year"]) == {2023, 2024, 2030, 2035}           # 2050 not configured
    assert set(df["source"]) == {"IEA_WEO2025"}
    assert not df.duplicated(["region", "year", "scenario", "source", "variable"]).any()
    # history copied to both scenarios
    assert _val(df, "WEO-2025 CPS", "total_generation_twh", 2024)["value"] == 4000.0
    # capacity: total = mapped products incl. battery (outside the WEO Total)
    assert _val(df, "WEO-2025 STEPS", "total_capacity_gw", 2024)["value"] == pytest.approx(CAP_TOTAL + 20)
    assert _val(df, "WEO-2025 STEPS", "capacity_weo_solar_gw", 2035)["value"] == pytest.approx(300.0)
    assert "capacity_weo_renewables_gw" not in set(df["variable"])


def test_parse_weo_interpolates_2030(cfg):
    df = parse_weo(_weo_raw(scale35=1.55), cfg)
    r = _val(df, "WEO-2025 STEPS", "total_generation_twh", 2030)
    assert r["value"] == pytest.approx(4000 + (6200 - 4000) * 6 / 11)
    assert r["interpolated"]
    assert df[df["year"] == 2030]["interpolated"].all()
    assert not df[df["year"] != 2030]["interpolated"].any()


def test_parse_weo_capacity_must_add_up_to_total(cfg):
    with pytest.raises(ValueError, match="do not add up"):
        parse_weo(_weo_raw(total_override=CAP_TOTAL * 1.05), cfg)   # 5 % > 1 % tolerance
    parse_weo(_weo_raw(total_override=CAP_TOTAL * 1.005), cfg)       # 0.5 % passes


def test_parse_weo_wrong_unit_raises(cfg):
    raw = _weo_raw()
    raw.loc[raw["FLOW"] == "Electricity generation", "UNIT"] = "PJ"
    with pytest.raises(ValueError, match="unit"):
        parse_weo(raw, cfg)


def test_parse_weo_missing_column_raises(cfg):
    with pytest.raises(KeyError, match="FLOW"):
        parse_weo(_weo_raw().drop(columns="FLOW"), cfg)


def test_load_weo_optional_when_absent(tmp_path, cfg):
    c = copy.deepcopy(cfg)
    c["paths"]["raw_iea_weo"] = str(tmp_path / "nothing")
    assert load_iea_weo(c) is None
    c["iea_weo"]["required"] = True
    with pytest.raises(FileNotFoundError):
        load_iea_weo(c)


def test_load_weo_reads_csv(tmp_path, cfg):
    c = copy.deepcopy(cfg)
    c["paths"]["raw_iea_weo"] = str(tmp_path)
    _weo_raw().to_csv(tmp_path / "weo.csv", index=False)
    assert len(load_iea_weo(c)) > 0


# --- regional DC 2035 scaling --------------------------------------------

def _dc_rows():
    rows = []
    for sc, w30, w35 in (("Base", 900.0, 1200.0), ("Lift-Off", 1000.0, 1500.0)):
        rows += [("World", 2030, sc, "IEA", "dc_consumption", w30, "TWh"),
                 ("World", 2035, sc, "IEA", "dc_consumption", w35, "TWh")]
    rows += [("US", 2030, "Base", "IEA", "dc_consumption", 300.0, "TWh"),
             ("US", 2030, "Base", "IEA", "dc_capacity", 60.0, "GW"),   # no World capacity ratio
             ("CN", 2030, "Base", "IEA", "dc_consumption", 150.0, "TWh"),
             ("CN", 2035, "Base", "IEA", "dc_consumption", 175.0, "TWh")]  # already has 2035
    df = pd.DataFrame(rows, columns=TIDY_COLUMNS)
    df["exploratory"] = df["year"] == 2035
    df["interpolated"] = False
    return df


def test_scale_regional_dc_2035(cfg):
    new = scale_regional_dc(_dc_rows(), cfg)
    assert list(new.columns) == TIDY_COLUMNS + OPTIONAL_COLUMNS
    assert len(new) == 1                                     # US consumption only
    r = new.iloc[0]
    assert (r["region"], r["year"], r["scenario"], r["variable"]) == ("US", 2035, "Base", "dc_consumption")
    assert r["value"] == pytest.approx(300 * 1200 / 900)    # regional 2030 * World Base 2035/2030
    assert r["exploratory"] and not r["interpolated"]
    assert r["source"] == cfg["dc_2035_scaling"]["source"]


def test_scale_uses_each_scenarios_own_world_ratio(cfg):
    df = _dc_rows()
    extra = df[(df["region"] == "US") & (df["variable"] == "dc_consumption")].assign(scenario="Lift-Off")
    new = scale_regional_dc(pd.concat([df, extra], ignore_index=True), cfg).set_index("scenario")
    assert new.loc["Base", "value"] == pytest.approx(400.0)
    assert new.loc["Lift-Off", "value"] == pytest.approx(450.0)  # 300 * 1500/1000


def test_scale_on_real_data_if_present(cfg):
    from src.data_ingestion import load_iea_annex
    from src.data_processing import process_iea
    try:
        iea = process_iea(load_iea_annex(cfg), cfg)
    except FileNotFoundError:
        pytest.skip("IEA data annex not in data/raw/iea")
    iea["interpolated"] = False
    new = scale_regional_dc(iea, cfg)
    assert set(new["region"]) == {"US", "Europe", "CN"} and new["exploratory"].all()
    w = iea[(iea["region"] == "World") & (iea["scenario"] == "Base") & (iea["variable"] == "dc_capacity")]
    ratio = w.set_index("year").loc[2035, "value"] / w.set_index("year").loc[2030, "value"]
    us30 = iea[(iea["region"] == "US") & (iea["year"] == 2030) & (iea["variable"] == "dc_capacity")]["value"].iat[0]
    us35 = new[(new["region"] == "US") & (new["variable"] == "dc_capacity")]["value"].iat[0]
    assert np.isclose(us35, us30 * ratio)
