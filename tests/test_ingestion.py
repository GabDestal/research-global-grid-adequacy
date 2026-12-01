"""Loader tests: quad -> TWh conversion and AEO row matching.

Synthetic sheets mimic the AEO .xlsx layout, so these run without the raw data.
Tests marked `needs_raw` also check the real downloaded files and are skipped
when data/raw/ is empty (the raw files are gitignored).
"""
import copy

import numpy as np
import pandas as pd
import pytest

from src.data_ingestion import (
    LOADER_COLUMNS,
    _read_sheet,
    aeo_metadata,
    check_capacity_totals,
    convert_units,
    load_eia_aeo,
    load_iea_annex,
    parse_aeo_sheet,
    quad_to_twh,
    select_aeo_rows,
)
from src.utils import load_config, resolve_path


@pytest.fixture(scope="module")
def cfg():
    return load_config()


# ---------------------------------------------------------------------------
# quad Btu -> TWh
# ---------------------------------------------------------------------------

def test_quad_factor_in_config_is_29307(cfg):
    assert cfg["units"]["conversions"]["quad Btu -> TWh"] == pytest.approx(293.07)


def test_quad_factor_matches_physical_definition(cfg):
    btu_per_kwh = 3412.14
    expected = 1e15 / btu_per_kwh / 1e9  # quad -> kWh -> TWh
    assert quad_to_twh(1.0, cfg) == pytest.approx(expected, rel=1e-4)


def test_quad_to_twh_scalar_and_series(cfg):
    assert quad_to_twh(0.0, cfg) == 0.0
    assert quad_to_twh(2.0, cfg) == pytest.approx(586.14)
    s = pd.Series([0.5, 1.0], index=[2025, 2026])
    out = quad_to_twh(s, cfg)
    assert list(out.index) == [2025, 2026]
    np.testing.assert_allclose(out.to_numpy(), [146.535, 293.07])


def test_same_unit_is_identity_and_unknown_conversion_raises(cfg):
    assert convert_units(5.0, "GW", "GW", cfg) == 5.0
    assert convert_units(5.0, "billion kWh", "TWh", cfg) == 5.0
    with pytest.raises(KeyError, match="MWh -> TWh"):
        convert_units(5.0, "MWh", "TWh", cfg)


# ---------------------------------------------------------------------------
# AEO sheet parsing and row matching (synthetic sheet, real layout)
# ---------------------------------------------------------------------------

HEADER_ROW = 10  # 1-based, as in config


def _aeo_sheet(rows: list[tuple[str | None, str, list]], years=(2025, 2026, 2027)) -> pd.DataFrame:
    """Build an object frame shaped like an AEO sheet: metadata in rows 3-5,
    years in row 10 cols C.. plus a trailing CAGR column, data rows below."""
    ncol = 2 + len(years) + 1
    grid = [[None] * ncol for _ in range(HEADER_ROW - 1)]
    grid[0][1] = "cb2026.d021826b"
    grid[2][2:4] = ["Report", "Annual Energy Outlook 2026"]
    grid[3][2:6] = ["Scenario", "cb2026", None, "Counterfactual Baseline"]
    grid[4][2:4] = ["Datekey", "d021826b"]
    grid.append([None, " Header", *years, f"{years[0]}-{years[-1]}"])
    grid.append([None] * ncol)
    for key, label, values in rows:
        grid.append([key, label, *values])
    return pd.DataFrame(grid, dtype=object)


DC_ROWS = [
    (None, "Electricity", [None, None, None, None]),
    ("CKI000:ga_DataCtrServ", "   Data Center Servers 4/", [0.1, 0.2, 0.3, "5.0%"]),
    ("CKI000:la_DataCtrServ", "   Data Center Servers 4/", [0.1, 0.2, 0.3, "5.0%"]),
    ("CKI000:oa_DataCtrServ", "   Data Center Servers 4/", [9.1, 9.2, 9.3, "1.0%"]),
    ("CKI000:ga_DataCtrServX", "   decoy with shared prefix", [7.0, 7.0, 7.0, "--"]),
    (None, "Data source: EIA", [None, None, None, None]),
]


def test_parse_drops_cagr_and_keyless_rows():
    t = parse_aeo_sheet(_aeo_sheet(DC_ROWS), HEADER_ROW)
    assert list(t.columns) == [2025, 2026, 2027]
    assert all(isinstance(c, int) for c in t.columns)
    assert "--" not in t.to_numpy() and "5.0%" not in t.to_numpy()
    assert list(t.index) == [
        "CKI000:ga_DataCtrServ", "CKI000:la_DataCtrServ", "CKI000:oa_DataCtrServ", "CKI000:ga_DataCtrServX",
    ]


def test_select_matches_ga_not_oa_row():
    t = parse_aeo_sheet(_aeo_sheet(DC_ROWS), HEADER_ROW)
    sel = select_aeo_rows(t, ["CKI000:ga_DataCtrServ"])
    assert sel.index.tolist() == ["CKI000:ga_DataCtrServ"]
    assert sel.iloc[0].tolist() == [0.1, 0.2, 0.3]  # not the oa_ (with losses) values


def test_select_is_exact_not_prefix_or_substring():
    t = parse_aeo_sheet(_aeo_sheet(DC_ROWS), HEADER_ROW)
    with pytest.raises(KeyError, match="CKI000:ga_DataCtr"):
        select_aeo_rows(t, ["CKI000:ga_DataCtr"])
    with pytest.raises(KeyError, match="DataCtrServ"):
        select_aeo_rows(t, ["DataCtrServ"])


def test_select_strips_whitespace_in_column_a():
    rows = [("  EGC000:ga_TotalElectric ", "Total", [1.0, 2.0, 3.0, "1%"])]
    t = parse_aeo_sheet(_aeo_sheet(rows), HEADER_ROW)
    assert select_aeo_rows(t, ["EGC000:ga_TotalElectric"]).iloc[0].tolist() == [1.0, 2.0, 3.0]


def test_missing_key_raises():
    t = parse_aeo_sheet(_aeo_sheet(DC_ROWS), HEADER_ROW)
    with pytest.raises(KeyError, match="ESD000:ia_Total"):
        select_aeo_rows(t, ["CKI000:ga_DataCtrServ", "ESD000:ia_Total"])


def test_duplicate_key_raises():
    rows = DC_ROWS + [("CKI000:ga_DataCtrServ", "dup", [1, 1, 1, "--"])]
    with pytest.raises(ValueError, match="Duplicate"):
        parse_aeo_sheet(_aeo_sheet(rows), HEADER_ROW)


def test_non_numeric_cell_in_selected_row_raises():
    rows = [("ESD000:ia_Total", "Total", [1.0, "NA", 3.0, "--"])]
    t = parse_aeo_sheet(_aeo_sheet(rows), HEADER_ROW)
    with pytest.raises(ValueError, match="Non-numeric"):
        select_aeo_rows(t, ["ESD000:ia_Total"])


def test_wrong_header_row_raises():
    with pytest.raises(ValueError, match="integer years"):
        parse_aeo_sheet(_aeo_sheet(DC_ROWS), HEADER_ROW - 1)


def test_metadata_reads_scenario_from_sheet():
    meta = aeo_metadata(_aeo_sheet(DC_ROWS), HEADER_ROW)
    assert meta["Report"] == "Annual Energy Outlook 2026"
    assert meta["Scenario"] == "cb2026"
    assert meta["Scenario name"] == "Counterfactual Baseline"


def _capacity_rows(ba_total=250.0, ca_total=10.0, ga_total=260.0):
    """Synthetic Table 9 rows: ba = coal 150 + renewables 100, ca = combined cycle 10."""
    return [
        ("EGC000:ba_CoalSteam", "Coal", [150.0, 150.0, 150.0, "1%"]),
        ("EGC000:ba_RenewableSour", "Renewables", [ba_total - 150.0] * 3 + ["1%"]),
        ("EGC000:ba_Total", "Total", [ba_total] * 3 + ["1%"]),
        ("EGC000:ca_CombinedCycle", "Combined Cycle", [ca_total] * 3 + ["1%"]),
        ("EGC000:ca_RenewableSour", "Renewable Sources", [0.0] * 3 + ["--"]),
        ("EGC000:ca_Total", "Total", [ca_total] * 3 + ["1%"]),
        ("EGC000:ga_TotalElectric", "Total Electric", [ga_total] * 3 + ["1%"]),
        *END_USE_ROWS,
    ]


# End-use sectors (outside ga_TotalElectric): 1 coal + 4 gas + 5 renewables = 10 GW
END_USE_ROWS = [
    ("EGC000:ha_Coal", "Coal", [1.0] * 3 + ["--"]),
    ("EGC000:ha_Petroleum", "Petroleum", [0.0] * 3 + ["--"]),
    ("EGC000:ha_NaturalGas", "Natural Gas", [4.0] * 3 + ["--"]),
    ("EGC000:ha_OtherGaseousF", "Other Gaseous Fuels", [0.0] * 3 + ["--"]),
    ("EGC000:ha_RenewableSour", "Renewable Sources", [5.0] * 3 + ["--"]),
    ("EGC000:ha_Other", "Other", [0.0] * 3 + ["--"]),
    ("EGC000:ha_Total", "Total", [10.0] * 3 + ["--"]),
]


def _renewable_rows(hydro=30.0, solar=40.0, wind=30.0, total=None):
    """Synthetic Table 16 electric power sector capacity (sums to the Table 9 renewables, 100 GW)."""
    vals = {"ConventionalH": hydro, "Geothermal": 0.0, "MunicipalSoli": 0.0, "WoodandOtherB": 0.0,
            "SolarPhotovol": solar, "Wind": wind, "OffshoreWind": 0.0}
    rows = [(f"REN000:ba_{k}", k, [v] * 3 + ["1%"]) for k, v in vals.items()]
    total = sum(vals.values()) if total is None else total
    end_use = {"ConventionalH": 0.0, "Geothermal": 0.0, "MunicipalSoli": 0.0, "Biomass": 1.0,
               "SolarPhotovol": 4.0, "WindWind": 0.0}   # sums to ha_RenewableSour = 5
    rows += [("REN000:ba_Total", "Total", [total] * 3 + ["1%"])]
    rows += [(f"REN000:da_{k}", k, [v] * 3 + ["1%"]) for k, v in end_use.items()]
    return rows + [("REN000:da_Total", "Total", [5.0] * 3 + ["1%"])]


def _write_case(directory, cfg, capacity_rows=None, sheet="cb2026.d021826b", renewable_rows=None):
    directory.mkdir(parents=True, exist_ok=True)
    sheets = {
        "aeotab9.xlsx": capacity_rows or _capacity_rows(),
        "aeotab8.xlsx": [("ESD000:ia_Total", "Total", [4000.0, 4100.0, 4200.0, "1%"]),
                         ("ESD000:ga_TotalElectric", "Total Net Generation", [4400.0, 4500.0, 4600.0, "1%"])],
        "aeotab5.xlsx": DC_ROWS,
        "aeotab16.xlsx": renewable_rows or _renewable_rows(),
    }
    for name, rows in sheets.items():
        _aeo_sheet(rows).to_excel(directory / name, sheet_name=sheet, header=False, index=False)


def _local_cfg(cfg, tmp_path, cases):
    c = copy.deepcopy(cfg)
    c["paths"]["raw_eia"] = str(tmp_path)
    c["eia"]["aeo_xlsx"]["cases"] = cases
    return c


CB_CASE = {"label": "Counterfactual Baseline (formerly Reference)", "scenario_key": "cb2026",
           "dir": ".", "sheet": "cb2026.d021826b", "required": True}


def test_load_eia_aeo_end_to_end_on_synthetic_workbooks(tmp_path, cfg):
    _write_case(tmp_path, cfg)
    df = load_eia_aeo(_local_cfg(cfg, tmp_path, [CB_CASE]))

    assert list(df.columns) == LOADER_COLUMNS
    assert set(df["source"]) == {"EIA_AEO2026"}
    assert set(df["scenario"]) == {"Counterfactual Baseline (formerly Reference)"}
    assert set(df["region"]) == {"US"}
    assert not df["exploratory"].any()
    dc = df[df["variable"] == "dc_servers"].set_index("year")
    assert (dc["unit"] == "TWh").all()
    np.testing.assert_allclose(dc["value"], [29.307, 58.614, 87.921])  # 0.1/0.2/0.3 quad
    assert df[df["variable"] == "total_sales_twh"]["value"].tolist() == [4000.0, 4100.0, 4200.0]
    assert df[df["variable"] == "total_generation_twh"]["value"].tolist() == [4400.0, 4500.0, 4600.0]
    assert (df[df["variable"] == "total_capacity_gw"]["unit"] == "GW").all()
    # both blocks emitted, same tech mapping; renewables replaced by the Table 16 split
    assert {"capacity_power_only_coal_gw", "capacity_chp_combined_cycle_gw", "chp_capacity_gw",
            "capacity_electric_power_hydro_gw", "capacity_electric_power_solar_gw",
            "capacity_electric_power_onshore_wind_gw"} <= set(df["variable"])
    assert not df["variable"].str.endswith("_renewables_gw").any()
    y25 = df[df["year"] == 2025]
    caps = y25[y25["variable"].str.match(r"^capacity_.+_gw$") & ~y25["variable"].str.startswith("capacity_end_use_")]
    assert caps["value"].sum() == pytest.approx(260.0)  # still equals ga_TotalElectric
    # end-use block: total row + techs, renewables split by Table 16 (biomass 1 + solar 4)
    eu = y25[y25["variable"].str.startswith("capacity_end_use_")].set_index("variable")["value"]
    assert eu.sum() == pytest.approx(10.0)
    assert y25.set_index("variable").loc["end_use_capacity_gw", "value"] == 10.0
    assert eu["capacity_end_use_solar_gw"] == 4.0 and eu["capacity_end_use_gas_gw"] == 4.0
    assert "capacity_end_use_renewables_gw" not in eu.index


def test_end_use_techs_must_sum_to_total(tmp_path, cfg):
    rows = [r if r[0] != "EGC000:ha_Total" else ("EGC000:ha_Total", "Total", [12.0] * 3 + ["--"])
            for r in _capacity_rows()]
    _write_case(tmp_path, cfg, rows)
    with pytest.raises(ValueError, match="end-use tech rows"):
        load_eia_aeo(_local_cfg(cfg, tmp_path, [CB_CASE]))


def test_table16_split_sums_to_table9_renewables(tmp_path, cfg):
    # Table 16 sum 101 GW vs Table 9 renewables 100 + 0 GW: off by 1 GW > 0.5 tol
    _write_case(tmp_path, cfg, renewable_rows=_renewable_rows(hydro=31.0))
    with pytest.raises(ValueError, match=r"EGC000:ba_RenewableSour \+ EGC000:ca_RenewableSour"):
        load_eia_aeo(_local_cfg(cfg, tmp_path, [CB_CASE]))


def test_table16_split_within_tolerance_passes(tmp_path, cfg):
    _write_case(tmp_path, cfg, renewable_rows=_renewable_rows(hydro=30.4))  # 0.4 GW off
    load_eia_aeo(_local_cfg(cfg, tmp_path, [CB_CASE]))


def test_table16_split_must_sum_to_its_own_total(tmp_path, cfg):
    _write_case(tmp_path, cfg, renewable_rows=_renewable_rows(total=103.0))  # a type missing from config
    with pytest.raises(ValueError, match="REN000:ba_Total"):
        load_eia_aeo(_local_cfg(cfg, tmp_path, [CB_CASE]))


def test_block_totals_must_sum_to_sector_total(tmp_path, cfg):
    _write_case(tmp_path, cfg, _capacity_rows(ga_total=261.0))  # 250 + 10 != 261
    with pytest.raises(ValueError, match="ba_Total.*ca_Total.*ga_TotalElectric"):
        load_eia_aeo(_local_cfg(cfg, tmp_path, [CB_CASE]))


def test_block_total_within_tolerance_passes(tmp_path, cfg):
    _write_case(tmp_path, cfg, _capacity_rows(ga_total=260.4))  # |diff| 0.4 <= 0.5
    load_eia_aeo(_local_cfg(cfg, tmp_path, [CB_CASE]))


def test_tech_rows_must_sum_to_block_total(cfg):
    rows = _capacity_rows()
    rows[0] = ("EGC000:ba_CoalSteam", "Coal", [149.0, 150.0, 150.0, "1%"])  # 1 GW short in 2025
    t = parse_aeo_sheet(_aeo_sheet(rows), HEADER_ROW)
    tspec = cfg["eia"]["aeo_xlsx"]["tables"]["aeotab9.xlsx"]
    with pytest.raises(ValueError, match="power_only tech rows"):
        check_capacity_totals(t, tspec, 0.5, "test")


def test_optional_case_skipped_when_files_absent(tmp_path, cfg):
    _write_case(tmp_path, cfg)
    side = {"label": "High Economic Growth", "scenario_key": "hm2026", "dir": "high", "sheet": None,
            "required": False}
    df = load_eia_aeo(_local_cfg(cfg, tmp_path, [CB_CASE, side]))
    assert set(df["scenario"]) == {CB_CASE["label"]}


def test_required_case_missing_raises(tmp_path, cfg):
    with pytest.raises(FileNotFoundError, match="missing"):
        load_eia_aeo(_local_cfg(cfg, tmp_path, [CB_CASE]))


def test_side_case_loaded_from_its_own_dir_and_only_sheet(tmp_path, cfg):
    _write_case(tmp_path, cfg)
    # side case workbook: different sheet name, scenario key read from the sheet itself
    _write_case(tmp_path / "high", cfg, sheet="whatever.d000000a")
    side = {"label": "High Economic Growth", "scenario_key": "cb2026", "dir": "high", "sheet": None,
            "required": False}
    df = load_eia_aeo(_local_cfg(cfg, tmp_path, [CB_CASE, side]))
    assert set(df["scenario"]) == {CB_CASE["label"], "High Economic Growth"}
    assert not df.duplicated(["region", "year", "scenario", "source", "variable"]).any()


def test_scenario_key_mismatch_raises(tmp_path, cfg):
    _write_case(tmp_path, cfg)
    wrong = {**CB_CASE, "scenario_key": "ref2026"}
    with pytest.raises(ValueError, match="'cb2026' != config scenario_key 'ref2026'"):
        load_eia_aeo(_local_cfg(cfg, tmp_path, [wrong]))


def test_scenario_key_not_set_raises(tmp_path, cfg):
    _write_case(tmp_path, cfg)
    with pytest.raises(ValueError, match="set scenario_key"):
        load_eia_aeo(_local_cfg(cfg, tmp_path, [{**CB_CASE, "scenario_key": None}]))


def test_read_sheet_none_requires_single_sheet(tmp_path):
    path = tmp_path / "two.xlsx"
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame([[1]]).to_excel(xw, sheet_name="a", header=False, index=False)
        pd.DataFrame([[2]]).to_excel(xw, sheet_name="b", header=False, index=False)
    with pytest.raises(ValueError, match="sheets"):
        _read_sheet(path, None)
    assert _read_sheet(path, "b").iat[0, 0] == 2


# ---------------------------------------------------------------------------
# Config consistency
# ---------------------------------------------------------------------------

def test_derating_classes_cover_every_loader_tech(cfg):
    tables = cfg["eia"]["aeo_xlsx"]["tables"]
    techs = set(tables["aeotab9.xlsx"]["breakdown"]["techs"].values())
    techs |= set(tables["aeotab9.xlsx"]["end_use"]["techs"].values())
    for split in tables["aeotab16.xlsx"]["renewable_split"]:
        techs |= set(split["techs"].values())
    techs |= set(cfg["iea_weo"]["capacity"]["products"].values())
    d = cfg["capacity_derating"]
    assert techs <= set(d["tech_class"])
    assert set(d["tech_class"].values()) <= set(d["classes"])
    assert all(0 < f <= 1 for f in d["classes"].values())
    assert set(d["variable_renewable_classes"]) <= set(d["classes"])


def test_pjm_class_ratings(cfg):
    c = cfg["capacity_derating"]["classes"]
    assert c == {"nuclear": 0.96, "coal": 0.85, "gas_cc": 0.78, "gas_ct": 0.67, "onshore_wind": 0.34,
                 "offshore_wind": 0.60, "solar": 0.10, "solar_fixed": 0.07, "hydro": 0.35,
                 "storage_4h": 0.59, "storage_6h": 0.68, "other": 0.75, "hydro_conventional": 0.75}
    tc = cfg["capacity_derating"]["tech_class"]
    assert tc["pumped_storage"] == "storage_6h" and tc["hydro"] == "hydro_conventional"
    assert tc["renewables"] == "solar"
    assert cfg["capacity_derating"]["class_sensitivities"]["hydro_conventional"] == [0.35, 0.85]


def test_dc_peak_method_valid(cfg):
    assert cfg["dc_load"]["dc_peak_method"] in ("low", "high", "both")
    assert "use_dc_capacity_gw" not in cfg["dc_load"]


def test_eia_case_labels_listed_in_scenarios(cfg):
    labels = [c["label"] for c in cfg["eia"]["aeo_xlsx"]["cases"]]
    assert labels == cfg["scenarios"]["eia"]
    assert labels[0] == "Counterfactual Baseline (formerly Reference)"


def test_europe_not_eu(cfg):
    assert "Europe" in cfg["regions"] and "EU" not in cfg["regions"]
    assert cfg["iea"]["regions"]["Europe"] == "Europe"


# ---------------------------------------------------------------------------
# Real downloaded files (skipped when absent)
# ---------------------------------------------------------------------------

def _have(cfg, key, *names):
    d = resolve_path(cfg["paths"][key])
    return all((d / n).exists() for n in names)


needs_aeo = pytest.mark.skipif(
    not _have(load_config(), "raw_eia", "aeotab5.xlsx", "aeotab8.xlsx", "aeotab9.xlsx"),
    reason="AEO .xlsx not in data/raw/eia",
)
needs_iea = pytest.mark.skipif(
    not _have(load_config(), "raw_iea", load_config()["iea"]["file"]),
    reason="IEA data annex not in data/raw/iea",
)


@needs_aeo
def test_real_aeo_values(cfg):
    df = load_eia_aeo(cfg)
    df = df[df["scenario"] == cfg["eia"]["aeo_xlsx"]["cases"][0]["label"]]
    v = df.pivot_table(index="variable", columns="year", values="value")
    assert v.columns.min() == 2025 and v.columns.max() == 2050
    assert v.loc["total_capacity_gw", 2025] == pytest.approx(1247.5956, rel=1e-6)
    assert v.loc["total_sales_twh", 2025] == pytest.approx(4069.2781, rel=1e-6)
    assert v.loc["total_generation_twh", 2025] == pytest.approx(4517.5620, rel=1e-6)
    assert v.loc["capacity_electric_power_solar_gw", 2025] == pytest.approx(154.48204, rel=1e-6)
    assert v.loc["dc_servers", 2025] == pytest.approx(0.3576915264 * 293.07, rel=1e-6)
    # derating inputs: ba_Total + ca_Total == ga_TotalElectric, and each block's techs sum to its total
    tol = cfg["capacity_derating"]["sum_tolerance_gw"]
    total = v.loc["power_only_capacity_gw"] + v.loc["chp_capacity_gw"]
    assert ((total - v.loc["total_capacity_gw"]).abs() <= tol).all()
    # all technology rows (Table 9 non-renewables + Table 16 split) sum to the sector total
    techs = [c for c in v.index if c.startswith("capacity_") and c.endswith("_gw")]
    assert not any(c.endswith("_renewables_gw") for c in techs)
    main = [c for c in techs if not c.startswith("capacity_end_use_")]
    eu = [c for c in techs if c.startswith("capacity_end_use_")]
    assert ((v.loc[main].sum() - v.loc["total_capacity_gw"]).abs() <= tol).all()
    # end-use: EGC000:ha_Total 107.34 GW in 2025, renewables split by Table 16 da_ rows
    assert v.loc["end_use_capacity_gw", 2025] == pytest.approx(107.343, rel=1e-4)
    assert ((v.loc[eu].sum() - v.loc["end_use_capacity_gw"]).abs() <= tol).all()


@needs_iea
def test_real_iea_values(cfg):
    df = load_iea_annex(cfg)
    assert list(df.columns) == LOADER_COLUMNS
    assert not df.duplicated(["region", "year", "scenario", "source", "variable"]).any()

    def val(region, scenario, variable, year):
        m = (df.region == region) & (df.scenario == scenario) & (df.variable == variable) & (df.year == year)
        assert m.sum() == 1
        return df.loc[m].iloc[0]

    r = val("World", "Lift-Off", "dc_capacity_total", 2035)
    assert r.value == 404 and r.exploratory and r.unit == "GW"
    assert not val("World", "Lift-Off", "dc_capacity_total", 2030).exploratory
    assert val("World", "Headwinds", "dc_consumption_total", 2023).value == 361  # history in every scenario
    assert val("World", "Base", "dc_consumption_it_hyperscale", 2024).value == 146  # IT sub-block
    assert val("World", "Base", "dc_consumption_hyperscale", 2024).value == 166
    assert val("US", "Base", "dc_consumption_total", 2024).value == 183
    assert val("Europe", "Base", "dc_load_factor_total", 2030).value == 48
    assert val("CN", "Base", "dc_capacity_it_total", 2030).value == 49

    reg = df[df.region != "World"]
    assert set(reg.region) == {"US", "Europe", "CN"}
    assert set(reg.scenario) == {"Base"}
    assert set(reg.year) == {2020, 2023, 2024, 2030}
    assert set(df[df.exploratory].year) == {2035}
