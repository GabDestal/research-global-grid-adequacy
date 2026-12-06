"""Regression tests for two fixes:
1. lf_sensitivity sweeps around each row's own LF, so its band contains the baseline IRM.
2. the validation loader accepts the EIA Retrospective file in its native WIDE layout.
"""
import copy

import numpy as np
import pandas as pd
import pytest

from src import uncertainty, validation
from src.data_processing import load_tidy
from src.utils import PROJECT_ROOT, load_config

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "dummy_tidy.csv"


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    c["regions"] = ["DUMMY_A", "DUMMY_B"]
    c["demand_basis"] = "sales"
    c["load_factor"]["method"] = "fixed"
    c["load_factor"]["baseline"] = 0.70  # deliberately OUTSIDE load_factor.range (0.55-0.65)
    c["capacity_derating"]["classes"] = {"coal": 0.8, "renewables": 0.2, "combined_cycle": 1.0}
    c["capacity_derating"]["tech_class"] = {t: t for t in ("coal", "renewables", "combined_cycle")}
    c["capacity_derating"]["variable_renewable_classes"] = ["renewables"]
    c["years"]["base_year"] = 2023
    c["erosion"] = {"horizon_years": [2030, 2035], "margin_year": None, "margin_year_by_grid_source": {}}
    c["monte_carlo"]["load_factor"] = {"half_width": 0.03}
    return c


def test_lf_band_contains_baseline(cfg):
    band = uncertainty.lf_sensitivity(load_tidy(FIXTURE), cfg).dropna(subset=["irm_baseline"])
    assert not band.empty
    assert (band["irm_min"] <= band["irm_baseline"] + 1e-9).all()
    assert (band["irm_baseline"] <= band["irm_max"] + 1e-9).all()
    # higher LF -> lower peak -> higher IRM, so the band has non-zero width
    assert (band["irm_max"] - band["irm_min"] > 0).all()


def test_retrospective_wide_layout_is_melted(tmp_path, cfg):
    series = "CNSM_NA_ELEP_NA_ELS_NA_USA_BLNKWH"
    wide = pd.DataFrame({
        "edition": ["2020", "2020", "", ""],
        "case_name": ["REFERENCE", "REFERENCE", "", ""],
        "product": ["AEO", "AEO", "MER", "MER"],
        "year": [2021, 2022, 2021, 2022],
        series: [3800.0, 3850.0, 3760.0, 3820.0],
        "GEN_NA_ALLS_NA_SLR_NA_NA_BLNKWH": [1.0, 2.0, 3.0, 4.0],  # unmapped series is ignored
    })
    retro = tmp_path / "eia" / "retrospective"
    retro.mkdir(parents=True)
    wide.to_csv(retro / "dashappdata_allcases.csv", index=False)
    cfg["paths"]["raw_eia"] = str(tmp_path / "eia")

    out = validation._load_retrospective(cfg)
    assert out is not None and len(out) == 4
    assert set(out["variable"]) == {"sales"}
    mer = out[out["product"] == "MER"].set_index("year")["value"]
    assert np.isclose(mer.loc[2022], 3820.0)
    assert set(out.loc[out["product"] == "AEO", "vintage"]) == {2020}
