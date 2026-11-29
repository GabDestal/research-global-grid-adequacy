"""Schema / unit checks on the tidy table."""
import pandas as pd
import pytest

from src.data_processing import TIDY_COLUMNS, harmonise_units, load_tidy, validate_tidy
from src.utils import PROJECT_ROOT, load_config

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "dummy_tidy.csv"


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture
def tidy():
    return load_tidy(FIXTURE)


def test_fixture_has_exact_schema(tidy):
    assert list(tidy.columns) == TIDY_COLUMNS


def test_fixture_validates(tidy, cfg):
    validate_tidy(tidy, cfg)


def test_fixture_is_labelled_dummy(tidy):
    assert (tidy["source"] == "DUMMY_FIXTURE").all()
    assert tidy["region"].str.startswith("DUMMY_").all()


def test_wrong_columns_rejected(tidy):
    with pytest.raises(ValueError, match="Columns"):
        validate_tidy(tidy.drop(columns="unit"))


def test_nulls_rejected(tidy):
    tidy.loc[0, "value"] = None
    with pytest.raises(ValueError, match="null"):
        validate_tidy(tidy)


def test_negative_values_rejected(tidy):
    tidy.loc[0, "value"] = -1.0
    with pytest.raises(ValueError, match="negative"):
        validate_tidy(tidy)


def test_wrong_unit_for_variable_rejected(tidy, cfg):
    tidy.loc[tidy["variable"] == "capacity", "unit"] = "TWh"
    with pytest.raises(ValueError, match="capacity"):
        validate_tidy(tidy, cfg)


def test_duplicate_keys_rejected(tidy):
    with pytest.raises(ValueError, match="duplicate"):
        validate_tidy(pd.concat([tidy, tidy.iloc[[0]]], ignore_index=True))


def test_harmonise_units():
    df = pd.DataFrame({
        "region": ["X"] * 4, "year": [2023] * 4, "scenario": ["Base"] * 4,
        "source": ["DUMMY_FIXTURE"] * 4, "variable": ["sales", "sales", "capacity", "sales"],
        "value": [1500.0, 2.0e6, 4000.0, 3.0], "unit": ["GWh", "MWh", "MW", "billion kWh"],
    })
    out = harmonise_units(df)
    assert out["value"].tolist() == pytest.approx([1.5, 2.0, 4.0, 3.0])
    assert out["unit"].tolist() == ["TWh", "TWh", "GW", "TWh"]


def test_harmonise_unknown_unit():
    df = pd.DataFrame({"value": [1.0], "unit": ["kWh/yr"]})
    with pytest.raises(ValueError, match="Unknown units"):
        harmonise_units(df)
