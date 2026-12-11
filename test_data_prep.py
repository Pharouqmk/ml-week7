import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_prep import (EXCLUDED, FEATURE_SETS, RAW_2021, TARGET_CLASSES, build_model_table, feature_lists, load_2021, make_target, parse_percent, parse_productivity)

needs_data = pytest.mark.skipif(not RAW_2021.exists(), reason="the raw survey file is not in the repository (privacy); place 2021_rws.csv in data/raw/")


def test_percentage_answers_are_parsed_correctly():
    s = pd.Series(["I would prefer not to work remotely", "Less than 10% of my time", "10%", "20%", "50% - About half of my time", "60%", "100% - All of my time", "Rarely or never"])
    assert parse_percent(s).tolist() == [0, 5, 10, 20, 50, 60, 100, 0]


def test_target_class_boundaries():
    s = pd.Series(["I would prefer not to work remotely", "Less than 10% of my time", "10%", "40%", "50% - About half of my time", "60%", "90%", "100% - All of my time"])
    assert make_target(s).tolist() == ["none_or_minimal", "none_or_minimal", "some", "some", "some", "majority", "majority", "majority"]


def test_productivity_parsing():
    s = pd.Series(["My productivity is about same when I work remotely", "I’m 10% more productive when working remotely", "I’m 20% less productive when working remotely"])
    assert parse_productivity(s).tolist() == [0, 10, -20]


def test_no_identifier_target_or_sensitive_column_is_a_feature():
    forbidden = set(EXCLUDED) | {"target", "gender", "birth_year", "response_id"}
    for name in FEATURE_SETS:
        num, cat = feature_lists(name)
        assert not (set(num) | set(cat)) & forbidden, name


def test_preference_questions_are_excluded_to_prevent_leakage():
    for leak in ("pref_q4_2020", "pref_2021", "hybrid_frequency_preferred"):
        assert leak in EXCLUDED


@needs_data
def test_target_distribution_matches_the_documented_counts():
    t = build_model_table(load_2021())
    assert len(t) == 1512 and t["target"].value_counts().to_dict() == {"some": 686, "majority": 635, "none_or_minimal": 191}


@needs_data
def test_model_table_has_no_missing_values_and_all_features_exist():
    t = build_model_table(load_2021())
    assert not t.isna().any().any()
    for name in FEATURE_SETS:
        num, cat = feature_lists(name); assert set(num + cat) <= set(t.columns)


@needs_data
def test_response_ids_are_unique_in_2021():
    assert load_2021()["response_id"].is_unique
