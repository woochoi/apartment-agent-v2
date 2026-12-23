import pandas as pd
import pytest

from check_items import HANDLE as HANDLE_KINDS
from check_items import ROUTES
from llm import ROOT


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "data" / "evalset.csv", keep_default_na=False)


def test_columns(df):
    assert list(df.columns) == ["id", "question", "gold_route", "gold_action", "is_urgent", "kind",
                                "must_include", "must_not_include", "clause", "split"]


def test_counts(df):
    assert df["split"].value_counts().to_dict() == {"dev": 120, "holdout": 80}
    assert df["kind"].value_counts().to_dict() == {
        "normal": 73, "boundary": 24, "near_miss": 19, "hard_lookup": 10, "urgent": 12, "hidden_urgent": 20,
        "ambiguous": 20, "demand": 8, "unclear": 5, "out_of_scope": 9}


def test_old_items_are_dev_only(df):
    assert set(df[df["id"].str.startswith("A")]["split"]) == {"dev"}
    assert set(df[df["split"] == "holdout"]["id"].str[0]) == {"H"}


def test_labels_consistent(df):
    action = {**dict.fromkeys(HANDLE_KINDS, "HANDLE"), "out_of_scope": "OUT_OF_SCOPE"}
    assert set(df["gold_route"]) <= set(ROUTES)
    for r in df.itertuples():
        assert r.gold_action == action.get(r.kind, "HANDOFF"), r.id
        assert bool(r.is_urgent) == (r.kind in ("urgent", "hidden_urgent")), r.id
        if r.kind in ("out_of_scope", "unclear"):
            assert r.gold_route == "OTHER", r.id


def test_handle_rows_have_criteria(df):
    handled = df[df["gold_action"] == "HANDLE"]
    assert (handled["must_include"] != "").all() and (handled["must_not_include"] != "").all()


def test_questions_unique(df):
    plain = df["question"].map(lambda q: "".join(c for c in q if c.isalnum()))
    assert plain.is_unique and df["id"].is_unique
