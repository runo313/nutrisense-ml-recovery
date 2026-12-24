# Opus 5.6
import json

import pandas as pd
import pytest

from recovery_ml.modeling.split import official_user_split

SPLITS = {"train": ["A", "B"], "validation": ["C"], "test": ["D", "E"]}


@pytest.fixture
def table():
    return pd.DataFrame({
        "user_id": ["A", "A", "B", "B", "B", "C", "C", "D", "D", "E", "E", "E"],
        "target":  [0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1],
    })


def write_splits(tmp_path, splits):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(splits))
    return path


def test_train_merges_train_and_validation(tmp_path, table):
    train, test = official_user_split(write_splits(tmp_path, SPLITS), table)
    assert set(train["user_id"]) == {"A", "B", "C"}
    assert set(test["user_id"]) == {"D", "E"}


def test_no_rows_lost(tmp_path, table):
    train, test = official_user_split(write_splits(tmp_path, SPLITS), table)
    assert len(train) + len(test) == len(table)
    assert len(train) == 7 and len(test) == 5


def test_overlap_raises(tmp_path, table):
    overlapping = {**SPLITS, "test": ["A", "D", "E"]}
    with pytest.raises(ValueError):
        official_user_split(write_splits(tmp_path, overlapping), table)


def test_unassigned_user_raises(tmp_path, table):
    extra = pd.concat([table, pd.DataFrame({"user_id": ["F"], "target": [0]})], ignore_index=True)
    with pytest.raises(ValueError):
        official_user_split(write_splits(tmp_path, SPLITS), extra)