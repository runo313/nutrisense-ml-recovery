from pandas import DataFrame
import pandas as pd
from pathlib import Path
import json

def time_split(table: DataFrame, test_fraction: float) -> tuple[DataFrame, DataFrame]:
    """First part of the timeline is train, the rest is test. Never shuffled."""
    ordered = table.sort_values("local_date").reset_index(drop=True)
    cut = int(len(ordered) * (1 - test_fraction))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def split_summary(train: DataFrame, test: DataFrame) -> str:
    def part(name: str, df: DataFrame) -> str:
        return (
            f"{name}: {len(df)} rows ({int(df['target'].sum())} bad) | "
            f"{df['local_date'].min()} to {df['local_date'].max()}"
        )
    return part("Train", train) + "\n" + part("Test", test)

def official_user_split(json_split_path: Path, train_data: DataFrame) -> tuple[DataFrame, DataFrame]:
    with open(json_split_path, "r", encoding="utf-8") as f:
        split = json.load(f)

    train_users = set(split["train"]) | set(split["validation"])
    test_users = set(split["test"])

    overlap = train_users & test_users
    if overlap:
        raise ValueError(f"Users present in both train/validation and test splits: {len(overlap)}")

    table_users = set(train_data["user_id"].unique())
    unassigned = table_users - (train_users | test_users)
    if unassigned:
        raise ValueError(f"Users in table missing from both splits: {len(unassigned)}")

    train_mask = train_data["user_id"].isin(train_users)
    test_mask = train_data["user_id"].isin(test_users)

    train_df = train_data.loc[train_mask].reset_index(drop=True)
    test_df = train_data.loc[test_mask].reset_index(drop=True)
    return train_df, test_df
