from pandas import DataFrame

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
