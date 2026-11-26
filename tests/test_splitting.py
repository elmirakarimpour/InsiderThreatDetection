import pandas as pd
from insider_threat_detection.data.splitting import chronological_split


def test_chronological_split_has_disjoint_time_ranges():
    frame = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=10).repeat(2),
        "value": range(20),
    })
    train, validation, test = chronological_split(frame, "date")
    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test["date"].min()
    assert len(train) + len(validation) + len(test) == len(frame)
