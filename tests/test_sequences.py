import numpy as np
import pandas as pd
from insider_threat_detection.data.sequences import build_user_sequences


def test_sequences_are_built_per_user_and_in_time_order():
    frame = pd.DataFrame({
        "user": ["u1", "u1", "u1", "u2", "u2"],
        "date": pd.to_datetime([
            "2024-01-02", "2024-01-01", "2024-01-03",
            "2024-01-01", "2024-01-02"
        ]),
        "activity": [2, 1, 3, 10, 20],
    })
    x, users, ends = build_user_sequences(
        frame, ["activity"], "user", "date", sequence_length=2
    )
    assert x.shape == (3, 2, 1)
    assert list(x[0, :, 0]) == [1.0, 2.0]
    assert list(users) == ["u1", "u1", "u2"]
    assert len(ends) == 3
