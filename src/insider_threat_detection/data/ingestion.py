from __future__ import annotations

from pathlib import Path
import pandas as pd


def read_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read a CSV file without modifying the source file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {source}")
    return pd.read_csv(source, **kwargs)
