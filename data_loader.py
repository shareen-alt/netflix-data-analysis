"""Step 1: load the raw CSV safely.

Uses a path relative to THIS file, so it works on your laptop and on Render.
"""
from pathlib import Path
import pandas as pd

# project_root/src/data_loader.py -> parents[1] is project_root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data" / "netflix_titles.csv"

EXPECTED_COLUMNS = [
    "show_id", "type", "title", "director", "cast", "country",
    "date_added", "release_year", "rating", "duration",
    "listed_in", "description",
]


def load_raw_data(path: Path = DEFAULT_CSV) -> pd.DataFrame:
    """Read the CSV and check it has the columns we expect."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Put netflix_titles.csv in the data/ folder."
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # e.g. corrupted or empty file
        raise ValueError(f"Could not read {path}: {exc}") from exc

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")
    return df
