"""Step 2: measure the problems in the RAW data (before cleaning)."""
import pandas as pd

# Ratings look like "PG-13" or "TV-MA". A value like "74 min" is a mistake.
MISPLACED_DURATION_PATTERN = r"^\d+\s*min$"
DATE_FORMAT = "%B %d, %Y"  # e.g. "September 25, 2021"


def build_quality_report(raw: pd.DataFrame) -> dict:
    """Return a dictionary of data-quality facts about the raw dataset."""
    rating = raw["rating"].astype("string").str.strip()
    dates = raw["date_added"].astype("string").str.strip()

    parsed = pd.to_datetime(dates, format=DATE_FORMAT, errors="coerce")
    missing_dates = dates.isna()
    # "Invalid" = a value exists, but it cannot be read as a date
    invalid_dates = (~missing_dates) & parsed.isna()

    misplaced = rating.str.match(MISPLACED_DURATION_PATTERN, na=False)

    return {
        "total_records": len(raw),
        "total_columns": raw.shape[1],
        "duplicate_full_rows": int(raw.duplicated().sum()),
        "duplicate_show_ids": int(raw["show_id"].duplicated().sum()),
        "duplicate_title_type_year": int(
            raw.duplicated(subset=["title", "type", "release_year"]).sum()
        ),
        "missing_by_column": raw.isna().sum().to_dict(),
        "missing_date_added": int(missing_dates.sum()),
        "invalid_date_added": int(invalid_dates.sum()),
        "ratings_in_duration_column": int(misplaced.sum()),
        "misplaced_rows": raw.loc[misplaced, ["title", "rating", "duration"]]
        .to_dict("records"),
    }
