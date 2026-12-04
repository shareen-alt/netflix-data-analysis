"""Step 3: clean the data. Every change is recorded in a 'cleaning log'.

Golden rules:
- Never silently delete rows. We only fix or label them.
- release_year (when it was made) and date_added (when Netflix added it)
  are DIFFERENT things, so we keep them as separate columns.
"""
import pandas as pd
from src.data_quality import MISPLACED_DURATION_PATTERN, DATE_FORMAT

TEXT_COLUMNS = ["director", "cast", "country", "listed_in"]
BIN_WIDTH = 15  # movie duration bins, in minutes


def _is_text_column(series: pd.Series) -> bool:
    """True for columns that hold text: 'object' columns (the usual way pandas
    stores text, even when some cells are empty) and the newer 'string' type.
    Numeric, boolean and date columns return False and are never touched."""
    return pd.api.types.is_object_dtype(series.dtype) or isinstance(
        series.dtype, pd.StringDtype
    )


def _strip_text(series: pd.Series) -> pd.Series:
    """Strip spaces from the start/end of every TEXT value in a column.

    Missing values stay missing, and anything that is not text (for example a
    number hiding in an object column) is left exactly as it was, so numbers
    are never turned into strings."""
    if isinstance(series.dtype, pd.StringDtype):
        return series.str.strip()
    return series.map(lambda value: value.strip() if isinstance(value, str) else value)


def _split_unique(value) -> list:
    """'A, B, A' -> ['A', 'B'].  Removes blanks and repeats inside ONE title,
    so a title can never be counted twice for the same country/genre/person."""
    if pd.isna(value):
        return []
    seen, out = set(), []
    for part in str(value).split(","):
        part = part.strip()
        if part and part not in seen:
            seen.add(part)
            out.append(part)
    return out


def _duration_bin(minutes):
    """90 -> '90-104'. Missing -> None."""
    if pd.isna(minutes):
        return None
    low = int(minutes // BIN_WIDTH) * BIN_WIDTH
    return f"{low}-{low + BIN_WIDTH - 1}"


def clean_data(raw: pd.DataFrame):
    """Return (clean_dataframe, list_of_cleaning_actions)."""
    df = raw.copy()  # never modify the original
    log = []

    # 1. Remove stray spaces from every text column (object OR string dtype).
    # NOTE: we deliberately do NOT use pd.api.types.is_string_dtype here. On an
    # object column that contains missing values (like date_added), it can say
    # "not text" and the column would be skipped, leaving " August 4, 2017" as is.
    for col in df.columns:
        if _is_text_column(df[col]):
            df[col] = _strip_text(df[col])
    log.append("Stripped leading/trailing spaces from all text columns.")

    # 2. Fix ratings that were typed into the duration column.
    bad = df["rating"].astype("string").str.match(MISPLACED_DURATION_PATTERN, na=False)
    can_move = bad & df["duration"].isna()
    df.loc[can_move, "duration"] = df.loc[can_move, "rating"]
    df.loc[bad, "rating"] = pd.NA
    log.append(
        f"Moved {int(can_move.sum())} durations out of the 'rating' column "
        f"back into 'duration'; their rating is now 'Unrated'."
    )

    # 3. Missing ratings -> 'Unrated' (row is kept).
    n_missing_rating = int(df["rating"].isna().sum())
    df["rating"] = df["rating"].fillna("Unrated")
    log.append(f"Set {n_missing_rating} ratings to 'Unrated' (4 originally blank + 3 fixed above).")

    # 4. Parse date_added. Bad/missing dates become NaT, row is KEPT.
    df["date_added"] = pd.to_datetime(df["date_added"], format=DATE_FORMAT, errors="coerce")
    df["added_year"] = df["date_added"].dt.year.astype("Int64")
    df["added_month"] = df["date_added"].dt.month.astype("Int64")
    n_nat = int(df["date_added"].isna().sum())
    log.append(
        f"Parsed date_added; {n_nat} rows have no valid date. They stay in the "
        f"dataset and are excluded ONLY from charts that use date_added."
    )

    # 5. Missing text -> 'Unknown' (display) while list columns stay empty.
    for col in TEXT_COLUMNS:
        df[col] = df[col].fillna("Unknown")
    log.append("Filled missing director/cast/country/listed_in with 'Unknown'.")

    # 6. Split multi-value columns into lists (no double counting per title).
    df["countries"] = df["country"].where(df["country"] != "Unknown").map(_split_unique)
    df["genres"] = df["listed_in"].map(_split_unique)
    df["directors"] = df["director"].where(df["director"] != "Unknown").map(_split_unique)
    df["actors"] = df["cast"].where(df["cast"] != "Unknown").map(_split_unique)
    log.append("Split country, genre, director and cast into lists; repeats inside one title removed.")

    # 7. Turn duration text into numbers: minutes for movies, seasons for TV.
    number = pd.to_numeric(df["duration"].astype("string").str.extract(r"(\d+)")[0])
    is_movie = df["type"] == "Movie"
    df["duration_min"] = number.where(is_movie)
    df["seasons"] = number.where(~is_movie)
    df["duration_bin"] = df["duration_min"].map(_duration_bin)
    log.append(f"Converted duration to numbers; movie minutes grouped into {BIN_WIDTH}-minute bins.")

    return df, log
