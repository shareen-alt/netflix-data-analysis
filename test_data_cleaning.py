"""Basic tests. Run with:  python -m pytest"""
import pandas as pd
from src.data_cleaning import clean_data, _split_unique, _duration_bin


def _sample():
    return pd.DataFrame({
        "show_id": ["s1", "s2", "s3"],
        "type": ["Movie", "Movie", "TV Show"],
        "title": ["A", "B", "C"],
        "director": ["Dir One", None, None],
        "cast": [None, None, None],
        "country": ["India, India, United States", None, "Japan"],
        "date_added": ["September 25, 2021", None, "not a date"],
        "release_year": [2020, 2019, 2021],
        "rating": ["PG", "74 min", None],       # row 2: rating typed in duration
        "duration": ["90 min", None, "2 Seasons"],
        "listed_in": ["Dramas, Comedies", "Dramas", "Anime Series"],
        "description": ["x", "y", "z"],
    })


def test_no_rows_lost():
    clean, _ = clean_data(_sample())
    assert len(clean) == 3


def test_misplaced_rating_is_fixed():
    clean, _ = clean_data(_sample())
    row = clean[clean["title"] == "B"].iloc[0]
    assert row["duration_min"] == 74
    assert row["rating"] == "Unrated"


def test_missing_rating_becomes_unrated():
    clean, _ = clean_data(_sample())
    assert clean.loc[clean["title"] == "C", "rating"].iloc[0] == "Unrated"


def test_bad_dates_kept_but_empty():
    clean, _ = clean_data(_sample())
    assert clean["date_added"].isna().sum() == 2


def test_split_removes_duplicates_in_one_title():
    assert _split_unique("India, India, United States") == ["India", "United States"]
    assert _split_unique(None) == []


def test_duration_bins_and_seasons():
    assert _duration_bin(90) == "90-104"
    clean, _ = clean_data(_sample())
    assert clean.loc[clean["title"] == "C", "seasons"].iloc[0] == 2


# ---------------------------------------------------------------------------
# Regression tests: whitespace stripping and date_added (Phase 1 bug fix)
#
# Why the bug was easy to miss: pandas often stores text as "object" columns.
# If such a column ALSO contains a missing value, the old check
# pd.api.types.is_string_dtype() said "this is not text" and skipped it, so
# " August 4, 2017" kept its leading space and failed to parse as a date.
# So every test below puts a missing value in the same column on purpose.
# ---------------------------------------------------------------------------
from src.data_loader import load_raw_data
from src.data_quality import build_quality_report

EXPECTED_TOTAL = 8807
EXPECTED_MISSING_DATES = 10


def _both_text_types(df):
    """The same data as 'object' columns (older pandas default) and as 'string'
    columns, so the fix is proven for both."""
    return [df.astype(object), df.astype("string")]


def test_leading_space_date_is_parsed():
    df = _sample()
    df["date_added"] = [" August 4, 2017", None, "September 25, 2021 "]
    for variant in _both_text_types(df):
        clean, _ = clean_data(variant)
        assert clean["date_added"].isna().sum() == 1          # only the None
        assert clean["date_added"].iloc[0] == pd.Timestamp("2017-08-04")
        assert clean["date_added"].iloc[2] == pd.Timestamp("2021-09-25")
        assert clean["added_year"].iloc[0] == 2017


def test_every_text_column_is_stripped():
    df = _sample()
    df["title"] = ["  A", "B  ", " C "]
    df["director"] = [" Dir One ", None, None]       # object column with a gap
    df["description"] = ["x ", " y", None]
    for variant in _both_text_types(df):
        clean, _ = clean_data(variant)
        assert list(clean["title"]) == ["A", "B", "C"]
        assert clean["director"].iloc[0] == "Dir One"
        assert clean["description"].iloc[0] == "x"
        assert clean["description"].iloc[1] == "y"


def test_numeric_columns_are_not_turned_into_strings():
    clean, _ = clean_data(_sample().astype(object))
    # release_year was numbers (even inside an object column): still numbers
    assert all(isinstance(v, (int, float)) for v in clean["release_year"])
    assert not any(isinstance(v, str) for v in clean["release_year"])

    real_numbers = _sample()                         # a true int64 column
    clean, _ = clean_data(real_numbers)
    assert pd.api.types.is_integer_dtype(clean["release_year"])


def test_bundled_dataset_has_exactly_10_missing_dates():
    raw = load_raw_data()
    assert len(raw) == EXPECTED_TOTAL
    assert int(raw["date_added"].isna().sum()) == EXPECTED_MISSING_DATES


def test_bundled_dataset_cleans_correctly_for_every_text_type():
    raw = load_raw_data()
    for variant in (raw, raw.astype(object)):         # string AND object dtype
        clean, _ = clean_data(variant)
        assert len(clean) == EXPECTED_TOTAL                              # no rows lost
        assert int(clean["date_added"].isna().sum()) == EXPECTED_MISSING_DATES
        assert int(clean["date_added"].notna().sum()) == EXPECTED_TOTAL - EXPECTED_MISSING_DATES
        assert clean["added_year"].notna().sum() == EXPECTED_TOTAL - EXPECTED_MISSING_DATES


def test_cleaning_and_quality_report_agree_on_dates():
    raw = load_raw_data().astype(object)
    report = build_quality_report(raw)
    clean, _ = clean_data(raw)
    assert report["missing_date_added"] == EXPECTED_MISSING_DATES
    assert report["invalid_date_added"] == 0
    assert int(clean["date_added"].isna().sum()) == (
        report["missing_date_added"] + report["invalid_date_added"]
    )
