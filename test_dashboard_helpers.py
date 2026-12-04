import pandas as pd

from src.data_loader import load_raw_data
from src.data_cleaning import clean_data
from src.dashboard_helpers import filter_catalogue, metric_summary, count_categories


def cleaned_df():
    raw = load_raw_data()
    df, _ = clean_data(raw)
    return df


def test_global_filters_combine_with_and_logic():
    df = cleaned_df()
    filtered = filter_catalogue(
        df, content_type="Movie", countries=["India"],
        genres=["Dramas"], ratings=["TV-14"],
        release_year_range=(2000, 2020),
    )
    assert filtered["type"].eq("Movie").all()
    assert filtered["countries"].apply(lambda x: "India" in x).all()
    assert filtered["genres"].apply(lambda x: "Dramas" in x).all()
    assert filtered["rating"].eq("TV-14").all()
    assert filtered["release_year"].between(2000, 2020).all()


def test_empty_filter_results_are_safe():
    df = cleaned_df()
    filtered = filter_catalogue(df, countries=["__not_a_country__"])
    assert filtered.empty
    assert metric_summary(filtered) == {
        "titles": 0, "movies": 0, "tv_shows": 0, "countries": 0
    }
    assert count_categories(filtered, "genres").empty


def test_kpis_count_unique_titles_and_country_associations():
    df = cleaned_df()
    summary = metric_summary(df)
    assert summary["titles"] == 8807
    assert summary["movies"] == 6131
    assert summary["tv_shows"] == 2676
    assert summary["countries"] == 122


def test_category_counts_deduplicate_title_category_pairs():
    sample = pd.DataFrame({
        "show_id": ["s1", "s1", "s2"],
        "genres": [["Drama", "Drama"], ["Drama"], ["Comedy"]],
    })
    counts = count_categories(sample, "genres")
    got = dict(zip(counts["genres"], counts["title_count"]))
    assert got == {"Drama": 1, "Comedy": 1}
