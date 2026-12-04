"""Netflix Phase 4 dashboard entry point. Run with: streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from src.dashboard_helpers import (
    CSV_PATH, BG, RED, WHITE, GREY, load_cleaned_data, filter_catalogue,
    list_column_values, metric_summary, csv_bytes,
)
from src.dashboard_pages import (
    overview_page, genre_page, country_page, time_page,
    ratings_page, duration_page, people_page,
)

st.set_page_config(
    page_title="Netflix Catalogue Analytics",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{ background: {BG}; color: {WHITE}; }}
    [data-testid="stSidebar"] {{ background: #101010; border-right: 1px solid #303030; }}
    h1, h2, h3 {{ color: {WHITE}; }}
    [data-testid="stMetric"] {{
        background: #202020; border: 1px solid #343434; padding: 16px;
        border-radius: 10px;
    }}
    [data-testid="stMetricLabel"] {{ color: {GREY}; }}
    [data-testid="stMetricValue"] {{ color: {WHITE}; }}
    div.stButton > button, div.stDownloadButton > button {{
        border: 1px solid {RED}; color: {WHITE}; background: #202020;
        border-radius: 8px;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{
        border: 1px solid {RED}; color: white; background: #3a1114;
    }}
    [data-testid="stCaptionContainer"] {{ color: #b8b8b8; }}
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data(show_spinner=False)
def _load_data():
    return load_cleaned_data(CSV_PATH)


def _reset_filters():
    """Clear widget state in a callback before Streamlit reruns the script."""
    for key in ["filter_type", "filter_countries", "filter_genres", "filter_ratings", "filter_years"]:
        st.session_state.pop(key, None)


def main():
    st.sidebar.markdown("# 🎬 NETFLIX")
    st.sidebar.caption("CATALOGUE ANALYTICS")
    st.sidebar.markdown("---")
    try:
        df = _load_data()
    except Exception as exc:
        st.error(f"Could not load the Netflix dataset: {exc}")
        st.info("Check that data/netflix_titles.csv exists and that the project dependencies are installed.")
        st.stop()

    st.sidebar.subheader("Explore dashboard")
    page = st.sidebar.radio(
        "Navigate",
        ["Overview", "Genre Analysis", "Country Analysis", "Time Analysis",
         "Ratings Analysis", "Duration Analysis", "Directors & Cast"],
        label_visibility="collapsed",
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Global filters")
    st.sidebar.caption("All selected filters are applied together.")
    content_type = st.sidebar.selectbox("Content type", ["All", "Movie", "TV Show"], key="filter_type")
    country_options = list_column_values(df, "countries")
    genre_options = list_column_values(df, "genres")
    rating_options = sorted(df["rating"].dropna().astype(str).unique().tolist())
    countries = st.sidebar.multiselect("Country", country_options, key="filter_countries",
                                       help="Choose one or more country credits. A title can have multiple countries.")
    genres = st.sidebar.multiselect("Genre", genre_options, key="filter_genres",
                                    help="Choose one or more genres.")
    ratings = st.sidebar.multiselect("Maturity rating", rating_options, key="filter_ratings")
    min_year = int(df["release_year"].min()) if not df.empty else 1925
    max_year = int(df["release_year"].max()) if not df.empty else 2021
    year_range = st.sidebar.slider("Original release year", min_year, max_year,
                                   (min_year, max_year), key="filter_years")
    st.sidebar.button("↺ Reset all filters", use_container_width=True, on_click=_reset_filters)

    filtered = filter_catalogue(
        df, content_type=content_type, countries=countries, genres=genres,
        ratings=ratings, release_year_range=year_range,
    )
    kpis = metric_summary(filtered)
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Showing **{kpis['titles']:,}** of **{df['show_id'].nunique():,}** titles")
    st.sidebar.download_button(
        "⬇ Download filtered CSV",
        data=csv_bytes(filtered),
        file_name="netflix_filtered_catalogue.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.sidebar.caption("Catalogue metadata only · Not viewing or revenue data")

    if page == "Overview":
        overview_page(filtered, kpis)
    elif page == "Genre Analysis":
        genre_page(filtered)
    elif page == "Country Analysis":
        country_page(filtered)
    elif page == "Time Analysis":
        time_page(filtered)
    elif page == "Ratings Analysis":
        ratings_page(filtered)
    elif page == "Duration Analysis":
        duration_page(filtered)
    elif page == "Directors & Cast":
        people_page(filtered)

    st.markdown("---")
    st.caption("Netflix Catalogue Analytics · Phase 4 · Built with Streamlit, Pandas and Plotly")


if __name__ == "__main__":
    main()
