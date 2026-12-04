"""Reusable data and UI helpers for the Phase 4 Streamlit dashboard."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable
import io

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "netflix_titles.csv"

# Reuse the visual identity established in Phase 3.
from src.visualizations import BG, PANEL, RED, WHITE, GREY, PALETTE, TYPE_COLORS


@st.cache_data(show_spinner="Loading and preparing the Netflix catalogue...")
def load_cleaned_data(csv_path: str | Path = CSV_PATH) -> pd.DataFrame:
    """Load the original CSV and pass it through the unchanged Phase 1 cleaner."""
    from src.data_loader import load_raw_data
    from src.data_cleaning import clean_data

    raw = load_raw_data(Path(csv_path))
    cleaned, _cleaning_log = clean_data(raw)
    return cleaned


def filter_catalogue(
    df: pd.DataFrame,
    content_type: str = "All",
    countries: Iterable[str] | None = None,
    genres: Iterable[str] | None = None,
    ratings: Iterable[str] | None = None,
    release_year_range: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Apply all dashboard filters together; an empty selection means 'all'."""
    filtered = df.copy()
    if content_type != "All":
        filtered = filtered[filtered["type"].eq(content_type)]
    selected_countries = list(countries or [])
    if selected_countries:
        filtered = filtered[filtered["countries"].apply(
            lambda values: any(v in selected_countries for v in (values or []))
        )]
    selected_genres = list(genres or [])
    if selected_genres:
        filtered = filtered[filtered["genres"].apply(
            lambda values: any(v in selected_genres for v in (values or []))
        )]
    selected_ratings = list(ratings or [])
    if selected_ratings:
        filtered = filtered[filtered["rating"].isin(selected_ratings)]
    if release_year_range is not None and "release_year" in filtered:
        lo, hi = release_year_range
        filtered = filtered[filtered["release_year"].between(lo, hi)]
    return filtered


def explode_unique(df: pd.DataFrame, column: str, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    """Explode a list column and retain one row per title/category assignment."""
    if df.empty or column not in df:
        return pd.DataFrame(columns=["show_id", *extra, column])
    cols = ["show_id", *extra, column]
    rows = df[cols].explode(column)
    rows = rows[rows[column].notna()].copy()
    rows[column] = rows[column].astype(str).str.strip()
    rows = rows[rows[column].ne("") & rows[column].str.lower().ne("unknown")]
    return rows.drop_duplicates(["show_id", *extra, column])


def count_categories(df: pd.DataFrame, column: str, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    rows = explode_unique(df, column, extra)
    keys = [*extra, column]
    if rows.empty:
        return pd.DataFrame(columns=[*keys, "title_count"])
    return (rows.groupby(keys)["show_id"].nunique()
            .rename("title_count").reset_index()
            .sort_values("title_count", ascending=False))


def country_iso3(country: str) -> str | None:
    """Map common dataset country labels to ISO-3 without guessing unknown names."""
    aliases = {
        "United States": "USA", "United Kingdom": "GBR", "South Korea": "KOR",
        "North Korea": "PRK", "Russia": "RUS", "Syria": "SYR",
        "Iran": "IRN", "Venezuela": "VEN", "Taiwan": "TWN",
        "Czech Republic": "CZE", "Vietnam": "VNM", "Moldova": "MDA",
        "Bolivia": "BOL", "Tanzania": "TZA", "Laos": "LAO",
        "Micronesia": "FSM", "Palestine": "PSE", "Kosovo": "XKX",
        "Côte d’Ivoire": "CIV", "Cote d'Ivoire": "CIV",
    }
    if country in aliases:
        return aliases[country]
    try:
        import pycountry
        found = pycountry.countries.lookup(country)
        return found.alpha_3
    except (ImportError, LookupError):
        return None


def style_plotly(fig, title: str | None = None):
    """Apply the same dark Netflix-inspired theme to dashboard charts."""
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"} if title else None,
        paper_bgcolor=BG, plot_bgcolor=PANEL,
        font={"color": WHITE, "family": "Arial"},
        margin={"l": 55, "r": 25, "t": 70, "b": 55},
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"color": WHITE}},
        hoverlabel={"bgcolor": "#292929", "font": {"color": WHITE}},
        colorway=PALETTE,
    )
    fig.update_xaxes(gridcolor="#3A3A3A", zerolinecolor="#6B6B6B")
    fig.update_yaxes(gridcolor="#3A3A3A", zerolinecolor="#6B6B6B")
    return fig


def render_chart(fig, key: str, use_container_width: bool = True):
    """Render Plotly chart with a practical PNG export when Kaleido is available."""
    st.plotly_chart(fig, use_container_width=use_container_width, key=key,
                    config={"displaylogo": False, "scrollZoom": True,
                            "toImageButtonOptions": {"format": "png", "scale": 2}})


def render_empty(message: str = "No records match the current filters.") -> None:
    st.info(message)


def render_interpretation(represented: str, finding: str, conclusion: str, limitation: str):
    with st.expander("How to interpret this chart", expanded=False):
        st.write(f"**What it represents:** {represented}")
        st.write(f"**Visible pattern / numerical finding:** {finding}")
        st.write(f"**Reasonable conclusion:** {conclusion}")
        st.write(f"**What it cannot tell us:** {limitation}")


def csv_bytes(df: pd.DataFrame) -> bytes:
    """Return the currently filtered catalogue as a UTF-8 CSV download."""
    return df.to_csv(index=False).encode("utf-8-sig")


def list_column_values(df: pd.DataFrame, column: str) -> list[str]:
    values = set()
    for items in df[column].dropna():
        if isinstance(items, list):
            values.update(str(x) for x in items if str(x).strip() and str(x).lower() != "unknown")
    return sorted(values)


def metric_summary(df: pd.DataFrame) -> dict:
    """Catalogue KPIs calculated from unique show IDs in the current filter."""
    ids = df["show_id"].nunique() if not df.empty else 0
    movies = df.loc[df["type"].eq("Movie"), "show_id"].nunique() if not df.empty else 0
    shows = df.loc[df["type"].eq("TV Show"), "show_id"].nunique() if not df.empty else 0
    country_rows = explode_unique(df, "countries")
    country_count = country_rows["countries"].nunique() if not country_rows.empty else 0
    return {"titles": int(ids), "movies": int(movies), "tv_shows": int(shows),
            "countries": int(country_count)}
