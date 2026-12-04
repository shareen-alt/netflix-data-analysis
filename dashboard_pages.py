"""Page renderers for the Netflix Phase 4 Streamlit dashboard."""
from __future__ import annotations

import calendar
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard_helpers import (
    RED, GREY, TYPE_COLORS, count_categories, country_iso3, render_chart,
    render_empty, render_interpretation, style_plotly,
)


def _heading(title: str, subtitle: str):
    st.title(title)
    st.caption(subtitle)


def _top_people(df: pd.DataFrame, column: str, label: str) -> pd.DataFrame:
    rows = df[["show_id", column]].explode(column)
    rows = rows[rows[column].notna()].copy()
    rows[column] = rows[column].astype(str).str.strip()
    rows = rows[rows[column].ne("") & rows[column].str.lower().ne("unknown")]
    rows = rows.drop_duplicates(["show_id", column])
    if rows.empty:
        return pd.DataFrame(columns=[label, "title_count"])
    return (rows.groupby(column)["show_id"].nunique().nlargest(10)
            .rename("title_count").reset_index().rename(columns={column: label}))


def overview_page(df: pd.DataFrame, kpis: dict):
    _heading("Netflix Catalogue | Overview",
             "A data-driven snapshot of the titles represented in the supplied Netflix catalogue.")
    st.markdown("Explore the catalogue using the shared sidebar filters. Counts represent catalogue titles, not viewing activity.")
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Total titles", "Movies", "TV Shows", "Countries"],
                                 [kpis["titles"], kpis["movies"], kpis["tv_shows"], kpis["countries"]]):
        col.metric(label, f"{value:,}")
    if df.empty:
        render_empty()
        return

    left, right = st.columns(2)
    type_counts = df.groupby("type")["show_id"].nunique().reindex(["Movie", "TV Show"]).dropna().reset_index(name="titles")
    fig = px.pie(type_counts, names="type", values="titles", hole=.58,
                 color="type", color_discrete_map=TYPE_COLORS,
                 title="Movies vs TV Shows", hover_data=["titles"])
    render_chart(style_plotly(fig), "overview_type")
    genres = count_categories(df, "genres").head(10).sort_values("title_count")
    with right:
        if not genres.empty:
            fig = px.bar(genres, x="title_count", y="genres", orientation="h",
                         title="Top 10 genres", labels={"title_count": "Unique titles", "genres": "Genre"},
                         color_discrete_sequence=[RED], text="title_count")
            fig.update_traces(texttemplate="%{text:,}", textposition="outside")
            render_chart(style_plotly(fig), "overview_genres")
        else:
            render_empty("No genre information is available for this selection.")
    countries = count_categories(df, "countries").head(10).sort_values("title_count")
    with left:
        if not countries.empty:
            fig = px.bar(countries, x="title_count", y="countries", orientation="h",
                         title="Top 10 countries", labels={"title_count": "Unique titles", "countries": "Country"},
                         color_discrete_sequence=[GREY], text="title_count")
            fig.update_traces(texttemplate="%{text:,}", textposition="outside")
            render_chart(style_plotly(fig), "overview_countries")
        else:
            render_empty("No country information is available for this selection.")
    dated = df.dropna(subset=["date_added"]).copy()
    if not dated.empty:
        dated["added_year"] = pd.to_datetime(dated["date_added"], errors="coerce").dt.year
        trend = dated.dropna(subset=["added_year"]).groupby("added_year")["show_id"].nunique().reset_index(name="titles_added")
        with right:
            fig = px.line(trend, x="added_year", y="titles_added", markers=True,
                          title="Titles added to Netflix by year",
                          labels={"added_year": "Year added", "titles_added": "Unique titles"})
            render_chart(style_plotly(fig), "overview_added_trend")
    st.subheader("Catalogue insights")
    if not genres.empty:
        st.write(f"**Leading genre:** {genres.iloc[-1]['genres']} is represented by {int(genres.iloc[-1]['title_count']):,} titles in this filtered catalogue.")
    if not countries.empty:
        st.write(f"**Leading country:** {countries.iloc[-1]['countries']} is associated with {int(countries.iloc[-1]['title_count']):,} titles. Country credits can overlap.")
    if not dated.empty:
        st.write(f"**Date coverage:** {dated['show_id'].nunique():,} filtered titles have a usable Netflix addition date.")
    render_interpretation("The content mix and leading genre/country categories in the filtered catalogue.",
                          "The displayed counts update with the sidebar selections.",
                          "The dashboard describes which titles are represented in this dataset.",
                          "The dataset contains no viewing hours, revenue, user ratings or audience demographics.")


def genre_page(df: pd.DataFrame):
    _heading("Genre Analysis", "Explore title-to-genre associations. A title can belong to multiple genres.")
    if df.empty:
        render_empty(); return
    counts = count_categories(df, "genres")
    if counts.empty:
        render_empty("No genre metadata is available."); return
    top = counts.head(10).sort_values("title_count")
    fig = px.bar(top, x="title_count", y="genres", orientation="h", text="title_count",
                 title="Top 10 genres", labels={"title_count": "Unique titles", "genres": "Genre"},
                 color_discrete_sequence=[RED])
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    render_chart(style_plotly(fig), "genre_top10")
    render_interpretation("Unique title counts associated with each genre.",
                          f"{counts.iloc[0]['genres']} leads with {int(counts.iloc[0]['title_count']):,} title associations.",
                          "This genre has the largest catalogue representation among the filtered records.",
                          "It does not establish viewership, popularity or audience preference.")
    by_type = count_categories(df, "genres", ("type",))
    if not by_type.empty:
        fig = px.bar(by_type, x="title_count", y="genres", color="type", barmode="group",
                     title="Genre representation by content type",
                     labels={"title_count": "Unique titles", "genres": "Genre", "type": "Content type"},
                     color_discrete_map=TYPE_COLORS)
        render_chart(style_plotly(fig), "genre_by_type")
    release = df.dropna(subset=["release_year"]).copy()
    if not release.empty:
        release["decade"] = (pd.to_numeric(release["release_year"], errors="coerce") // 10 * 10)
        rows = release[["show_id", "decade", "genres"]].explode("genres")
        rows = rows[rows["genres"].notna() & rows["decade"].notna()]
        top_names = counts.head(12)["genres"].tolist()
        rows = rows[rows["genres"].isin(top_names)].drop_duplicates(["show_id", "decade", "genres"])
        heat = rows.groupby(["genres", "decade"])["show_id"].nunique().unstack(fill_value=0)
        if not heat.empty:
            fig = px.imshow(heat, aspect="auto", color_continuous_scale=["#292929", "#8B0000", RED],
                            title="Top genres by original release decade",
                            labels={"x": "Release decade", "y": "Genre", "color": "Unique titles"})
            render_chart(style_plotly(fig), "genre_decade_heatmap")
    st.caption("Genre totals overlap because one title may have multiple genre labels.")


def country_page(df: pd.DataFrame):
    _heading("Country Analysis", "Country counts are title-country associations; titles credited to multiple countries are counted in each.")
    if df.empty:
        render_empty(); return
    counts = count_categories(df, "countries")
    if counts.empty:
        render_empty("No country metadata is available."); return
    top = counts.head(10).sort_values("title_count")
    fig = px.bar(top, x="title_count", y="countries", orientation="h", text="title_count",
                 title="Top 10 countries", labels={"title_count": "Unique titles", "countries": "Country"},
                 color_discrete_sequence=[RED])
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    render_chart(style_plotly(fig), "country_top10")
    india = counts[counts["countries"].eq("India")]
    leaders = counts[counts["countries"].ne("India")].head(5)
    compare = pd.concat([india, leaders]).drop_duplicates("countries").sort_values("title_count")
    if not compare.empty:
        fig = px.bar(compare, x="title_count", y="countries", orientation="h",
                     title="India compared with leading countries",
                     labels={"title_count": "Unique titles", "countries": "Country"},
                     color=compare["countries"].eq("India").map({True: "India", False: "Other leading countries"}),
                     color_discrete_map={"India": RED, "Other leading countries": GREY})
        render_chart(style_plotly(fig), "country_india_compare")
    by_type = count_categories(df, "countries", ("type",))
    if not by_type.empty:
        top_names = counts.head(15)["countries"].tolist()
        chart_df = by_type[by_type["countries"].isin(top_names)]
        fig = px.bar(chart_df, x="title_count", y="countries", color="type", barmode="stack",
                     title="Movies vs TV Shows by country (top 15)",
                     labels={"title_count": "Unique titles", "countries": "Country", "type": "Content type"},
                     color_discrete_map=TYPE_COLORS)
        render_chart(style_plotly(fig), "country_by_type")
    map_rows = df[["show_id", "countries"]].explode("countries")
    map_rows = map_rows[map_rows["countries"].notna()].copy()
    map_rows["iso3"] = map_rows["countries"].map(country_iso3)
    map_rows = map_rows.dropna(subset=["iso3"]).drop_duplicates(["show_id", "iso3"])
    mapped = (map_rows.groupby("iso3")["show_id"].nunique()
              .rename("title_count").reset_index())
    if not mapped.empty:
        fig = px.choropleth(mapped, locations="iso3", color="title_count", locationmode="ISO-3",
                            hover_name="iso3", color_continuous_scale=["#292929", "#8B0000", RED],
                            title="Global catalogue representation",
                            labels={"title_count": "Unique title-country associations"})
        render_chart(style_plotly(fig), "country_world_map")
        st.caption(f"Map includes {len(mapped)} matched country codes. Unmatched country labels are omitted, not guessed.")
    india_count = int(india["title_count"].iloc[0]) if not india.empty else 0
    render_interpretation("Unique titles credited to each country.",
                          f"India is associated with {india_count:,} titles in the current selection.",
                          "Country credits describe catalogue production/association metadata.",
                          "Country associations overlap and do not prove where viewers watched a title.")


def time_page(df: pd.DataFrame):
    _heading("Time Analysis", "Distinguish original release year from the date Netflix added a title.")
    if df.empty:
        render_empty(); return
    added = df.dropna(subset=["date_added"]).copy()
    if not added.empty:
        added["date_added"] = pd.to_datetime(added["date_added"], errors="coerce")
        added = added.dropna(subset=["date_added"])
        yearly = added.groupby(added["date_added"].dt.year)["show_id"].nunique().rename("titles_added").reset_index()
        yearly.columns = ["added_year", "titles_added"]
        fig = px.line(yearly, x="added_year", y="titles_added", markers=True,
                      title="Netflix titles added per year",
                      labels={"added_year": "Year added to Netflix", "titles_added": "Unique titles"})
        render_chart(style_plotly(fig), "time_added_year")
        monthly = added.groupby(added["date_added"].dt.month)["show_id"].nunique().reindex(range(1, 13), fill_value=0).rename("titles_added").reset_index()
        monthly.columns = ["month_number", "titles_added"]
        monthly["month"] = monthly["month_number"].map(lambda m: calendar.month_abbr[int(m)])
        fig = px.bar(monthly, x="month", y="titles_added", title="Netflix additions by month",
                     labels={"month": "Month", "titles_added": "Unique titles"},
                     color_discrete_sequence=[RED])
        render_chart(style_plotly(fig), "time_monthly")
    else:
        render_empty("No valid date_added values in this selection.")
    releases = df.dropna(subset=["release_year"]).copy()
    if not releases.empty:
        releases["release_year"] = pd.to_numeric(releases["release_year"], errors="coerce")
        releases = releases.dropna(subset=["release_year"])
        trend = releases.groupby(["release_year", "type"])["show_id"].nunique().reset_index(name="titles")
        fig = px.line(trend, x="release_year", y="titles", color="type", markers=True,
                      title="Original release trends by content type",
                      labels={"release_year": "Original release year", "titles": "Unique titles"},
                      color_discrete_map=TYPE_COLORS)
        render_chart(style_plotly(fig), "time_release_year")
        releases["decade"] = (releases["release_year"].astype(int) // 10) * 10
        decade = releases.groupby("decade")["show_id"].nunique().reset_index(name="titles")
        decade["decade_label"] = decade["decade"].astype(str) + "s"
        fig = px.bar(decade, x="decade_label", y="titles", title="Titles by original release decade",
                     labels={"decade_label": "Release decade", "titles": "Unique titles"},
                     color_discrete_sequence=[GREY])
        render_chart(style_plotly(fig), "time_decades")
    render_interpretation("Netflix addition dates and original release years are separate timelines.",
                          "The yearly charts show how the filtered catalogue is distributed across these two time measures.",
                          "The dates describe when a title was originally released and when it entered the Netflix catalogue.",
                          "The dataset does not show why Netflix added a title or how many people watched it.")


def ratings_page(df: pd.DataFrame):
    _heading("Maturity Ratings", "Ratings are content maturity classifications, not audience review scores.")
    if df.empty:
        render_empty(); return
    data = df.copy()
    data["rating"] = data["rating"].fillna("Unrated").replace("", "Unrated")
    counts = data.groupby("rating")["show_id"].nunique().sort_values(ascending=False).reset_index(name="titles")
    fig = px.bar(counts.sort_values("titles").tail(15), x="titles", y="rating", orientation="h",
                 title="Maturity rating distribution (top 15)",
                 labels={"titles": "Unique titles", "rating": "Maturity rating"},
                 color_discrete_sequence=[RED])
    render_chart(style_plotly(fig), "rating_distribution")
    cross = data.groupby(["rating", "type"])["show_id"].nunique().reset_index(name="titles")
    fig = px.bar(cross, x="rating", y="titles", color="type", barmode="group",
                 title="Maturity ratings by content type",
                 labels={"rating": "Maturity rating", "titles": "Unique titles", "type": "Content type"},
                 color_discrete_map=TYPE_COLORS)
    render_chart(style_plotly(fig), "rating_by_type")
    lead = counts.iloc[0]
    render_interpretation("Unique title counts by maturity classification.",
                          f"{lead['rating']} is the most frequently recorded rating with {int(lead['titles']):,} titles.",
                          "The rating field describes the catalogue's maturity-label mix.",
                          "It is not a measure of quality, user satisfaction or popularity.")


def duration_page(df: pd.DataFrame):
    _heading("Duration Analysis", "Movie runtime is measured in minutes; TV Show duration is measured in seasons.")
    if df.empty:
        render_empty(); return
    movies = df[df["type"].eq("Movie")].copy()
    movies["duration_min"] = pd.to_numeric(movies["duration_min"], errors="coerce")
    movies = movies.dropna(subset=["duration_min"])
    if not movies.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Movies with duration", f"{len(movies):,}")
        c2.metric("Median runtime", f"{movies['duration_min'].median():.0f} min")
        c3.metric("Mean runtime", f"{movies['duration_min'].mean():.1f} min")
        fig = px.histogram(movies, x="duration_min", nbins=max(1, int(np.ceil((movies["duration_min"].max()+1)/15))),
                           title="Movie runtime distribution (approximately 15-minute bins)",
                           labels={"duration_min": "Runtime (minutes)", "count": "Number of movies"},
                           color_discrete_sequence=[RED])
        fig.update_traces(xbins={"size": 15})
        render_chart(style_plotly(fig), "duration_hist")
        fig = px.box(movies, y="duration_min", points="outliers", title="Movie runtime spread",
                     labels={"duration_min": "Runtime (minutes)"}, color_discrete_sequence=[RED])
        render_chart(style_plotly(fig), "duration_box")
    else:
        render_empty("No movie runtime values match the current filters.")
    tv = df[df["type"].eq("TV Show")].copy()
    tv["seasons"] = pd.to_numeric(tv["seasons"], errors="coerce")
    tv = tv.dropna(subset=["seasons"])
    if not tv.empty:
        seasons = tv.groupby("seasons")["show_id"].nunique().sort_index().reset_index(name="titles")
        fig = px.bar(seasons, x="seasons", y="titles", title="TV Shows by number of seasons",
                     labels={"seasons": "Number of seasons", "titles": "Unique TV Shows"},
                     color_discrete_sequence=[GREY])
        render_chart(style_plotly(fig), "duration_seasons")
    else:
        render_empty("No TV season values match the current filters.")
    render_interpretation("The distribution of movie runtimes and TV show season counts.",
                          "The median runtime and season-frequency chart summarize catalogue duration metadata.",
                          "These values describe the recorded lengths of titles in the filtered catalogue.",
                          "They do not indicate completion rates, engagement or audience retention.")


def people_page(df: pd.DataFrame):
    _heading("Directors & Cast", "Counts represent unique title credits per person; credits may be incomplete.")
    if df.empty:
        render_empty(); return
    c1, c2 = st.columns(2)
    for col, source, title, key in [(c1, "directors", "Top 10 directors", "people_directors"),
                                    (c2, "actors", "Top 10 actors", "people_actors")]:
        with col:
            data = _top_people(df, source, "person")
            if not data.empty:
                fig = px.bar(data.sort_values("title_count"), x="title_count", y="person",
                             orientation="h", title=title,
                             labels={"title_count": "Unique titles", "person": "Person"},
                             color_discrete_sequence=[RED if source == "directors" else GREY])
                render_chart(style_plotly(fig), key)
            else:
                render_empty(f"No {source} credits are available.")
    search = st.text_input("Search director or actor name", placeholder="Type a name...")
    records = []
    for source, label in [("directors", "Director"), ("actors", "Actor")]:
        rows = df[["show_id", "title", "type", source]].explode(source)
        rows = rows[rows[source].notna()].copy()
        rows[source] = rows[source].astype(str).str.strip()
        rows = rows[rows[source].ne("") & rows[source].str.lower().ne("unknown")]
        if search:
            rows = rows[rows[source].str.contains(search, case=False, na=False)]
        for _, row in rows.drop_duplicates(["show_id", source]).iterrows():
            records.append({"Person": row[source], "Role": label, "Title": row["title"], "Type": row["type"]})
    if records:
        st.dataframe(pd.DataFrame(records).sort_values(["Person", "Title"]),
                     use_container_width=True, hide_index=True)
    else:
        st.info("No credited people match this search.")
    render_interpretation("Unique title credits associated with directors and cast members.",
                          "The rankings identify people with the most credits in the current catalogue selection.",
                          "The results describe the available credit metadata.",
                          "Credit counts do not measure popularity, talent, billing prominence or audience reach.")
