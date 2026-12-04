"""
Phase 3 — reusable Netflix catalogue visualizations.

Input contract
--------------
Pass the *cleaned* DataFrame returned by src.data_cleaning.clean_data().
The module does not reload, mutate, or rewrite the source CSV.

Public API
----------
create_visualizations(df, output_dir="outputs/charts", save=True)
    Returns {"static": {name: matplotlib_figure}, "interactive": {name: plotly_figure},
             "summary": {...}, "interpretations": {...}}.

Category counts use unique show_id values after exploding the Phase 1 list columns.
Country/genre/person totals are overlapping associations, not partitions of the catalogue.
"""

from __future__ import annotations

from pathlib import Path
import calendar
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Netflix-inspired palette, applied consistently to Matplotlib, Seaborn and Plotly.
BG = "#141414"
PANEL = "#202020"
RED = "#E50914"
RED_DARK = "#8B0000"
WHITE = "#F5F5F1"
GREY = "#A7A7A7"
MUTED = "#6B6B6B"
PALETTE = [RED, "#B3B3B3", "#777777", "#E6E6E6", "#8B0000", "#555555"]
TYPE_COLORS = {"Movie": RED, "TV Show": "#B3B3B3"}

sns.set_theme(style="darkgrid", rc={
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": WHITE, "axes.labelcolor": WHITE, "xtick.color": GREY,
    "ytick.color": GREY, "axes.edgecolor": MUTED, "grid.color": "#3A3A3A",
    "font.family": "DejaVu Sans", "figure.max_open_warning": 0,
})
plt.rcParams.update({
    "figure.figsize": (11, 6), "figure.dpi": 110, "savefig.dpi": 160,
    "axes.titleweight": "bold", "axes.titlesize": 15, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
})


def _require_columns(df: pd.DataFrame) -> None:
    required = {"show_id", "type", "date_added", "release_year", "rating",
                "countries", "genres", "directors", "actors", "duration_min", "seasons"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            "Expected the Phase 1 cleaned DataFrame. Missing columns: "
            + ", ".join(missing)
        )


def _valid_list_rows(df: pd.DataFrame, column: str, extra=()):
    """Explode a Phase 1 list column and deduplicate title-category assignments."""
    cols = ["show_id", *extra, column]
    rows = df[cols].explode(column)
    rows = rows[rows[column].notna()]
    rows[column] = rows[column].astype(str).str.strip()
    rows = rows[rows[column].ne("") & rows[column].str.lower().ne("unknown")]
    return rows.drop_duplicates(["show_id", *extra, column])


def _count_by(rows, category, extra=None):
    keys = [category] if extra is None else [*extra, category]
    return rows.groupby(keys, dropna=False)["show_id"].nunique()


def _finish_mpl(fig, title, xlabel=None, ylabel=None):
    fig.patch.set_facecolor(BG)
    for ax in fig.axes:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=GREY)
        ax.xaxis.label.set_color(WHITE)
        ax.yaxis.label.set_color(WHITE)
        ax.title.set_color(WHITE)
        if xlabel is not None:
            ax.set_xlabel(xlabel, color=WHITE)
        if ylabel is not None:
            ax.set_ylabel(ylabel, color=WHITE)
    fig.suptitle(title, color=WHITE, fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def _save_mpl(fig, out, name):
    fig.savefig(out / f"{name}.png", bbox_inches="tight", facecolor=BG)


def _plotly_theme(fig, title, x_title=None, y_title=None):
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        paper_bgcolor=BG, plot_bgcolor=PANEL, font={"color": WHITE, "family": "Arial"},
        margin={"l": 65, "r": 35, "t": 75, "b": 60},
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"color": WHITE}},
        hoverlabel={"bgcolor": "#292929", "font": {"color": WHITE}},
    )
    fig.update_xaxes(title=x_title, gridcolor="#3A3A3A", zerolinecolor=MUTED)
    fig.update_yaxes(title=y_title, gridcolor="#3A3A3A", zerolinecolor=MUTED)
    return fig


def _save_plotly(fig, out, name):
    fig.write_html(out / f"{name}.html", include_plotlyjs="cdn", full_html=True)


def create_visualizations(
    df: pd.DataFrame,
    output_dir: str | Path = "outputs/charts",
    save: bool = True,
) -> dict:
    """Build all Phase 3 charts from the cleaned Phase 1 DataFrame."""
    _require_columns(df)
    data = df.copy(deep=False)
    out = Path(output_dir)
    if save:
        out.mkdir(parents=True, exist_ok=True)

    # Defensive coercion: missing values are excluded only from charts that need them.
    total = int(data["show_id"].nunique())
    type_counts = data.groupby("type")["show_id"].nunique().sort_values(ascending=False)
    movie_count = int(type_counts.get("Movie", 0))
    tv_count = int(type_counts.get("TV Show", 0))
    country_rows = _valid_list_rows(data, "countries", ("type",))
    genre_rows = _valid_list_rows(data, "genres", ("type",))
    director_rows = _valid_list_rows(data, "directors")
    actor_rows = _valid_list_rows(data, "actors")
    country_counts = _count_by(country_rows, "countries").sort_values(ascending=False)
    genre_counts = _count_by(genre_rows, "genres").sort_values(ascending=False)
    rating_counts = data["rating"].fillna("Unrated").replace("", "Unrated").value_counts()
    dated = data.dropna(subset=["date_added"]).copy()
    dated["date_added"] = pd.to_datetime(dated["date_added"], errors="coerce")
    dated = dated.dropna(subset=["date_added"])
    movies = data[data["type"].eq("Movie")].copy()
    movies["duration_min"] = pd.to_numeric(movies["duration_min"], errors="coerce")
    movies = movies.dropna(subset=["duration_min"])
    tv = data[data["type"].eq("TV Show")].copy()
    tv["seasons"] = pd.to_numeric(tv["seasons"], errors="coerce")
    tv = tv.dropna(subset=["seasons"])
    releases = data.dropna(subset=["release_year"]).copy()
    releases["release_year"] = pd.to_numeric(releases["release_year"], errors="coerce")
    releases = releases.dropna(subset=["release_year"])
    releases["release_decade"] = (releases["release_year"].astype(int) // 10) * 10

    static, interactive = {}, {}
    interpretations = {}

    # A1. Content type donut
    fig, ax = plt.subplots(figsize=(8, 6))
    labels = [k for k in ["Movie", "TV Show"] if type_counts.get(k, 0) > 0]
    vals = [int(type_counts[k]) for k in labels]
    if vals:
        wedges, _, autotexts = ax.pie(
            vals, labels=None, colors=[TYPE_COLORS[k] for k in labels],
            startangle=90, counterclock=False, autopct="%1.1f%%",
            wedgeprops={"width": 0.42, "edgecolor": BG, "linewidth": 2},
            textprops={"color": WHITE},
        )
        ax.legend(wedges, [f"{k} · {v:,}" for k, v in zip(labels, vals)],
                  loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
        for t in autotexts:
            t.set_color(WHITE)
    ax.text(0, 0, f"{total:,}\nTITLES", ha="center", va="center",
            color=WHITE, fontsize=17, fontweight="bold")
    static["content_type_donut"] = _finish_mpl(fig, "Catalogue mix · Movies vs TV Shows")
    interpretations["content_type"] = (
        f"The catalogue contains {total:,} unique titles: {movie_count:,} Movies "
        f"({movie_count / total * 100:.1f}%) and {tv_count:,} TV Shows "
        f"({tv_count / total * 100:.1f}%). This is catalogue composition, not viewership."
        if total else "No title records are available."
    )

    # A2. KPI summary panel
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_axis_off()
    country_total = int(country_counts.size)
    kpis = [("TOTAL TITLES", total), ("MOVIES", movie_count),
            ("TV SHOWS", tv_count), ("COUNTRIES", country_total)]
    for i, (label, value) in enumerate(kpis):
        x = 0.125 + i * 0.25
        ax.text(x, 0.62, f"{value:,}", ha="center", va="center",
                fontsize=27, fontweight="bold", color=RED if i == 0 else WHITE,
                transform=ax.transAxes)
        ax.text(x, 0.32, label, ha="center", va="center",
                fontsize=10, color=GREY, transform=ax.transAxes)
    static["kpi_summary"] = _finish_mpl(fig, "Netflix catalogue · at a glance")

    # A3. Content type bar
    fig, ax = plt.subplots(figsize=(8, 5))
    if vals:
        bars = ax.bar(labels, vals, color=[TYPE_COLORS[k] for k in labels], width=.58)
        ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=4)
    static["content_type_bar"] = _finish_mpl(fig, "Titles by content type", "Content type", "Unique titles")

    # B4. Top 10 genres
    top_genres = genre_counts.head(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    if not top_genres.empty:
        p = top_genres.sort_values()
        bars = ax.barh(p.index, p.values, color=RED)
        ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=4)
    static["top_10_genres"] = _finish_mpl(fig, "Top 10 genres", "Unique titles associated with genre", "Genre")
    interpretations["genres"] = (
        f"{genre_counts.index[0]} is the most represented genre with {int(genre_counts.iloc[0]):,} "
        "unique titles. A title can belong to multiple genres, so genre counts overlap; "
        "they do not measure viewing popularity."
        if len(genre_counts) else "No genre values are available."
    )

    # B5. Genre by content type
    gt = genre_rows.groupby(["genres", "type"])["show_id"].nunique().unstack(fill_value=0)
    gt = gt.loc[top_genres.index] if len(top_genres) else gt
    fig, ax = plt.subplots(figsize=(11, 6))
    if not gt.empty:
        gt.plot(kind="barh", stacked=True, ax=ax,
                color=[TYPE_COLORS.get(c, GREY) for c in gt.columns], width=.75)
        ax.legend(title="Type", facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE)
    static["genre_by_type"] = _finish_mpl(fig, "Top genres · Movies vs TV Shows", "Unique titles", "Genre")

    # B6. Genre × release decade heatmap
    top_genre_names = top_genres.index.tolist()
    gd = _valid_list_rows(releases, "genres")
    gd = gd[gd["genres"].isin(top_genre_names)]
    if len(gd):
        gd = gd.merge(releases[["show_id", "release_decade"]].drop_duplicates(), on="show_id", how="left")
        heat = gd.pivot_table(index="genres", columns="release_decade",
                              values="show_id", aggfunc="nunique", fill_value=0)
        heat = heat.reindex(top_genre_names).fillna(0)
    else:
        heat = pd.DataFrame()
    fig, ax = plt.subplots(figsize=(13, 6))
    if not heat.empty:
        sns.heatmap(heat, cmap=sns.light_palette(RED, as_cmap=True), linewidths=.3,
                    linecolor="#333333", ax=ax, cbar_kws={"label": "Unique titles"})
    static["genre_release_decade_heatmap"] = _finish_mpl(fig, "Top genres across original release decades", "Release decade", None)

    # B7. Exact genre combinations (only when there are repeated combinations)
    combos = data.loc[data["listed_in"].notna(), ["show_id", "listed_in"]].copy()
    combos["listed_in"] = combos["listed_in"].astype(str).str.strip()
    combos = combos[combos["listed_in"].ne("") & combos["listed_in"].str.lower().ne("unknown")]
    combo_counts = combos.groupby("listed_in")["show_id"].nunique().sort_values(ascending=False).head(10)
    if len(combo_counts) >= 2:
        fig, ax = plt.subplots(figsize=(11, 6))
        p = combo_counts.sort_values()
        bars = ax.barh(p.index, p.values, color=RED_DARK)
        ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=4)
        static["top_genre_combinations"] = _finish_mpl(fig, "Most common exact genre combinations", "Unique titles", "Listed genre combination")
        interpretations["genre_combinations"] = (
            f"The most frequent exact listed combination is “{combo_counts.index[0]}” "
            f"({int(combo_counts.iloc[0]):,} titles). This preserves the dataset's exact grouping; "
            "it is not a ranking of individual genres."
        )

    # C8. Top 10 countries
    top_countries = country_counts.head(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    if len(top_countries):
        p = top_countries.sort_values()
        bars = ax.barh(p.index, p.values, color=RED)
        ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=4)
    static["top_10_countries"] = _finish_mpl(fig, "Top 10 countries by catalogue representation", "Unique titles associated with country", "Country")
    interpretations["countries"] = (
        f"{country_counts.index[0]} is associated with {int(country_counts.iloc[0]):,} unique titles. "
        "Country associations overlap because a title may list multiple countries; totals must not be summed."
        if len(country_counts) else "No country values are available."
    )

    # C9. India vs leading other countries
    others = country_counts.drop(labels=["India"], errors="ignore").head(4)
    india_compare = pd.concat([country_counts.reindex(["India"]).dropna(), others]).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    if len(india_compare):
        bars = ax.barh(india_compare.index, india_compare.values,
                       color=[RED if c == "India" else GREY for c in india_compare.index])
        ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=4)
    static["india_vs_leading_countries"] = _finish_mpl(fig, "India vs leading country associations", "Unique titles", "Country")
    india_n = int(country_counts.get("India", 0))
    india_rank = int(country_counts.rank(method="min", ascending=False).get("India", np.nan)) if india_n else None
    interpretations["india"] = (
        f"India is associated with {india_n:,} unique titles"
        + (f" (ranked #{india_rank} among countries with recorded values)." if india_rank else ".")
        + " This counts catalogue associations, not India-origin viewership or revenue."
    )

    # C10. Country by content type
    ct = country_rows.groupby(["countries", "type"])["show_id"].nunique().unstack(fill_value=0)
    ct = ct.reindex(top_countries.index).fillna(0)
    fig, ax = plt.subplots(figsize=(11, 6))
    if not ct.empty:
        ct.plot(kind="barh", stacked=True, ax=ax,
                color=[TYPE_COLORS.get(c, GREY) for c in ct.columns], width=.75)
        ax.legend(title="Type", facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE)
    static["country_by_type"] = _finish_mpl(fig, "Movies vs TV Shows across top countries", "Unique titles", "Country")

    # C11. Optional map: only when pycountry can reliably resolve country names.
    try:
        import pycountry
        geo = country_counts.rename("titles").rename_axis("country").reset_index()
        def iso3(name):
            try:
                return pycountry.countries.lookup(name).alpha_3
            except LookupError:
                aliases = {"South Korea": "KOR", "North Korea": "PRK",
                           "Russia": "RUS", "Syria": "SYR", "Taiwan": "TWN",
                           "Venezuela": "VEN", "Iran": "IRN", "Bolivia": "BOL",
                           "Tanzania": "TZA", "Vietnam": "VNM"}
                return aliases.get(name)
        geo["iso3"] = geo["country"].map(iso3)
        geo = geo.dropna(subset=["iso3"])
        if len(geo) >= 5:
            map_fig = px.choropleth(
                geo, locations="iso3", color="titles", hover_name="country",
                color_continuous_scale=["#3A1111", RED], projection="natural earth",
                hover_data={"iso3": False, "titles": ":,d"},
            )
            _plotly_theme(map_fig, "Global catalogue representation by country",
                          None, None)
            interactive["country_world_map"] = map_fig
            interpretations["world_map"] = (
                f"The map plots {len(geo)} country names resolved to ISO-3 codes. "
                "Unmatched names are omitted; multi-country titles appear in each listed country."
            )
    except ImportError:
        pass

    # D12. Netflix titles added per year
    added_year = dated.groupby(dated["date_added"].dt.year)["show_id"].nunique().sort_index()
    fig, ax = plt.subplots(figsize=(11, 5))
    if len(added_year):
        ax.plot(added_year.index, added_year.values, color=RED, linewidth=2.5, marker="o", markersize=4)
        ax.fill_between(added_year.index, added_year.values, color=RED, alpha=.14)
    static["titles_added_per_year"] = _finish_mpl(fig, "Titles added to Netflix by year", "Year added to catalogue", "Unique titles added")
    if len(added_year):
        interactive["titles_added_per_year"] = _plotly_theme(
            px.line(pd.DataFrame({"added_year": added_year.index, "titles_added": added_year.values}),
                    x="added_year", y="titles_added", markers=True,
                    hover_data={"added_year": True, "titles_added": ":,d"}),
            "Titles added to Netflix by year", "Year added to catalogue", "Unique titles added"
        )
        interpretations["addition_year"] = (
            f"The peak recorded addition year is {int(added_year.idxmax())}, with "
            f"{int(added_year.max()):,} titles. This reflects the dates in this historical snapshot, "
            "not Netflix's current release schedule."
        )
    else:
        interpretations["addition_year"] = "No valid date_added values are available."

    # D13. Original release trends
    release_type = releases.groupby(["release_year", "type"])["show_id"].nunique().unstack(fill_value=0).sort_index()
    fig, ax = plt.subplots(figsize=(11, 5))
    if not release_type.empty:
        for typ in release_type.columns:
            ax.plot(release_type.index, release_type[typ], label=typ,
                    color=TYPE_COLORS.get(typ, GREY), linewidth=2)
        ax.legend(facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE)
    static["original_release_trends"] = _finish_mpl(fig, "Original release trends by content type", "Original release year", "Unique titles")
    release_year_total = releases.groupby("release_year")["show_id"].nunique().sort_values(ascending=False)
    if len(release_year_total):
        interpretations["original_release"] = (
            f"The most represented original release year is {int(release_year_total.index[0])} "
            f"({int(release_year_total.iloc[0]):,} titles). This is distinct from the year a title was added to Netflix."
        )
    interpretations["genre_by_type"] = (
        "The stacked bars show unique-title counts by genre and content type. International Movies "
        "is the largest overall genre association; categories overlap because a title can carry several genres."
    )
    if "India" in ct.index:
        india_movie = int(ct.loc["India"].get("Movie", 0))
        india_tv = int(ct.loc["India"].get("TV Show", 0))
        interpretations["country_by_type"] = (
            f"India has {india_movie:,} associated Movies and {india_tv:,} associated TV Shows. "
            "Country totals overlap for multi-country titles."
        )

    # D14. Monthly addition chart (all years pooled)
    monthly = dated.groupby(dated["date_added"].dt.month)["show_id"].nunique().reindex(range(1, 13), fill_value=0)
    months = [calendar.month_abbr[m] for m in range(1, 13)]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(months, monthly.values, color=RED)
    ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=3)
    static["monthly_additions"] = _finish_mpl(fig, "Netflix additions by calendar month", "Calendar month (all years pooled)", "Unique titles added")
    monthly_go = go.Figure(data=[go.Bar(
        x=months, y=monthly.values, marker_color=RED,
        hovertemplate="%{x}: %{y:,} titles<extra></extra>",
    )])
    interactive["monthly_additions"] = _plotly_theme(
        monthly_go, "Netflix additions by calendar month",
        "Calendar month (all years pooled)", "Unique titles added"
    )
    if len(monthly):
        interpretations["monthly_additions"] = (
            f"{calendar.month_name[int(monthly.idxmax())]} has the highest pooled count "
            f"({int(monthly.max()):,}); {calendar.month_name[int(monthly.idxmin())]} is lowest "
            f"({int(monthly.min()):,}). Counts pool every year and are not adjusted for unequal year coverage."
        )


    # D15. Decade-wise release distribution
    decade_counts = releases.groupby("release_decade")["show_id"].nunique().sort_index()
    fig, ax = plt.subplots(figsize=(11, 5))
    if len(decade_counts):
        bars = ax.bar(decade_counts.index.astype(str) + "s", decade_counts.values, color=RED)
        ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=3)
    static["release_by_decade"] = _finish_mpl(fig, "Original releases by decade", "Release decade", "Unique titles")
    if len(decade_counts):
        interpretations["release_decade"] = (
            f"The {int(decade_counts.idxmax())}s are the largest represented release decade "
            f"({int(decade_counts.max()):,} titles). The latest decade is partial in this historical dataset."
        )

    # E16. Maturity rating distribution
    rating_top = rating_counts.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    p = rating_top.sort_values()
    if len(p):
        bars = ax.barh(p.index, p.values, color=RED)
        ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=4)
    static["maturity_rating_distribution"] = _finish_mpl(fig, "Content maturity rating distribution", "Unique titles", "Maturity rating")
    if len(rating_top):
        interpretations["ratings"] = (
            f"The most common maturity label is {rating_top.index[0]} "
            f"({int(rating_top.iloc[0]):,} titles). These are content classifications, "
            "not audience review scores or quality ratings."
        )

    # E17. Rating by content type
    rt = pd.crosstab(data["rating"].fillna("Unrated").replace("", "Unrated"), data["type"])
    fig, ax = plt.subplots(figsize=(11, 6))
    if not rt.empty:
        rt.plot(kind="barh", stacked=True, ax=ax,
                color=[TYPE_COLORS.get(c, GREY) for c in rt.columns], width=.75)
        ax.legend(title="Type", facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE)
    static["rating_by_type"] = _finish_mpl(fig, "Maturity ratings by content type", "Unique titles", "Maturity rating")
    if "TV-MA" in rt.index:
        interpretations["rating_by_type"] = (
            f"TV-MA accounts for {int(rt.loc['TV-MA'].get('Movie', 0)):,} Movies and "
            f"{int(rt.loc['TV-MA'].get('TV Show', 0)):,} TV Shows. These are maturity labels, not user ratings."
        )

    # F18. Movie duration histogram (15-minute bins)
    fig, ax = plt.subplots(figsize=(10, 5))
    if len(movies):
        upper = int(np.ceil(movies["duration_min"].max() / 15) * 15)
        bins = np.arange(0, max(upper + 15, 30), 15)
        ax.hist(movies["duration_min"], bins=bins, color=RED, edgecolor=BG, alpha=.95)
    static["movie_duration_histogram"] = _finish_mpl(fig, "Movie duration distribution · 15-minute bins", "Movie duration (minutes)", "Number of movies")
    if len(movies):
        interpretations["movie_duration"] = (
            f"Among {len(movies):,} movies with a parsed duration, the median is "
            f"{movies['duration_min'].median():.0f} minutes and the mean is "
            f"{movies['duration_min'].mean():.1f} minutes. The histogram describes listed runtimes, "
            "not completion rates or audience preferences."
        )

    # F19. Movie duration box plot
    fig, ax = plt.subplots(figsize=(8, 5))
    if len(movies):
        sns.boxplot(x=movies["duration_min"], color=RED, ax=ax, width=.38,
                    flierprops={"marker": "o", "markerfacecolor": GREY,
                                "markeredgecolor": GREY, "markersize": 3})
    static["movie_duration_boxplot"] = _finish_mpl(fig, "Movie duration · spread and outliers", "Movie duration (minutes)", "")

    # F20. TV seasons
    season_counts = tv["seasons"].astype(int).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    if len(season_counts):
        bars = ax.bar(season_counts.index.astype(str), season_counts.values, color=RED)
        ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=3)
    static["tv_seasons_distribution"] = _finish_mpl(fig, "TV shows by number of seasons", "Number of seasons", "Number of TV shows")
    if len(tv):
        one_season = int(tv["seasons"].eq(1).sum())
        interpretations["tv_seasons"] = (
            f"{one_season:,} of {len(tv):,} TV shows with parsed season counts "
            f"({one_season / len(tv) * 100:.1f}%) have one season. This does not establish "
            "whether a show was cancelled, completed, or renewed."
        )

    # G21. Directors
    director_counts = _count_by(director_rows, "directors").sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    if len(director_counts):
        p = director_counts.sort_values()
        bars = ax.barh(p.index, p.values, color=RED)
        ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=4)
    static["top_10_directors"] = _finish_mpl(fig, "Top 10 directors by catalogue titles", "Unique titles", "Director")
    if len(director_counts):
        interpretations["directors"] = (
            f"{director_counts.index[0]} has the most credited titles in this dataset "
            f"({int(director_counts.iloc[0])}). Credits are catalogue metadata, not a measure of quality."
        )

    # G22. Actors
    actor_counts = _count_by(actor_rows, "actors").sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    if len(actor_counts):
        p = actor_counts.sort_values()
        bars = ax.barh(p.index, p.values, color=RED)
        ax.bar_label(bars, fmt=lambda x: f"{x:,.0f}", color=WHITE, padding=4)
    static["top_10_actors"] = _finish_mpl(fig, "Top 10 actors by catalogue titles", "Unique titles", "Actor")
    if len(actor_counts):
        interpretations["actors"] = (
            f"{actor_counts.index[0]} appears in the most titles in the cast field "
            f"({int(actor_counts.iloc[0])}). Cast completeness and billing are not measured."
        )

    # Interactive Plotly versions for the charts where hover/filtering adds value.
    type_df = type_counts.rename("titles").rename_axis("type").reset_index()
    if not type_df.empty:
        interactive["content_type_donut"] = _plotly_theme(
            px.pie(type_df, names="type", values="titles", hole=.58,
                   color="type", color_discrete_map=TYPE_COLORS),
            "Catalogue mix · Movies vs TV Shows"
        )
        interactive["content_type_donut"].update_traces(textinfo="percent+label")
    if len(top_genres):
        interactive["top_10_genres"] = _plotly_theme(
            px.bar(top_genres.sort_values().rename("titles").reset_index(),
                   x="titles", y="genres", orientation="h", color_discrete_sequence=[RED],
                   hover_data={"titles": ":,d"}),
            "Top 10 genres", "Unique titles associated with genre", "Genre"
        )
    if len(top_countries):
        interactive["top_10_countries"] = _plotly_theme(
            px.bar(top_countries.sort_values().rename("titles").reset_index(),
                   x="titles", y="countries", orientation="h",
                   color_discrete_sequence=[RED], hover_data={"titles": ":,d"}),
            "Top 10 countries", "Unique titles associated with country", "Country"
        )
    if not ct.empty:
        interactive["country_by_type"] = _plotly_theme(
            px.bar(ct.reset_index().melt(id_vars="countries", var_name="type", value_name="titles"),
                   x="titles", y="countries", color="type", orientation="h",
                   color_discrete_map=TYPE_COLORS, barmode="stack",
                   hover_data={"titles": ":,d"}),
            "Movies vs TV Shows across top countries", "Unique titles", "Country"
        )
    if len(release_type):
        interactive["original_release_trends"] = _plotly_theme(
            px.line(release_type.reset_index(), x="release_year", y=list(release_type.columns),
                    markers=False, labels={"value": "Unique titles", "release_year": "Original release year",
                                           "variable": "Content type"}),
            "Original release trends by content type", "Original release year", "Unique titles"
        )
    if len(rating_counts):
        interactive["rating_by_type"] = _plotly_theme(
            px.bar(rt.reset_index().melt(id_vars="rating", var_name="type", value_name="titles"),
                   x="titles", y="rating", color="type", orientation="h",
                   color_discrete_map=TYPE_COLORS, barmode="stack",
                   hover_data={"titles": ":,d"}),
            "Maturity ratings by content type", "Unique titles", "Maturity rating"
        )
    if len(season_counts):
        interactive["tv_seasons_distribution"] = _plotly_theme(
            px.bar(season_counts.rename("tv_shows").rename_axis("seasons").reset_index(),
                   x="seasons", y="tv_shows", color_discrete_sequence=[RED],
                   hover_data={"tv_shows": ":,d"}),
            "TV shows by number of seasons", "Number of seasons", "Number of TV shows"
        )

    if save:
        for name, fig in static.items():
            _save_mpl(fig, out, name)
        for name, fig in interactive.items():
            _save_plotly(fig, out, name)

    summary = {
        "total_titles": total, "movies": movie_count, "tv_shows": tv_count,
        "countries_with_titles": int(country_counts.size),
        "titles_missing_date_added": int(data["date_added"].isna().sum()),
        "movies_with_duration": int(len(movies)), "tv_shows_with_seasons": int(len(tv)),
        "top_genre": (str(genre_counts.index[0]), int(genre_counts.iloc[0])) if len(genre_counts) else None,
        "top_country": (str(country_counts.index[0]), int(country_counts.iloc[0])) if len(country_counts) else None,
        "india_titles": india_n, "india_country_rank": india_rank,
        "top_rating": (str(rating_top.index[0]), int(rating_top.iloc[0])) if len(rating_top) else None,
        "median_movie_minutes": float(movies["duration_min"].median()) if len(movies) else None,
        "mean_movie_minutes": float(movies["duration_min"].mean()) if len(movies) else None,
        "one_season_tv_shows": int(tv["seasons"].eq(1).sum()) if len(tv) else 0,
    }
    return {"static": static, "interactive": interactive,
            "summary": summary, "interpretations": interpretations}
