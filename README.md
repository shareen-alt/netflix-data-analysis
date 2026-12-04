# Netflix Catalogue Analysis — Phases 1–4

This project preserves the original Phase 1 data loader, cleaner and quality checks, the Phase 2 EDA notebook, and the Phase 3 reusable visualizations. Phase 4 adds a modular Streamlit dashboard.

## Run the dashboard

From this project directory:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit opens the dashboard in your browser. If it does not open automatically, visit the local URL printed in the terminal (usually `http://localhost:8501`).

## Dashboard sections

- **Overview:** filtered catalogue KPIs, content type mix, leading genres/countries and addition trend.
- **Genre Analysis:** top genres, genre by content type and genre-by-release-decade heatmap.
- **Country Analysis:** country ranking, India comparison, content type by country and geographic map where country labels match an ISO-3 code.
- **Time Analysis:** Netflix addition dates, original release trends, monthly additions and release decades.
- **Ratings Analysis:** maturity ratings and ratings by content type.
- **Duration Analysis:** movie runtime histogram/box plot and TV Show season counts.
- **Directors & Cast:** top credited people and a searchable title-credit table.

## Filters and downloads

The sidebar filters combine using AND logic: content type, country, genre, maturity rating and original release-year range. An empty multi-select means all values for that field. Use **Reset all filters** to clear selections. **Download filtered CSV** exports the currently filtered rows.

Country and genre counts are title associations. Since a title can have multiple countries or genres, those category totals overlap and must not be summed as if they were mutually exclusive.

## Architecture

- `app.py` — application entry point, navigation, global filters and CSV download.
- `src/dashboard_helpers.py` — cached data loading, filter logic, category counting, KPI summaries, chart styling and ISO country mapping.
- `src/dashboard_pages.py` — rendering functions for the seven dashboard sections.
- `src/visualizations.py` — unchanged Phase 3 static/interactive chart-generation module.
- `src/data_loader.py`, `src/data_cleaning.py`, `src/data_quality.py` — unchanged Phase 1 pipeline.
- `notebooks/netflix_eda.ipynb` — Phase 2 EDA notebook.
- `outputs/charts/` — Phase 3 chart exports.

The dashboard reuses the Phase 1 loader/cleaner and the Phase 3 palette. Its charts are recalculated from the filtered dataframe so that global filters do not leave stale, unfiltered chart results on screen.

## Tests

```bash
pytest -q
```

Tests cover the existing Phase 1/3 behavior plus combined filters, empty results, KPI counts and title-category de-duplication.

## Important interpretation limits

This dataset describes Netflix catalogue metadata. It does not contain viewership, watch time, revenue, audience demographics or user review scores. Maturity ratings are not review scores. Country/genre/director/actor counts are catalogue associations, not popularity measures.

## Beginner notes

- `@st.cache_data` caches the loaded and cleaned dataframe between reruns so the CSV is not reprocessed on every interaction.
- `st.sidebar` hosts global filters and navigation.
- `st.multiselect`, `st.selectbox` and `st.slider` collect filter selections.
- `filter_catalogue()` applies all filters together with Pandas boolean masks.
- `groupby()` and `nunique()` count unique title IDs; `explode()` expands list-valued genre/country/person fields.
- Plotly Express builds interactive charts; `st.plotly_chart()` embeds them in Streamlit.
- `st.download_button()` provides the currently filtered CSV.
