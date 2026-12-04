import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import load_raw_data
from src.data_cleaning import clean_data
from src.visualizations import create_visualizations


def load_cleaned(project_root):
    raw = load_raw_data(project_root / "data" / "netflix_titles.csv")
    cleaned, _ = clean_data(raw)
    return cleaned


def test_all_phase3_visualizations_build_from_phase1_cleaned_data(tmp_path):
    project_root = __import__("pathlib").Path(__file__).resolve().parents[1]
    df = load_cleaned(project_root)
    result = create_visualizations(df, output_dir=tmp_path, save=True)

    assert result["summary"]["total_titles"] == 8807
    assert result["summary"]["movies"] == 6131
    assert result["summary"]["tv_shows"] == 2676
    assert len(result["static"]) >= 20
    assert "country_world_map" in result["interactive"]
    assert "monthly_additions" in result["interactive"]
    assert len(list(tmp_path.glob("*.png"))) == len(result["static"])
    assert len(list(tmp_path.glob("*.html"))) == len(result["interactive"])
    plt.close("all")


def test_empty_categories_do_not_crash(tmp_path):
    project_root = __import__("pathlib").Path(__file__).resolve().parents[1]
    df = load_cleaned(project_root).iloc[[0]].copy()
    for column in ["countries", "genres", "directors", "actors"]:
        df[column] = [[]]
    result = create_visualizations(df, output_dir=tmp_path, save=False)
    assert result["summary"]["total_titles"] == 1
    assert result["summary"]["countries_with_titles"] == 0
    assert "top_10_genres" in result["static"]
    plt.close("all")


def test_empty_dataframe_does_not_crash():
    project_root = __import__("pathlib").Path(__file__).resolve().parents[1]
    df = load_cleaned(project_root).iloc[0:0].copy()
    result = create_visualizations(df, save=False)
    assert result["summary"]["total_titles"] == 0
    assert result["summary"]["movies"] == 0
    assert result["summary"]["tv_shows"] == 0
    plt.close("all")
