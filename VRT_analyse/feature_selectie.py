import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import spearmanr

DATA_PATH = r"C:\Users\gerritsk\Documents\CrisisBeheersing\CB\Natuurbrandmodel\creating_model_pipeline\data\weather_df_twente.csv"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

WEATHER_VARS = [
    "temp_gem", "temp_max", "temp_min",
    "vocht_gem", "vocht_max", "vocht_min",
    "neerslag_som", "neerslag_max",
    "wind_gem", "wind_max", "wind_min",
    "HDWI", "HDWI_gust",
    "temp_gem_som_3", "temp_gem_som_7",
    "vocht_gem_som_3", "vocht_gem_som_7",
    "neerslag_som_3", "neerslag_som_7",
]

sns.set_theme(style="whitegrid", palette="muted")


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df


def compute_rankings(df: pd.DataFrame) -> pd.DataFrame:
    X = df[WEATHER_VARS].fillna(df[WEATHER_VARS].median())
    y = df["brand"]

    mi_scores = mutual_info_classif(X, y, random_state=42)

    spearman_scores = []
    for var in WEATHER_VARS:
        corr, _ = spearmanr(df[var].fillna(df[var].median()), y)
        spearman_scores.append(abs(corr))

    ranking = (
        pd.DataFrame({
            "variabele": WEATHER_VARS,
            "mutual_info": mi_scores,
            "spearman_abs": spearman_scores,
        })
        .sort_values("mutual_info", ascending=False)
        .reset_index(drop=True)
    )
    ranking.index += 1
    return ranking


def print_ranking(ranking: pd.DataFrame) -> None:
    print("\nVariabele ranking — voorspellend vermogen voor 'brand' (gesorteerd op mutual information):\n")
    print(f"  {'Rang':<5} {'Variabele':<22} {'Mutual Info':>12} {'Spearman |r|':>13}")
    print("  " + "-" * 56)
    for rank, row in ranking.iterrows():
        print(f"  {rank:<5} {row['variabele']:<22} {row['mutual_info']:>12.4f} {row['spearman_abs']:>13.4f}")


def plot_ranking(ranking: pd.DataFrame) -> None:
    ranked = ranking.sort_values("mutual_info", ascending=True)
    colors = ["#e05c5c" if i >= len(ranking) - 4 else "#3a7abf" if i >= len(ranking) - 9 else "#aaaaaa"
              for i in range(len(ranked))]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(ranked["variabele"], ranked["mutual_info"], color=colors, alpha=0.85)
    ax.set_xlabel("Mutual Information score")
    ax.set_title("Variabele ranking — voorspellend vermogen voor 'brand'", fontsize=13, fontweight="bold")
    ax.axvline(x=0, color="black", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_ranking.png"), dpi=150)
    plt.close()
    print("  Opgeslagen: output/feature_ranking.png")


def plot_correlation_matrix(df: pd.DataFrame) -> None:
    X = df[WEATHER_VARS].fillna(df[WEATHER_VARS].median())
    corr = X.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, vmin=-1, vmax=1, ax=ax,
        annot_kws={"size": 7}, linewidths=0.5,
    )
    ax.set_title("Pearson correlatiematrix — weervariabelen", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlatie_matrix.png"), dpi=150)
    plt.close()
    print("  Opgeslagen: output/correlatie_matrix.png")


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Data laden van: {DATA_PATH}")
    df = load_data(DATA_PATH)
    print(f"  {len(df):,} rijen geladen")

    missing = [v for v in WEATHER_VARS if v not in df.columns]
    if missing:
        print(f"  Waarschuwing: kolommen niet gevonden in data: {missing}")

    print("\nVariabele ranking berekenen...")
    ranking = compute_rankings(df)
    print_ranking(ranking)

    print("\nVisualisaties opslaan...")
    plot_ranking(ranking)
    plot_correlation_matrix(df)

    print(f"\nKlaar. Alle grafieken staan in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
