import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

DATA_PATH = r"C:\Users\gerritsk\Documents\CrisisBeheersing\CB\Natuurbrandmodel\creating_model_pipeline\data\weather_df_twente.csv"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
N_BINS = 15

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


def bin_variable(df: pd.DataFrame, var: str, n_bins: int) -> pd.DataFrame:
    col = df[var].dropna()
    vmin, vmax = col.min(), col.max()
    bins = np.linspace(vmin, vmax, n_bins + 1)

    labels = [f"{bins[i]:.1f}–{bins[i+1]:.1f}" for i in range(n_bins)]
    df = df.copy()
    df["_bin"] = pd.cut(df[var], bins=bins, labels=labels, include_lowest=True)

    grouped = (
        df.groupby("_bin", observed=True)["brand"]
        .agg(brandkans=lambda x: x.mean() * 100, n_obs="count")
        .reset_index()
    )
    return grouped


def plot_variable(grouped: pd.DataFrame, var: str) -> None:
    fig, ax1 = plt.subplots(figsize=(12, 5))

    x = range(len(grouped))
    bars = ax1.bar(x, grouped["brandkans"], color="#e05c5c", alpha=0.8, label="Brandkans (%)")
    ax1.set_ylabel("Brandkans per bin (%)", color="#e05c5c")
    ax1.tick_params(axis="y", labelcolor="#e05c5c")
    ax1.set_ylim(0, 100)

    ax2 = ax1.twinx()
    ax2.plot(x, grouped["n_obs"], color="#3a7abf", marker="o", linewidth=2, label="Aantal observaties")
    ax2.set_ylabel("Aantal observaties", color="#3a7abf")
    ax2.tick_params(axis="y", labelcolor="#3a7abf")

    ax1.set_xticks(list(x))
    ax1.set_xticklabels(grouped["_bin"].astype(str), rotation=45, ha="right", fontsize=8)
    ax1.set_xlabel("Bin (waardebereik)")
    ax1.set_title(f"Brandkans per bin — {var}", fontsize=13, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{var}.png"), dpi=150)
    plt.close()


def plot_fires_per_year(df: pd.DataFrame) -> None:
    per_jaar = df.groupby(df["date"].dt.year)["brand"].sum().reset_index()
    per_jaar.columns = ["jaar", "branden"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(per_jaar["jaar"].astype(str), per_jaar["branden"], color="#e05c5c", alpha=0.85)
    ax.set_xlabel("Jaar")
    ax.set_ylabel("Aantal branddagen")
    ax.set_title("Aantal branddagen per jaar", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "branden_per_jaar.png"), dpi=150)
    plt.close()


def plot_fires_per_week(df: pd.DataFrame) -> None:
    df = df.copy()
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    per_week = df.groupby("week")["brand"].sum().reset_index()
    per_week.columns = ["weeknummer", "branden"]

    all_weeks = pd.DataFrame({"weeknummer": range(1, 54)})
    per_week = all_weeks.merge(per_week, on="weeknummer", how="left").fillna(0)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(per_week["weeknummer"].astype(str), per_week["branden"], color="#e8943a", alpha=0.85)
    ax.set_xlabel("Weeknummer (ISO)")
    ax.set_ylabel("Aantal branddagen")
    ax.set_title("Aantal branddagen per weeknummer", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.xticks(rotation=90, fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "branden_per_weeknummer.png"), dpi=150)
    plt.close()


def print_jaar_statistieken(df: pd.DataFrame) -> None:
    df = df.copy()
    df["jaar"] = df["date"].dt.year
    stats = (
        df.groupby("jaar")["brand"]
        .agg(totaal="count", branden="sum")
        .assign(
            pct_brand=lambda x: x["branden"] / x["totaal"] * 100,
            pct_geen_brand=lambda x: (x["totaal"] - x["branden"]) / x["totaal"] * 100,
        )
        .reset_index()
    )

    print("\nBranddagen per jaar:")
    print(f"  {'Jaar':<6} {'Totaal':>8} {'Branden':>9} {'% Brand':>9} {'% Geen brand':>14}")
    print("  " + "-" * 50)
    for _, row in stats.iterrows():
        print(
            f"  {int(row['jaar']):<6} {int(row['totaal']):>8} {int(row['branden']):>9} "
            f"{row['pct_brand']:>8.1f}% {row['pct_geen_brand']:>13.1f}%"
        )


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Data laden van: {DATA_PATH}")
    df = load_data(DATA_PATH)
    print(f"  {len(df):,} rijen geladen | branddagen: {df['brand'].sum():.0f} ({df['brand'].mean()*100:.2f}%)")

    missing = [v for v in WEATHER_VARS if v not in df.columns]
    if missing:
        print(f"  Waarschuwing: kolommen niet gevonden in data: {missing}")

    print_jaar_statistieken(df)

    print("\nWeervariabelen analyseren...")
    for var in WEATHER_VARS:
        if var not in df.columns:
            continue
        grouped = bin_variable(df, var, N_BINS)
        plot_variable(grouped, var)
        print(f"  Opgeslagen: output/{var}.png")

    print("\nTemporele analyse...")
    plot_fires_per_year(df)
    print("  Opgeslagen: output/branden_per_jaar.png")

    plot_fires_per_week(df)
    print("  Opgeslagen: output/branden_per_weeknummer.png")

    print(f"\nKlaar. Alle grafieken staan in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
