"""explore.py - Look at the Seoul bike data before building any model.

Run:  python explore.py
It prints facts about the data and saves charts into the figures/ folder.
"""
import os

import matplotlib

matplotlib.use("Agg")  # draw charts into image files instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = "data/SeoulBikeData.csv"

# The CSV has 14 columns. We rename them by position to short, clean names,
# because the original names contain units and odd symbols.
COLUMNS = [
    "date", "rented", "hour", "temp", "humidity", "wind", "visibility",
    "dew_point", "solar", "rain", "snow", "season", "holiday", "functioning",
]


def load_raw(path=DATA_PATH):
    """Read the CSV. Falls back to latin1 if the file is not UTF-8."""
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin1")
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns but found {df.shape[1]}")
    df.columns = COLUMNS
    return df


def main():
    os.makedirs("figures", exist_ok=True)
    df = load_raw()

    print("Rows and columns:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nColumn types:")
    print(df.dtypes)
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nSummary statistics:")
    print(df.describe().T)

    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    print("\nDate range:", df["date"].min().date(), "to", df["date"].max().date())
    print("\nFunctioning day counts:")
    print(df["functioning"].value_counts())
    print("\nHoliday counts:")
    print(df["holiday"].value_counts())
    print("\nSeason counts:")
    print(df["season"].value_counts())

    # Only look at hours when the service was running
    func = ~df["functioning"].astype(str).str.strip().str.lower().isin(["no", "nofunc"])
    df = df[func]

    # Chart 1: how are the rental counts distributed?
    plt.figure(figsize=(7, 4))
    sns.histplot(df["rented"], bins=40)
    plt.title("Distribution of bikes rented per hour")
    plt.xlabel("Bikes rented in one hour")
    plt.tight_layout()
    plt.savefig("figures/01_rented_distribution.png", dpi=150)
    plt.close()

    # Chart 2: average rentals for each hour of the day
    plt.figure(figsize=(7, 4))
    df.groupby("hour")["rented"].mean().plot(marker="o")
    plt.title("Average rentals by hour of day")
    plt.xlabel("Hour (0-23)")
    plt.ylabel("Average bikes rented")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/02_rentals_by_hour.png", dpi=150)
    plt.close()

    # Chart 3: temperature vs rentals
    plt.figure(figsize=(7, 4))
    plt.scatter(df["temp"], df["rented"], s=5, alpha=0.3)
    plt.title("Temperature vs rentals")
    plt.xlabel("Temperature (C)")
    plt.ylabel("Bikes rented")
    plt.tight_layout()
    plt.savefig("figures/03_temp_vs_rented.png", dpi=150)
    plt.close()

    # Chart 4: rentals by season
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="season", y="rented")
    plt.title("Rentals by season")
    plt.tight_layout()
    plt.savefig("figures/04_rentals_by_season.png", dpi=150)
    plt.close()

    # Chart 5: which numeric columns move together?
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation between numeric columns")
    plt.tight_layout()
    plt.savefig("figures/05_correlation.png", dpi=150)
    plt.close()

    print("\nSaved 5 charts into the figures/ folder.")


if __name__ == "__main__":
    main()