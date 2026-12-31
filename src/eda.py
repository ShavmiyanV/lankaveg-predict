from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
project_root = Path(__file__).resolve().parent.parent

dataset_path = (
    project_root / "data" / "processed"
    / "cleaned_vegetable_prices.csv"
)

figures_path = project_root / "results" / "figures"

figures_path.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(dataset_path)

# Use proposed training years for EDA
df = df[df["year"] <= 2017].copy()

sns.set_theme(style="whitegrid")

# 1. Retail price distribution
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="retail_price",
    bins=50,
    kde=True,
    color="seagreen"
)

plt.title("Distribution of Vegetable Retail Prices")
plt.xlabel("Retail Price (LKR)")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    figures_path / "price_distribution.png",
    dpi=200
)

plt.close()

# 2. Vegetable price comparison
average_prices = (
    df.groupby("vegetable_type")["retail_price"]
    .median()
    .sort_values()
)

plt.figure(figsize=(10, 7))

average_prices.plot(
    kind="barh",
    color="seagreen"
)

plt.title("Median Retail Price by Vegetable Type")
plt.xlabel("Median Retail Price (LKR)")
plt.ylabel("Vegetable Type")
plt.tight_layout()

plt.savefig(
    figures_path / "vegetable_price_comparison.png",
    dpi=200
)

plt.close()

# 3. Average yearly price trend
yearly_prices = (
    df.groupby("year")["retail_price"].mean()
)

plt.figure(figsize=(10, 6))

yearly_prices.plot(
    marker="o",
    color="seagreen"
)

plt.title("Average Vegetable Prices by Year")
plt.xlabel("Year")
plt.ylabel("Average Retail Price (LKR)")
plt.xticks(yearly_prices.index)
plt.tight_layout()

plt.savefig(
    figures_path / "yearly_price_trend.png",
    dpi=200
)

plt.close()

# 4. Numerical feature correlation
numerical_columns = [
    "retail_price",
    "mean_farmer_price",
    "rain_sum",
    "mean_apparent_temperature",
    "lanka_auto_diesel_price",
    "usd_exchange_rate",
    "no_of_holidays"
]

plt.figure(figsize=(11, 8))

sns.heatmap(
    df[numerical_columns].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Numerical Feature Correlation")
plt.tight_layout()

plt.savefig(
    figures_path / "correlation_heatmap.png",
    dpi=200
)

plt.close()

# 5. Seasonal price comparison
plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="seasonality",
    y="retail_price",
    color="mediumseagreen"
)

plt.title("Retail Prices by Cultivation Season")
plt.xlabel("Season")
plt.ylabel("Retail Price (LKR)")
plt.tight_layout()

plt.savefig(
    figures_path / "seasonal_price_comparison.png",
    dpi=200
)

plt.close()

print("EDA completed successfully.")
print("Graphs saved to:", figures_path)