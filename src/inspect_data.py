from pathlib import Path

import pandas as pd

# Locate the dataset
project_root = Path(__file__).resolve().parent.parent
dataset_path = project_root / "data" / "raw" / "vegetable_prices.csv"

# Load the dataset
df = pd.read_csv(dataset_path)

print("\n===== DATASET SHAPE =====")
print(df.shape)

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== FIRST FIVE RECORDS =====")
print(df.head().to_string())

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATE RECORDS =====")
print(df.duplicated().sum())

print("\n===== AVAILABLE YEARS =====")
print(df["year"].value_counts().sort_index())

print("\n===== VEGETABLE TYPES =====")
print(df["vegetable_type"].unique())

print("\n===== RETAIL MARKETS =====")
print(df["retail_market"].unique())

print("\n===== PRICE STATISTICS =====")
print(df["retail_price"].describe())

print("\n===== DUPLICATE MARKET-WEEK-VEGETABLE KEYS =====")
print(
    df.duplicated(
        subset=[
            "year",
            "week",
            "retail_market",
            "vegetable_type",
        ]
    ).sum()
)