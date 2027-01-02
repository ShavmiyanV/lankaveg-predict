from pathlib import Path

import pandas as pd

# Project paths
project_root = Path(__file__).resolve().parent.parent

input_path = (
    project_root / "data" / "processed"
    / "cleaned_vegetable_prices.csv"
)

output_path = (
    project_root / "data" / "processed"
    / "model_dataset.csv"
)

# Load cleaned dataset
df = pd.read_csv(input_path)

print("Original cleaned dataset:", df.shape)

# Group records by year, market and vegetable
group_columns = [
    "year",
    "retail_market",
    "vegetable_type"
]

# Sort records chronologically
df = df.sort_values(
    group_columns + ["week_number"]
).reset_index(drop=True)

# Define columns for creating lag features
lag_columns = [
    "retail_price",
    "rain_sum",
    "mean_apparent_temperature",
    "lanka_auto_diesel_price",
    "usd_exchange_rate"
]

# Create previous-week features
for column in lag_columns:
    df[f"{column}_lag_1"] = (
        df.groupby(group_columns)[column].shift(1)
    )

print("\nLag features created successfully.")

# Remove the first week of each group
df = df[df["week_number"] > 1].copy()

# Select model input features
features = [
    "retail_market",
    "vegetable_type",
    "week_number",
    "retail_price_lag_1",
    "rain_sum_lag_1",
    "mean_apparent_temperature_lag_1",
    "lanka_auto_diesel_price_lag_1",
    "usd_exchange_rate_lag_1"
]

target = "retail_price"

# Select required columns
model_df = df[
    ["year"] + features + [target]
].copy()

# Check for missing values
assert model_df.isna().sum().sum() == 0, (
    "Unexpected missing values detected"
)

# Define chronological dataset splits
year_to_split = {
    2013: "train",
    2014: "train",
    2015: "train",
    2016: "train",
    2017: "train",
    2018: "validation",
    2019: "test"
}

model_df["split"] = model_df["year"].map(
    year_to_split
)

assert model_df["split"].notna().all(), (
    "Unknown year detected"
)

# Save final model-ready dataset
output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

model_df.to_csv(output_path, index=False)

# Display results
print("\n===== FEATURE ENGINEERING RESULTS =====")
print("Final dataset shape:", model_df.shape)
print("Number of input features:", len(features))

print("\n===== MODEL INPUT FEATURES =====")
for feature in features:
    print(feature)

print("\n===== MISSING VALUES =====")
print(model_df.isna().sum())

print("\n===== DATASET SPLIT =====")
print(model_df["split"].value_counts())

print("\n===== RECORDS BY YEAR =====")
print(
    model_df["year"]
    .value_counts()
    .sort_index()
)

print("\n===== FIRST FIVE MODEL RECORDS =====")
print(model_df.head().to_string())

print("\nModel dataset saved successfully:")
print(output_path)