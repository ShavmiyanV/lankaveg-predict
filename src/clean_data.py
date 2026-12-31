from pathlib import Path

import pandas as pd

# Define file paths
project_root = Path(__file__).resolve().parent.parent

input_path = (
    project_root / "data" / "raw" / "vegetable_prices.csv"
)

output_path = (
    project_root / "data" / "processed"
    / "cleaned_vegetable_prices.csv"
)

# Load original dataset
df = pd.read_csv(input_path)

print("Original dataset shape:", df.shape)

# 1. Remove the completely empty column
df = df.drop(columns=["Unnamed: 15"])

# 2. Remove exact duplicate records
df = df.drop_duplicates()

# 3. Remove extra whitespace from text columns
text_columns = [
    "retail_market",
    "vegetable_type",
    "vegetable_zone",
    "seasonality",
    "week"
]

for column in text_columns:
    df[column] = df[column].str.strip()

# 4. Convert week into a numerical value
df["week_number"] = (
    df["week"]
    .str.replace("w", "", regex=False)
    .astype(int)
)

# 5. Validate week numbers
assert df["week_number"].between(1, 52).all(), (
    "Invalid week numbers detected"
)

# 6. Validate retail prices
assert df["retail_price"].notna().all(), (
    "Missing target values detected"
)

assert (df["retail_price"] > 0).all(), (
    "Invalid retail prices detected"
)

# 7. Validate unique observations
key_columns = [
    "year",
    "week_number",
    "retail_market",
    "vegetable_type"
]

assert not df.duplicated(subset=key_columns).any(), (
    "Duplicate market-week-vegetable records detected"
)

# 8. Sort records chronologically within each group
df = df.sort_values(
    by=[
        "retail_market",
        "vegetable_type",
        "year",
        "week_number"
    ]
).reset_index(drop=True)

# 9. Verify weekly coverage
weekly_counts = df.groupby(
    ["retail_market", "vegetable_type", "year"]
)["week_number"].nunique()

assert (weekly_counts == 52).all(), (
    "Incomplete weekly groups detected"
)

# 10. Save the cleaned dataset
output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(output_path, index=False)

# Display cleaning results
print("\n===== CLEANING RESULTS =====")
print("Cleaned dataset shape:", df.shape)
print("Duplicate records:", df.duplicated().sum())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== WEEKLY COVERAGE =====")
print(weekly_counts.describe())

print("\n===== FIRST FIVE RECORDS =====")
print(df.head().to_string())

print("\nCleaned dataset saved successfully.")
print(output_path)