from pathlib import Path
from math import sqrt

import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Project paths
project_root = Path(__file__).resolve().parent.parent

dataset_path = (
    project_root / "data" / "processed"
    / "model_dataset.csv"
)

models_path = project_root / "models"
results_path = project_root / "results"

models_path.mkdir(parents=True, exist_ok=True)
results_path.mkdir(parents=True, exist_ok=True)

# Load model-ready dataset
df = pd.read_csv(dataset_path)

# Define input features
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

# Select training and validation datasets
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]

X_train = train_df[features]
y_train = train_df[target]

X_val = val_df[features]
y_val = val_df[target]

print("Training records:", len(X_train))
print("Validation records:", len(X_val))

# Identify categorical and numerical features
categorical_features = [
    "retail_market",
    "vegetable_type"
]

numerical_features = [
    feature for feature in features
    if feature not in categorical_features
]

# Function for evaluating predictions
def evaluate_model(model_name, y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)
    rmse = sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# ==========================================
# BASELINE 1: NAIVE PERSISTENCE
# ==========================================

naive_predictions = X_val["retail_price_lag_1"]

naive_results = evaluate_model(
    "Naive Persistence",
    y_val,
    naive_predictions
)

# ==========================================
# BASELINE 2: LINEAR REGRESSION
# ==========================================

# Preprocessing for categorical features
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# Create ML pipeline
linear_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

# Train Linear Regression
linear_model.fit(X_train, y_train)

# Generate validation predictions
linear_predictions = linear_model.predict(X_val)

# Evaluate Linear Regression
linear_results = evaluate_model(
    "Linear Regression",
    y_val,
    linear_predictions
)

# ==========================================
# SAVE RESULTS
# ==========================================

results_df = pd.DataFrame([
    naive_results,
    linear_results
])

print("\n===== BASELINE VALIDATION RESULTS =====")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    results_path / "baseline_validation_metrics.csv",
    index=False
)

# Save the trained Linear Regression pipeline
joblib.dump(
    linear_model,
    models_path / "linear_regression.joblib"
)

print("\nBaseline model training completed.")
print("Model and evaluation results saved.")