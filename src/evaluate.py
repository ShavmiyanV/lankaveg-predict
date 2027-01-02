from pathlib import Path
from math import sqrt

import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from catboost import CatBoostRegressor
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
figures_path = results_path / "figures"

figures_path.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(dataset_path)

# Select untouched test dataset
test_df = df[df["split"] == "test"].copy()
test_df = test_df.reset_index(drop=True)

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

X_test = test_df[features]
y_test = test_df["retail_price"]

print("Test records:", len(X_test))


# ==========================================
# LOAD TRAINED MODELS
# ==========================================

linear_model = joblib.load(
    models_path / "linear_regression.joblib"
)

default_model = CatBoostRegressor()

default_model.load_model(
    str(models_path / "catboost_default.cbm")
)

tuned_model = CatBoostRegressor()

tuned_model.load_model(
    str(models_path / "catboost_tuned.cbm")
)

print("All trained models loaded successfully.")


# ==========================================
# GENERATE TEST PREDICTIONS
# ==========================================

predictions = {
    "Naive Persistence":
        X_test["retail_price_lag_1"].to_numpy(),

    "Linear Regression":
        linear_model.predict(X_test),

    "Default CatBoost":
        default_model.predict(X_test),

    "Tuned CatBoost":
        tuned_model.predict(X_test)
}


# ==========================================
# EVALUATE MODELS
# ==========================================

results = []

for model_name, y_pred in predictions.items():

    results.append({
        "Model": model_name,
        "MAE": mean_absolute_error(
            y_test, y_pred
        ),
        "RMSE": sqrt(
            mean_squared_error(y_test, y_pred)
        ),
        "R2": r2_score(
            y_test, y_pred
        )
    })

results_df = pd.DataFrame(results)

print("\n===== FINAL TEST RESULTS =====")

print(
    results_df.round(4).to_string(
        index=False
    )
)

results_df.to_csv(
    results_path / "test_comparison.csv",
    index=False
)

# Save actual and predicted prices
predictions_df = test_df[
    [
        "year",
        "week_number",
        "retail_market",
        "vegetable_type"
    ]
].copy()

predictions_df["Actual"] = y_test

for model_name, y_pred in predictions.items():
    predictions_df[model_name] = y_pred

predictions_df.to_csv(
    results_path / "test_predictions.csv",
    index=False
)

sns.set_theme(style="whitegrid")


# ==========================================
# GRAPH 1: MODEL PERFORMANCE COMPARISON
# ==========================================

fig, axes = plt.subplots(
    1, 3, figsize=(16, 6)
)

model_labels = [
    "Persistence",
    "Linear",
    "Default CB",
    "Tuned CB"
]

colors = [
    "gray",
    "steelblue",
    "orange",
    "seagreen"
]

for ax, metric in zip(
    axes, ["MAE", "RMSE", "R2"]
):

    bars = ax.bar(
        model_labels,
        results_df[metric],
        color=colors
    )

    ax.set_title(metric)
    ax.tick_params(axis="x", rotation=25)
    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3
    )
    ax.margins(y=0.15)

    if metric != "R2":
        ax.set_ylabel("Error (LKR)")

fig.suptitle(
    "Model Performance Comparison - 2019 Test Data"
)

plt.tight_layout()

plt.savefig(
    figures_path / "test_model_comparison.png",
    dpi=200
)

plt.close()


# ==========================================
# GRAPH 2: ACTUAL VS PREDICTED PRICES
# ==========================================

y_pred = predictions["Tuned CatBoost"]

plt.figure(figsize=(9, 7))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.3,
    color="seagreen",
    s=15
)

lower = min(y_test.min(), y_pred.min())
upper = max(y_test.max(), y_pred.max())

plt.plot(
    [lower, upper],
    [lower, upper],
    "--",
    color="red",
    label="Perfect prediction"
)

plt.title("Actual vs Predicted Prices - Tuned CatBoost")
plt.xlabel("Actual Retail Price (LKR)")
plt.ylabel("Predicted Retail Price (LKR)")
plt.legend()
plt.tight_layout()

plt.savefig(
    figures_path / "actual_vs_predicted.png",
    dpi=200
)

plt.close()


# ==========================================
# GRAPH 3: WEEKLY FORECAST EXAMPLE
# ==========================================

example_df = predictions_df[
    (
        predictions_df["retail_market"]
        == "Colombo"
    ) &
    (
        predictions_df["vegetable_type"]
        == "CARROT"
    )
].sort_values("week_number")

plt.figure(figsize=(12, 6))

plt.plot(
    example_df["week_number"],
    example_df["Actual"],
    label="Actual price",
    color="black"
)

plt.plot(
    example_df["week_number"],
    example_df["Tuned CatBoost"],
    label="CatBoost prediction",
    color="seagreen",
    linestyle="--"
)

plt.plot(
    example_df["week_number"],
    example_df["Naive Persistence"],
    label="Persistence prediction",
    color="steelblue",
    alpha=0.7,
    linestyle=":"
)

plt.title("Weekly Carrot Price Forecast - Colombo, 2019")
plt.xlabel("Week Number")
plt.ylabel("Retail Price (LKR)")
plt.legend()
plt.tight_layout()

plt.savefig(
    figures_path / "weekly_prediction_example.png",
    dpi=200
)

plt.close()


# ==========================================
# GRAPH 4: CATBOOST FEATURE IMPORTANCE
# ==========================================

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": tuned_model.get_feature_importance()
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    results_path / "feature_importance.csv",
    index=False
)

plt.figure(figsize=(11, 6))

importance_df.sort_values(
    "Importance"
).plot(
    x="Feature",
    y="Importance",
    kind="barh",
    color="seagreen",
    legend=False,
    ax=plt.gca()
)

plt.title("Tuned CatBoost Feature Importance")
plt.xlabel("Feature Importance")
plt.ylabel("Input Feature")
plt.tight_layout()

plt.savefig(
    figures_path / "catboost_feature_importance.png",
    dpi=200
)

plt.close()

print("\n===== CATBOOST FEATURE IMPORTANCE =====")

print(
    importance_df.round(4).to_string(
        index=False
    )
)

print("\nFinal evaluation completed successfully.")
print("Evaluation results and graphs saved.")