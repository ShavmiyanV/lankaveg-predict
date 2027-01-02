from pathlib import Path
from itertools import product
from math import sqrt
import json

import pandas as pd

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

models_path.mkdir(parents=True, exist_ok=True)
results_path.mkdir(parents=True, exist_ok=True)

# Load dataset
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

categorical_features = [
    "retail_market",
    "vegetable_type"
]

# Training and validation datasets
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]

X_train = train_df[features]
y_train = train_df[target]

X_val = val_df[features]
y_val = val_df[target]

print("Training records:", len(X_train))
print("Validation records:", len(X_val))


# Evaluation function
def evaluate_model(model_name, y_true, y_pred):

    return {
        "Model": model_name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "R2": r2_score(y_true, y_pred)
    }


# ==========================================
# EXPERIMENT 1: DEFAULT CATBOOST
# ==========================================

print("\n===== TRAINING DEFAULT CATBOOST =====")

default_model = CatBoostRegressor(
    random_seed=42,
    verbose=False,
    allow_writing_files=False,
    thread_count=4
)

default_model.fit(
    X_train,
    y_train,
    cat_features=categorical_features
)

default_predictions = default_model.predict(X_val)

default_results = evaluate_model(
    "Default CatBoost",
    y_val,
    default_predictions
)

default_model.save_model(
    str(models_path / "catboost_default.cbm")
)

print("\nDefault CatBoost results:")
print(default_results)


# ==========================================
# EXPERIMENT 2: HYPERPARAMETER TUNING
# ==========================================

print("\n===== HYPERPARAMETER TUNING =====")

depth_values = [4, 6]
learning_rates = [0.03, 0.1]
regularization_values = [3, 8]

configurations = list(
    product(
        depth_values,
        learning_rates,
        regularization_values
    )
)

tuning_results = []

best_mae = float("inf")
best_model = None
best_config = None

for experiment, config in enumerate(
    configurations, start=1
):

    depth, learning_rate, l2_leaf_reg = config

    print(
        f"\nExperiment {experiment}/"
        f"{len(configurations)}"
    )

    print(
        f"Depth: {depth}, "
        f"Learning rate: {learning_rate}, "
        f"L2: {l2_leaf_reg}"
    )

    model = CatBoostRegressor(
        iterations=700,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        loss_function="RMSE",
        eval_metric="MAE",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=4
    )

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_features,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        use_best_model=True
    )

    predictions = model.predict(X_val)

    metrics = evaluate_model(
        "CatBoost",
        y_val,
        predictions
    )

    tuning_results.append({
        "Experiment": experiment,
        "Depth": depth,
        "Learning Rate": learning_rate,
        "L2 Regularization": l2_leaf_reg,
        "Trees": model.tree_count_,
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "R2": metrics["R2"]
    })

    print(
        f"MAE: {metrics['MAE']:.4f} | "
        f"RMSE: {metrics['RMSE']:.4f} | "
        f"R2: {metrics['R2']:.4f}"
    )

    # Select best model using validation MAE
    if metrics["MAE"] < best_mae:

        best_mae = metrics["MAE"]
        best_model = model

        best_config = {
            "depth": depth,
            "learning_rate": learning_rate,
            "l2_leaf_reg": l2_leaf_reg,
            "iterations": int(model.tree_count_),
            "random_seed": 42,
            "loss_function": "RMSE",
            "eval_metric": "MAE"
        }


# ==========================================
# SAVE TUNING RESULTS
# ==========================================

tuning_df = pd.DataFrame(tuning_results)

tuning_df = tuning_df.sort_values(
    "MAE"
).reset_index(drop=True)

tuning_df.to_csv(
    results_path / "catboost_tuning_results.csv",
    index=False
)

print("\n===== HYPERPARAMETER EXPERIMENTS =====")
print(tuning_df.round(4).to_string(index=False))

print("\n===== BEST HYPERPARAMETERS =====")
print(json.dumps(best_config, indent=4))

# Save tuned model
best_model.save_model(
    str(models_path / "catboost_tuned.cbm")
)

# Save best configuration
with open(
    models_path / "catboost_best_params.json",
    "w"
) as file:
    json.dump(best_config, file, indent=4)


# ==========================================
# FINAL VALIDATION COMPARISON
# ==========================================

tuned_predictions = best_model.predict(X_val)

tuned_results = evaluate_model(
    "Tuned CatBoost",
    y_val,
    tuned_predictions
)

baseline_df = pd.read_csv(
    results_path / "baseline_validation_metrics.csv"
)

catboost_df = pd.DataFrame([
    default_results,
    tuned_results
])

comparison_df = pd.concat(
    [baseline_df, catboost_df],
    ignore_index=True
)

comparison_df.to_csv(
    results_path / "validation_comparison.csv",
    index=False
)

print("\n===== ALL MODEL VALIDATION RESULTS =====")

print(
    comparison_df.round(4).to_string(
        index=False
    )
)

print("\n===== BEST VALIDATION MODEL BY MAE =====")

print(
    comparison_df.loc[
        comparison_df["MAE"].idxmin()
    ].to_string()
)

print("\nCatBoost training and tuning completed.")
print("Models and results saved successfully.")