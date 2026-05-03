import pandas as pd
import numpy as np
import mlflow
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
data = pd.read_csv("data/training_data.csv")

X = data.drop("job_completion_min", axis=1)
y = data["job_completion_min"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

mlflow.set_experiment("gpuforge-job-completion")

results = []

def evaluate(name, model):
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

        mlflow.log_params(model.get_params())
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("mape", mape)

        mlflow.set_tag("experiment_type", "baseline_comparison")

        return {
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape
        }

# Train models
results.append(evaluate("Ridge", Ridge()))
results.append(evaluate("GradientBoosting", GradientBoostingRegressor(random_state=42)))

# Best model
best = min(results, key=lambda x: x["rmse"])
import joblib

# Train best model again and save
if best["name"] == "Ridge":
    final_model = Ridge()
else:
    final_model = GradientBoostingRegressor(random_state=42)

final_model.fit(X_train, y_train)

os.makedirs("models", exist_ok=True)
joblib.dump(final_model, "models/best_model.pkl")
output = {
    "experiment_name": "gpuforge-job-completion",
    "models": results,
    "best_model": best["name"],
    "best_metric_name": "rmse",
    "best_metric_value": best["rmse"]
}

# Save JSON
os.makedirs("results", exist_ok=True)

with open("results/step1_tracking.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 1 Done")

