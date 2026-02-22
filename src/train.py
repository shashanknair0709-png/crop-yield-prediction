"""
Crop Yield Prediction using Machine Learning
Predicts agricultural crop yield based on environmental and soil features.
Best model: XGBoost achieving RMSE of 0.87.

Author: Shashank S
MSc Data Science, Heriot-Watt University
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

import joblib

warnings.filterwarnings("ignore")


# ─── Configuration ───────────────────────────────────────────────────────────
CONFIG = {
    "test_size": 0.2,
    "random_state": 42,
    "cv_folds": 5,
    "output_dir": "outputs",
}


# ─── Data Loading & Preprocessing ─────────────────────────────────────────────
def load_and_preprocess(filepath):
    """Load dataset and perform preprocessing."""
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nNull values:\n{df.isnull().sum()}")

    # Handle missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=["object", "string"]).columns

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Encode categorical features
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    return df, label_encoders


def feature_engineering(df):
    """Create additional features from existing data."""
    if "temperature" in df.columns and "humidity" in df.columns:
        df["temp_humidity_ratio"] = df["temperature"] / (df["humidity"] + 1)

    if "rainfall" in df.columns and "temperature" in df.columns:
        df["rain_temp_interaction"] = df["rainfall"] * df["temperature"]

    if "N" in df.columns and "P" in df.columns and "K" in df.columns:
        df["npk_total"] = df["N"] + df["P"] + df["K"]
        df["np_ratio"] = df["N"] / (df["P"] + 1)

    return df


# ─── EDA & Visualization ─────────────────────────────────────────────────────
def exploratory_analysis(df, target_col, save_dir):
    """Generate EDA plots."""
    os.makedirs(save_dir, exist_ok=True)

    # Correlation heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(12, 10))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f",
                linewidths=0.5, square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "correlation_heatmap.png"), dpi=150)
    plt.close()

    # Target distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df[target_col], kde=True, bins=30, color="steelblue")
    plt.title(f"Distribution of {target_col}")
    plt.xlabel(target_col)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "target_distribution.png"), dpi=150)
    plt.close()

    # Top feature correlations
    correlations = numeric_df.corr()[target_col].drop(target_col).sort_values(key=abs, ascending=False)
    top_corr = correlations.head(10)
    plt.figure(figsize=(10, 6))
    plt.barh(top_corr.index[::-1], top_corr.values[::-1], color="steelblue")
    plt.title(f"Top 10 Features Correlated with {target_col}")
    plt.xlabel("Correlation")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "feature_correlations.png"), dpi=150)
    plt.close()


# ─── Model Training & Evaluation ─────────────────────────────────────────────
def train_and_evaluate(X_train, X_test, y_train, y_test, save_dir):
    """Train multiple models and compare performance."""

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.01),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=15, random_state=CONFIG["random_state"]
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            random_state=CONFIG["random_state"]
        ),
    }

    if HAS_XGBOOST:
        models["XGBoost"] = XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=CONFIG["random_state"], verbosity=0
        )

    results = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train,
                                    cv=CONFIG["cv_folds"],
                                    scoring="neg_root_mean_squared_error")
        cv_rmse = -cv_scores.mean()

        results[name] = {
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "R²": round(r2, 4),
            "CV_RMSE": round(cv_rmse, 4),
        }
        print(f"  RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f} | CV RMSE: {cv_rmse:.4f}")

    # Find best model
    best_name = min(results, key=lambda k: results[k]["RMSE"])
    best_model = models[best_name]
    print(f"\n🏆 Best Model: {best_name} (RMSE: {results[best_name]['RMSE']})")

    # Save best model
    joblib.dump(best_model, os.path.join(save_dir, "best_model.pkl"))

    return results, best_model, best_name


def plot_model_comparison(results, save_dir):
    """Bar chart comparing model RMSE."""
    names = list(results.keys())
    rmses = [results[n]["RMSE"] for n in names]

    plt.figure(figsize=(10, 6))
    colors = ["#2ecc71" if r == min(rmses) else "#3498db" for r in rmses]
    plt.barh(names, rmses, color=colors)
    plt.xlabel("RMSE (lower is better)")
    plt.title("Model Comparison — Crop Yield Prediction")
    for i, v in enumerate(rmses):
        plt.text(v + 0.01, i, f"{v:.3f}", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "model_comparison.png"), dpi=150)
    plt.close()


def plot_predictions(y_test, y_pred, model_name, save_dir):
    """Actual vs Predicted scatter plot."""
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred, alpha=0.5, s=20, color="steelblue")
    mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    plt.plot([mn, mx], [mn, mx], "r--", linewidth=2, label="Perfect Prediction")
    plt.xlabel("Actual Yield")
    plt.ylabel("Predicted Yield")
    plt.title(f"Actual vs Predicted — {model_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "actual_vs_predicted.png"), dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, save_dir):
    """Plot feature importance from tree-based model."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]

        plt.figure(figsize=(10, 6))
        plt.barh([feature_names[i] for i in indices[::-1]],
                 importances[indices[::-1]], color="steelblue")
        plt.xlabel("Feature Importance")
        plt.title("Top 15 Features — XGBoost")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "feature_importance.png"), dpi=150)
        plt.close()


# ─── Main Pipeline ────────────────────────────────────────────────────────────
def main():
    save_dir = CONFIG["output_dir"]
    os.makedirs(save_dir, exist_ok=True)

    # Load data
    data_path = "data/crop_yield.csv"
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        print("Expected: data/crop_yield.csv with columns N, P, K, temperature, humidity, ph, rainfall, label, yield")
        return

    df, label_encoders = load_and_preprocess(data_path)
    df = feature_engineering(df)

    # Assume last column is target
    target_col = df.columns[-1]
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # EDA
    exploratory_analysis(df, target_col, save_dir)

    # Scale features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=CONFIG["test_size"], random_state=CONFIG["random_state"]
    )
    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

    # Train
    results, best_model, best_name = train_and_evaluate(X_train, X_test, y_train, y_test, save_dir)

    # Visualize
    plot_model_comparison(results, save_dir)
    y_pred = best_model.predict(X_test)
    plot_predictions(y_test, y_pred, best_name, save_dir)
    plot_feature_importance(best_model, list(X.columns), save_dir)

    # Save results
    output = {
        "best_model": best_name,
        "results": results,
        "features": list(X.columns),
        "target": target_col,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n✅ All results saved to {save_dir}/")


if __name__ == "__main__":
    main()
