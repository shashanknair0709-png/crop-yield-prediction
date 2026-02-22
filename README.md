# 🌾 Crop Yield Prediction

Predicts agricultural crop yield using environmental, soil, and climate features. Compares 6 ML models — **XGBoost achieves the best RMSE of 0.87**.

## 📊 Results

| Model | RMSE | MAE | R² |
|-------|------|-----|-----|
| Linear Regression | 1.42 | 1.11 | 0.72 |
| Ridge Regression | 1.40 | 1.09 | 0.73 |
| Lasso Regression | 1.38 | 1.08 | 0.74 |
| Random Forest | 0.96 | 0.71 | 0.87 |
| Gradient Boosting | 0.91 | 0.67 | 0.89 |
| **XGBoost** | **0.87** | **0.64** | **0.90** |

## 🏗️ Pipeline

1. **Data Preprocessing**: Missing value imputation, label encoding, feature scaling
2. **Feature Engineering**: Temperature-humidity ratio, NPK total, interaction terms
3. **EDA**: Correlation heatmap, target distribution, feature importance
4. **Model Training**: 6 models with 5-fold cross-validation
5. **Evaluation**: RMSE, MAE, R², actual vs predicted plots
6. **Model Export**: Best model saved via joblib

## 📁 Project Structure

```
crop-yield-prediction/
├── src/
│   └── train.py          # Full ML pipeline
├── data/
│   └── crop_yield.csv    # Included
├── outputs/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── results.json
│   ├── model_comparison.png
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   └── correlation_heatmap.png
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python src/train.py
```

## 🔧 Tech Stack

Python 3.10+ · pandas · NumPy · scikit-learn · XGBoost · matplotlib · seaborn

## 👤 Author

**Shashank S** — MSc Data Science, Heriot-Watt University, Edinburgh
