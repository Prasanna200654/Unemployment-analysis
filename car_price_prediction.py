import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from joblib import dump

data_path = "car data.csv"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

horsepower_map = {
    "ritz": 67,
    "sx4": 124,
    "ciaz": 103,
    "wagon": 68,
    "swift": 84,
    "vitara": 103,
    "s": 124,
    "alto": 48,
    "ertiga": 103,
    "dzire": 89,
    "ignis": 82,
    "800": 40,
}
mileage_map = {
    "ritz": 18.5,
    "sx4": 18.0,
    "ciaz": 20.5,
    "wagon": 20.0,
    "swift": 22.0,
    "vitara": 21.5,
    "s": 18.0,
    "alto": 23.0,
    "ertiga": 18.5,
    "dzire": 23.0,
    "ignis": 22.0,
    "800": 24.0,
}

raw = pd.read_csv(data_path)
raw = raw.dropna()
raw["brand"] = raw["Car_Name"].str.split().str[0].str.lower()
raw["age"] = 2026 - raw["Year"]
raw["brand_goodwill"] = raw.groupby("brand")["Present_Price"].transform("mean")
raw["horsepower"] = raw["brand"].map(horsepower_map).fillna(90)
raw["mileage_kmpl"] = raw["brand"].map(mileage_map).fillna(18.0)
raw["mileage_per_year"] = raw["Driven_kms"] / raw["age"].replace(0, 1)
raw = raw.rename(columns={"Selling_Price": "target"})
raw = raw.drop(columns=["Car_Name", "Year"])

numeric_features = ["Present_Price", "Driven_kms", "age", "brand_goodwill", "horsepower", "mileage_kmpl", "mileage_per_year"]
category_features = ["Fuel_Type", "Selling_type", "Transmission", "Owner"]

X = raw[numeric_features + category_features]
y = raw["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), category_features),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(random_state=42, n_estimators=200, max_depth=10))
    ]
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)
cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")

feature_names_num = numeric_features
feature_names_cat = model.named_steps["preprocessor"].named_transformers_["cat"].get_feature_names_out(category_features)
feature_names = np.concatenate([feature_names_num, feature_names_cat])
importances = model.named_steps["regressor"].feature_importances_
feature_importance = pd.Series(importances, index=feature_names).sort_values(ascending=False)

corr = raw[numeric_features + ["target"]].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_matrix.png"), dpi=150)
plt.close()

plt.figure(figsize=(10, 6))
plt.barh(feature_importance.index, feature_importance.values, color=plt.cm.viridis(np.linspace(0, 1, len(feature_importance))))
plt.gca().invert_yaxis()
plt.xlabel("Importance")
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
plt.close()

plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red", linewidth=2)
plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Predicted vs Actual Selling Price")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "prediction_vs_actual.png"), dpi=150)
plt.close()

residuals = y_test - predictions
plt.figure(figsize=(8, 6))
plt.scatter(predictions, residuals, alpha=0.7)
plt.axhline(0, color="red", linewidth=2)
plt.xlabel("Predicted Selling Price")
plt.ylabel("Residuals")
plt.title("Residuals of Predictions")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "residuals.png"), dpi=150)
plt.close()

with open(os.path.join(OUTPUT_DIR, "evaluation.txt"), "w") as f:
    f.write(f"RMSE: {rmse:.4f}\n")
    f.write(f"R2: {r2:.4f}\n")
    f.write(f"CV R2 mean: {cv_scores.mean():.4f}\n")
    f.write(f"CV R2 std: {cv_scores.std():.4f}\n")

dump(model, os.path.join(OUTPUT_DIR, "car_price_model.joblib"))
print(f"rmse={rmse:.4f}")
print(f"r2={r2:.4f}")
print(f"cv_r2_mean={cv_scores.mean():.4f}")
