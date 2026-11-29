
import pandas as pd
import numpy as np
import joblib
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


DATA_PATH = "data/national_land_acquisition.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)


features = [
    "state",
    "district",
    "project_type",
    "area_acres",
    "affected_villages",
    "objections",
    "litigation_cases",
    "administrative_stage",
    "compensation_amount_lakh",
    "procedural_delay_days"
]

X = df[features]
y_class = df["risk_level"]
y_reg = df["delay_days"]


categorical_features = [
    "state",
    "district",
    "project_type",
    "administrative_stage"
]

numerical_features = [
    "area_acres",
    "affected_villages",
    "objections",
    "litigation_cases",
    "compensation_amount_lakh",
    "procedural_delay_days"
]


preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numerical_features)
    ]
)


X_train, X_test, y_class_train, y_class_test = train_test_split(
    X, y_class,
    test_size=0.2,
    random_state=42,
    stratify=y_class
)

X_train_reg, X_test_reg, y_reg_train, y_reg_test = train_test_split(
    X, y_reg,
    test_size=0.2,
    random_state=42
)


classifier = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        class_weight="balanced",
        random_state=42
    ))
])


regressor = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        random_state=42
    ))
])


print("\nTraining classification model...")
classifier.fit(X_train, y_class_train)

print("Training regression model...")
regressor.fit(X_train_reg, y_reg_train)

class_predictions = classifier.predict(X_test)

print("\n===== CLASSIFICATION RESULTS =====")
print("Accuracy:", round(accuracy_score(y_class_test, class_predictions), 4))

print("\nClassification Report:")
print(classification_report(
    y_class_test,
    class_predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_class_test,
    class_predictions,
    labels=["Low", "Medium", "High"]
))

reg_predictions = regressor.predict(X_test_reg)

mae = mean_absolute_error(y_reg_test, reg_predictions)
rmse = np.sqrt(mean_squared_error(y_reg_test, reg_predictions))
r2 = r2_score(y_reg_test, reg_predictions)

print("\n===== REGRESSION RESULTS =====")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

joblib.dump(classifier, os.path.join(MODEL_DIR, "risk_classifier.pkl"))
joblib.dump(regressor, os.path.join(MODEL_DIR, "delay_regressor.pkl"))

metrics = {
    "classification_accuracy": float(accuracy_score(y_class_test, class_predictions)),
    "classification_report": classification_report(
        y_class_test,
        class_predictions,
        output_dict=True,
        zero_division=0
    ),
    "confusion_matrix": confusion_matrix(
        y_class_test,
        class_predictions,
        labels=["Low", "Medium", "High"]
    ).tolist(),
    "regression_mae": float(mae),
    "regression_rmse": float(rmse),
    "regression_r2": float(r2)
}

with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

print("\nModels saved successfully inside models/")
print("Training completed!")
