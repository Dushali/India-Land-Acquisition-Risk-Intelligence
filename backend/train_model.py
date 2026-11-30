
import pandas as pd
import numpy as np
import joblib
import os
import json
import time

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    RandomForestRegressor
)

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

print("=" * 60)
print("DATASET LOADED")
print("Dataset shape:", df.shape)
print("\nRisk distribution:")
print(df["risk_level"].value_counts())
print("=" * 60)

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

X = df[features]
y = df["risk_level"]

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.25,
    random_state=42,
    stratify=y_train_full
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "num",
                "passthrough",
                numerical_features
            )
        ]
    )

experiments = [

    {
        "name": "Random Forest - 200 Trees",
        "model": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight=None,
            random_state=42,
            n_jobs=-1
        )
    },

    {
        "name": "Random Forest - 300 Trees",
        "model": RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight=None,
            random_state=42,
            n_jobs=-1
        )
    },

    {
        "name": "Random Forest - Balanced",
        "model": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    },

    {
        "name": "Extra Trees - 200 Trees",
        "model": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight=None,
            random_state=42,
            n_jobs=-1
        )
    },

    {
        "name": "Extra Trees - 300 Trees",
        "model": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight=None,
            random_state=42,
            n_jobs=-1
        )
    },

    {
        "name": "Random Forest - Deeper",
        "model": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight=None,
            random_state=42,
            n_jobs=-1
        )
    }
]


results = []

best_accuracy = -1
best_model = None
best_name = None

print("\n" + "=" * 60)
print("MODEL EXPERIMENTS")
print("=" * 60)

for experiment in experiments:

    name = experiment["name"]
    estimator = experiment["model"]

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", estimator)
    ])

    print("\nTraining:", name)

    start = time.time()

    pipeline.fit(X_train, y_train)

    training_time = time.time() - start

    val_predictions = pipeline.predict(X_val)

    val_accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    results.append({
        "model": name,
        "validation_accuracy": float(val_accuracy),
        "training_time_seconds": round(training_time, 2)
    })

    print("Validation accuracy:", round(val_accuracy, 4))
    print("Training time:", round(training_time, 2), "seconds")

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy
        best_model = pipeline
        best_name = name


results = sorted(
    results,
    key=lambda x: x["validation_accuracy"],
    reverse=True
)

print("\n" + "=" * 60)
print("VALIDATION RANKING")
print("=" * 60)

for result in results:

    print(
        result["model"],
        "| Accuracy:",
        round(result["validation_accuracy"], 4),
        "| Time:",
        result["training_time_seconds"],
        "seconds"
    )

print("\nBest model:", best_name)
print("Best validation accuracy:", round(best_accuracy, 4))

print("\nRefitting selected model on training + validation data...")

start = time.time()

best_model.fit(
    X_train_full,
    y_train_full
)

print(
    "Refitting completed in",
    round(time.time() - start, 2),
    "seconds"
)

test_predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

report = classification_report(
    y_test,
    test_predictions,
    labels=["Low", "Medium", "High"],
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=["Low", "Medium", "High"]
)

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print("Selected model:", best_name)
print("Test accuracy:", round(test_accuracy, 4))

print("\nClass-wise metrics:")

for label in ["Low", "Medium", "High"]:

    print(
        label,
        "| Precision:",
        round(report[label]["precision"], 4),
        "| Recall:",
        round(report[label]["recall"], 4),
        "| F1:",
        round(report[label]["f1-score"], 4)
    )

print("\nFull classification report:")

print(
    classification_report(
        y_test,
        test_predictions,
        labels=["Low", "Medium", "High"],
        zero_division=0
    )
)

print("\nConfusion matrix:")
print(matrix)

model_step = best_model.named_steps["model"]

preprocessor_step = best_model.named_steps["preprocessor"]

feature_names = preprocessor_step.get_feature_names_out()

importance_values = model_step.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance_values
}).sort_values(
    by="importance",
    ascending=False
)

print("\nTop 15 encoded feature importances:")

print(importance_df.head(15).to_string(index=False))

importance_df.to_csv(
    os.path.join(MODEL_DIR, "feature_importance.csv"),
    index=False
)

classifier_path = os.path.join(
    MODEL_DIR,
    "risk_classifier.pkl"
)

joblib.dump(best_model, classifier_path, compress=3)

print("\nClassifier saved:", classifier_path)

metrics = {

    "classification_accuracy": float(test_accuracy),

    "validation_accuracy": float(best_accuracy),

    "selected_model": best_name,

    "classification_report": report,

    "confusion_matrix": matrix.tolist(),

    "classes": ["Low", "Medium", "High"],

    "training_records": int(len(X_train_full)),

    "testing_records": int(len(X_test)),

    "dataset_records": int(len(df)),

    "synthetic_data": True,

    "model_comparison": results
}

metrics_path = os.path.join(
    MODEL_DIR,
    "metrics.json"
)

with open(metrics_path, "w") as f:

    json.dump(metrics, f, indent=4)

print("Metrics saved:", metrics_path)

print("\nTraining temporary compatibility regressor...")

X_reg = df[features]
y_reg = df["delay_days"]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = (
    train_test_split(
        X_reg,
        y_reg,
        test_size=0.20,
        random_state=42
    )
)

regressor = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("model", RandomForestRegressor(
        n_estimators=80,
        max_depth=10,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    ))
])

start = time.time()

regressor.fit(
    X_train_reg,
    y_train_reg
)

print(
    "Regression training completed in",
    round(time.time() - start, 2),
    "seconds"
)

reg_predictions = regressor.predict(X_test_reg)

mae = mean_absolute_error(
    y_test_reg,
    reg_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test_reg,
        reg_predictions
    )
)

r2 = r2_score(
    y_test_reg,
    reg_predictions
)

print("\nRegression results:")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2:", round(r2, 4))

joblib.dump(
    regressor,
    os.path.join(
        MODEL_DIR,
        "delay_regressor.pkl"
    ),
    compress=3
)

print("Compatibility regressor saved.")

print("\n" + "=" * 60)
print("MODEL SELECTION AND TRAINING COMPLETED!")
print("=" * 60)
