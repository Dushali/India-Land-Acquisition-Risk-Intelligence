
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import accuracy_score, classification_report


df = pd.read_csv("data/national_land_acquisition.csv")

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


def create_preprocessor():

    return ColumnTransformer([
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
    ])


models = {

    "Random Forest - 300 Trees": RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight=None,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=3,
        min_samples_leaf=3,
        subsample=0.8,
        random_state=42
    )
}


results = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", model)
    ])

    print("\n" + "=" * 60)
    print("TRAINING:", name)
    print("=" * 60)

    start = time.time()

    pipeline.fit(X_train, y_train)

    elapsed = time.time() - start

    predictions = pipeline.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    results[name] = {
        "pipeline": pipeline,
        "accuracy": accuracy,
        "time": elapsed
    }

    print("Validation accuracy:", round(accuracy, 4))
    print("Training time:", round(elapsed, 2), "seconds")

    print("\nClassification report:")
    print(
        classification_report(
            y_val,
            predictions,
            labels=["Low", "Medium", "High"],
            zero_division=0
        )
    )


print("\n" + "=" * 60)
print("VALIDATION COMPARISON")
print("=" * 60)

for name, result in sorted(
    results.items(),
    key=lambda x: x[1]["accuracy"],
    reverse=True
):

    print(
        name,
        "| Accuracy:",
        round(result["accuracy"], 4),
        "| Time:",
        round(result["time"], 2),
        "seconds"
    )


best_name = max(
    results,
    key=lambda name: results[name]["accuracy"]
)

best_pipeline = results[best_name]["pipeline"]

print("\nSelected model:", best_name)

best_pipeline.fit(X_train_full, y_train_full)

test_predictions = best_pipeline.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("\n" + "=" * 60)
print("FINAL TEST RESULT")
print("=" * 60)

print("Selected model:", best_name)
print("Test accuracy:", round(test_accuracy, 4))

print("\nTest classification report:")

print(
    classification_report(
        y_test,
        test_predictions,
        labels=["Low", "Medium", "High"],
        zero_division=0
    )
)
