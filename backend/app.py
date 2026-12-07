import os
import json
import io
import joblib
import numpy as np
import pandas as pd

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB CSV limit

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": [
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "https://india-land-acquisition-risk-intelli.vercel.app",
            ]
        }
    },
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "national_land_acquisition.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "risk_classifier.pkl")
REGRESSOR_PATH = os.path.join(MODEL_DIR, "delay_regressor.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

FEATURES = [
    "state",
    "district",
    "project_type",
    "area_acres",
    "affected_villages",
    "objections",
    "litigation_cases",
    "administrative_stage",
    "compensation_amount_lakh",
    "procedural_delay_days",
]
CATEGORICAL_FEATURES = [
    "state", "district", "project_type", "administrative_stage"
]
NUMERICAL_FEATURES = [
    "area_acres", "affected_villages", "objections", "litigation_cases",
    "compensation_amount_lakh", "procedural_delay_days"
]

# Fail at startup if a required artifact is missing. Render logs will show the
# exact missing path instead of serving a misleading "healthy" response.
for required_path in [DATA_PATH, CLASSIFIER_PATH, REGRESSOR_PATH]:
    if not os.path.exists(required_path):
        raise FileNotFoundError(f"Required project file not found: {required_path}")

classifier = joblib.load(CLASSIFIER_PATH)
regressor = joblib.load(REGRESSOR_PATH)
df = pd.read_csv(DATA_PATH)


def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return {}
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}


metrics = load_metrics()


def json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def get_feature_importance():
    """Read importance from the saved classifier; never retrain a model here."""
    try:
        model = classifier.named_steps["model"]
        preprocessor = classifier.named_steps["preprocessor"]
        importances = model.feature_importances_
        names = preprocessor.get_feature_names_out()
        rows = [
            {"feature": str(names[i]), "importance": float(importances[i])}
            for i in range(min(len(names), len(importances)))
        ]
        return sorted(rows, key=lambda row: row["importance"], reverse=True)
    except Exception:
        # A saved feature_importance.csv is optional; return an empty list if
        # the saved estimator does not expose compatible pipeline steps.
        path = os.path.join(MODEL_DIR, "feature_importance.csv")
        if os.path.exists(path):
            try:
                saved = pd.read_csv(path)
                if {"feature", "importance"}.issubset(saved.columns):
                    return saved.sort_values(
                        "importance", ascending=False
                    ).to_dict(orient="records")
            except Exception:
                pass
        return []


def prepare_features(frame):
    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    prepared = frame[FEATURES].copy()
    for column in NUMERICAL_FEATURES:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        prepared[column] = prepared[column].fillna("Unknown").astype(str)
    return prepared


@app.route("/")
def home():
    return jsonify({
        "message": "India Land Acquisition Risk Intelligence API",
        "status": "running",
    })


@app.route("/api/health")
def health():
    checks = {
        "dataset_loaded": isinstance(df, pd.DataFrame) and not df.empty,
        "classifier_loaded": classifier is not None,
        "regressor_loaded": regressor is not None,
    }
    healthy = all(checks.values())
    return jsonify({
        "status": "healthy" if healthy else "unhealthy",
        "checks": checks,
        "dataset_records": int(len(df)),
    }), (200 if healthy else 503)


@app.route("/api/states")
def get_states():
    try:
        state_analytics = (
            df.groupby("state")
            .agg(
                total_projects=("state", "size"),
                average_delay_days=("delay_days", "mean"),
                low_risk_count=("risk_level", lambda values: (values == "Low").sum()),
                medium_risk_count=("risk_level", lambda values: (values == "Medium").sum()),
                high_risk_count=("risk_level", lambda values: (values == "High").sum()),
            )
            .reset_index()
            .sort_values("total_projects", ascending=False)
        )
        state_analytics["average_delay_days"] = (
            state_analytics["average_delay_days"].round(2)
        )
        return jsonify({
            "state_analytics": state_analytics.to_dict(orient="records")
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/dashboard")
def dashboard():
    risk_counts = df["risk_level"].value_counts().to_dict()
    project_counts = df["project_type"].value_counts().to_dict()
    state_counts = df.groupby("state").size().sort_values(ascending=False).to_dict()

    return jsonify({
        "total_projects": int(len(df)),
        "high_risk_projects": int(risk_counts.get("High", 0)),
        "risk_counts": {
            "Low": int(risk_counts.get("Low", 0)),
            "Medium": int(risk_counts.get("Medium", 0)),
            "High": int(risk_counts.get("High", 0)),
        },
        "average_delay_days": round(float(df["delay_days"].mean()), 2),
        "average_procedural_delay_days": round(
            float(df["procedural_delay_days"].mean()), 2
        ),
        "project_type_counts": {
            str(key): int(value) for key, value in project_counts.items()
        },
        "state_counts": {
            str(key): int(value) for key, value in state_counts.items()
        },
        "synthetic_data": True,
    })


@app.route("/api/metrics")
def get_metrics():
    return jsonify(load_metrics())


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send prediction inputs as a JSON object."}), 400

    try:
        input_frame = prepare_features(pd.DataFrame([data]))
        predicted_risk = str(classifier.predict(input_frame)[0])
        predicted_delay = float(regressor.predict(input_frame)[0])

        response = {
            "risk_level": predicted_risk,
            "predicted_risk": predicted_risk,
            "predicted_delay_days": round(predicted_delay, 2),
        }

        if hasattr(classifier, "predict_proba"):
            probabilities = classifier.predict_proba(input_frame)[0]
            classes = classifier.classes_
            probability_map = {
                str(classes[index]): round(float(probabilities[index]), 4)
                for index in range(len(classes))
            }
            # Values are fractions from 0 to 1. Frontend should multiply by
            # 100 only when displaying percentages.
            response["risk_probabilities"] = probability_map
            response["probabilities"] = probability_map

        return jsonify(response)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/feature-importance")
def feature_importance():
    try:
        return jsonify(get_feature_importance())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/data-lab")
def data_lab():
    try:
        overview = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "duplicate_rows": int(df.duplicated().sum()),
        }
        missing_values = {
            column: int(value) for column, value in df.isnull().sum().items()
        }
        class_distribution = {
            str(key): int(value)
            for key, value in df["risk_level"].value_counts().items()
        }

        numerical_df = df.select_dtypes(include=np.number)
        statistics = (
            numerical_df.describe()
            .T[["mean", "std", "min", "max"]]
            .fillna(0)
            .to_dict(orient="index")
        )

        outliers = {}
        for column in numerical_df.columns:
            series = numerical_df[column].dropna()
            if series.empty:
                outliers[column] = 0
                continue
            q1, q3 = series.quantile([0.25, 0.75])
            iqr = q3 - q1
            outliers[column] = int(
                ((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum()
            )

        engineered = df.copy()
        villages = engineered["affected_villages"].replace(0, np.nan)
        engineered["objections_per_village"] = engineered["objections"] / villages
        engineered["litigation_per_village"] = engineered["litigation_cases"] / villages
        engineered = engineered.replace([np.inf, -np.inf], np.nan)

        new_features = ["objections_per_village", "litigation_per_village"]
        feature_sample = (
            engineered[
                [
                    "state", "affected_villages", "objections", "litigation_cases",
                    "objections_per_village", "litigation_per_village",
                ]
            ]
            .head(10)
            .fillna(0)
            .round(2)
            .to_dict(orient="records")
        )

        pca_features = [
            "area_acres", "affected_villages", "objections", "litigation_cases",
            "compensation_amount_lakh", "procedural_delay_days",
        ]
        pca_data = (
            df[pca_features + ["risk_level"]]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        pca = {
            "components": 2,
            "explained_variance": [0.0, 0.0],
            "total_variance": 0.0,
            "points": [],
        }

        if len(pca_data) >= 2:
            pca_sample = pca_data.sample(
                n=min(1000, len(pca_data)), random_state=42
            )
            scaled = StandardScaler().fit_transform(pca_sample[pca_features])
            pca_model = PCA(n_components=2)
            components = pca_model.fit_transform(scaled)
            explained = pca_model.explained_variance_ratio_

            pca["explained_variance"] = [
                float(explained[0]), float(explained[1])
            ]
            pca["total_variance"] = float(explained.sum())
            pca["points"] = [
                {
                    "PC1": float(components[index][0]),
                    "PC2": float(components[index][1]),
                    "risk": str(pca_sample["risk_level"].iloc[index]),
                }
                for index in range(min(500, len(components)))
            ]

        return jsonify({
            "overview": overview,
            "missing_values": missing_values,
            "class_distribution": class_distribution,
            "statistics": statistics,
            "outliers": outliers,
            "feature_engineering": {
                "new_features": new_features,
                "sample": feature_sample,
            },
            "pca": pca,
            "disclaimer": (
                "This dataset is synthetic and intended for academic and "
                "research demonstration. Statistical analysis, outliers and "
                "PCA are exploratory."
            ),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/batch-template")
def batch_template():
    try:
        # Use an actual dataset row so category values match model training.
        sample = df[FEATURES].head(1)
        if sample.empty:
            sample = pd.DataFrame([{
                "state": "Punjab",
                "district": "District-01",
                "project_type": "Highway",
                "area_acres": 100,
                "affected_villages": 3,
                "objections": 10,
                "litigation_cases": 2,
                "administrative_stage": "Planning",
                "compensation_amount_lakh": 500,
                "procedural_delay_days": 30,
            }])
        buffer = io.BytesIO()
        sample.to_csv(buffer, index=False)
        buffer.seek(0)
        return send_file(
            buffer,
            mimetype="text/csv",
            as_attachment=True,
            download_name="land_acquisition_batch_template.csv",
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/batch-analysis", methods=["POST"])
def batch_analysis():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Please upload a CSV file."}), 400
    if not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported."}), 400

    try:
        batch = pd.read_csv(uploaded)
        if batch.empty:
            return jsonify({"error": "The uploaded CSV has no rows."}), 400
        if len(batch) > 5000:
            return jsonify({"error": "Please upload at most 5,000 rows at a time."}), 400

        input_frame = prepare_features(batch)
        predictions = classifier.predict(input_frame)
        probabilities = (
            classifier.predict_proba(input_frame)
            if hasattr(classifier, "predict_proba") else None
        )
        delays = regressor.predict(input_frame)

        classes = (
            list(classifier.classes_)
            if hasattr(classifier, "classes_") else []
        )

        results = []
        confidence_values = []
        for index, risk in enumerate(predictions):
            confidence = (
                float(np.max(probabilities[index]) * 100)
                if probabilities is not None else 0.0
            )
            confidence_values.append(confidence)
            row = batch.iloc[index].to_dict()
            row.update({
                "predicted_risk": str(risk),
                "prediction_confidence": round(confidence, 2),
                "predicted_delay_days": round(float(delays[index]), 2),
            })
            if probabilities is not None:
                for class_index, class_name in enumerate(classes):
                    row[f"probability_{class_name.lower()}"] = round(
                        float(probabilities[index][class_index]) * 100, 2
                    )
            results.append({key: json_safe(value) for key, value in row.items()})

        distribution = pd.Series(predictions).value_counts().to_dict()
        summary = {
            "total_projects": int(len(results)),
            "high_risk": int(distribution.get("High", 0)),
            "medium_risk": int(distribution.get("Medium", 0)),
            "low_risk": int(distribution.get("Low", 0)),
            "average_confidence": round(
                float(np.mean(confidence_values)), 2
            ) if confidence_values else 0,
            "risk_distribution": {
                "Low": int(distribution.get("Low", 0)),
                "Medium": int(distribution.get("Medium", 0)),
                "High": int(distribution.get("High", 0)),
            },
        }
        return jsonify({
            "summary": summary,
            "results": results,
            "disclaimer": "Predictions are generated using a model trained on synthetic data.",
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/ensemble-lab")
def ensemble_lab():
    """
    Lightweight model-performance response based on the already-trained model.
    Does not train four additional models on Render for every first visit.
    """
    try:
        current_metrics = load_metrics()
        report = current_metrics.get("classification_report", {})
        weighted = report.get("weighted avg", {})
        matrix = current_metrics.get("confusion_matrix", [])

        accuracy = current_metrics.get("accuracy")
        if accuracy is None and matrix:
            matrix_array = np.asarray(matrix, dtype=float)
            total = matrix_array.sum()
            accuracy = (
                float(np.trace(matrix_array) / total) if total else 0.0
            )
        if accuracy is None:
            accuracy = 0.0

        precision = float(weighted.get("precision", 0.0))
        recall = float(weighted.get("recall", 0.0))
        f1 = float(weighted.get("f1-score", weighted.get("f1_score", 0.0)))

        classes = current_metrics.get(
            "classes",
            list(getattr(classifier, "classes_", ["Low", "Medium", "High"]))
        )

        return jsonify({
            "results": [{
                "algorithm": "Random Forest (selected model)",
                "accuracy": float(accuracy),
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "roc_auc": float(current_metrics.get("roc_auc", 0.0)),
                "confusion_matrix": matrix,
            }],
            "classes": classes,
            "train_size": int(current_metrics.get("training_records", 0)),
            "test_size": int(current_metrics.get("testing_records", 0)),
            "feature_importance": get_feature_importance(),
            "disclaimer": (
                "Performance is measured on a held-out test split from "
                "synthetic data. It is not validated against government records."
            ),
            "evaluation_source": "saved_model_metrics",
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)

