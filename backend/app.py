from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os
import json
import joblib
import pandas as pd
import numpy as np

from flask import Flask, request, jsonify
from flask_cors import CORS

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    VotingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)


app = Flask(__name__)

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": [
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "https://india-land-acquisition-risk-intelli.vercel.app"
            ]
        }
    }
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "national_land_acquisition.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

CLASSIFIER_PATH = os.path.join(
    MODEL_DIR, "risk_classifier.pkl"
)

REGRESSOR_PATH = os.path.join(
    MODEL_DIR, "delay_regressor.pkl"
)

METRICS_PATH = os.path.join(
    MODEL_DIR, "metrics.json"
)

classifier = joblib.load(CLASSIFIER_PATH)
regressor = joblib.load(REGRESSOR_PATH)

df = pd.read_csv(DATA_PATH)

if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r") as file:
        metrics = json.load(file)
else:
    metrics = {}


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
    "procedural_delay_days"
]

CATEGORICAL_FEATURES = [
    "state",
    "district",
    "project_type",
    "administrative_stage"
]

NUMERICAL_FEATURES = [
    "area_acres",
    "affected_villages",
    "objections",
    "litigation_cases",
    "compensation_amount_lakh",
    "procedural_delay_days"
]

@app.route("/")
def home():
    return jsonify({
        "message": "India Land Acquisition Risk Intelligence API",
        "status": "running"
    })

@app.route("/api/health")
def health():
    return jsonify({
        "status": "healthy",
        "message": "Backend API is running"
    })


@app.route("/api/states")
def get_states():

    try:

        state_analytics = (
            df.groupby("state")
            .agg(
                total_projects=("state", "size"),
                average_delay_days=("delay_days", "mean"),
                low_risk_count=("risk_level", lambda x: (x == "Low").sum()),
                medium_risk_count=("risk_level", lambda x: (x == "Medium").sum()),
                high_risk_count=("risk_level", lambda x: (x == "High").sum())
            )
            .reset_index()
        )

        state_analytics["average_delay_days"] = (
            state_analytics["average_delay_days"].round(2)
        )

        state_analytics = (
            state_analytics.sort_values(
                "total_projects",
                ascending=False
            )
        )

        return jsonify({

            "state_analytics": (
                state_analytics.to_dict(orient="records")
            )

        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500

@app.route("/api/dashboard")
def dashboard():

    risk_counts = df["risk_level"].value_counts().to_dict()

    project_counts = (
        df["project_type"].value_counts().to_dict()
    )

    state_counts = (
        df.groupby("state")
        .size()
        .sort_values(ascending=False)
        .to_dict()
    )

    return jsonify({
        "total_projects": int(len(df)),

        "high_risk_projects": int(
            risk_counts.get("High", 0)
        ),

        "risk_counts": {
            "Low": int(risk_counts.get("Low", 0)),
            "Medium": int(risk_counts.get("Medium", 0)),
            "High": int(risk_counts.get("High", 0))
        },

        "average_delay_days": round(
            float(df["delay_days"].mean()), 2
        ),

        "average_procedural_delay_days": round(
            float(df["procedural_delay_days"].mean()), 2
        ),

        "project_type_counts": project_counts,
        "state_counts": state_counts
    })


@app.route("/api/metrics")
def get_metrics():
    return jsonify(metrics)


@app.route("/api/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not data:
        return jsonify({
            "error": "No input data provided"
        }), 400

    try:

        input_data = pd.DataFrame([data])

        # Ensure correct feature order
        input_data = input_data[FEATURES]

        # Predict risk category
        predicted_risk = classifier.predict(
            input_data
        )[0]

        # Predict delay
        predicted_delay = float(
            regressor.predict(input_data)[0]
        )

        response = {
            "predicted_risk": str(predicted_risk),

            "predicted_delay_days": round(
                predicted_delay, 2
            )
        }

        # Risk probabilities
        if hasattr(classifier, "predict_proba"):

            probabilities = (
                classifier.predict_proba(input_data)[0]
            )

            classes = classifier.classes_

            response["risk_probabilities"] = {
                str(classes[i]): round(
                    float(probabilities[i]), 4
                )
                for i in range(len(classes))
            }

        return jsonify(response)

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


@app.route("/api/feature-importance")
def feature_importance():

    try:

        model = classifier.named_steps["model"]

        preprocessor = (
            classifier.named_steps["preprocessor"]
        )

        importances = model.feature_importances_

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        result = sorted(
            [
                {
                    "feature": str(feature_names[i]),

                    "importance": float(
                        importances[i]
                    )
                }

                for i in range(len(importances))
            ],

            key=lambda x: x["importance"],
            reverse=True
        )

        return jsonify(result)

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


@app.route("/api/data-lab")
def data_lab():

    try:

        # =========================================
        # DATASET OVERVIEW
        # =========================================

        overview = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "duplicate_rows": int(df.duplicated().sum())
        }

        # =========================================
        # MISSING VALUES
        # =========================================

        missing_values = {
            col: int(value)
            for col, value in df.isnull().sum().items()
        }

        # =========================================
        # RISK CLASS DISTRIBUTION
        # =========================================

        class_distribution = {
            str(key): int(value)
            for key, value in df["risk_level"]
            .value_counts()
            .items()
        }

        # =========================================
        # NUMERICAL STATISTICS
        # =========================================

        numerical_df = df.select_dtypes(
            include=np.number
        )

        statistics = (
            numerical_df.describe()
            .T[["mean", "std", "min", "max"]]
            .fillna(0)
            .to_dict(orient="index")
        )

        # =========================================
        # OUTLIER ANALYSIS (IQR)
        # =========================================

        outliers = {}

        for col in numerical_df.columns:

            series = numerical_df[col].dropna()

            if len(series) == 0:
                outliers[col] = 0
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            count = (
                (series < lower) |
                (series > upper)
            ).sum()

            outliers[col] = int(count)

        # =========================================
        # FEATURE ENGINEERING
        # =========================================

        engineered = df.copy()

        villages = (
            engineered["affected_villages"]
            .replace(0, np.nan)
        )

        engineered["objections_per_village"] = (
            engineered["objections"] / villages
        )

        engineered["litigation_per_village"] = (
            engineered["litigation_cases"] / villages
        )

        engineered = engineered.replace(
            [np.inf, -np.inf],
            np.nan
        )

        new_features = [
            "objections_per_village",
            "litigation_per_village"
        ]

        feature_sample = (
            engineered[
                [
                    "state",
                    "affected_villages",
                    "objections",
                    "litigation_cases",
                    "objections_per_village",
                    "litigation_per_village"
                ]
            ]
            .head(10)
            .fillna(0)
            .round(2)
            .to_dict(orient="records")
        )


        pca_features = [
                    "area_acres",
                    "affected_villages",
                    "objections",
                    "litigation_cases",
                    "compensation_amount_lakh",
                    "procedural_delay_days"
                ]

        pca_data = (
        df[pca_features + ["risk_level"]]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        pca_sample = pca_data.sample(
        n=min(1000, len(pca_data)),
        random_state=42
            )

        X_pca = pca_sample[pca_features]

        scaler = StandardScaler()

        scaled_data = scaler.fit_transform(X_pca)

        pca_model = PCA(n_components=2)

        components = pca_model.fit_transform(
            scaled_data
        )

        pca_points = [

            {
                "PC1": float(components[i][0]),
                "PC2": float(components[i][1]),
                "risk": str(
                    pca_sample["risk_level"].iloc[i]
                )
            }

            for i in range(
                min(500, len(components))
            )
        ]

        explained_variance = (
            pca_model.explained_variance_ratio_
        )

        pca = {

            "components": 2,

            "explained_variance": [
                float(explained_variance[0]),
                float(explained_variance[1])
            ],

            "total_variance": float(
                explained_variance.sum()
            ),

            "points": pca_points
        }

        # =========================================
        # FINAL RESPONSE
        # =========================================

        summary = {

            "overview": overview,

            "missing_values": missing_values,

            "class_distribution": class_distribution,

            "statistics": statistics,

            "outliers": outliers,

            "feature_engineering": {

                "new_features": new_features,

                "sample": feature_sample
            },

            "pca": pca,

            "disclaimer": (
                "The dataset is synthetic and is intended "
                "for academic and research demonstration. "
                "Statistical analysis, outliers and PCA "
                "are exploratory."
            )
        }

        return jsonify(summary)

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500



_ensemble_cache = None


@app.route("/api/ensemble-lab")
def ensemble_lab():

    global _ensemble_cache

    if _ensemble_cache is not None:
        return jsonify(_ensemble_cache)

    try:

        sample = df.sample(
            n=min(5000, len(df)),
            random_state=42
        )

        X = sample[FEATURES]

        y = sample["risk_level"]

        # Train-test split
        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y
            )
        )

        preprocessor = ColumnTransformer(
            transformers=[

                (
                    "numerical",
                    SimpleImputer(
                        strategy="median"
                    ),
                    NUMERICAL_FEATURES
                ),

                (
                    "categorical",
                    Pipeline([
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="most_frequent"
                            )
                        ),

                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore"
                            )
                        )
                    ]),
                    CATEGORICAL_FEATURES
                )

            ]
        )

        # =================================================
        # MODELS
        # =================================================

        models = [

            (
                "Random Forest",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=12,
                    random_state=42,
                    n_jobs=1
                )
            ),

            (
                "Extra Trees",
                ExtraTreesClassifier(
                    n_estimators=100,
                    max_depth=12,
                    random_state=42,
                    n_jobs=1
                )
            ),

            (
                "Gradient Boosting",
                GradientBoostingClassifier(
                    n_estimators=50,
                    max_depth=3,
                    random_state=42
                )
            ),

            (
                "Voting Classifier",
                VotingClassifier(
                    estimators=[

                        (
                            "rf",
                            RandomForestClassifier(
                                n_estimators=100,
                                max_depth=12,
                                random_state=42,
                                n_jobs=1
                            )
                        ),

                        (
                            "et",
                            ExtraTreesClassifier(
                                n_estimators=100,
                                max_depth=12,
                                random_state=42,
                                n_jobs=1
                            )
                        ),

                        (
                            "gb",
                            GradientBoostingClassifier(
                                n_estimators=50,
                                max_depth=3,
                                random_state=42
                            )
                        )

                    ],
                    voting="soft"
                )
            )

        ]


        results = []

        importances = []

        classes = sorted(
            y.unique().tolist()
        )

        for name, model in models:

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])

            pipeline.fit(
                X_train,
                y_train
            )

            predictions = pipeline.predict(
                X_test
            )

            probabilities = (
                pipeline.predict_proba(X_test)
            )

            model_classes = (
                pipeline.named_steps["model"].classes_
            )

            result = {

                "algorithm": name,

                "accuracy": float(
                    accuracy_score(
                        y_test,
                        predictions
                    )
                ),

                "precision": float(
                    precision_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )
                ),

                "recall": float(
                    recall_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )
                ),

                "f1_score": float(
                    f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )
                ),

                "roc_auc": float(
                    roc_auc_score(
                        y_test,
                        probabilities,
                        multi_class="ovr",
                        labels=model_classes
                    )
                ),

                "confusion_matrix": (
                    confusion_matrix(
                        y_test,
                        predictions,
                        labels=classes
                    ).tolist()
                )
            }

            results.append(result)

        
            if name != "Voting Classifier":

                tree_model = (
                    pipeline.named_steps["model"]
                )

                importances.append(
                    tree_model.feature_importances_
                )


        avg_importance = np.mean(
            importances,
            axis=0
        )

        fitted_preprocessor = (
            Pipeline([
                ("preprocessor", preprocessor)
            ])
            .fit(X_train)
            .named_steps["preprocessor"]
        )

        feature_names = (
            fitted_preprocessor
            .get_feature_names_out()
        )

        feature_importance = sorted(

            [
                {
                    "feature": str(
                        feature_names[i]
                    ),

                    "importance": float(
                        avg_importance[i]
                    )
                }

                for i in range(
                    len(avg_importance)
                )
            ],

            key=lambda x: x["importance"],
            reverse=True
        )

        results.sort(
            key=lambda x: x["f1_score"],
            reverse=True
        )


        _ensemble_cache = {

            "results": results,

            "classes": classes,

            "train_size": int(
                len(X_train)
            ),

            "test_size": int(
                len(X_test)
            ),

            "feature_importance": (
                feature_importance
            ),

            "disclaimer": (
                "Results are based on simulated synthetic "
                "data and are not validated against real "
                "government records."
            )
        }

        return jsonify(_ensemble_cache)

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":

    app.run(
        debug=True,
        port=5000
    )
