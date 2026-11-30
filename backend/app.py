
from sklearn.metrics import classification_report
from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
import io
from flask import send_file
classification_lab_cache = None

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import randint
import shap
from lime.lime_tabular import LimeTabularExplainer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    classification_report
)
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.metrics import classification_report

app = Flask(__name__)
from flask_cors import CORS

CORS(app, resources={
    r"/api/*": {
        "origins": [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "https://india-land-acquisition-risk-intelli.vercel.app"
        ]
    }
})


MODEL_DIR = "models"
DATA_PATH = "data/national_land_acquisition.csv"

CLASSIFIER_PATH = os.path.join(MODEL_DIR, "risk_classifier.pkl")
REGRESSOR_PATH = os.path.join(MODEL_DIR, "delay_regressor.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

classifier = joblib.load(CLASSIFIER_PATH)
regressor = joblib.load(REGRESSOR_PATH)
df = pd.read_csv(DATA_PATH)

with open(METRICS_PATH, "r") as file:
    metrics = json.load(file)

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
        "models_loaded": True
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "JSON input required"}), 400

        missing = [feature for feature in FEATURES if feature not in data]

        if missing:
            return jsonify({
                "error": "Missing input fields",
                "missing_fields": missing
            }), 400

        input_df = pd.DataFrame([{
            feature: data[feature] for feature in FEATURES
        }])

        risk_prediction = classifier.predict(input_df)[0]
        delay_prediction = regressor.predict(input_df)[0]

        probabilities = classifier.predict_proba(input_df)[0]
        classes = classifier.classes_

        risk_probabilities = {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(classes, probabilities)
        }

        return jsonify({
            "risk_level": str(risk_prediction),
            "estimated_delay_days": round(float(delay_prediction)),
            "risk_probabilities": risk_probabilities,
            "disclaimer": "Predictions are based on synthetic training data and are not validated on real government records."
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/dashboard")
def dashboard():
    total_projects = len(df)

    risk_counts = (
        df["risk_level"]
        .value_counts()
        .to_dict()
    )

    state_counts = (
        df.groupby("state")
        .size()
        .sort_values(ascending=False)
        .to_dict()
    )

    project_type_counts = (
        df.groupby("project_type")
        .size()
        .to_dict()
    )

    average_delay = round(float(df["delay_days"].mean()), 2)

    average_procedural_delay = round(
        float(df["procedural_delay_days"].mean()), 2
    )

    return jsonify({
        "total_projects": total_projects,
        "risk_counts": risk_counts,
        "state_counts": state_counts,
        "project_type_counts": project_type_counts,
        "average_delay_days": average_delay,
        "average_procedural_delay_days": average_procedural_delay
    })


@app.route("/api/metrics")
def get_metrics():
    return jsonify(metrics)


@app.route("/api/states")
def get_states():
    states = sorted(df["state"].unique().tolist())

    state_data = (
        df.groupby("state")
        .agg(
            total_projects=("state", "count"),
            average_delay_days=("delay_days", "mean"),
            high_risk_count=("risk_level", lambda x: (x == "High").sum()),
            medium_risk_count=("risk_level", lambda x: (x == "Medium").sum()),
            low_risk_count=("risk_level", lambda x: (x == "Low").sum())
        )
        .reset_index()
    )

    state_data["average_delay_days"] = (
        state_data["average_delay_days"].round(2)
    )

    return jsonify({
        "states": states,
        "state_analytics": state_data.to_dict(orient="records")
    })


@app.route("/api/feature-importance")
def feature_importance():
    model = classifier.named_steps["model"]
    preprocessor = classifier.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()
    importance_values = model.feature_importances_

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance_values
    })

    importance_df = importance_df.sort_values(
        "importance", ascending=False
    ).head(20)

    return jsonify(
        importance_df.to_dict(orient="records")
    )
@app.route("/api/data-lab")
def data_lab():
    # Dataset overview
    overview = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "duplicate_rows": int(df.duplicated().sum())
    }

    # Missing value analysis
    missing_values = {
        col: int(val)
        for col, val in df.isnull().sum().items()
    }

    # Numerical columns
    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Statistical summary
    statistics = df[numeric_columns].describe().round(2).to_dict()

    # Outlier analysis using IQR
    outliers = {}

    for col in numeric_columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers[col] = int(
            ((df[col] < lower_bound) |
             (df[col] > upper_bound)).sum()
        )

    # Class distribution
    class_distribution = (
        df["risk_level"]
        .value_counts()
        .to_dict()
    )

    # Feature engineering
    engineered_df = df.copy()

    engineered_df["objections_per_village"] = (
        engineered_df["objections"] /
        engineered_df["affected_villages"].replace(0, 1)
    )

    engineered_df["litigation_per_village"] = (
        engineered_df["litigation_cases"] /
        engineered_df["affected_villages"].replace(0, 1)
    )

    feature_engineering = {
        "new_features": [
            "objections_per_village",
            "litigation_per_village"
        ],
        "sample": engineered_df[
            [
                "objections_per_village",
                "litigation_per_village"
            ]
        ].head(10).round(2).to_dict(orient="records")
    }

    # PCA / dimensionality reduction
    pca_columns = [
        "area_acres",
        "affected_villages",
        "objections",
        "litigation_cases",
        "compensation_amount_lakh",
        "procedural_delay_days"
    ]

    scaled_data = StandardScaler().fit_transform(
        df[pca_columns]
    )

    pca = PCA(n_components=2)

    pca_data = pca.fit_transform(scaled_data)

    pca_result = {
        "components": 2,
        "explained_variance": [
            round(float(x), 4)
            for x in pca.explained_variance_ratio_
        ],
        "total_variance": round(
            float(sum(pca.explained_variance_ratio_)), 4
        ),
        "points": [
            {
                "PC1": round(float(row[0]), 3),
                "PC2": round(float(row[1]), 3),
                "risk": str(df.iloc[i]["risk_level"])
            }
            for i, row in enumerate(pca_data[:300])
        ]
    }

    return jsonify({
        "overview": overview,
        "missing_values": missing_values,
        "statistics": statistics,
        "outliers": outliers,
        "class_distribution": class_distribution,
        "feature_engineering": feature_engineering,
        "pca": pca_result,
        "disclaimer": "Analysis is based on synthetic data."
    })
@app.route("/api/classification-lab")
def classification_lab():

    global classification_lab_cache

    if classification_lab_cache is not None:
        return jsonify(classification_lab_cache)

    try:
        X = df[FEATURES].copy()
        y = df["risk_level"].copy()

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

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore"))
                    ]),
                    categorical_features
                ),
                (
                    "numerical",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ]),
                    numerical_features
                )
            ]
        )

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=500
            ),

            "KNN": KNeighborsClassifier(
                n_neighbors=5,
                n_jobs=1
            ),

            "Decision Tree": DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=4,
                random_state=42
            ),

            "SVM": SVC(
                probability=True,
                random_state=42
            ),

            "Naive Bayes": GaussianNB()
        }

        results = []

        for name, model in models.items():

            if name == "Naive Bayes":
                current_preprocessor = ColumnTransformer(
                    transformers=[
                        (
                            "categorical",
                            Pipeline([
                                ("imputer", SimpleImputer(
                                    strategy="most_frequent"
                                )),
                                ("encoder", OneHotEncoder(
                                    handle_unknown="ignore",
                                    sparse_output=False
                                ))
                            ]),
                            categorical_features
                        ),
                        (
                            "numerical",
                            Pipeline([
                                ("imputer", SimpleImputer(
                                    strategy="median"
                                )),
                                ("scaler", StandardScaler())
                            ]),
                            numerical_features
                        )
                    ]
                )
            else:
                current_preprocessor = preprocessor

            pipeline = Pipeline([
                ("preprocessor", current_preprocessor),
                ("model", model)
            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)
            probabilities = pipeline.predict_proba(X_test)

            roc_curves = {}

            for class_name in ["Low", "Medium", "High"]:

                class_index = list(pipeline.classes_).index(class_name)

                fpr, tpr, thresholds = roc_curve(
                    (y_test == class_name).astype(int),
                    probabilities[:, class_index]
                )

                roc_curves[class_name] = {
                    "fpr": fpr.tolist(),
                    "tpr": tpr.tolist()
                }

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            auc = roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="weighted"
            )

            matrix = confusion_matrix(
                y_test,
                predictions,
                labels=["Low", "Medium", "High"]
            )

            report = classification_report(
                y_test,
                predictions,
                labels=["Low", "Medium", "High"],
                target_names=["Low", "Medium", "High"],
                output_dict=True,
                zero_division=0
            )

            results.append({
                "algorithm": name,
                "accuracy": round(float(accuracy), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1_score": round(float(f1), 4),
                "roc_auc": round(float(auc), 4),
                "confusion_matrix": matrix.tolist(),
                "classification_report": report,
                "roc_curves": roc_curves
            })

        results.sort(
            key=lambda x: x["f1_score"],
            reverse=True
        )

        response_data = {
            "results": results,
            "classes": ["Low", "Medium", "High"],
            "train_size": len(X_train),
            "test_size": len(X_test),
            "disclaimer": "Evaluation is performed on synthetic data and does not represent validated real-world performance."
        }

        classification_lab_cache = response_data

        return jsonify(response_data)

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

@app.route("/api/ensemble-lab")
def ensemble_lab():
    try:
        X = df[FEATURES].copy()
        y = df["risk_level"].copy()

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

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore"))
                    ]),
                    categorical_features
                ),
                (
                    "numerical",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ]),
                    numerical_features
                )
            ]
        )

        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        models = {
            "Random Forest": RandomForestClassifier(
                n_estimators=50,
                max_depth=8,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=1
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=30,
                learning_rate=0.1,
                max_depth=2,
                random_state=42
            ),

            "Extra Trees": ExtraTreesClassifier(
                n_estimators=50,
                max_depth=8,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=1
            )
        }

        models["Voting Classifier"] = VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(
                    n_estimators=40,
                    max_depth=8,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=1
                )),
                ("gb", GradientBoostingClassifier(
                    n_estimators=25,
                    learning_rate=0.1,
                    max_depth=2,
                    random_state=42
                )),
                ("et", ExtraTreesClassifier(
                    n_estimators=40,
                    max_depth=8,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=1
                ))
            ],
            voting="soft",
            n_jobs=1
        )

        results = []
        importance_values = []

        for name, model in models.items():

            model.fit(X_train_processed, y_train)

            predictions = model.predict(X_test_processed)
            probabilities = model.predict_proba(X_test_processed)

            accuracy = accuracy_score(y_test, predictions)

            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            auc = roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="weighted"
            )

            matrix = confusion_matrix(
                y_test,
                predictions,
                labels=["Low", "Medium", "High"]
            )

            results.append({
                "algorithm": name,
                "accuracy": round(float(accuracy), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1_score": round(float(f1), 4),
                "roc_auc": round(float(auc), 4),
                "confusion_matrix": matrix.tolist()
            })

            if hasattr(model, "feature_importances_"):
                importance_values.append(
                    model.feature_importances_
                )

        results.sort(
            key=lambda x: x["f1_score"],
            reverse=True
        )

        feature_names = preprocessor.get_feature_names_out()

        average_importance = (
            sum(importance_values) / len(importance_values)
        )

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": average_importance
        })

        importance_df = importance_df.sort_values(
            "importance",
            ascending=False
        ).head(15)

        feature_importance_data = [
            {
                "feature": str(row["feature"]),
                "importance": round(float(row["importance"]), 5)
            }
            for _, row in importance_df.iterrows()
        ]

        return jsonify({
            "results": results,
            "feature_importance": feature_importance_data,
            "classes": ["Low", "Medium", "High"],
            "train_size": len(X_train),
            "test_size": len(X_test),
            "disclaimer": "Ensemble evaluation is based on synthetic data and does not represent validated real-world performance."
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

@app.route("/api/regression-lab")
def regression_lab():
    try:
        X = df[FEATURES].copy()
        y = df["delay_days"].copy()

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

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore"))
                    ]),
                    categorical_features
                ),
                (
                    "numerical",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ]),
                    numerical_features
                )
            ]
        )

        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        models = {
            "Linear Regression": LinearRegression(),

            "Decision Tree": DecisionTreeRegressor(
                max_depth=6,
                min_samples_leaf=4,
                random_state=42
            ),

            "Random Forest": RandomForestRegressor(
                n_estimators=40,
                max_depth=8,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=1
            ),

            "Gradient Boosting": GradientBoostingRegressor(
                n_estimators=30,
                learning_rate=0.1,
                max_depth=2,
                random_state=42
            )
        }

        results = []
        prediction_data = {}
        importance_values = []

        for name, model in models.items():

            model.fit(X_train_processed, y_train)

            predictions = model.predict(X_test_processed)

            mae = mean_absolute_error(y_test, predictions)
            mse = mean_squared_error(y_test, predictions)
            rmse = float(mse ** 0.5)
            r2 = r2_score(y_test, predictions)

            results.append({
                "algorithm": name,
                "mae": round(float(mae), 4),
                "mse": round(float(mse), 4),
                "rmse": round(float(rmse), 4),
                "r2": round(float(r2), 4)
            })

            prediction_data[name] = [
                {
                    "actual": round(float(actual), 2),
                    "predicted": round(float(predicted), 2),
                    "residual": round(float(actual - predicted), 2)
                }
                for actual, predicted in zip(
                    y_test.iloc[:100],
                    predictions[:100]
                )
            ]

            if hasattr(model, "feature_importances_"):
                importance_values.append(
                    model.feature_importances_
                )

        results.sort(key=lambda x: x["mae"])

        feature_names = preprocessor.get_feature_names_out()

        average_importance = (
            sum(importance_values) / len(importance_values)
        )

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": average_importance
        })

        importance_df = importance_df.sort_values(
            "importance",
            ascending=False
        ).head(15)

        feature_importance_data = [
            {
                "feature": str(row["feature"]),
                "importance": round(float(row["importance"]), 5)
            }
            for _, row in importance_df.iterrows()
        ]

        return jsonify({
            "results": results,
            "prediction_data": prediction_data,
            "feature_importance": feature_importance_data,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "target": "delay_days",
            "disclaimer": "Regression evaluation is based on synthetic data and does not represent validated real-world performance."
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500
@app.route("/api/hyperparameter-tuning")
@app.route("/api/hyperparameter-tuning")
@app.route("/api/hyperparameter-tuning")
def hyperparameter_tuning():

    try:
        X = df[FEATURES].copy()
        y = df["risk_level"].copy()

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

        # Reduce dataset size for cloud execution
        if len(X) > 1200:
            X, _, y, _ = train_test_split(
                X,
                y,
                train_size=1200,
                random_state=42,
                stratify=y
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore"))
                    ]),
                    categorical_features
                ),
                (
                    "num",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ]),
                    numerical_features
                )
            ]
        )

        cv_folds = 2

        # Logistic Regression Grid Search
        logistic_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=200,
                solver="lbfgs"
            ))
        ])

        logistic_grid = {
            "classifier__C": [0.1, 1],
            "classifier__class_weight": [None, "balanced"]
        }

        grid_search = GridSearchCV(
            logistic_pipeline,
            logistic_grid,
            cv=cv_folds,
            scoring="f1_weighted",
            n_jobs=1
        )

        grid_search.fit(X_train, y_train)

        # Random Forest Randomized Search
        rf_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                random_state=42,
                n_jobs=1
            ))
        ])

        rf_parameters = {
            "classifier__n_estimators": [30, 50],
            "classifier__max_depth": [5, 10],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1, 2],
            "classifier__max_features": ["sqrt"],
            "classifier__class_weight": [None, "balanced"]
        }

        random_search = RandomizedSearchCV(
            rf_pipeline,
            rf_parameters,
            n_iter=2,
            cv=cv_folds,
            scoring="f1_weighted",
            random_state=42,
            n_jobs=1
        )

        random_search.fit(X_train, y_train)

        results = [
            {
                "search_method": "GridSearchCV",
                "algorithm": "Logistic Regression",
                "best_params": grid_search.best_params_,
                "best_cv_score": round(
                    float(grid_search.best_score_), 4
                ),
                "test_f1_score": round(
                    float(f1_score(
                        y_test,
                        grid_search.best_estimator_.predict(X_test),
                        average="weighted"
                    )), 4
                )
            },
            {
                "search_method": "RandomizedSearchCV",
                "algorithm": "Random Forest",
                "best_params": random_search.best_params_,
                "best_cv_score": round(
                    float(random_search.best_score_), 4
                ),
                "test_f1_score": round(
                    float(f1_score(
                        y_test,
                        random_search.best_estimator_.predict(X_test),
                        average="weighted"
                    )), 4
                )
            }
        ]

        return jsonify({
            "results": results,
            "cv_folds": cv_folds,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "scoring": "Weighted F1 Score",
            "dataset_used": int(len(X)),
            "disclaimer": "Hyperparameters were tuned using synthetic land acquisition data. Results are experimental and not real-world validation."
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
@app.route("/api/explainability", methods=["GET"])
def explainability():
    try:
        X = df[FEATURES].copy()
        y = df["risk_level"].copy()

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

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore"))
                    ]),
                    categorical_features
                ),
                (
                    "numerical",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ]),
                    numerical_features
                )
            ]
        )

        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        if hasattr(X_train_processed, "toarray"):
            X_train_processed = X_train_processed.toarray()

        if hasattr(X_test_processed, "toarray"):
            X_test_processed = X_test_processed.toarray()

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            random_state=42
        )

        model.fit(X_train_processed, y_train)

        feature_names = preprocessor.get_feature_names_out().tolist()
        class_names = model.classes_.tolist()

        # Select a project from the dataset using the query parameter
        project_index = int(request.args.get("index", 0))

        if project_index < 0 or project_index >= len(X):
            return jsonify({"error": "Invalid project index"}), 400

        selected_project = X.iloc[[project_index]]
        selected_processed = preprocessor.transform(selected_project)

        if hasattr(selected_processed, "toarray"):
            selected_processed = selected_processed.toarray()

        prediction = model.predict(selected_processed)[0]
        probabilities = model.predict_proba(selected_processed)[0]

        predicted_class_index = list(model.classes_).index(prediction)

        # SHAP explanations
        explainer = shap.TreeExplainer(model)

        # Calculate global importance on a limited test sample
        shap_sample = X_test_processed[:100]

        shap_values = explainer.shap_values(shap_sample)

        if isinstance(shap_values, list):
            global_values = np.mean(
                np.stack([
                    np.abs(np.asarray(values))
                    for values in shap_values
                ]),
                axis=0
            )

            global_importance = global_values.mean(axis=0)

            local_values = np.asarray(
                shap_values[predicted_class_index]
            )[0]

        else:
            shap_values = np.asarray(shap_values)

            if shap_values.ndim == 3:
                global_importance = np.abs(shap_values).mean(axis=(0, 2))

                selected_shap = explainer.shap_values(selected_processed)

                if isinstance(selected_shap, list):
                    local_values = np.asarray(
                        selected_shap[predicted_class_index]
                    )[0]
                else:
                    selected_shap = np.asarray(selected_shap)

                    if selected_shap.ndim == 3:
                        local_values = selected_shap[
                            0, :, predicted_class_index
                        ]
                    else:
                        local_values = selected_shap[0]

            else:
                global_importance = np.abs(shap_values).mean(axis=0)

                selected_shap = explainer.shap_values(selected_processed)

                if isinstance(selected_shap, list):
                    local_values = np.asarray(
                        selected_shap[predicted_class_index]
                    )[0]
                else:
                    selected_shap = np.asarray(selected_shap)
                    local_values = selected_shap[0]

        global_data = sorted(
            [
                {
                    "feature": str(feature_names[i]),
                    "importance": float(global_importance[i])
                }
                for i in range(len(feature_names))
            ],
            key=lambda x: x["importance"],
            reverse=True
        )[:15]

        local_shap_data = [
            {
                "feature": str(feature_names[i]),
                "value": float(local_values[i])
            }
            for i in range(len(feature_names))
        ]

        local_shap_data.sort(
            key=lambda x: abs(x["value"]),
            reverse=True
        )

        # LIME explanation on transformed feature space
        lime_explainer = LimeTabularExplainer(
            training_data=X_train_processed,
            feature_names=feature_names,
            class_names=[str(c) for c in class_names],
            mode="classification",
            discretize_continuous=True,
            random_state=42
        )

        lime_explanation = lime_explainer.explain_instance(
            selected_processed[0],
            model.predict_proba,
            num_features=15
        )

        lime_data = [
            {
                "feature": str(feature),
                "weight": float(weight)
            }
            for feature, weight in lime_explanation.as_list()
        ]

        return jsonify({
            "prediction": str(prediction),
            "probabilities": {
                str(class_names[i]): float(probabilities[i])
                for i in range(len(class_names))
            },
            "project_index": project_index,
            "global_shap": global_data,
            "local_shap": local_shap_data[:15],
            "lime": lime_data,
            "classes": [str(c) for c in class_names],
            "disclaimer": "Explanations are generated from synthetic data and a simulated Random Forest model. They do not establish real-world causal relationships."
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

@app.route("/api/time-series", methods=["GET"])
def time_series():

    try:
        horizon = request.args.get("horizon", 12, type=int)

        if horizon not in [3, 6, 12]:
            return jsonify({
                "error": "Forecast horizon must be 3, 6 or 12 months."
            }), 400

        if "procedural_delay_days" not in df.columns:
            return jsonify({
                "error": "Required delay column not found."
            }), 400

        raw_values = pd.to_numeric(
            df["procedural_delay_days"],
            errors="coerce"
        ).dropna().values

        if len(raw_values) < 100:
            return jsonify({
                "error": "Insufficient data to generate time series."
            }), 400

        # Generate a reproducible simulated monthly series
        rng = np.random.default_rng(42)

        months = 60

        sampled_delays = rng.choice(
            raw_values,
            size=months,
            replace=True
        )

        trend = np.linspace(0, 12, months)

        seasonal = 8 * np.sin(
            2 * np.pi * np.arange(months) / 12
        )

        noise = rng.normal(0, 5, months)

        series_values = np.maximum(
            0,
            sampled_delays + trend + seasonal + noise
        )

        dates = pd.date_range(
            end=pd.Timestamp.today().normalize().replace(day=1),
            periods=months,
            freq="MS"
        )

        series = pd.Series(
            series_values,
            index=dates,
            name="delay"
        )

        # Holdout evaluation using the last 12 months
        train = series.iloc[:-12]
        test = series.iloc[-12:]

        models = {
            "ARIMA": {
                "order": (2, 1, 2)
            },
            "SARIMA": {
                "order": (1, 1, 1),
                "seasonal_order": (1, 1, 1, 12)
            }
        }

        evaluation = []
        forecasts = {}

        for name, params in models.items():

            if name == "ARIMA":

                evaluation_model = ARIMA(
                    train,
                    order=params["order"]
                ).fit()

                evaluation_forecast = evaluation_model.forecast(
                    steps=12
                )

                full_model = ARIMA(
                    series,
                    order=params["order"]
                ).fit()

            else:

                evaluation_model = SARIMAX(
                    train,
                    order=params["order"],
                    seasonal_order=params["seasonal_order"],
                    enforce_stationarity=False,
                    enforce_invertibility=False
                ).fit(disp=False)

                evaluation_forecast = evaluation_model.forecast(
                    steps=12
                )

                full_model = SARIMAX(
                    series,
                    order=params["order"],
                    seasonal_order=params["seasonal_order"],
                    enforce_stationarity=False,
                    enforce_invertibility=False
                ).fit(disp=False)

            mae = mean_absolute_error(
                test,
                evaluation_forecast
            )

            rmse = np.sqrt(
                mean_squared_error(
                    test,
                    evaluation_forecast
                )
            )

            forecast_result = full_model.get_forecast(
                steps=horizon
            )

            forecast_mean = forecast_result.predicted_mean

            confidence = forecast_result.conf_int()

            future_dates = pd.date_range(
                start=series.index[-1] + pd.offsets.MonthBegin(1),
                periods=horizon,
                freq="MS"
            )

            forecasts[name] = [
                {
                    "date": date.strftime("%Y-%m"),
                    "forecast": round(float(value), 2),
                    "lower": round(float(lower), 2),
                    "upper": round(float(upper), 2)
                }
                for date, value, lower, upper in zip(
                    future_dates,
                    forecast_mean,
                    confidence.iloc[:, 0],
                    confidence.iloc[:, 1]
                )
            ]

            evaluation.append({
                "model": name,
                "mae": round(float(mae), 2),
                "rmse": round(float(rmse), 2)
            })

        historical = [
            {
                "date": date.strftime("%Y-%m"),
                "delay": round(float(value), 2)
            }
            for date, value in series.items()
        ]

        holdout = [
            {
                "date": date.strftime("%Y-%m"),
                "actual": round(float(actual), 2)
            }
            for date, actual in test.items()
        ]

        return jsonify({
            "historical": historical,
            "holdout_actual": holdout,
            "forecasts": forecasts,
            "evaluation": evaluation,
            "horizon": horizon,
            "series_length": months,
            "models": {
                "ARIMA": "ARIMA(2,1,2)",
                "SARIMA": "SARIMA(1,1,1)(1,1,1,12)"
            },
            "disclaimer": (
                "Time series observations are simulated from the "
                "synthetic project dataset. Forecasts are experimental "
                "and are not real-world government predictions."
            )
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500

@app.route("/api/cross-validation", methods=["GET"])
def cross_validation_lab():

    try:

        X = df[FEATURES].copy()
        y = df["risk_level"].copy()

        categorical_features = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        numerical_features = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        preprocessing = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ]),
                    numerical_features
                ),
                (
                    "cat",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(
                            handle_unknown="ignore"
                        ))
                    ]),
                    categorical_features
                )
            ]
        )

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=2000,
                class_weight="balanced"
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            )
        }

        cv_methods = {
            "K-Fold": KFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            ),

            "Stratified K-Fold": StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )
        }

        scoring = {
    "accuracy": "accuracy",
    "precision": "precision_weighted",
    "recall": "recall_weighted",
    "f1": "f1_weighted"
}

        results = []

        for cv_name, cv_strategy in cv_methods.items():

            for model_name, model in models.items():

                pipeline = Pipeline([
                    ("preprocessor", preprocessing),
                    ("classifier", model)
                ])

                cv_result = cross_validate(
                    pipeline,
                    X,
                    y,
                    cv=cv_strategy,
                    scoring=scoring,
                    return_train_score=False,
                    n_jobs=-1
                )

                fold_results = []

                for i in range(5):

                    fold_results.append({
                        "fold": i + 1,
                        "accuracy": round(
                            float(cv_result["test_accuracy"][i]), 4
                        ),
                        "precision": round(
                            float(cv_result["test_precision"][i]), 4
                        ),
                        "recall": round(
                            float(cv_result["test_recall"][i]), 4
                        ),
                        "f1": round(
                            float(cv_result["test_f1"][i]), 4
                        )
                    })

                results.append({

                    "validation": cv_name,
                    "model": model_name,

                    "accuracy": round(
                        float(np.mean(cv_result["test_accuracy"])), 4
                    ),

                    "accuracy_std": round(
                        float(np.std(cv_result["test_accuracy"])), 4
                    ),

                    "precision": round(
                        float(np.mean(cv_result["test_precision"])), 4
                    ),

                    "recall": round(
                        float(np.mean(cv_result["test_recall"])), 4
                    ),

                    "f1": round(
                        float(np.mean(cv_result["test_f1"])), 4
                    ),

                    "f1_std": round(
                        float(np.std(cv_result["test_f1"])), 4
                    ),

                    "folds": fold_results

                })

        return jsonify({

            "results": results,

            "dataset_size": int(len(X)),

            "features": int(X.shape[1]),

            "fold_count": 5,

            "methods": [
                "K-Fold",
                "Stratified K-Fold"
            ],

            "models": [
                "Logistic Regression",
                "Random Forest"
            ],

            "disclaimer": (
                "Cross validation results are experimental and "
                "based on the synthetic project dataset."
            )

        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500

@app.route("/api/pipeline-lab", methods=["GET"])
def pipeline_lab():

    try:

        X = df[FEATURES].copy()
        y = df["risk_level"].copy()

        categorical_features = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        numerical_features = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        preprocessing = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ]),
                    numerical_features
                ),
                (
                    "cat",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(
                            handle_unknown="ignore"
                        ))
                    ]),
                    categorical_features
                )
            ]
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=2000,
                class_weight="balanced"
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            )
        }

        results = []

        for model_name, model in models.items():

            pipeline = Pipeline([
                ("preprocessor", preprocessing),
                ("classifier", model)
            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            accuracy = accuracy_score(
                y_test, predictions
            )

            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            cm = confusion_matrix(
                y_test,
                predictions,
                labels=["Low", "Medium", "High"]
            )

            report = classification_report(
                y_test,
                predictions,
                labels=["Low", "Medium", "High"],
                output_dict=True,
                zero_division=0
            )

            results.append({

                "model": model_name,

                "accuracy": round(float(accuracy), 4),

                "precision": round(float(precision), 4),

                "recall": round(float(recall), 4),

                "f1": round(float(f1), 4),

                "confusion_matrix": cm.tolist(),

                "classification_report": report

            })

        return jsonify({

            "dataset_size": int(len(X)),

            "train_size": int(len(X_train)),

            "test_size": int(len(X_test)),

            "features": int(X.shape[1]),

            "categorical_features": categorical_features,

            "numerical_features": numerical_features,

            "split_ratio": "80:20",

            "random_state": 42,

            "class_labels": ["Low", "Medium", "High"],

            "results": results,

            "pipeline_steps": [
                "Train-Test Split",
                "Missing Value Imputation",
                "Feature Scaling",
                "Categorical Encoding",
                "Model Training",
                "Evaluation"
            ],

            "disclaimer": (
                "Pipeline evaluation uses a synthetic project dataset. "
                "Results are experimental and are not validated against "
                "real government land acquisition records."
            )

        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500

@app.route("/api/batch-template", methods=["GET"])
def batch_template():
    try:
        template = df[FEATURES].head(10).copy()
        output = io.BytesIO()
        template.to_csv(output, index=False)
        output.seek(0)

        return send_file(
            output,
            mimetype="text/csv",
            as_attachment=True,
            download_name="land_acquisition_batch_template.csv"
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/batch-analysis", methods=["POST"])
def batch_analysis():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No CSV file uploaded"}), 400

        file = request.files["file"]

        if not file.filename.lower().endswith(".csv"):
            return jsonify({"error": "Please upload a CSV file"}), 400

        uploaded_df = pd.read_csv(file)

        if uploaded_df.empty:
            return jsonify({"error": "Uploaded CSV is empty"}), 400

        missing_columns = [
            feature for feature in FEATURES
            if feature not in uploaded_df.columns
        ]

        if missing_columns:
            return jsonify({
                "error": "Required features are missing from the CSV",
                "missing_columns": missing_columns,
                "required_features": FEATURES
            }), 400

        X = df[FEATURES].copy()
        y = df["risk_level"].copy()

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

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        preprocessor = ColumnTransformer([
            ("num", numeric_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features)
        ])

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                class_weight="balanced"
            ))
        ])

        model.fit(X, y)

        batch_X = uploaded_df[FEATURES].copy()

        predictions = model.predict(batch_X)
        probabilities = model.predict_proba(batch_X)

        confidence = probabilities.max(axis=1) * 100

        results_df = uploaded_df.copy()
        results_df["predicted_risk"] = predictions
        results_df["prediction_confidence"] = np.round(confidence, 2)

        total_projects = len(results_df)

        risk_counts = (
            results_df["predicted_risk"]
            .value_counts()
            .reindex(["Low", "Medium", "High"], fill_value=0)
        )

        risk_distribution = [
            {
                "risk_level": level,
                "count": int(count),
                "percentage": round(
                    (count / total_projects) * 100, 2
                )
            }
            for level, count in risk_counts.items()
        ]

        average_confidence = round(float(np.mean(confidence)), 2)

        result_records = results_df.replace(
            {np.nan: None}
        ).to_dict(orient="records")

        return jsonify({
            "total_projects": total_projects,
            "risk_distribution": risk_distribution,
            "average_confidence": average_confidence,
            "results": result_records,
            "disclaimer": (
                "Predictions are experimental and based on synthetic "
                "training data. They are not validated against actual "
                "government land acquisition records."
            )
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
