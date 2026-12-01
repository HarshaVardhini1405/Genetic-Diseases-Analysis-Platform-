import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from xgboost import XGBClassifier


def main():
    parser = argparse.ArgumentParser(
        description="Train an XGBoost classification model for an academic dataset."
    )
    parser.add_argument("--data", required=True, help="Path to CSV dataset")
    parser.add_argument("--target", required=True, help="Exact target column name")
    args = parser.parse_args()

    data_path = Path(args.data)
    if data_path.suffix.lower() != ".csv":
        raise ValueError("This starter training script expects a CSV dataset.")

    df = pd.read_csv(data_path)
    if args.target not in df.columns:
        raise ValueError(
            f"Target '{args.target}' not found. Available columns: {list(df.columns)}"
        )

    df = df.dropna(subset=[args.target]).copy()
    y_encoder = LabelEncoder()
    y = y_encoder.fit_transform(df.pop(args.target).astype(str))
    X = df

    if X.empty or len(np.unique(y)) < 2:
        raise ValueError("Need at least one feature and at least two target classes.")

    counts = pd.Series(y).value_counts()
    stratify = y if counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    numeric = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X_train.columns if c not in numeric]

    transformers = []
    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))

    preprocessor = ColumnTransformer(transformers=transformers)
    class_count = len(y_encoder.classes_)
    classifier_args = {
        "n_estimators": 250,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "random_state": 42,
    }
    if class_count == 2:
        classifier_args["objective"] = "binary:logistic"
        classifier_args["eval_metric"] = "logloss"
    else:
        classifier_args["objective"] = "multi:softprob"
        classifier_args["num_class"] = class_count
        classifier_args["eval_metric"] = "mlogloss"

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(**classifier_args)),
    ])
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_weighted": float(precision_score(
            y_test, predictions, average="weighted", zero_division=0
        )),
        "recall_weighted": float(recall_score(
            y_test, predictions, average="weighted", zero_division=0
        )),
        "f1_weighted": float(f1_score(
            y_test, predictions, average="weighted", zero_division=0
        )),
    }

    probabilities = pipeline.predict_proba(X_test)
    if class_count == 2:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities[:, 1]))
        except ValueError:
            pass

    Path("model").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "feature_columns": X.columns.tolist(),
        "model_name": "XGBoost",
        "class_labels": y_encoder.classes_.tolist(),
        "target_name": args.target,
    }, "model/model.joblib")

    with open("reports/metrics.json", "w", encoding="utf-8") as file:
        json.dump({
            "model": "XGBoost",
            "test_size": 0.2,
            "metrics": metrics,
            "class_labels": y_encoder.classes_.tolist(),
        }, file, indent=2)

    print("Test-set metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print("\nSaved model to model/model.joblib")
    print("Saved metrics to reports/metrics.json")
    print("Reminder: metrics are dataset-specific and do not establish clinical validity.")


if __name__ == "__main__":
    main()
