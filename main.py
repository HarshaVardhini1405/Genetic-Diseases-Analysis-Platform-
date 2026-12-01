from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path("model/model.joblib")

app = FastAPI(
    title="Genetic Diseases Analysis Platform",
    description=(
        "Academic ML API prototype. Not for medical diagnosis or clinical decisions."
    ),
    version="1.0.0",
)

class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ..., description="Feature names and values matching the training dataset."
    )

def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run train_model.py before calling /predict."
        )
    return joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok", "model_available": MODEL_PATH.exists()}

@app.get("/")
def root():
    return {
        "message": "Genetic Diseases Analysis Platform API",
        "docs": "/docs",
        "notice": "Educational prototype only; not a medical diagnostic tool.",
    }

@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        artifact = load_artifact()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    expected = artifact["feature_columns"]
    supplied = request.features
    missing = [name for name in expected if name not in supplied]
    extra = [name for name in supplied if name not in expected]
    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={"missing_features": missing, "unexpected_features": extra},
        )

    row = pd.DataFrame(
        [{name: supplied[name] for name in expected}],
        columns=expected,
    )
    try:
        pipeline = artifact["pipeline"]
        encoded_prediction = int(pipeline.predict(row)[0])
        classes = artifact["class_labels"]
        predicted_label = (
            classes[encoded_prediction]
            if encoded_prediction < len(classes)
            else str(encoded_prediction)
        )
        response = {
            "predicted_dataset_label": predicted_label,
            "model": artifact["model_name"],
            "notice": "Model output is not a diagnosis. Seek qualified medical advice.",
        }
        if hasattr(pipeline, "predict_proba"):
            scores = pipeline.predict_proba(row)[0]
            response["class_scores"] = {
                str(label): float(score)
                for label, score in zip(classes, scores)
            }
        return response
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")
