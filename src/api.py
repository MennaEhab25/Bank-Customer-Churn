"""Bank Customer Churn — small REST API (bonus challenge).

Run from the src/ folder:
    uvicorn api:app --reload

Then open http://127.0.0.1:8000/docs to try it in the browser.
The API reuses predict() from predict.py and never retrains.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from predict import CLASSIFICATION_MODELS, DEFAULT_THRESHOLD, REGRESSION_MODELS, predict, validate

app = FastAPI(
    title="Bank Customer Churn API",
    description="Predicts customer account balance, churn probability, and customer segment.",
    version="1.0.0",
)


class Customer(BaseModel):
    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_one(
    customer: Customer,
    threshold: float = Query(DEFAULT_THRESHOLD, ge=0.05, le=0.95, description="Decision threshold selected on validation data"),
    reg_model: str = Query("AdaBoost", description="Regression model name"),
    clf_model: str = Query("AdaBoost", description="Classification model name"),
):
    if reg_model not in REGRESSION_MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown reg_model: {reg_model}. Choose from {list(REGRESSION_MODELS)}")
    if clf_model not in CLASSIFICATION_MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown clf_model: {clf_model}. Choose from {list(CLASSIFICATION_MODELS)}")
    row = pd.DataFrame([customer.model_dump()])
    errors = validate(row)
    if errors:
        raise HTTPException(status_code=400, detail=errors)
    out = predict(row, reg_name=reg_model, clf_name=clf_model, threshold=threshold).iloc[0]
    return {
        "predicted_balance": float(out["predicted_balance"]),
        "churn_label": str(out["churn_label"]),
        "churn_probability": float(out["churn_probability"]),
        "threshold_used": float(threshold),
        "cluster": int(out["cluster"]),
    }
