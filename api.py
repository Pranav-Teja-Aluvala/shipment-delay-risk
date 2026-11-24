"""Validated predictions from a Colab-trained model."""
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from pathlib import Path

ROOT = Path(__file__).resolve().parent

app = FastAPI(title="Shipment Delay Risk", version="1.0")


class Shipment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    promised_days: int = Field(ge=0, le=30)
    order_hour: int = Field(ge=0, le=23)
    order_weekday: int = Field(ge=0, le=6)
    shipping_mode: Literal["First Class", "Second Class", "Standard Class", "Same Day"]
    market: str = Field(min_length=1, max_length=48)
    order_region: str = Field(min_length=1, max_length=48)
    customer_segment: Literal["Consumer", "Corporate", "Home Office"]


@lru_cache
def load_artifact():
    path = ROOT / "artifacts" / "model.joblib"
    if not path.is_file():
        raise HTTPException(503, "Place the Colab model export at artifacts/model.joblib.")
    return joblib.load(path)


@app.get("/health")
def health():
    load_artifact()
    return {"status": "ready"}


@app.post("/predict")
def predict(shipment: Shipment):
    artifact = load_artifact()
    row = pd.DataFrame([shipment.model_dump()]).fillna(float("nan"))
    score = float(artifact["model"].predict_proba(row)[0, 1])
    return {"risk_score": score, "threshold": artifact["threshold"],
            "review_recommended": score >= artifact["threshold"]}
