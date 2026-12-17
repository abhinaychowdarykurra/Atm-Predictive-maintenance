import json
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path("atm_model.joblib")
METRICS_PATH = Path("metrics.json")
DASHBOARD_PATH = Path("dashboard.html")

app = FastAPI(
    title="ATM Predictive Maintenance & Failure Risk API",
    description="Predicts 48-hour ATM hardware failure probability from IoT sensor telemetry.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

artifact = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class TelemetryInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "temperature_c": 30.0,
                    "card_reader_jams_24h": 0,
                    "dispenser_errors_24h": 0,
                    "days_since_service": 5,
                }
            ]
        },
    )

    temperature_c: float = Field(..., ge=0.0, le=100.0, description="Internal temperature in Celsius (0–100)")
    card_reader_jams_24h: int = Field(..., ge=0, le=50, description="Card reader jams in the last 24 hours (0–50)")
    dispenser_errors_24h: int = Field(..., ge=0, le=50, description="Cash dispenser errors in the last 24 hours (0–50)")
    days_since_service: int = Field(..., ge=0, le=365, description="Days since last preventive maintenance (0–365)")


class PredictionResponse(BaseModel):
    failure_probability: float
    failure_probability_pct: str
    predicted_failure_48h: bool
    threshold_used: float
    risk_tier: str
    recommended_action: str


@app.get("/", include_in_schema=False)
def serve_dashboard():
    if not DASHBOARD_PATH.exists():
        raise HTTPException(status_code=404, detail="dashboard.html not found.")
    return FileResponse(DASHBOARD_PATH)


@app.get("/health")
def health_check():
    return {
        "status": "ok" if artifact is not None else "model_missing",
        "model_loaded": artifact is not None,
    }


@app.get("/metrics")
def get_metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found. Run train_model.py first.")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/predict", response_model=PredictionResponse)
def predict_failure(payload: TelemetryInput):
    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Model file atm_model.joblib not found. Run train_model.py first.",
        )

    model = artifact["model"]
    features = artifact["features"]
    threshold = artifact["threshold"]

    input_df = pd.DataFrame([payload.model_dump()])[features]
    prob = float(model.predict_proba(input_df)[0, 1])

    if prob >= 0.65:
        risk_tier = "High"
        action = "Schedule urgent Level 2 technician inspection within 12 hours."
    elif prob >= threshold:
        risk_tier = "Medium"
        action = "Flag terminal for preventive maintenance within 48 hours."
    else:
        risk_tier = "Low"
        action = "Continue routine automated monitoring."

    return PredictionResponse(
        failure_probability=round(prob, 4),
        failure_probability_pct=f"{prob * 100:.2f}%",
        predicted_failure_48h=prob >= threshold,
        threshold_used=threshold,
        risk_tier=risk_tier,
        recommended_action=action,
    )
