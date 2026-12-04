from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import HealthResponse, PredictRequest, PredictResponse
from src.config import InferenceSettings, load_config


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = InferenceSettings()
    cfg = load_config(settings.config_path)
    model_path = Path(settings.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")

    app.state.model = joblib.load(model_path)
    app.state.model_version = settings.model_version
    app.state.threshold = cfg.inference.threshold
    yield


app = FastAPI(
    title="Credit Risk Inference API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model_loaded = getattr(app.state, "model", None) is not None
    model_version = getattr(app.state, "model_version", "unknown")
    return HealthResponse(
        status="ok" if model_loaded else "error",
        model_loaded=model_loaded,
        model_version=model_version,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    features = pd.DataFrame([payload.model_dump()])
    probability = float(model.predict_proba(features)[0, 1])
    prediction = int(probability >= app.state.threshold)

    return PredictResponse(
        prediction=prediction,
        default_probability=round(probability, 4),
        model_version=app.state.model_version,
    )
