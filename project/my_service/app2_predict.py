"""Step 2: the model behind a web address. No checks on the input yet."""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI

from local_docs import use_local_docs

MODELS = Path(__file__).parent / "models"
pipeline = joblib.load(MODELS / "student_risk.joblib")          # loaded once, when the service starts
info = json.loads((MODELS / "student_risk.json").read_text())

app = FastAPI(title="Student risk service", version="0.2", docs_url=None, redoc_url=None)
use_local_docs(app)


@app.get("/")
def home():
    return {"service": app.title, "version": app.version, "model": info["model"]}


@app.post("/predict")
def predict(student: dict):
    row = pd.DataFrame([student])
    risk = float(pipeline.predict_proba(row)[0, 1])
    return {"risk": round(risk, 3), "flagged": risk >= info["threshold"], "threshold": info["threshold"]}
