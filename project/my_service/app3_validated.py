"""Step 3: the same service, with an input contract and clear error messages."""
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from local_docs import use_local_docs

MODELS = Path(__file__).parent / "models"
try:
    pipeline = joblib.load(MODELS / "student_risk.joblib")
    info = json.loads((MODELS / "student_risk.json").read_text())
except FileNotFoundError:
    pipeline, info = None, None             # the service still starts, and /health says what is wrong

YesNo = Literal["yes", "no"]
Job = Literal["teacher", "health", "services", "at_home", "other"]
Scale = Field(ge=1, le=5)                   # the 1-to-5 scales of the questionnaire


class Student(BaseModel):
    """One student, as known at the start of the school year."""
    model_config = ConfigDict(extra="forbid")          # an unknown field is an error, not something to ignore

    school: Literal["GP", "MS"]
    sex: Literal["F", "M"]
    age: int = Field(ge=15, le=22)
    address: Literal["U", "R"]
    famsize: Literal["LE3", "GT3"]
    Pstatus: Literal["T", "A"]
    Medu: int | None = Field(default=None, ge=0, le=4)        # may be unknown: the pipeline fills it in
    Fedu: int = Field(ge=0, le=4)
    Mjob: Job
    Fjob: Job
    reason: Literal["home", "reputation", "course", "other"]
    guardian: Literal["mother", "father", "other"]
    traveltime: int = Field(ge=1, le=4)
    studytime: int = Field(ge=1, le=4)
    failures: int = Field(ge=0, le=3)
    schoolsup: YesNo
    famsup: YesNo
    paid: YesNo
    activities: YesNo
    nursery: YesNo
    higher: YesNo
    internet: YesNo | None = None                             # may be unknown
    romantic: YesNo
    famrel: int | None = Field(default=None, ge=1, le=5)      # may be unknown
    freetime: int = Scale
    goout: int = Scale
    Dalc: int = Scale
    Walc: int = Scale
    health: int = Scale
    absences: int | None = Field(default=None, ge=0, le=100)  # may be unknown
    G1: int = Field(ge=0, le=20)                              # the grade of the first period


class Prediction(BaseModel):
    risk: float = Field(description="Estimated probability of failing the final exam, from 0 to 1")
    flagged: bool = Field(description="True if the risk reaches the threshold agreed with the school")
    threshold: float


app = FastAPI(title="Student risk service", version="1.0", docs_url=None, redoc_url=None)
use_local_docs(app)


@app.get("/")
def home():
    return {"service": app.title, "version": app.version, "documentation": "/docs"}


@app.get("/health")
def health():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="The model file is missing. Run Part 1 of Lab 7 to create it.")
    return {"status": "ok", **info}


@app.post("/predict", response_model=Prediction)
def predict(student: Student):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="The model file is missing. Run Part 1 of Lab 7 to create it.")
    row = pd.DataFrame([student.model_dump()]).replace({None: np.nan})
    risk = float(pipeline.predict_proba(row)[0, 1])
    return Prediction(risk=round(risk, 3), flagged=risk >= info["threshold"], threshold=info["threshold"])
