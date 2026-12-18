"""Step 5: the service of step 4, now keeping a log, and able to ask its callers for a key.

    python -m uvicorn app5_logged:app --port 8000
"""
import os

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError

from app3_validated import Prediction, Student, info, pipeline          # the contract and the model of step 3
from local_docs import use_local_docs
from service_log import accepted, refused, write_log

KEY = os.environ.get("RISK_SERVICE_KEY")        # if this is set, callers must send the same text as X-API-Key

app = FastAPI(title="Student risk service", version="1.2", docs_url=None, redoc_url=None)
use_local_docs(app)


def check_key(x_api_key: str | None = Header(default=None)):
    if KEY and x_api_key != KEY:
        raise HTTPException(status_code=401, detail="This service needs a key. Send it in the header X-API-Key.")


@app.exception_handler(RequestValidationError)
async def log_the_refusal(request: Request, error: RequestValidationError):
    write_log(refused(request.url.path, [f"{problem['loc'][-1]}: {problem['msg']}" for problem in error.errors()]))
    return await request_validation_exception_handler(request, error)       # then answer 422, as before


@app.get("/")
def home():
    return {"service": app.title, "version": app.version, "documentation": "/docs"}


@app.get("/health")
def health():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="The model file is missing. Run Part 1 of Lab 7 to create it.")
    return {"status": "ok", **info, "key needed": bool(KEY)}


def assess(students, endpoint):
    """Predict for a list of students, and write one log line for each."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="The model file is missing. Run Part 1 of Lab 7 to create it.")
    rows = pd.DataFrame([student.model_dump() for student in students]).replace({None: np.nan})
    predictions = []
    for student, risk in zip(students, pipeline.predict_proba(rows)[:, 1]):
        prediction = Prediction(risk=round(float(risk), 3), flagged=risk >= info["threshold"], threshold=info["threshold"])
        write_log(accepted(endpoint, info["model"], student.model_dump(), prediction.risk, prediction.flagged))
        predictions.append(prediction)
    return predictions


@app.post("/predict", response_model=Prediction, dependencies=[Depends(check_key)])
def predict(student: Student):
    return assess([student], "/predict")[0]


@app.post("/predict_batch", response_model=list[Prediction], dependencies=[Depends(check_key)])
def predict_batch(students: list[Student]):
    return assess(students, "/predict_batch") if students else []
