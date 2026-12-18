"""Step 4: one more address, for many students at once (a solution to the editor task of Part 5)."""
import numpy as np
import pandas as pd
from fastapi import HTTPException

from app3_validated import Prediction, Student, app, info, pipeline

app.version = "1.1"                 # everything of step 3, plus the address below


@app.post("/predict_batch", response_model=list[Prediction])
def predict_batch(students: list[Student]):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="The model file is missing. Run Part 1 of Lab 7 to create it.")
    if not students:
        return []
    rows = pd.DataFrame([student.model_dump() for student in students]).replace({None: np.nan})
    risks = pipeline.predict_proba(rows)[:, 1]
    return [Prediction(risk=round(float(risk), 3), flagged=risk >= info["threshold"], threshold=info["threshold"])
            for risk in risks]
