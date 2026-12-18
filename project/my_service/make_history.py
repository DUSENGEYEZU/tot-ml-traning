"""Create logs/history.jsonl and logs/outcomes.csv: twelve weeks of use of the risk service (run once; included ready-made).

    python make_history.py

THE HISTORY IS SIMULATED. Nobody used this service for twelve weeks. Every line is one of the 130 test
students of Days 1 and 2, drawn again and again (about 130 a week), passed through the same contract and
the same model as in the service, and written with the same functions as the service's own log. Three
things were put in on purpose, as they happen in real use, so that the session has something to find:

  - now and then, a typing error in the register (120 absences);
  - on the Wednesday of week 6, a new version of the register sends "Yes" and "No" with a capital letter;
  - from week 9 on, the register counts every missed lesson, where it used to count missed days:
    the same absence is now recorded as a number four times as large.

outcomes.csv holds what the school knows months later: who was really at risk (failed the final exam).
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.model_selection import train_test_split

from app3_validated import Student, info, pipeline
from service_log import accepted, refused

HERE = Path(__file__).parent
clean = pd.read_csv(HERE.parent / "data" / "student" / "student_clean.csv")
X = clean.drop(columns=["G1", "G2", "G3", "passed"])
_, students, _, passed = train_test_split(X, clean["passed"], test_size=0.2, stratify=clean["passed"], random_state=42)
pool = [{name: (None if pd.isna(value) else value if isinstance(value, str) else int(value)) for name, value in row.items()}
        for _, row in students.iterrows()]
at_risk = (1 - passed).tolist()

random = np.random.default_rng(2026)
first_monday = datetime(2026, 9, 7)
requests = []
for week in range(1, 13):
    for _ in range(130):
        who = int(random.integers(0, len(pool)))
        day = int(random.integers(0, 5))
        when = first_monday + timedelta(weeks=week - 1, days=day, seconds=int(random.integers(8 * 3600, 16 * 3600)))
        student = dict(pool[who])
        if random.random() < 0.01:                                         # a typing error in the register
            student["absences"] = 120
        if week == 6 and day == 2:                                         # the new version of the register, for one day
            student["higher"] = student["higher"].capitalize()
        if week >= 9 and student["absences"] is not None:                  # lessons, where it used to be days
            student["absences"] = student["absences"] * 4
        requests.append((when, who, student))
requests.sort(key=lambda request: request[0])

lines, valid = [], []
for number, (when, who, student) in enumerate(requests, start=1):
    try:
        checked = Student.model_validate(student)
        valid.append((len(lines), checked))
        lines.append((f"h{number:05d}", when, who, None))
    except ValidationError as error:
        problems = [f"{problem['loc'][-1]}: {problem['msg']}" for problem in error.errors()]
        lines.append((f"h{number:05d}", when, who, problems))
rows = pd.DataFrame([checked.model_dump() for _, checked in valid]).replace({None: np.nan})
risks = dict(zip((position for position, _ in valid), pipeline.predict_proba(rows)[:, 1]))
checked_students = dict(valid)

(HERE / "logs").mkdir(exist_ok=True)
with open(HERE / "logs" / "history.jsonl", "w", encoding="utf-8") as file:
    for position, (number, when, who, problems) in enumerate(lines):
        if problems:
            line = refused("/predict", problems, when, number)
        else:
            risk = float(risks[position])
            line = accepted("/predict_batch", info["model"], checked_students[position].model_dump(), round(risk, 3),
                            bool(risk >= info["threshold"]), when, number)
        file.write(json.dumps(line) + "\n")
pd.DataFrame({"id": [number for number, *_ in lines], "at_risk": [at_risk[who] for _, _, who, _ in lines]}).to_csv(
    HERE / "logs" / "outcomes.csv", index=False)
print(f"history.jsonl written: {len(lines)} lines, {sum(problems is not None for *_, problems in lines)} of them refusals")
