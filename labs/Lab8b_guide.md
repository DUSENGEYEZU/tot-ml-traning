---
noteId: "4b512dd0fa1311f1947d87be7834a9d9"
tags: []

---

# Lab 8b — Operating a deployed model: step-by-step guide

Day 4, 15:15–16:30 · about 75 minutes · notebook: `Lab8b_operating_a_model.ipynb`

**Goal.** Look after a model that is in use: give the service a log, read from the log what is happening to the
model, tell a problem with the data from a problem with the model, and check whom the model's mistakes
fall on. Then plan how to run deployment labs with your own students.

**Before you start.** Labs 7 and 8. The folder `service`, with the file `logs/history.jsonl` (included ready-made).

**What this lab produces.** A log of your own requests in `service/logs/predictions.jsonl`, and a monitoring routine of
four questions that you can reuse for any deployed model.

## How to use this guide

1. Open `/Users/longin/ML-ToT/labs/Lab8b_operating_a_model.ipynb` in your editor (VS Code or Cursor) and, at the top right of the notebook,
   choose the kernel **dataanalysis (3.13.1)**. Or, in a terminal:
   ```
   source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
   cd /Users/longin/ML-ToT
   jupyter lab
   ```
   and in JupyterLab double-click `labs`, then `Lab8b_operating_a_model.ipynb`.
2. Work through the notebook from top to bottom. For every step: read the text, click the grey
   code cell, press **Shift + Enter**, and compare what appears with **You should see** in this guide.

Each step below gives the code (the same as in the notebook), **Why** you run it, what **You should
see**, and what to **Notice**. Small differences in the last decimal place are normal. A different
number, a missing table or a red error message is not: see *If something goes wrong* at the end.

The **Your turn** boxes are short exercises. They do not block you: the notebook runs to the end
even if you skip them. Their answers are at the end of this guide.

## Contents

- Part 0 — Set up (3 min)
- Part 1 — Give the service a memory (12 min)
- Part 2 — Read the log: twelve weeks of use (22 min)
- Part 3 — When the results arrive (10 min)
- Part 4 — Whom do the mistakes fall on? (10 min)
- Part 5 — Running deployment labs with your own students (18 min)
- Answers to the Your-turn exercises
- If something goes wrong
- Teaching this lab to your own students

---

## Part 0 — Set up

*about 3 minutes*

Since this morning, the model has users. From now on, the question is no longer "how good is the model?" but
"how good is the model **today**?". On Day 2 you answered the first question once, with a test set. The
second has to be answered again and again, for as long as the model is used, and the test set cannot answer
it: the world moves on, and the test set stays in September.

A deployed model has no test set. It has a **log**.

**The last service of the week** is `app5_logged`. By default the notebook **starts and stops it itself**, so
*Kernel → Restart Kernel and Run All Cells…* works from top to bottom with no extra window. Only one service can
answer on port 8000 at a time: stop any service that is already running there (window 2, **Ctrl + C**) before you run all.

To start it by hand instead, in the service window (window 2 of Labs 7 and 8), change `"1"` to `"0"` in the
`LAB7_AUTOSTART` line of Step 0.1 and type:

```
source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
cd /Users/longin/ML-ToT/service
python -m uvicorn app5_logged:app --port 8000
```

Then this session needs only two windows: the notebook, and the service terminal.

> All commands in this guide are for the trainer's Mac, in the *dataanalysis* environment. `RUN_ON_MAC.md` in this
> folder is a one-page summary of how to start and stop everything by hand.

### Step 0.1 — Import the libraries and check the service

**Why.** The libraries, and the usual check that the right service is answering.

**Do.** Run this cell:

```python
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

SERVICE = Path.cwd().parent / "service"
LOGS = SERVICE / "logs"

sys.path.insert(0, str(SERVICE))
from lab_tools import API, stop_app, use_app

use_app("app5_logged")
```

**You should see.**

```text
app5_logged is answering at http://127.0.0.1:8000
```

---

## Part 1 — Give the service a memory

*about 12 minutes*

Until now the service forgot every request the moment it had answered. The lines that scrolled past in
window 2 said that *a* request had come, not what was asked or what was answered. Open `app5_logged.py`:

```python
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
```

It is the service of Lab 7 with three additions.

- **`assess`** writes one line to a file for every student it predicts for: the time, what was asked, what
  was answered. The file is `logs/predictions.jsonl`: one piece of JSON per line.
- **`log_the_refusal`** does the same for every request that the contract refuses. FastAPI calls it in the
  moment of the refusal; it notes the reasons, and then lets the usual 422 answer go out.
- **`check_key`** can ask callers for a key. It is switched off for now; Part 4 comes back to it.

Writing the lines is the work of a small module, `service_log.py`:

```python
"""The log of the risk service: one line of JSON for every student assessed, and one for every request refused.

The log holds what the model was asked and what it answered. It holds no name and no student number:
the service never receives them.
"""
import json
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

LOG = Path(__file__).parent / "logs" / "predictions.jsonl"
_one_at_a_time = threading.Lock()


def write_log(line, path=LOG):
    path.parent.mkdir(exist_ok=True)
    with _one_at_a_time, open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def accepted(endpoint, model, student, risk, flagged, when=None, number=None):
    """The log line of one student who was assessed."""
    return {"id": number or uuid4().hex[:10], "time": (when or datetime.now()).isoformat(timespec="seconds"),
            "status": 200, "endpoint": endpoint, "model": model, "risk": risk, "flagged": flagged, "student": student}


def refused(endpoint, problems, when=None, number=None):
    """The log line of one request that the contract refused."""
    return {"id": number or uuid4().hex[:10], "time": (when or datetime.now()).isoformat(timespec="seconds"),
            "status": 422, "endpoint": endpoint, "problems": problems}
```

### Step 1.1 — Send three requests and read the log

**Why.** Three requests: the student of Lab 7, the same student at the other school and without past failures,
and the same student with an impossible number of absences. Then the cell reads the log file and shows
its last three lines (without the time and the number of the line, which differ every time).

**Do.** Run this cell:

```python
student = json.loads((SERVICE / "student.json").read_text())           # the student of Lab 7
requests.post(API + "/predict", json=student)
requests.post(API + "/predict", json={**student, "school": "GP", "failures": 0})
requests.post(API + "/predict", json={**student, "absences": 120})

lines = [json.loads(line) for line in (LOGS / "predictions.jsonl").read_text().splitlines()]
for line in lines[-3:]:
    print({name: value for name, value in line.items() if name not in ("id", "time", "student")})
print("fields of an accepted line:", list(lines[-3]))
print("answers kept about the student:", len(lines[-3]["student"]))
```

**You should see.**

```text
{'status': 200, 'endpoint': '/predict', 'model': 'tuned logistic regression', 'risk': 0.932, 'flagged': True}
{'status': 200, 'endpoint': '/predict', 'model': 'tuned logistic regression', 'risk': 0.14, 'flagged': False}
{'status': 422, 'endpoint': '/predict', 'problems': ['absences: Input should be less than or equal to 100']}
fields of an accepted line: ['id', 'time', 'status', 'endpoint', 'model', 'risk', 'flagged', 'student']
answers kept about the student: 30
```

**Notice.** Two students assessed, with the risk and the flag that were answered; one request refused, with
the reason. Look at what an accepted line keeps: when, which address, **which model**, the answer, and
the 30 answers about the student. With these, every prediction the service ever made can be examined
later. And look at what is missing: a name, a student number. The service never receives them (the
contract of Lab 7 forbids unknown fields), so its log cannot leak them. That was a design decision,
taken before the first line was logged. Still, 30 answers about a person can be enough to recognise
that person in a small school. A log of predictions is personal data: it needs an owner, a place that
is not public, and a date on which it is deleted.

### Your turn 1

Send the first three students of the 12-week history (see the hint) in **one** request to
`/predict_batch`. How many lines does the log gain: one, or three? Why is that the better choice?

*Hint.* Count the lines before and after:
`len((LOGS / "predictions.jsonl").read_text().splitlines())`. Three students to send:
`[json.loads(line)["student"] for line in (LOGS / "history.jsonl").read_text().splitlines()[:3]]`.

*Answer: at the end of this guide.*

---

## Part 2 — Read the log: twelve weeks of use

*about 22 minutes*

One afternoon of requests is not enough to learn how a model lives. So the folder `logs` contains a second
file, `history.jsonl`: the log of this service over the first twelve weeks of a school year, in which the two
schools entered their classes into the register, about 130 students a week.

**This history is simulated, and you should know how.** Nobody used the service for twelve weeks. Every line
is one of the 130 test students of Days 1 and 2, drawn again and again, sent through the same contract and
the same model, and written by the same functions as the lines you have just produced. Three things were put
in on purpose, of the kind that happens to every deployed model. The program that did it, `make_history.py`,
is in the folder `service`, and its first lines say what the three things are. **Do not open it yet.** Find
them in the log first: that is the exercise, and it is the daily work of whoever operates a model.

Monitoring means asking the log the same few questions, week after week. Here are four, from the cheapest
to the most valuable.

### Step 2.1 — Question 1: is the service being used, and how much does it refuse?

**Why.** The first question needs nothing but counting: how many requests came each week, and how many of
them did the contract refuse? `pd.read_json(..., lines=True)` reads a file with one piece of JSON per
line straight into a table.

**Do.** Run this cell:

```python
history = pd.read_json(LOGS / "history.jsonl", lines=True)
history["time"] = pd.to_datetime(history["time"])
history["week"] = (history["time"] - pd.Timestamp("2026-09-07")).dt.days // 7 + 1      # week 1 starts on Monday 7 September

by_week = history.groupby("week").agg(requests=("id", "size"), refused=("status", lambda status: (status == 422).sum()))
print(len(history), "lines, from", history["time"].min().date(), "to", history["time"].max().date())
print(by_week.T)

by_week["refused"].plot.bar(color="#D97706", figsize=(8, 3), title="Refused requests per week")
plt.ylabel("requests")
plt.tight_layout()
plt.show()
```

**You should see.**

```text
1560 lines, from 2026-09-07 to 2026-11-27
week       1    2    3    4    5    6    7    8    9    10   11   12
requests  130  130  130  130  130  130  130  130  130  130  130  130
refused     1    0    2    2    1   29    1    2    2    2    1    0
```

![Output of step 2.1](img/lab8b_2_1.png)

**Notice.** 1,560 lines; 130 requests in every week. The refusals: none, one or two in a week, and 29 in
week 6. The usual one or two are what Lab 8 showed: a typing error in the register now and then. Week 6
is something else, and it would have been visible on the day it happened, to anybody who looked. A sudden
rise in refusals almost never means that the callers have all started making mistakes. It means that
something upstream has changed.

### Your turn 2

What happened in week 6? List the reasons for the refusals of that week, with the number of times
each occurs, and the days on which they happened. What would you tell the people who maintain the
register?

*Hint.* `week6 = history[(history["week"] == 6) & (history["status"] == 422)]`. Each line has a list in
`problems`; `week6["problems"].str[0]` takes its first entry. For the days: `week6["time"].dt.day_name()`.

*Answer: at the end of this guide.*

### Step 2.2 — Question 2: what is the model answering?

**Why.** The second question looks at the answers of the model, which the log has for every student: the
average risk, and the share of students who were flagged. The first four weeks serve as the picture of
"usual"; the dashed line marks it.

**Do.** Run this cell:

```python
accepted = history[history["status"] == 200].copy()
accepted["flagged"] = accepted["flagged"].astype(bool)

answers = accepted.groupby("week").agg(mean_risk=("risk", "mean"), share_flagged=("flagged", "mean"))
usual = answers.loc[1:4, "share_flagged"].mean()
print(answers.round(3).T)
print(f"share flagged in weeks 1 to 4: {usual:.3f}")

answers["share_flagged"].plot(marker="o", figsize=(8, 3), ylim=(0, 0.6), title="Share of students flagged, per week")
plt.axhline(usual, color="grey", linestyle="--")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.show()
```

**You should see.**

```text
week              1      2      3      4      5      6      7      8      9      10     11     12
mean_risk      0.211  0.186  0.185  0.213  0.203  0.185  0.203  0.167  0.263  0.284  0.266  0.254
share_flagged  0.326  0.262  0.281  0.328  0.333  0.277  0.341  0.273  0.414  0.438  0.372  0.369
share flagged in weeks 1 to 4: 0.299
```

![Output of step 2.2](img/lab8b_2_2.png)

**Notice.** For eight weeks, between 26 and 34 students in a hundred are flagged: around the 31 in a hundred
of the test set of Day 2, moving up and down as different students arrive. From week 9 the line jumps to
about 40 and stays there. Nothing was refused, no error appeared, the service ran perfectly, and yet
the model is now proposing a third more students for support than the school planned for. Either the
students have changed, or what the model is told about them has. The answers alone cannot say which.

### Step 2.3 — Question 3: what is the model being asked?

**Why.** The third question looks at the inputs. `pd.json_normalize` unpacks the 30 answers of every line into
30 columns. For each column of numbers, the cell compares its average in weeks 1 to 8 with its average
in weeks 9 to 12. The column `shift` expresses the difference in units of the column's usual spread
(its standard deviation), so that columns with different scales can be compared; the table shows the
six largest.

**Do.** Run this cell:

```python
answers_about = pd.json_normalize(accepted["student"].tolist())
answers_about["week"] = accepted["week"].values
numbers = answers_about.select_dtypes("number").columns.drop("week")

before, after = answers_about[answers_about["week"] <= 8], answers_about[answers_about["week"] >= 9]
change = pd.DataFrame({"weeks 1-8": before[numbers].mean(), "weeks 9-12": after[numbers].mean()})
change["shift"] = (change["weeks 9-12"] - change["weeks 1-8"]) / before[numbers].std()
print(change.sort_values("shift", key=abs, ascending=False).round(2).head(6))
print("share of students from the school MS:", round((before["school"] == "MS").mean(), 3), "then", round((after["school"] == "MS").mean(), 3))
```

**You should see.**

```text
            weeks 1-8  weeks 9-12  shift
absences         3.56       13.52   2.10
traveltime       1.59        1.67   0.12
Dalc             1.49        1.59   0.11
goout            3.04        3.17   0.11
age             16.90       16.97   0.06
Medu             2.57        2.63   0.05
share of students from the school MS: 0.401 then 0.404
```

**Notice.** One column stands out: `absences`. Its average went from 3.6 to 13.5, a shift of more than two
standard deviations. No other column moved by more than about a tenth of a standard deviation, which is the
ordinary difference between one group of students and the next; the share of the two schools did not
change either. This is **data drift**: the data that arrive no longer look like the data the model was
trained on. The table has found *where*. It cannot say *why*: either students now miss school four
times as often, or absences are being written down differently.

### Your turn 3

Which is it: are students missing more school, or has the way of counting changed? Look at the
values of `absences` themselves, before and after. In particular: what share of them can be divided by
4?

*Hint.* `before["absences"].dropna()` and `after["absences"].dropna()`. A whole number `n` can be divided
by 4 if `n % 4 == 0`. Printing `sorted(after["absences"].dropna().unique())` is revealing too.

*Answer: at the end of this guide.*

---

## Part 3 — When the results arrive

*about 10 minutes*

The three questions so far need no knowledge of who really failed. That is their strength: they can be asked
on the day itself. The question that matters most, "is the model still right?", has to wait until the truth
is known. For this model, that is the end of the school year. The file `outcomes.csv` holds what the school
knows then: for every line of the history, whether the student was really at risk.

### Step 3.1 — Question 4: is the model still right?

**Why.** `merge` joins each prediction of the log with what really happened, through the number of the line
(`id`). `quality` then computes, for a part of the log, the numbers of Day 2: the share flagged,
precision (of the flagged students, how many were really at risk), recall (of the students at risk, how
many were flagged), and ROC-AUC.

**Do.** Run this cell:

```python
outcomes = pd.read_csv(LOGS / "outcomes.csv")
known = accepted.merge(outcomes, on="id")


def quality(part):
    flagged, at_risk = part["flagged"], part["at_risk"] == 1
    return {"students": len(part), "share flagged": flagged.mean(), "precision": at_risk[flagged].mean(),
            "recall": flagged[at_risk].mean(), "ROC-AUC": roc_auc_score(at_risk, part["risk"])}


table = pd.DataFrame({"weeks 1-8": quality(known[known["week"] <= 8]), "weeks 9-12": quality(known[known["week"] >= 9])})
print(table.round(3))
```

**You should see.**

```text
               weeks 1-8  weeks 9-12
students        1002.000     515.000
share flagged      0.303       0.398
precision          0.293       0.273
recall             0.527       0.718
ROC-AUC            0.710       0.705
```

**Notice.** Read the last row first. ROC-AUC: 0.710, then 0.705. (Not the 0.745 of Day 2: the history draws
the test students at random, some of them many times, others never.) By the measure you used all week
to judge a model, **nothing happened**. The model ranks students about as well as before. And yet the share flagged
went from 30 to 40 in a hundred, and precision fell from 0.293 to 0.273: more students called in, a
smaller part of them rightly. (Recall rose, which is no comfort: flag everybody, and recall is 1.)
Why does ROC-AUC not see it? It only looks at the *order* of the risks, and multiplying everybody's
absences by four changes the order little. The threshold of Day 2, 0.209, is a fixed number: when
all the risks move up, more of them pass it. Two lessons. A model can stay as good at ranking and
still do its job worse, because the job is a decision at a threshold. And: monitor the number the
decision is made from. A dashboard with a reassuring ROC-AUC would have hidden this for a year.

### Your turn 4

Repair the data, not the model. Take the students of weeks 9 to 12 as they are in the log, divide
their absences by 4, and send them to the service again, in one request to `/predict_batch`. What share
is flagged now?

*Hint.* `late = accepted[accepted["week"] >= 9]["student"].tolist()` gives the dictionaries. Build corrected
copies with `{**student, "absences": student["absences"] // 4}`, taking care of the students whose
absences are unknown (`None`).

*Answer: at the end of this guide.*

### What to do when a number moves

| What you see | Likely cause | What to do |
|---|---|---|
| Refusals rise suddenly | A caller, or a program in front of it, has changed what it sends. | Read the reasons in the log. Talk to whoever maintains the caller. The model is not involved. |
| One input shifts, the others do not | The meaning or the unit of that column has changed, or a new source of data has been connected. | Find out what changed upstream. Repair the translation. **Do not retrain.** |
| Many inputs shift together, slowly | The population is changing: other students, another school, other habits. | Wait for outcomes if you can. If quality has fallen, retrain on recent data, and evaluate as on Day 2. |
| Inputs are stable, but quality falls when outcomes arrive | The relation between the answers and the outcome has changed (new exam rules, a support programme that works). | Retrain on recent data. The old data may now mislead: consider leaving them out. |
| Nothing moves | The model is doing what it did. | Nothing, except keep looking. Retraining "to be safe" replaces a model you have tested by one you have not. |

**Retraining is a new Day 2, not a button.** A retrained model is a new model: it needs its own evaluation, its
own threshold, a comparison with the model it replaces on the same recent data, and a way back if it turns
out worse. The label of Lab 7 (`student_risk.json`) and the field `model` in every log line exist for that
day: they say which model gave which answer.

**One more thing the outcomes cannot tell you.** If the support programme works, flagged students pass, and
the log will say that the model was wrong about them. A model whose predictions are acted upon changes the
outcomes it is judged by. There is no simple cure; the honest minimum is to know it, and to keep a note of
who received support.

---

## Part 4 — Whom do the mistakes fall on?

*about 10 minutes*

A model is wrong about some students; you measured how often on Day 2. A responsible operator asks one more
question: **is it wrong about everybody equally?** The log, joined with the outcomes, can answer it. The cell
below uses weeks 1 to 8, before the trouble with the absences.

### Step 4.1 — Compare the two schools

**Why.** For each school: how many of its students were really at risk, how many were flagged, and the two
kinds of error. "Passed, but flagged": of the students who passed, the share that was proposed for
support all the same. "At risk, and found": the recall, within that school.

**Do.** Run this cell:

```python
early = known[known["week"] <= 8].reset_index(drop=True)
early["school"] = [student["school"] for student in early["student"]]


def by_group(table, column):
    rows = {}
    for group, part in table.groupby(column):
        passed, at_risk = part[part["at_risk"] == 0], part[part["at_risk"] == 1]
        rows[group] = {"students": len(part), "really at risk": part["at_risk"].mean(), "flagged": part["flagged"].mean(),
                       "passed, but flagged": passed["flagged"].mean(), "at risk, and found": at_risk["flagged"].mean()}
    return pd.DataFrame(rows).T.round(3)


print(by_group(early, "school"))
```

**You should see.**

```text
    students  really at risk  flagged  passed, but flagged  at risk, and found
GP     600.0           0.060    0.200                0.177               0.556
MS     402.0           0.331    0.458                0.428               0.519
```

**Notice.** Of the students who went on to **pass**, the model flagged 18 in a hundred at the school GP, and
43 in a hundred at the school MS. A student of MS who is doing fine is more than twice as likely to be
called in as a student of GP who is doing fine. It is not an accident: the school is one of the heaviest
answers in the model (Lab 8), and with reason, since 33 in a hundred are at risk at MS against 6 at GP.
The model has learned something true about the schools and applies it to every single student of them.
Whether that is acceptable is not a question about ROC-AUC. If the flag opens the door to extra
teaching, many would say yes: more help where more is needed. If the same flag were used to decide who
may sit an exam, or who gets a scholarship, the same numbers would be a scandal. The model cannot know
what its flag is used for. The people who deploy it must.

### Your turn 5

Do the same comparison for boys and girls (`sex`), and for students who live in town and in the
country (`address`: U and R). The model gives no weight at all to `sex` and to `address` (Lab 8, Your
turn 1). Are its mistakes the same for both groups?

*Hint.* Add the columns as the cell above did for the school:
`early["sex"] = [student["sex"] for student in early["student"]]`, then `by_group(early, "sex")`.

*Answer: at the end of this guide.*

### Who may ask? A key for the service

Since Lab 8, anybody on the network can ask your service about any student. `app5_logged.py` can ask for a
key. *Try it if time allows; otherwise read it.* In window 2, stop the service, and start it again after
setting a key (any long text; in the terminal, without quotation marks):

```
export RISK_SERVICE_KEY=a-long-secret-text
python -m uvicorn app5_logged:app --port 8000
```

A caller without the key is turned away with the status code 401, "Unauthorized"; a caller who sends it in
the header `X-API-Key` is served as before:

```text
(.venv) service % curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @student.json
{"detail":"This service needs a key. Send it in the header X-API-Key."}
(.venv) service % curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -H "X-API-Key: a-long-secret-text" -d @student.json
{"risk":0.932,"flagged":true,"threshold":0.2089}
```

The register and the page for teachers would now each need the key, in their settings. To go back, close
window 2 and open a new one (the `export` is forgotten with the window), or type `unset RISK_SERVICE_KEY`.

A key like this is the least a service with personal data should have, and it is far from enough for a real
one. On a network, it travels as readable text unless the service is reached through HTTPS; one key for
everybody says nothing about *who* asked; and a key in a program's settings is found by whoever reads the
program. For a classroom this is a good place to stop. For a school, it is where the conversation with the
network administrator begins.

### A checklist before a model meets real people

| Question | Where this week answered it |
|---|---|
| Does the service check what it is sent? | the contract (Lab 7) |
| Does every wrong input get an explanation, and no prediction? | 422, and "not assessed" in the register (Labs 7, 8) |
| Does the application survive without the model? | `assess` never fails (Lab 8) |
| Do users see what the number is worth? | the sentence under the result (Lab 8) |
| Is there a log, without names, with an owner and an end date? | Part 1 of this session |
| Does somebody look at refusals, answers and inputs every week? | Part 2 |
| Is quality measured again when outcomes arrive, at the threshold that is used? | Part 3 |
| Is it known whom the mistakes fall on? | Part 4 |
| Can only those ask who should? | the key, as a beginning |
| Can a person overrule the model, and is it clear who answers for the decision? | no program can answer this one |

---

## Part 5 — Running deployment labs with your own students

*about 18 minutes*

*Discussion in groups of three or four, then in the room. No code.*

You have now done, as participants, the three deployment sessions that you will run as trainers: the
service (Lab 7), the applications (Lab 8), and this one. Use the last minutes of the day to plan how they
will work in **your** computer lab, with **your** students.

**1. The room (5 minutes, in your group).** Go through this list for the lab you teach in, and note every
point at which the answer is "no" or "I do not know".

| Needed | Why | If the answer is no |
|---|---|---|
| Python environment installed on every PC, the same on all | Labs 7 and 8 start three programs | Install once, with the offline package of this course; check with `verify_env.ipynb` |
| Students may start programs that listen on a port | `uvicorn`, `streamlit` | Ports on `127.0.0.1` need no special right; test one PC before the course |
| Two terminal windows and a browser fit on the screen | the four windows of Lab 7 | Work in pairs: one student runs the service, the other the callers |
| PCs can reach each other on the network | Lab 8, Part 3 | Do that part as a demonstration, or skip it; everything else works on one PC |
| The files survive until the next lesson | the saved model, the log | A USB stick per pair, or a shared folder; the ready-made files of the course are the fallback |
| Internet | not needed for any lab of Day 4 | (Docker is the only part that needs it) |

**2. The time (5 minutes).** Today took four and a half hours. Your students need more: they meet the terminal,
the browser's address bar and JSON for the first time. A plan that has worked: one lesson for Lab 7 Parts 0
to 2 (a service that says hello), one for Parts 3 to 5 (the model and the contract), one for Lab 8 Parts 1
and 2, one for this session. Where would you cut, if you had only two lessons?

**3. The assessment (5 minutes).** The guides of Labs 7 and 8 each propose a task marked by tests that you
run. Agree in your group on one such task for your students, and on the three tests you would run. Write
them down: they are a first draft of the assignment for Activity #12.

**4. In the room (3 minutes).** Each group names the one point of the list in step 1 that worries it most.
The trainer collects them: they are the agenda for the practical preparation at your institution.

### Step 5.1 — Stop the service

**Why.** The service stops. Its memory does not.

**Do.** Run this cell:

```python
stop_app()
print("Window 2: Ctrl + C stops the service. The log stays: service/logs/predictions.jsonl")
```

**You should see.**

```text
Window 2: Ctrl + C stops the service. The log stays: service/logs/predictions.jsonl
```

**Notice.** Open `predictions.jsonl` in your editor before you leave: your requests of this afternoon are
there, one per line. Tomorrow each team deploys its own model. Use `app5_logged.py` as the starting
point, and you will have a log from the first request on.

---

## What you did

1. **Gave the service a log**: one line per student assessed and per request refused, with the model that
   answered, and without a name.
2. **Asked the log three questions** that need no outcomes: how much is refused, what is answered, what
   is asked.
3. **Found two events**: a burst of refusals on one day, and a column whose meaning changed.
4. **Measured quality again** when the outcomes arrived, and saw that ROC-AUC had not noticed.
5. **Repaired the data** and left the model alone.
6. **Checked whom the mistakes fall on**, by school, sex and address.

Six rules to take away:

- A deployed model has no test set. It has a log: start it with the first request.
- Monitor in this order: refusals, answers, inputs, and quality when outcomes arrive.
- Watch the number the decision is made from. A stable ROC-AUC can hide a decision that has gone wrong.
- Drift is a question, not a verdict. Find what changed before you change the model.
- Retraining is a new Day 2: evaluate, choose the threshold, compare with the old model, keep a way back.
- Leaving a column out does not make a model fair. Measure the mistakes group by group.

**Check your understanding** (discuss with your neighbour):

1. On the Wednesday of week 6, 27 requests were refused. Without a contract they would have been
   accepted. Which of the four questions of this session would then have shown that something was
   wrong?
2. A colleague monitors a deployed model by computing its ROC-AUC every month on the test set of the
   day it was built. What does that number tell him?
3. The outcomes of this model arrive once a year. What can be monitored in the meantime, and what
   cannot?
4. After the change in the register, somebody proposes to retrain the model on weeks 9 to 12. Give two
   reasons against it.
5. The flag is used to offer extra lessons. Next year the ministry wants to use the same model to decide
   who repeats the year. What has to be checked again, and who should decide?

---

## Answers to the Your-turn exercises

### Your turn 1

```python
three = [json.loads(line)["student"] for line in (LOGS / "history.jsonl").read_text().splitlines()[:3]]
before = len((LOGS / "predictions.jsonl").read_text().splitlines())
answer = requests.post(API + "/predict_batch", json=three)
after = len((LOGS / "predictions.jsonl").read_text().splitlines())
print("status", answer.status_code, "| lines added:", after - before)
```

Output:

```text
status 200 | lines added: 3
```

Three lines: one for each student, not one for the request. The log is kept for questions about
the model ("what was this student told?", "how many were flagged this week?"), and those are questions
about students. A log with one line per request would have to be taken apart again before every
analysis. Decide what a log is for before you decide what goes into a line.

### Your turn 2

```python
week6 = history[(history["week"] == 6) & (history["status"] == 422)]
print(week6["problems"].str[0].value_counts().to_string())
print(week6.groupby(week6["time"].dt.day_name())["id"].size().to_string())
```

Output:

```text
problems
higher: Input should be 'yes' or 'no'                  27
absences: Input should be less than or equal to 100     2
time
Friday        1
Monday        1
Wednesday    27
```

27 of the 29 refusals have the same reason, `higher: Input should be 'yes' or 'no'`, and all 27
came on the Wednesday. For one day, something sent a value for `higher` that was neither "yes" nor "no";
on Thursday it was over. (It was "Yes" and "No", with a capital letter: a new version of the register,
put right the next day. The log of refusals does not keep the value itself, only the reason; whether it
should is a fair question.) 27 students got no risk that day. Nobody was harmed, because the contract
refused and the register showed "not assessed". Without the contract the service would have accepted
"Yes", treated it as an unknown answer, and returned a slightly wrong risk for 27 students, and no count
of anything would have moved. Refusals are the easiest thing to monitor, and they only exist if the
service has a contract.

### Your turn 3

```python
for name, part in [("weeks 1-8", before), ("weeks 9-12", after)]:
    values = part["absences"].dropna().astype(int)
    print(f"{name}: share that can be divided by 4: {(values % 4 == 0).mean():.2f} | values: {[int(value) for value in sorted(values.unique())[:9]]} ...")
```

Output:

```text
weeks 1-8: share that can be divided by 4: 0.63 | values: [0, 1, 2, 3, 4, 5, 6, 8, 9] ...
weeks 9-12: share that can be divided by 4: 1.00 | values: [0, 4, 8, 12, 16, 20, 24, 32, 36] ...
```

From week 9 on, **every** value can be divided by 4: 0, 4, 8, 12, 16. Students do not miss school
in fours. The way of counting has changed: since week 9 the register counts every missed lesson, where
it used to count missed days, and at these schools a day has four lessons. For the register this was an
improvement. For the model it changed the meaning of a column: it learned, on Day 2, what "12 absences"
says about a student when absences are days. Nobody told the model, and nobody thought of telling it,
because nobody who changed the register knew that a model was reading that column. This is the most
common way for a deployed model to go wrong: not a bug, not an attack, but an improvement somewhere
else.

### Your turn 4

```python
late = accepted[accepted["week"] >= 9]["student"].tolist()
corrected = [{**student, "absences": None if pd.isna(student["absences"]) else int(student["absences"]) // 4}
             for student in late]
answer = requests.post(API + "/predict_batch", json=corrected)
flagged_now = sum(one["flagged"] for one in answer.json())
print(f"status {answer.status_code}: {len(corrected)} students, share flagged {flagged_now / len(corrected):.3f}")
```

Output:

```text
status 200: 515 students, share flagged 0.307
```

With the absences counted in days again, the share flagged is back near 30 in a hundred, where
it was in weeks 1 to 8. The model was never broken. This is the reason not to answer every drift with
"retrain": a model retrained on the new numbers would have learned the new way of counting, and the
next change of the register would have broken it again, silently. The right repair was one line in
`to_contract` (Lab 8), the place that translates between the register and the model, and a word with
the people who maintain the register. Retraining is the answer when the *world* has changed, not when
the *plumbing* has.

### Your turn 5

```python
for column in ["sex", "address"]:
    early[column] = [student[column] for student in early["student"]]
    print(by_group(early, column)[["students", "really at risk", "passed, but flagged"]], "\n")
```

Output:

```text
   students  really at risk  passed, but flagged
F     619.0           0.153                0.208
M     383.0           0.193                0.343 

   students  really at risk  passed, but flagged
R     302.0           0.258                0.438
U     700.0           0.130                0.192 
```

No. Among the students who passed, 34 boys in a hundred are flagged against 21 girls, and 44
students from the country against 19 from town, although the model does not use either answer.
It does not need to. Students from the country go more often to the school MS, and the model uses the
school; other answers it uses are spread unevenly between boys and girls. **Leaving a column out of a
model does not make the model blind to it.** This is why "we do not use gender" is not an answer to
the question of fairness, and why the check has to be done on the outcomes, group by group, as you have
just done. For a model that touches people, this table belongs in the report next to the confusion
matrix.

---

## If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `RuntimeError: The service 'app5_logged' is not answering` | The service is not running, or an earlier one (`app4_batch`) still is. | Read the last lines of the message: they give the command to type in window 2. Then run the cell again. When you use Run All, the usual cause is a service still running on port 8000 from an earlier session: press **Ctrl + C** in its window, or close it, and run again. |
| `FileNotFoundError: ... predictions.jsonl` | The service has not written a line yet: no request has reached `app5_logged`. | Check Step 0.1, then run Step 1.1 again. |
| `FileNotFoundError: ... history.jsonl` | The simulated history is missing from `service/logs`. | Create it (the service may keep running): in a terminal, `cd /Users/longin/ML-ToT/service` and `python make_history.py`. |
| The numbers of Step 1.1 or Your turn 1 are right, but the log has more lines than you expect | The log is never emptied: every run of a cell adds lines. | Nothing. The cells only look at the last lines. |
| Every request is answered with 401 | The service was started with a key (Part 4) and the notebook sends none. | Close window 2, open a new terminal, and start the service without `export RISK_SERVICE_KEY=...`. |
| `NameError: name '...' is not defined` | A cell further up has not been run in this session (for example after restarting the kernel). | Click the cell with the error, then choose **Run → Run All Above Selected Cell**, and run the cell again. |
| `FileNotFoundError` mentioning `student_raw.csv` | The notebook was not opened from `/Users/longin/ML-ToT/labs`, so its folder is not `labs`. | Open the notebook from that folder, as shown at the top of this guide, and run the cell again. |
| `ModuleNotFoundError` | The notebook is not using the **dataanalysis** kernel. | Choose **dataanalysis (3.13.1)** as the kernel (top right of the notebook), restart the kernel and run the cell again. In a terminal that runs a service, the environment must be active: `source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate`. |
| A number differs from this guide in more than the last digit | A cell was run twice or out of order, so a variable no longer holds what the text assumes. | Choose **Kernel → Restart Kernel…** and run the cells again from the top. Running a cell twice adds lines to your own log, which does no harm. (To run the whole notebook in one go: stop any service in window 2 with **Ctrl + C**, then choose **Kernel → Restart Kernel and Run All Cells…**. The notebook starts and stops the service itself, unless you set `LAB7_AUTOSTART` to `"0"`.) |
| The cell number stays `[*]` for a long time | The cell is still running. | Wait. No cell in this lab takes more than a few seconds; if it does, choose **Kernel → Interrupt Kernel** and run it again. |

---

## Teaching this lab to your own students

Courses in machine learning usually end at the test score, and students leave believing that a model,
once evaluated, is finished. This session exists to break that belief with their own hands. It works
because the log contains a real surprise (Step 3.1): the measure they trusted all week sees nothing.
Do not announce it. Let them find it.

**Mistakes you will see, and what to say**

| What students do | Why they do it | What works |
|---|---|---|
| Log nothing, or only errors | A log is "for debugging". | Ask: a parent complains in March about a flag given in October. What can you tell them? |
| Log everything, with names | More data seems safer. | Who can read the file? When is it deleted? The service of Lab 7 cannot even receive a name: why was that a good idea? |
| Monitor only accuracy | It is the number they know. | Step 3.1. And: when do the labels arrive? What do you watch until then? |
| See drift, retrain | Retraining feels like maintenance. | Your turn 4: the model was never broken. Find the cause first. |
| Retrain and replace, without comparing | The new model "has more data". | A new model is an untested model. Same evaluation, same threshold question, old and new on the same recent data. |
| Declare the model fair because a column was left out | It sounds like the definition of fair. | Your turn 5: `address` has no weight, and the mistakes still differ. Measure, do not assume. |
| Treat the simulated history as real | It looks real. | Say it again at the end: the events were put in by hand. What students should take away is the four questions, not these numbers. |

**Running the session with a class**

- Tell them at the start that the history is simulated and that three things are hidden in it, and
  forbid `make_history.py` until Part 3. Students enjoy the hunt, and those who peek spoil only their own.
- Give Part 2 the most time. After Step 2.3 (the jump in week 9), stop and collect guesses on the board
  before anybody runs Step 2.4: "more students at risk this term", "the model is getting old", "a bug".
  Then let the data decide.
- Step 3.1 is the turning point. Ask the room to predict the ROC-AUC of weeks 9 to 12 before they run
  the cell. Almost everybody says "lower".
- Part 4 can become a long discussion, and should. If time is short, shorten Part 5, which can also be
  given as homework for the evening.
- The key (Part 4) is optional and needs a restart of the service. Do it as a demonstration unless the
  room is ahead of time.
- With your own students, replace the simulated history by the real log of their own service: have each
  pair send requests to another pair's service for a week, with one "change in the register" that you
  arrange in secret.

**An assessment idea.** Give students a log of a few thousand lines with one hidden change (you can make
it with a copy of `make_history.py`: another column, another week) and the outcomes. Ask for one page:
what changed, in which week, how they found it, and what they recommend, with the evidence. Mark the
reasoning, not the tools: a correct "do not retrain, repair the unit" with two supporting tables is a
full answer.

**Link to the rest of the week.** Tomorrow each team deploys its own model, as a page or as a column
(Lab 8). Ask every team to include, in its five-minute presentation, one sentence on each of the last
three rows of the checklist: who may ask, whom the mistakes fall on, and who answers for the decision.
