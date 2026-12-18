# Lab 7 — Serving a model as a REST API: step-by-step guide

Day 4, 10:45–12:30 · about 105 minutes · notebook: `Lab7_serving_a_model.ipynb`

**Goal.** Take the final model of Day 2 out of the notebook: save it to a file, load it in a small web service
built with FastAPI, give the service an input contract and clear error messages, and test it from the
browser, the command line and Python.

**Before you start.** Pre-learning video 7 (REST APIs and FastAPI). The file `results/lab4_final_model.json` (it is
included ready-made).

**What this lab produces.** A running web service that answers the question "is this student at risk?" for any program that
can send a web request, and the files `student_risk.joblib` and `student_risk.json` in `service/models`.

## How to use this guide

1. Open a **terminal** and type:
   ```
   source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
   cd /Users/longin/ML-ToT
   jupyter lab
   ```
2. In JupyterLab, double-click `labs` in the file list on the left, then `Lab7_serving_a_model.ipynb`.
3. Work through the notebook from top to bottom. For every step: read the text, click the grey
   code cell, press **Shift + Enter**, and compare what appears with **You should see** in this guide.

Each step below gives the code (the same as in the notebook), **Why** you run it, what **You should
see**, and what to **Notice**. Small differences in the last decimal place are normal. A different
number, a missing table or a red error message is not: see *If something goes wrong* at the end.

The **Your turn** boxes are short exercises. They do not block you: the notebook runs to the end
even if you skip them. Their answers are at the end of this guide.

## Contents

- Part 0 — Set up (5 min)
- Part 1 — Save the model so that another program can use it (20 min)
- Part 2 — A first web service (20 min)
- Part 3 — The model behind an address (20 min)
- Part 4 — An input contract, and errors that help (25 min)
- Part 5 — Test it, extend it, stop it (15 min)
- Answers to the Your-turn exercises
- If something goes wrong
- Teaching this lab to your own students

---

## Part 0 — Set up

*about 5 minutes*

For three days the model has lived in a notebook. Only you can use it there, only while the notebook is open,
and only by running cells. Today it becomes a **service**: a program that runs by itself, waits for requests,
and answers them. Any other program can then use the model without knowing anything about Python or
scikit-learn: a web page, a spreadsheet, the school's student-management system.

**This lab uses four windows.** Keep them side by side.

| Window | What it is | What you do there |
|---|---|---|
| 1 | JupyterLab, with this notebook | run cells, as in every lab |
| 2 | the **service window**: a terminal, in the folder `/Users/longin/ML-ToT/service` | start and stop the service; it shows the service's log |
| 3 | a web browser | look at the service |
| 4 | the **command window**: a second terminal, also in the folder `/Users/longin/ML-ToT/service` | type commands that talk to the service |

You open windows 2, 3 and 4 in Part 2, when they are first needed.

The service itself is ordinary Python, in the folder `service`, next to `labs` and `data`. Its files are
ready-made. You will read them, run them, and change them.

**One difference from the other labs.** Parts 2, 3, 4 and 5 each need a service on port 8000, and the first cell of
each part checks that the right one is answering. There are two ways to work, and you choose one:

- **Run All (the default).** The notebook starts and stops the services itself, so *Kernel → Restart Kernel and Run
  All Cells…* works from the first cell to the last, with no extra window. Use this to check that everything
  runs, or to see the results quickly. Only one service can answer on port 8000 at a time, so **stop any service
  that is already running there** (window 2, **Ctrl + C**) before you run all.
- **By hand, with the windows.** In the code cell of Step 0.1, change `"1"` to `"0"` in the line
  `os.environ.setdefault("LAB7_AUTOSTART", "1")`. Then you start each service yourself in window 2, as the steps below describe, and the
  first cell of each part only checks it. Work cell by cell with this guide open: about half of this lab
  happens outside the notebook, and those steps are only described here. This is the way to learn how a
  service is started, read and stopped.

> All commands in this guide are for the trainer's Mac, in the *dataanalysis* environment. `RUN_ON_MAC.md` in this
> folder is a one-page summary of how to start and stop everything by hand.

### Step 0.1 — Import the libraries and find the folders

**Why.** Two new libraries. `joblib` writes Python objects, such as a fitted pipeline, to a file. `requests`
sends web requests from Python: with it, this notebook plays the part of "another program" that uses the
service. `lab_tools` is a small helper in the service folder; its function `use_app` checks that the
right service is running before a cell tries to talk to it.

**Do.** Run this cell:

```python
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)

DATA = Path.cwd().parent / "data"
RESULTS = Path.cwd().parent / "results"
SERVICE = Path.cwd().parent / "service"
MODELS = SERVICE / "models"
RANDOM_STATE = 42

sys.path.insert(0, str(SERVICE))
from lab_tools import API, stop_app, use_app

print("Service folder found:", (SERVICE / "app1_hello.py").exists())
print("Final model of Day 2 found:", (RESULTS / "lab4_final_model.json").exists())
print("The service will be at:", API)
```

**You should see.**

```text
Service folder found: True
Final model of Day 2 found: True
The service will be at: http://127.0.0.1:8000
```

**Notice.** The address `http://127.0.0.1:8000` will come back all morning. `127.0.0.1` means "this computer";
it is also called `localhost`. `8000` is the **port**, the door of this computer at which the service
listens. Nothing in this lab leaves your laptop, and no internet connection is needed.

---

## Part 1 — Save the model so that another program can use it

*about 20 minutes*

A fitted model exists in the memory of one running notebook. When the notebook is closed, it is gone. The
first step of every deployment is to write it to a **file**, and the second is to prove that the file is
enough: that a program which has never seen the training data can load it and predict.

### Step 1.1 — Rebuild the final model of Day 2

**Why.** `lab4_final_model.json` is the record written at the end of Day 2: the model, its settings and its
threshold. This cell rebuilds exactly that model, the preparation of Lab 1 followed by the tuned logistic
regression, and fits it on the 519 training students. The last two lines check that it is the same
model, by repeating the test of Lab 4.

**Do.** Run this cell:

```python
clean = pd.read_csv(DATA / "student" / "student_clean.csv")
X = clean.drop(columns=["G1", "G2", "G3", "passed"])
X_train, X_test, passed_train, passed_test = train_test_split(
    X, clean["passed"], test_size=0.2, stratify=clean["passed"], random_state=RANDOM_STATE)      # as on Days 1 and 2
y_train, y_test = 1 - passed_train, 1 - passed_test                                            # 1 = at risk

final = json.loads((RESULTS / "lab4_final_model.json").read_text())

preprocess = ColumnTransformer([
    ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
     make_column_selector(dtype_include="number")),
    ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
     make_column_selector(dtype_exclude="number")),
])
pipeline = Pipeline([("preprocess", preprocess),
                     ("model", LogisticRegression(random_state=RANDOM_STATE, **final["settings"]))])
pipeline.fit(X_train, y_train)

risk_test = pipeline.predict_proba(X_test)[:, 1]
print(f"model: {final['model']}, threshold {final['threshold']}")
print(f"test ROC-AUC {roc_auc_score(y_test, risk_test):.3f}, flagged {(risk_test >= final['threshold']).sum()} of {len(X_test)}")
```

**You should see.**

```text
model: tuned logistic regression, threshold 0.2089
test ROC-AUC 0.745, flagged 40 of 130
```

**Notice.** Test ROC-AUC 0.745 and 40 students flagged: the numbers at the end of Lab 4. It is the same
model. Notice what `pipeline` contains: the imputers, the scaler, the encoder *and* the logistic
regression, all fitted. That matters now. A service receives raw values, an age, a school, a number of
absences, and the pipeline does everything that has to happen to them. If you had saved only the
logistic regression, the service would have to repeat the preparation by hand, and sooner or later it
would do it differently.

### Step 1.2 — Save the pipeline, and a description of it

**Why.** `joblib.dump` writes the whole fitted pipeline to one file. Next to it we write a small text file
with what a future user of the model file must know and cannot see by looking at it: which model this
is, the **threshold**, the **version of scikit-learn** it was made with, and the names of the columns
it expects.

**Do.** Run this cell:

```python
MODELS.mkdir(exist_ok=True)
joblib.dump(pipeline, MODELS / "student_risk.joblib")

info = {"model": final["model"], "threshold": final["threshold"],
        "scikit-learn": sklearn.__version__, "trained on": f"{len(X_train)} students",
        "columns": list(X.columns)}
(MODELS / "student_risk.json").write_text(json.dumps(info, indent=2))

for path in sorted(MODELS.glob("student_risk.*")):
    print(f"{path.name:22s} {path.stat().st_size / 1024:5.1f} KB")
```

**You should see.**

```text
student_risk.joblib      9.0 KB
student_risk.json        0.6 KB
```

**Notice.** Two files, both small. The `.joblib` file is the model; the `.json` file is its label. Three
things about the `.joblib` file. It can only be read by Python, with scikit-learn installed. It should
be loaded with the **same version** of scikit-learn that wrote it: another version may refuse it or,
worse, load it and predict differently. That is why the version is on the label, and why the course
fixed every version in `requirements.txt`. And it must come from a source you trust: loading such a
file can run any code that was put inside it. Never load a model file that a stranger sent you.

### Step 1.3 — Write one student to a file

**Why.** To try a service we need something to send. This cell takes one student of the test set, the one
with the highest risk, and writes him or her to a file in the format that web services speak: **JSON**,
names and values in braces. `as_record` turns a row of the table into ordinary Python values, with
`None` where a value is missing.

**Do.** Run this cell:

```python
def as_record(row):
    """One row of the table as a plain dictionary: whole numbers, text, and None for a missing value."""
    return {name: (None if pd.isna(value) else value if isinstance(value, str) else int(value))
            for name, value in row.items()}


highest = int(np.argmax(risk_test))                    # the test student with the highest risk
student = as_record(X_test.iloc[highest])
(SERVICE / "student.json").write_text(json.dumps(student, indent=1))

print(json.dumps(student))
print(f"risk given by the pipeline in this notebook: {risk_test[highest]:.3f}")
```

**You should see.**

```text
{"school": "MS", "sex": "M", "age": 19, "address": "U", "famsize": "GT3", "Pstatus": "T", "Medu": 2, "Fedu": 1, "Mjob": "at_home", "Fjob": "other", "reason": "course", "guardian": "other", "traveltime": 2, "studytime": 1, "failures": 3, "schoolsup": "no", "famsup": "no", "paid": "no", "activities": "yes", "nursery": "no", "higher": "no", "internet": "yes", "romantic": "yes", "famrel": 4, "freetime": 4, "goout": 3, "Dalc": 1, "Walc": 3, "health": 5, "absences": 4}
risk given by the pipeline in this notebook: 0.932
```

**Notice.** This is what a request to the service will look like: 30 names with their values, as text.
Anything that can produce such a text can use the model: a web form, a mobile app, a program in Java.
The risk of this student in the notebook is 0.932. Remember the number; the service must give the same
one.

### Step 1.4 — Prove that the file is enough: predict in a new Python process

**Why.** The six lines in `program` are a complete, separate Python program. `subprocess.run` starts a
**new** Python, which knows nothing of this notebook: no `pipeline`, no training data, no `X_test`. It
has only the three files in the service folder. If it can predict, the files are enough.

**Do.** Run this cell:

```python
program = '''
import json, joblib, pandas as pd
pipeline = joblib.load("models/student_risk.joblib")
info = json.load(open("models/student_risk.json"))
student = json.load(open("student.json"))
risk = pipeline.predict_proba(pd.DataFrame([student]))[0, 1]
print(f"risk {risk:.3f}, flagged {risk >= info['threshold']}")
'''
program = "\n".join(line.strip() for line in program.strip().splitlines())

result = subprocess.run([sys.executable, "-c", program], cwd=SERVICE, capture_output=True, text=True)
print(result.stdout + result.stderr)
```

**You should see.**

```text
risk 0.932, flagged True
```

**Notice.** The new process prints a risk of 0.932, the number from the notebook, and flags the student.
The model has left the notebook. These six lines are also, in essence, the whole of a deployment: load
once, receive a student, call `predict_proba`, compare with the threshold, answer. Everything else in
this lab is about doing that *on request*, for callers you do not control.

### Model files: what to know

| Format | For | Remember |
|---|---|---|
| `.joblib` (or `.pkl`) | scikit-learn models and pipelines | Python only; same library versions to load; only from a trusted source |
| `.keras` | Keras models (Lab 5) | the current Keras format: layers, weights and training settings in one file |
| `.h5` | Keras models, older projects | the previous Keras format; you will meet it in existing code and tutorials |
| ONNX | exchanging models between languages and tools | needs a conversion step; not used this week |

Whatever the format, a model file needs a label: what it predicts, from which columns, with which threshold,
trained on what, with which versions. A model file without a label is a number machine that nobody can
check.

---

## Part 2 — A first web service

*about 20 minutes*

Before the model, the smallest service that can exist. Open the file `app1_hello.py` in the folder `service`.
(In JupyterLab: go up one folder in the file list on the left, open `service`, and double-click the file. It
opens in a text editor.)

```python
"""Step 1: the smallest possible web service."""
from fastapi import FastAPI

from local_docs import use_local_docs

app = FastAPI(title="Student risk service", version="0.1", docs_url=None, redoc_url=None)
use_local_docs(app)                 # the /docs page works without internet


@app.get("/")
def home():
    return {"service": app.title, "version": app.version, "message": "The service is running."}


@app.get("/health")
def health():
    return {"status": "ok"}
```

Read it from the top. `FastAPI(...)` creates the service. Each function below it is one **address** of the
service, an *endpoint*: the line starting with `@app.get` says at which address the function answers, and
whatever the function returns is sent back to the caller, as JSON. `use_local_docs` belongs to this course:
it makes the documentation page, which you will see in a moment, work without internet.

**Start the service.** Open a new **terminal** (window 2) and type:

```
source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
cd /Users/longin/ML-ToT/service
python -m uvicorn app1_hello:app --port 8000
```

`uvicorn` is the program that receives the web requests and hands them to your functions. `app1_hello:app`
means: in the file `app1_hello.py`, the object called `app`. You should see:

```text
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

The prompt does not come back: the service is running and waiting. **Leave this window open.** To stop the
service later, click in the window and press **Ctrl + C**.

**Look at it in the browser** (window 3). Type each address into the address bar:

| Address | You should see |
|---|---|
| `http://127.0.0.1:8000/` | `{"service":"Student risk service","version":"0.1","message":"The service is running."}` |
| `http://127.0.0.1:8000/health` | `{"status":"ok"}` |
| `http://127.0.0.1:8000/docs` | the page below |

![The documentation page of the first service](img/lab7_docs_app1.png)

The page at `/docs` was not written by anybody. FastAPI built it from your code: one line for each endpoint.
Click on **GET /health**, then **Try it out**, then **Execute**: the page sends the request and shows the
answer. This page is called the *Swagger UI*. It is the documentation of your service, always up to date,
and a testing tool at the same time.

Now look at window 2. Every request has left a line (you will see more of them, one for each page you opened):

```text
INFO:     127.0.0.1:50000 - "GET / HTTP/1.1" 200 OK
INFO:     127.0.0.1:50000 - "GET /health HTTP/1.1" 200 OK
```

**The same from the command line.** A browser is one kind of caller. Another is `curl`, a small program
that sends a web request and prints the answer; it comes with macOS.

The service window is busy: it belongs to the service for as long as the service runs. So open a **second
terminal**, the command window (window 4), and type the same two lines as before:

```
source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
cd /Users/longin/ML-ToT/service
```

**Check the prompt.** It must now read `(.venv) ... service %`: the environment name in brackets, then your user and computer name, then the folder `service`. A new terminal always starts
somewhere else, in your own folder (`/Users/your name`), and several commands of this lab only work from
the service folder, because they read files that are there (`student.json`, `test_service.py`). Leave this
window open as well; you need it again in Parts 3, 4 and 5.

Now ask the service, from the command window:

```text
(.venv) service % curl http://127.0.0.1:8000/
{"service":"Student risk service","version":"0.1","message":"The service is running."}
(.venv) service % curl http://127.0.0.1:8000/health
{"status":"ok"}
```

Three callers, a browser, a documentation page and a command, have now asked the same service the same
question and received the same answer. The fourth caller is this notebook.

### Step 2.1 — Check that the first service is running

**Why.** From here on, the cells of this notebook talk to the service. `use_app` checks that the service
this part needs is the one that is answering. If it is not, the cell stops and tells you what to type
in window 2.

**Do.** Run this cell:

```python
use_app("app1_hello")
```

**You should see.**

```text
app1_hello is answering at http://127.0.0.1:8000
```

**Notice.** If you see an error here, read its last lines: they contain the exact command. This check
returns at the start of every part, because every part uses a different service on the same port.

### Step 2.2 — Send a request from Python

**Why.** `requests.get` does what the browser did: it sends a **GET** request to an address and waits for
the answer. An answer has three parts worth knowing: a **status code** (a number that says how it
went), **headers** (information about the answer, for example its format) and a **body** (the answer
itself).

**Do.** Run this cell:

```python
answer = requests.get(API + "/health")

print("status code: ", answer.status_code)
print("content type:", answer.headers["content-type"])
print("body as text:", answer.text)
print("body as a Python dictionary:", answer.json())
```

**You should see.**

```text
status code:  200
content type: application/json
body as text: {"status":"ok"}
body as a Python dictionary: {'status': 'ok'}
```

**Notice.** Status code **200** means "OK". The content type says that the body is JSON, and `answer.json()`
turns it into a Python dictionary. This is all there is to a web API: a program sends a request to an
address, and gets back a status code and some JSON. The caller does not know, and does not need to
know, that the service is written in Python.

### Your turn 1

Ask the service for an address it does not have, `/students`. Print the status code and the
body. What does the service do when it is asked something it does not know?

*Hint.* `answer = requests.get(API + "/students")`, then print `answer.status_code` and `answer.json()`.

*Answer: at the end of this guide.*

---

## Part 3 — The model behind an address

*about 20 minutes*

Now the model. Open `app2_predict.py`:

```python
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
```

Three things are new. The two lines after `MODELS` load the model file and its label **once, when the service
starts**, and not at every request: loading takes time, predicting takes almost none. The endpoint uses
`@app.post`: a **POST** request carries data with it, here the student. And the function `predict` is the
six-line program of Step 1.4, written as an endpoint: it receives a student as a dictionary, makes a
one-row table of it, asks the pipeline for the risk, and returns the risk, the flag and the threshold.

**Change the service.** In window 2, press **Ctrl + C** to stop the first service, then type:

```
python -m uvicorn app2_predict:app --port 8000
```

**Send it the student of Step 1.3**, from the command window (window 4). Look at the prompt first: it must
read `(.venv) service %`.

```text
(.venv) service % curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @student.json
{"risk":0.932,"flagged":true,"threshold":0.2089}
```

`-X POST` chooses the kind of request, `-H` says that the data are JSON, and `-d @student.json` sends the
content of the file `student.json`. The answer: the risk, 0.932, the number the notebook gave.

`curl` looks for `student.json` **in the folder the prompt is in**. If the answer is
`curl: Failed to open student.json`, the command window is in another folder: type `cd /Users/longin/ML-ToT/service`
and repeat the command (the **↑** key brings it back).

### Step 3.1 — Check that the second service is running

**Why.** The same check as before, now for the service with the model.

**Do.** Run this cell:

```python
use_app("app2_predict")
```

**You should see.**

```text
app2_predict is answering at http://127.0.0.1:8000
```

### Step 3.2 — Ask the service for a prediction

**Why.** `requests.post(..., json=student)` sends the dictionary of Step 1.3 as JSON, as `curl` did with the
file. Then the same for the first student of the test set.

**Do.** Run this cell:

```python
answer = requests.post(API + "/predict", json=student)
print(answer.status_code, answer.json())

other = as_record(X_test.iloc[0])                      # another student of the test set
answer = requests.post(API + "/predict", json=other)
print(answer.status_code, answer.json(), "| risk in this notebook:", round(float(risk_test[0]), 3))
```

**You should see.**

```text
200 {'risk': 0.932, 'flagged': True, 'threshold': 0.2089}
200 {'risk': 0.034, 'flagged': False, 'threshold': 0.2089} | risk in this notebook: 0.034
```

**Notice.** The service gives 0.932 for the first student and 0.034 for the second, the risks the notebook
gives. The model is now usable by any program on this computer and, with one more setting, by any
computer on the school's network. It looks finished. It is not.

### Step 3.3 — Send it what it should refuse

**Why.** A service is used by people and programs you do not control. Sooner or later one of them sends
something wrong: a typing error, a field forgotten, a value in the wrong unit. This cell sends five
kinds of wrong input, all variations of the low-risk student, and writes down how the service reacts.
`{**other, "failures": 30}` means: the student `other`, with `failures` replaced by 30.

**Before you run it:** two of these inputs make the service fail, on purpose. The service window
(window 2) will fill with two long error reports. That is what this step is meant to show; nothing is
wrong with your computer, and the service keeps running.

**Do.** Run this cell:

```python
def try_inputs(inputs):
    """Send each input to /predict; show the status code and the answer."""
    rows = []
    for what, data in inputs.items():
        answer = requests.post(API + "/predict", json=data)
        if answer.status_code == 200:
            said = answer.json()
        elif answer.status_code == 422:
            said = "; ".join(f"{problem['loc'][-1]}: {problem['msg']}" for problem in answer.json()["detail"])
        else:
            said = answer.text
        rows.append({"what was sent": what, "status": answer.status_code, "the service answered": said})
    return pd.DataFrame(rows)


without_failures = {name: value for name, value in other.items() if name != "failures"}
wrong_inputs = {
    "a correct student": other,
    "failures = 30 (the scale ends at 3)": {**other, "failures": 30},
    "school = 'XYZ' (no such school)": {**other, "school": "XYZ"},
    "age = 'fifteen'": {**other, "age": "fifteen"},
    "the field 'failures' left out": without_failures,
    "an extra field, shoe_size": {**other, "shoe_size": 43},
}
try_inputs(wrong_inputs)
```

**You should see.**

```text
                         what was sent  status                                    the service answered
0                    a correct student     200  {'risk': 0.034, 'flagged': False, 'threshold': 0.2089}
1  failures = 30 (the scale ends at 3)     200     {'risk': 1.0, 'flagged': True, 'threshold': 0.2089}
2      school = 'XYZ' (no such school)     200  {'risk': 0.053, 'flagged': False, 'threshold': 0.2089}
3                      age = 'fifteen'     500                                   Internal Server Error
4        the field 'failures' left out     500                                   Internal Server Error
5            an extra field, shoe_size     200  {'risk': 0.034, 'flagged': False, 'threshold': 0.2089}
```

**Notice.** Read the table line by line; each is a different way of failing. **failures = 30**: status 200,
and a risk close to 1. The value is impossible, and the service turned it into a confident prediction.
**school = 'XYZ'**: status 200 and a risk, slightly different from the correct one. The pipeline
quietly ignored a school it does not know. **shoe_size**: status 200; the extra field was thrown away
without a word, so a caller who mistypes a field name will never find out. **age = 'fifteen'** and the
**missing field**: status 500, "Internal Server Error". The service broke, and the caller is told
nothing about what was wrong with the request. Three silent wrong answers and two unhelpful crashes.
The silent ones are worse: nobody will ever notice them.

**What the service window shows after Step 3.3.** Look at window 2. For each of the two requests that got a
500, the service has written an error report of about a hundred lines, a *traceback*. It looks alarming, and
it is exactly what should happen: the service met an input it could not handle, answered the caller with
"Internal Server Error", and wrote down for its operator what went wrong. It did not stop; the line after
each report shows it answering the next request.

A traceback is read **from the bottom**. The last lines name the problem. The lines above them are the path
through the code that led there; almost all of them are inside libraries, and only one is yours. Shortened to
the lines that matter, the two reports are:

```text
INFO:     127.0.0.1:50000 - "POST /predict HTTP/1.1" 500 Internal Server Error
ERROR:    Exception in ASGI application
Traceback (most recent call last):
  ...
  File "/Users/longin/ML-ToT/service\app2_predict.py", line 27, in predict
    risk = float(pipeline.predict_proba(row)[0, 1])
  ...
ValueError: Cannot use median strategy with non-numeric data:
could not convert string to float: 'fifteen'

INFO:     127.0.0.1:50000 - "POST /predict HTTP/1.1" 500 Internal Server Error
ERROR:    Exception in ASGI application
Traceback (most recent call last):
  ...
  File "/Users/longin/ML-ToT/service\app2_predict.py", line 27, in predict
    risk = float(pipeline.predict_proba(row)[0, 1])
  ...
ValueError: columns are missing: {'failures'}
```

The first says that the text `'fifteen'` arrived where a number was expected; the second, that the column
`failures` is missing. Both problems are named clearly, **in window 2**. The caller, who made the mistake and
could correct it, saw none of this: only "Internal Server Error". And both reports point to the same line of
`app2_predict.py`, the call of `predict_proba`: the wrong input travelled all the way into the model before
anything noticed. Part 4 stops it at the door, and gives the explanation to the caller.

### Your turn 2

Find two more inputs that the service answers with status 200 although they make no sense. Try
a negative number of absences and a very large one. What happens to the risk?

*Hint.* `try_inputs({"absences = -50": {**other, "absences": -50}, "absences = 500": {**other, "absences": 500}})`.

*Answer: at the end of this guide.*

---

## Part 4 — An input contract, and errors that help

*about 25 minutes*

The cure is to say exactly what the service accepts, and to refuse everything else with a message that names
the problem. FastAPI does this with a **model of the input**: a class that lists every field with its type
and its allowed values. Open `app3_validated.py`:

```python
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
```

Read the class `Student`. `school: Literal["GP", "MS"]` means: this field is required and must be one of
these two texts. `age: int = Field(ge=15, le=22)`: a whole number, greater than or equal to 15 and less than
or equal to 22. `Medu: int | None = Field(default=None, ...)`: a whole number from 0 to 4 **or nothing**;
four fields may be left empty, because the pipeline knows how to fill them in. `extra="forbid"` refuses any
field that is not in the list. The class is the **contract** between the service and its callers, written
once, in one place.

The endpoint now says `student: Student` where it said `student: dict`. That one word makes FastAPI check
every request against the contract *before* your function runs. `response_model=Prediction` does the same
for the answer. And `/health` now reports which model is loaded, or says clearly that the model file is
missing, with the status code 503, "Service Unavailable".

**Change the service.** In window 2: **Ctrl + C**, then

```
python -m uvicorn app3_validated:app --port 8000
```

**Check it from the command window** (window 4, prompt `(.venv) service %`):

```text
(.venv) service % curl http://127.0.0.1:8000/health
{"status":"ok","model":"tuned logistic regression","threshold":0.2089,"scikit-learn":"1.9.1","trained on":"519 students","columns":["school","sex","age","address","famsize","Pstatus","Medu","Fedu","Mjob","Fjob","reason","guardian","traveltime","studytime","failures","schoolsup","famsup","paid","activities","nursery","higher","internet","romantic","famrel","freetime","goout","Dalc","Walc","health","absences"]}
(.venv) service % curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @student.json
{"risk":0.932,"flagged":true,"threshold":0.2089}
```

**Look at `/docs` again** in the browser, and reload the page. Click **POST /predict**, then **Try it out**.
Replace the text in the box by the student of Step 1.3: in the notebook, select the long line that starts with
`{"school": "MS"` in the output of that step, copy it, and paste it into the box. Then click **Execute**:

![The answer of the service in the documentation page](img/lab7_docs_predict.png)

Scroll down the page to **Schemas** and open **Student**: the whole contract is there, field by field, with
the allowed values. Somebody who wants to use your service needs nothing else. You wrote the class once;
the checking, the error messages and the documentation all come from it.

### Step 4.1 — Check that the third service is running

**Why.** The check, and a first request to `/health`, which now describes the model the service has
loaded.

**Do.** Run this cell:

```python
use_app("app3_validated")
print(requests.get(API + "/health").json())
```

**You should see.**

```text
app3_validated is answering at http://127.0.0.1:8000
{'status': 'ok', 'model': 'tuned logistic regression', 'threshold': 0.2089, 'scikit-learn': '1.9.1', 'trained on': '519 students', 'columns': ['school', 'sex', 'age', 'address', 'famsize', 'Pstatus', 'Medu', 'Fedu', 'Mjob', 'Fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures', 'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences']}
```

**Notice.** The answer of `/health` is the label of Step 1.2, read from `student_risk.json`. Whoever
operates the service can ask it at any time which model it is running. On the day there are two
versions of the model, that question will matter.

### Step 4.2 — Send the same wrong inputs again

**Why.** The six inputs of Step 3.3, sent to the new service. `try_inputs` shows, for a refused input, the
name of the field and the message.

**Do.** Run this cell:

```python
try_inputs(wrong_inputs)
```

**You should see.**

```text
                         what was sent  status                                                        the service answered
0                    a correct student     200                      {'risk': 0.034, 'flagged': False, 'threshold': 0.2089}
1  failures = 30 (the scale ends at 3)     422                           failures: Input should be less than or equal to 3
2      school = 'XYZ' (no such school)     422                                        school: Input should be 'GP' or 'MS'
3                      age = 'fifteen'     422  age: Input should be a valid integer, unable to parse string as an integer
4        the field 'failures' left out     422                                                    failures: Field required
5            an extra field, shoe_size     422                                   shoe_size: Extra inputs are not permitted
```

**Notice.** The correct student still gets his or her risk. The five others are all refused with the status
code **422**, "Unprocessable Entity", and each answer names the field and says what is wrong with it:
*failures: Input should be less than or equal to 3*, *school: Input should be 'GP' or 'MS'*,
*shoe_size: Extra inputs are not permitted*. No silent wrong answer is left, and no crash. Compare the
status codes with Step 3.3: the 200s that were lies and the 500s that blamed the service have all
become 4xx, a mistake of the caller, explained to the caller. You did not write a single `if` for this.
The contract did it.

**And the service window?** Look at window 2 again. This time there is no traceback at all, only one short line
for each refused request:

```text
INFO:     127.0.0.1:50000 - "POST /predict HTTP/1.1" 422 Unprocessable Entity
```

The service was never in trouble. It read the request, compared it with the contract, and sent it back. The
explanation went to the caller, who can act on it, and the log keeps one line as a record.

### Step 4.3 — Leave out what may be left out

**Why.** A contract should be strict where it must be, and no stricter. In the raw data of Lab 1, four
columns had missing values, and the pipeline learned how to fill them in. So the contract allows these
four to be left out. This cell sends a student without them.

**Do.** Run this cell:

```python
not_everything = {name: value for name, value in other.items()
                  if name not in ["Medu", "internet", "famrel", "absences"]}
answer = requests.post(API + "/predict", json=not_everything)

print("fields sent:", len(not_everything), "of", len(other))
print(answer.status_code, answer.json())
```

**You should see.**

```text
fields sent: 26 of 30
200 {'risk': 0.038, 'flagged': False, 'threshold': 0.2089}
```

**Notice.** 26 fields are enough: status 200, and a risk close to the 0.034 of the complete student. The
imputers inside the pipeline filled the four gaps with the typical values of the training students,
exactly as they did during training. This is the pipeline of Lab 1 paying off a second time: what was
built to prevent leakage also makes the deployed model tolerant of incomplete input, in a controlled
way.

### Your turn 3

A caller makes two mistakes in one request: `failures` is 30 **and** `school` is "XYZ". Send it,
and print the status code and the complete JSON body of the answer (use `json.dumps(..., indent=1)`).
What does a program that receives this answer learn?

*Hint.* `answer = requests.post(API + "/predict", json={**other, "failures": 30, "school": "XYZ"})`, then
`print(answer.status_code)` and `print(json.dumps(answer.json(), indent=1))`.

*Answer: at the end of this guide.*

### Your turn 4

How strict is the contract about *types*? Send the age as the text `"15"`, and then as the number
`15.5`. Which is accepted, and is that what you want?

*Hint.* `try_inputs({"age = '15' (a text)": {**other, "age": "15"}, "age = 15.5": {**other, "age": 15.5}})`.

*Answer: at the end of this guide.*

---

## Part 5 — Test it, extend it, stop it

*about 15 minutes*

You have just tested the service by hand, with a table of wrong inputs. Tomorrow somebody changes a line of
the service. Who checks that the table still comes out the same? Nobody will do it by hand every time. The
checks must be a **program**.

Open `test_service.py`:

```python
"""A few automatic checks of the running service (app3_validated or app4_batch).

    python test_service.py

Run it every time the service has been changed. It needs the service to be
running on port 8000.
"""
import json
from pathlib import Path

import requests

API = "http://127.0.0.1:8000"
student = json.loads((Path(__file__).parent / "student.json").read_text())


def test_health():
    answer = requests.get(API + "/health")
    assert answer.status_code == 200 and answer.json()["status"] == "ok"


def test_a_correct_student_gets_a_risk():
    answer = requests.post(API + "/predict", json=student)
    assert answer.status_code == 200
    assert 0 <= answer.json()["risk"] <= 1


def test_the_flag_follows_the_threshold():
    result = requests.post(API + "/predict", json=student).json()
    assert result["flagged"] == (result["risk"] >= result["threshold"])


def test_an_impossible_value_is_refused():
    answer = requests.post(API + "/predict", json={**student, "failures": 30})
    assert answer.status_code == 422


def test_an_unknown_category_is_refused():
    answer = requests.post(API + "/predict", json={**student, "school": "XYZ"})
    assert answer.status_code == 422


def test_a_missing_field_is_refused():
    incomplete = {name: value for name, value in student.items() if name != "failures"}
    assert requests.post(API + "/predict", json=incomplete).status_code == 422


def test_an_unknown_value_is_accepted_where_allowed():
    answer = requests.post(API + "/predict", json={**student, "absences": None})
    assert answer.status_code == 200


if __name__ == "__main__":
    tests = [function for name, function in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print("passed ", test.__name__)
        except AssertionError:
            failed += 1
            print("FAILED ", test.__name__)
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
```

Each function sends one request and states, with `assert`, what must be true of the answer. In the command
window (window 4, prompt `(.venv) service %`), with the service of Part 4 still running:

```text
(.venv) service % python test_service.py
passed  test_a_correct_student_gets_a_risk
passed  test_a_missing_field_is_refused
passed  test_an_impossible_value_is_refused
passed  test_an_unknown_category_is_refused
passed  test_an_unknown_value_is_accepted_where_allowed
passed  test_health
passed  test_the_flag_follows_the_threshold
7 of 7 tests passed
```

Seven short functions, and from now on one command says whether the service still keeps its promises. Run
it after every change.

### Step 5.1 — Run the tests from the notebook

**Why.** The same command, started from the notebook, for those who prefer to stay here.

**Do.** Run this cell:

```python
result = subprocess.run([sys.executable, "test_service.py"], cwd=SERVICE, capture_output=True, text=True)
print(result.stdout + result.stderr)
```

**You should see.**

```text
passed  test_a_correct_student_gets_a_risk
passed  test_a_missing_field_is_refused
passed  test_an_impossible_value_is_refused
passed  test_an_unknown_category_is_refused
passed  test_an_unknown_value_is_accepted_where_allowed
passed  test_health
passed  test_the_flag_follows_the_threshold
7 of 7 tests passed
```

**Notice.** All seven pass. Read their names: they are a description of the service in seven lines, and they
are the wrong inputs of Step 3.3 turned into permanent guards. When you teach deployment, ask for a
test file with every service; it shows better than any report whether the student has thought about
what can go wrong.

### A task for the editor: many students in one request

A school does not ask about one student. It has a list of 500. Sending 500 requests works, but it is slow and
awkward for the caller. Add an endpoint `/predict_batch` that accepts a **list** of students and returns a
list of predictions.

Try it yourself for ten minutes, in a copy of `app3_validated.py`. What you need:

- the type of the input is `list[Student]`, and the answer is `response_model=list[Prediction]`;
- make **one** table from all the students, `pd.DataFrame([student.model_dump() for student in students])`,
  and call `predict_proba` **once**;
- start your file with `python -m uvicorn your_file_name:app --port 8000 --reload`. With `--reload`, the
  service restarts by itself every time you save the file.

A finished version is in `app4_batch.py`. It reuses everything of `app3_validated.py` and adds one endpoint:

```python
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
```

For the last two steps, run it. In window 2: **Ctrl + C**, then

```
python -m uvicorn app4_batch:app --port 8000
```

### Step 5.2 — Send several students in one request

**Why.** The first three students of the test set, as a list of dictionaries, in one POST request to the
new address.

**Do.** Run this cell:

```python
use_app("app4_batch")

three = [as_record(X_test.iloc[k]) for k in range(3)]
answer = requests.post(API + "/predict_batch", json=three)
print(answer.status_code)
for prediction in answer.json():
    print(prediction)
```

**You should see.**

```text
app4_batch is answering at http://127.0.0.1:8000
200
{'risk': 0.034, 'flagged': False, 'threshold': 0.2089}
{'risk': 0.333, 'flagged': True, 'threshold': 0.2089}
{'risk': 0.144, 'flagged': False, 'threshold': 0.2089}
```

**Notice.** One request, three predictions, in the order in which the students were sent. The contract is
checked for every student of the list: one impossible value anywhere and the whole request is refused,
with a message that says which student and which field.

### Your turn 5

Send **all 130 test students** to `/predict_batch` in one request. How many are flagged? Compare
with Step 1.1.

*Hint.* Build the list with `[as_record(X_test.iloc[k]) for k in range(len(X_test))]`, post it, and count
with `sum(prediction["flagged"] for prediction in answer.json())`.

*Answer: at the end of this guide.*

### Your turn 6

Is one request with 100 students faster than 100 requests with one student each? Measure both
with `time.perf_counter()`, using `/predict` and `/predict_batch`.

*Hint.* Take `hundred = everybody[:100]` (or build the list as in Your turn 5). Time a `for` loop that posts each
student to `/predict`, then time one post of the whole list to `/predict_batch`.

*Answer: at the end of this guide.*

### Step 5.3 — Stop the service

**Why.** A service runs until it is stopped. Stop it now, so that port 8000 is free for Lab 8.

**Do.** Run this cell:

```python
stop_app()
print("In window 2, click in the window and press Ctrl + C. The prompt comes back: the service has stopped.")
```

**You should see.**

```text
In window 2, click in the window and press Ctrl + C. The prompt comes back: the service has stopped.
```

**Notice.** After Ctrl + C, reload `http://127.0.0.1:8000/` in the browser: the page cannot be reached. The
model file is still on the disk, the code is still in the folder, and one command brings the service
back. That is the difference between a model and a service: the model is a file; the service is a
running process that somebody has to start, watch and restart. The last session of today is about
that somebody.

---

## What you did

1. **Saved** the fitted pipeline with joblib, with a label, and proved in a new Python process that the
   file is enough.
2. **Started a web service** with FastAPI and uvicorn, and called it from a browser, from `/docs`, from
   the command line and from Python.
3. **Put the model behind an address**, `/predict`, and received the same risk as in the notebook.
4. **Broke it** with wrong inputs: three silent wrong answers and two crashes.
5. **Wrote an input contract** with Pydantic, and saw every wrong input refused with a message that
   names the field.
6. **Ran automatic tests** against the running service.
7. **Sent a batch** of 130 students and found the 40 flagged students of Day 2.

Six rules to take away:

- Save the whole pipeline, not only the model. The preparation is part of the model.
- A model file needs a label: what it predicts, its threshold, its versions. Load only files you trust.
- Load the model once, when the service starts. Predict at every request.
- The service guards the door. A model accepts any number and never complains.
- A wrong input gets a 4xx answer that says what is wrong. Never a 200, never a 500.
- Check that the service gives the same predictions as the notebook, and keep the check as a test.

**Check your understanding** (discuss with your neighbour):

1. A colleague saves only the fitted logistic regression and rewrites the scaling in the service "to
   keep the file small". What can go wrong?
2. The service answers 200 with a risk of 1.0 for a student with 500 absences. Is that a fault of the
   model, or of the service?
3. What is the difference between the status codes 422 and 500, from the point of view of the caller?
4. Why is the model loaded outside the function `predict`, and not inside it?
5. The school installs a new version of scikit-learn on the server. What do you check before the
   service is started again, and how?

---

## Answers to the Your-turn exercises

### Your turn 1

```python
answer = requests.get(API + "/students")
print("status code:", answer.status_code)
print("body:", answer.json())
```

Output:

```text
status code: 404
body: {'detail': 'Not Found'}
```

Status code **404**, "Not Found", with a small JSON body that says so. The service did not crash
and did not invent an answer: it said, in a way a program can read, that the address does not exist.
The first digit of a status code tells the story. **2xx**: it worked. **4xx**: the caller made a
mistake (a wrong address, a wrong input). **5xx**: the service itself failed. A well-built service
never answers 200 when something went wrong, and never answers 5xx for a mistake of the caller. Keep
these three families in mind for Parts 3 and 4.

### Your turn 2

```python
print(try_inputs({"absences = -50": {**other, "absences": -50},
                  "absences = 500": {**other, "absences": 500}}).to_string(index=False))
```

Output:

```text
 what was sent  status                                   the service answered
absences = -50     200 {'risk': 0.003, 'flagged': False, 'threshold': 0.2089}
absences = 500     200    {'risk': 1.0, 'flagged': True, 'threshold': 0.2089}
```

Both are accepted. With minus 50 absences the risk falls below that of the real student; with 500
absences it rises to 1.0. A logistic regression is a formula: it multiplies whatever number arrives by
a coefficient. It has no idea that a school year has fewer than 500 days, and it will never complain.
The model was tested on Day 2 with data from the same table it was trained on, where such values do
not occur. In use, anything can arrive. Guarding the door is the job of the service, not of the
model.

### Your turn 3

```python
answer = requests.post(API + "/predict", json={**other, "failures": 30, "school": "XYZ"})
print(answer.status_code)
print(json.dumps(answer.json(), indent=1))
```

Output:

```text
422
{
 "detail": [
  {
   "type": "literal_error",
   "loc": [
    "body",
    "school"
   ],
   "msg": "Input should be 'GP' or 'MS'",
   "input": "XYZ",
   "ctx": {
    "expected": "'GP' or 'MS'"
   }
  },
  {
   "type": "less_than_equal",
   "loc": [
    "body",
    "failures"
   ],
   "msg": "Input should be less than or equal to 3",
   "input": 30,
   "ctx": {
    "le": 3
   }
  }
 ]
}
```

One answer, status 422, with a list of **both** problems. For each one the body gives where it
is (`loc`: in the body, in the field `school`), what is wrong (`msg`), and what was received (`input`).
A person can read it; so can a program, which can show the message next to the right box of a web
form. The caller can correct everything in one go. Compare with the "Internal Server Error" of Step
3.3, which told the caller nothing. An error message is part of the product. It is worth as much care
as the correct answer.

### Your turn 4

```python
print(try_inputs({"age = '15' (a text)": {**other, "age": "15"},
                  "age = 15.5": {**other, "age": 15.5}}).to_string(index=False))
```

Output:

```text
      what was sent  status                                                      the service answered
age = '15' (a text)     200                    {'risk': 0.034, 'flagged': False, 'threshold': 0.2089}
         age = 15.5     422 age: Input should be a valid integer, got a number with a fractional part
```

The text "15" is accepted: it can be read as the whole number 15 without any doubt, so the
contract converts it. Web forms and spreadsheets often send numbers as text, and refusing them would
only annoy callers. 15.5 is refused: it cannot become a whole number without losing something. This is
a sensible default, and it is a choice. If you need a caller to send a real number and nothing else,
the contract can be made strict. What matters is that the behaviour is decided, written down in the
class, and visible at `/docs`, and not left to whatever the code happens to do.

### Your turn 5

```python
everybody = [as_record(X_test.iloc[k]) for k in range(len(X_test))]
answer = requests.post(API + "/predict_batch", json=everybody)
flagged = sum(prediction["flagged"] for prediction in answer.json())
print(f"status {answer.status_code}: {len(answer.json())} predictions, {flagged} students flagged")
```

Output:

```text
status 200: 130 predictions, 40 students flagged
```

130 predictions, 40 students flagged: the number of Step 1.1 and of Lab 4. The path is now
complete. A table of raw student records goes in at one end, as text over the network, passes the
contract, the imputers, the scaler, the encoder, the logistic regression and the threshold, and comes
out as 130 decisions that are identical to those of the notebook in which the model was built. That
identity, checked and not assumed, is what "the model is deployed" means.

### Your turn 6

```python
hundred = [as_record(X_test.iloc[k]) for k in range(100)]

start = time.perf_counter()
for one in hundred:
    requests.post(API + "/predict", json=one)
one_by_one = time.perf_counter() - start

start = time.perf_counter()
requests.post(API + "/predict_batch", json=hundred)
together = time.perf_counter() - start

print(f"100 requests of one student: {one_by_one:.2f} seconds")
print(f"1 request of 100 students:   {together:.2f} seconds")
print("the batch is faster:", together < one_by_one)
```

Output:

```text
100 requests of one student: 0.88 seconds
1 request of 100 students:   0.01 seconds
the batch is faster: True
```

The batch is many times faster; the exact times depend on your computer. Almost none of the time
of a single request is spent in the model. It goes into opening a connection, sending the request,
checking it, building a one-row table, and sending the answer. Doing that once for a hundred students
costs little more than doing it for one. Two lessons for deployment: measure before you optimise,
because the slow part is rarely where you expect it; and design the addresses of a service around
what its callers actually need to do.

---

## If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `RuntimeError: The service '...' is not answering` | The service this part needs is not running, or another one is. | Read the last lines of the message: they give the command to type in window 2. Then run the cell again. When you use Run All, the usual cause is a service that is still running on port 8000 from an earlier session: press **Ctrl + C** in its window, or close it, and run again. |
| Window 2: `Error loading ASGI app. Could not import module "app1_hello"` | The prompt is not in the service folder, or the file name is misspelt. | Type `cd /Users/longin/ML-ToT/service`, check the name, and start the service again. |
| Window 2: `error while attempting to bind on address ('127.0.0.1', 8000)` | Another service is still running on port 8000, in another window. | Find that window and press **Ctrl + C**. Then start the new service. |
| Window 2: `No module named uvicorn` | The dataanalysis environment is not active in this window. | Type `source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate`. Every new terminal needs it. |
| The browser says that the site cannot be reached | The service is not running, or the address is wrong. | Look at window 2: is there a line `Uvicorn running on ...`? The address starts with `http://`, not `https://`. |
| `curl: Failed to open student.json` (or `curl: option -d: error encountered when reading a file`) | `curl` looks for `student.json` in the folder the prompt is in, and the command window is in another folder. | In the command window, type `cd /Users/longin/ML-ToT/service` and repeat the command. |
| `python: can't open file '...test_service.py'` | The same: the command window is not in the service folder. | Type `cd /Users/longin/ML-ToT/service` and repeat the command. |
| Window 2 fills with a long `Traceback` during Step 3.3 | Expected: the service reports the two requests it could not handle. It keeps running. | Nothing. Read the text after Step 3.3. |
| You closed window 2 and the service is gone | A service lives in its window. | Open a new terminal, `source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate`, `cd /Users/longin/ML-ToT/service`, and start the service again. Nothing is lost. |
| `NameError: name '...' is not defined` | A cell further up has not been run in this session (for example after restarting JupyterLab). | Click the cell with the error, then choose **Run → Run All Above Selected Cell**, and run the cell again. |
| `FileNotFoundError` mentioning `student_raw.csv` | JupyterLab was not started from `/Users/longin/ML-ToT`, or the notebook is not in the `labs` folder. | Shut JupyterLab down and start it again as shown at the top of this guide. |
| `ModuleNotFoundError` | The dataanalysis environment is not active. | Close JupyterLab, type `source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate`, and start it again. |
| A number differs from this guide in more than the last digit | A cell was run twice or out of order, so a variable no longer holds what the text assumes. | Choose **Kernel → Restart Kernel…**, run the cells of Parts 0 and 1 again, then go on from the first cell of the part you were in. (To run the whole notebook in one go: stop any service in window 2 with **Ctrl + C**, then choose **Kernel → Restart Kernel and Run All Cells…**. The notebook starts and stops the services itself, unless you set `LAB7_AUTOSTART` to `0`.) |
| The cell number stays `[*]` for a long time | The cell is still running. | Wait. No cell in this lab takes more than a few seconds; if it does, choose **Kernel → Interrupt Kernel** and run it again. |

---

## Teaching this lab to your own students

For most students, a model ends at `model.score()`. This lab is often the first time they see that a
model has users. Its two turning points are the moment the browser shows the first answer (it works,
and it was easy) and Step 3.3 (it works, and it must not be trusted). Give both their time.

**Mistakes you will see, and what to say**

| What students do | Why they do it | What works |
|---|---|---|
| Save the model without the preparation steps | They built the preparation as separate cells. | Step 1.1: one pipeline. Ask them to send raw values to their service and compare with the notebook. |
| Load the model inside the endpoint function | It is where they need it. | Have them print a line when the model is loaded and send ten requests. |
| Accept `dict` as input | It is the shortest thing that works. | Step 3.3. Let them find a wrong input that gets a 200 before showing the contract. |
| Return 200 with an error text in the body | They think of the answer as a message for a person. | Your turn 1: status codes are for programs. Ask what a caller's code would have to do to notice the error. |
| Catch every exception and return a default prediction | A crash looks worse than a wrong answer. | It is the other way round. A wrong answer that looks right is the worst outcome a service can produce. |
| Test only with the example that works | It is the one in the tutorial. | Require a test file with at least three inputs that must be refused. |
| Never compare the service with the notebook | They assume the same code gives the same result. | Your turn 5: the same test students, the same 40 flags. Make this check part of every deployment task. |
| Leave the service running and start a second one | They lose track of the windows. | "Address already in use": find the first window and press Ctrl + C, or use another port with `--port 8001`. |

**Running the lab with a class**

- The four windows are the main practical difficulty. Arrange them on the projector first and have
  everybody copy the layout before Step 0.1.
- Typing errors in the terminal cost the most time. The three commands that start a service differ
  only in the file name; write them on the board.
- When the browser shows the first answer in Part 2, stop and ask: "who could use this now, and from
  where?" The idea that the caller needs no Python is the point of the whole day.
- Before Step 3.3, ask the room to propose wrong inputs, and send them live. Somebody will suggest
  one that is not in the table; add it to `wrong_inputs`.
- The editor task of Part 5 is optional. With 105 minutes, most groups reach it with ten minutes
  left: let the faster participants try it, and run `app4_batch.py` with everybody for the last two
  steps.
- If a laptop's firewall asks whether Python may accept incoming connections, answer "Deny": the
  service is only used from the same computer, and that keeps working.
- If port 8000 is taken by another program, add `--port 8001` to the command and change `API` in
  `service/lab_tools.py` to match.

**An assessment idea.** Give students a saved pipeline and its label, and ask for a service with one
prediction endpoint, an input contract, a health endpoint and a test file. Then mark it by running a
test file of your own that they have not seen: ten correct inputs whose predictions you know, and ten
wrong ones. The mark is the number of your tests that pass, plus two questions answered in writing:
which wrong inputs does your contract not catch, and what would you log? The assignment and rubric for
Activity #12 follow this pattern.

**Link to the rest of the week.** Lab 8, this afternoon, puts a web page for teachers in front of this
service and calls it from an ordinary application. The last session of the day asks what has to be
watched once the service runs: the 40 flagged students where 26 were planned (Lab 4) are the first
thing a log would show.
