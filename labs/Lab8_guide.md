---
noteId: "4b512dd1fa1311f1947d87be7834a9d9"
tags: []

---

# Lab 8 — A page for users, an existing application, and packaging: step-by-step guide

Day 4, 13:30–15:00 · about 90 minutes · notebook: `Lab8_using_the_service.ipynb`

**Goal.** Put the prediction service of Lab 7 to use: build a web page for teachers with Streamlit, connect the
service to an existing application (a school register with its own database), and see how the service can
be offered to a whole computer room at no cost.

**Before you start.** Lab 7. The folder `service` with its saved model (it is included ready-made).

**What this lab produces.** A web page that a teacher can use, and a school register that shows, next to each student, the
risk estimated by your model. The file `typical_student.json` in the folder `apps`.

## How to use this guide

1. Open `/Users/longin/ML-ToT/labs/Lab8_using_the_service.ipynb` in your editor (VS Code or Cursor) and, at the top right of the notebook,
   choose the kernel **dataanalysis (3.13.1)**. Or, in a terminal:
   ```
   source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
   cd /Users/longin/ML-ToT
   jupyter lab
   ```
   and in JupyterLab double-click `labs`, then `Lab8_using_the_service.ipynb`.
2. Work through the notebook from top to bottom. For every step: read the text, click the grey
   code cell, press **Shift + Enter**, and compare what appears with **You should see** in this guide.

Each step below gives the code (the same as in the notebook), **Why** you run it, what **You should
see**, and what to **Notice**. Small differences in the last decimal place are normal. A different
number, a missing table or a red error message is not: see *If something goes wrong* at the end.

The **Your turn** boxes are short exercises. They do not block you: the notebook runs to the end
even if you skip them. Their answers are at the end of this guide.

## Contents

- Part 0 — Set up (5 min)
- Part 1 — A page for teachers, with Streamlit (25 min)
- Part 2 — The model inside an existing application (35 min)
- Part 3 — One service for the whole room (15 min)
- Answers to the Your-turn exercises
- If something goes wrong
- Teaching this lab to your own students

---

## Part 0 — Set up

*about 5 minutes*

This morning the model became a service. A service has no face: its users are programs. This afternoon you
build two such programs, of two very different kinds.

| | Who uses it | What it is |
|---|---|---|
| Part 1 | a teacher, for one student | a new web page, written for the model, with **Streamlit** |
| Part 2 | the school office, for every student | the **school register**: an application that existed before the model, with its own database |

Neither of them contains the model. Both ask the service. That is the point of the morning's work: one
model, in one place, used by everything.

**The windows of this lab** are those of Lab 7.

| Window | What it is | What you do there |
|---|---|---|
| 1 | the notebook, in your editor (kernel *dataanalysis*) or in JupyterLab | run cells |
| 2 | the **service window**: a terminal in `/Users/longin/ML-ToT/service` | runs the prediction service, for the whole lab |
| 3 | a web browser | look at the pages |
| 4 | the **application window**: a second terminal, in `/Users/longin/ML-ToT/apps` | runs the page of Part 1, then the register of Part 2 |

**Start the prediction service now**, in window 2, and leave it running:

```
source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
cd /Users/longin/ML-ToT/service
python -m uvicorn app4_batch:app --port 8000
```

It is the last service of Lab 7: the input contract, and the two addresses `/predict` and `/predict_batch`.

Unlike Labs 7 and 8b, this notebook does not start the service itself: the page and the register need windows of their
own, so it cannot be run with *Run All Cells*, and about half of the lab happens outside it. Keep this guide open.

> All commands in this guide are for the trainer's Mac, in the *dataanalysis* environment. `RUN_ON_MAC.md` in this
> folder is a one-page summary of how to start and stop everything by hand.

### Step 0.1 — Import the libraries and check the service

**Why.** The libraries, the folders, and the check of Lab 7: is the right service answering? The folder `apps`
is new. It holds the two applications of this lab.

**Do.** Run this cell:

```python
import json
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 80)

DATA = Path.cwd().parent / "data"
SERVICE = Path.cwd().parent / "service"
APPS = Path.cwd().parent / "apps"

sys.path.insert(0, str(SERVICE))
from lab_tools import API, running_app, stop_app, use_app

use_app("app4_batch")
print("Folder of the applications found:", (APPS / "teacher1.py").exists())
```

**You should see.**

```text
app4_batch is answering at http://127.0.0.1:8000
Folder of the applications found: True
```

**Notice.** If the cell stops with an error, its last lines say what to type in window 2. Only one library
is new: `sqlite3`, which is part of Python. It reads the kind of database file that the school register
uses.

---

## Part 1 — A page for teachers, with Streamlit

*about 25 minutes*

A teacher will not type JSON into a `/docs` page. A teacher needs a form with a few questions, a button, and
an answer in plain words. **Streamlit** builds such pages from a short Python script: no HTML, no JavaScript.

### Step 1.1 — Prepare a typical student

**Why.** The service asks for 30 answers about a student. No teacher will fill in 30 boxes, and most of the
30 hardly move the prediction. So the page will ask for a few, and take the rest from a **typical
student**: for every question, the middle value (for numbers) or the most frequent answer (for
categories) among the 519 training students. This cell builds that student, saves it for the page, and
asks the service about it.

**Do.** Run this cell:

```python
clean = pd.read_csv(DATA / "student" / "student_clean.csv")
X = clean.drop(columns=["G1", "G2", "G3", "passed"])
X_train, X_test = train_test_split(X, test_size=0.2, stratify=clean["passed"], random_state=42)     # as in every lab

typical = {name: int(X_train[name].median()) if pd.api.types.is_numeric_dtype(X_train[name])
           else str(X_train[name].mode()[0]) for name in X.columns}
(APPS / "typical_student.json").write_text(json.dumps(typical, indent=1))

print(json.dumps(typical))
answer = requests.post(API + "/predict", json=typical)
print(answer.status_code, answer.json())
```

**You should see.**

```text
{"school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3", "Pstatus": "T", "Medu": 2, "Fedu": 2, "Mjob": "other", "Fjob": "other", "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2, "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no", "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 2, "health": 4, "absences": 2}
200 {'risk': 0.062, 'flagged': False, 'threshold': 0.2089}
```

**Notice.** The typical student has no past failures, 2 absences, and wants to go on to higher education.
The service gives a risk of 0.062: well below the threshold. Remember this design decision. It makes
the page easy to use, and it also means that the page shows the risk of a student who is partly
invented. Part 2 removes that weakness.

### Your turn 1

Which question should the page ask? Take the typical student and change **one** answer at a
time: `failures` to 3, `school` to "MS", `absences` to 30, `studytime` to 1, `higher` to "no", `romantic`
to "yes". Print the risk for each. Which answers move the risk, and which do not?

*Hint.* Loop over a list of small dictionaries, for example `{"failures": 3}`, and send
`{**typical, **change}` to `/predict`.

*Answer: at the end of this guide.*

### The smallest page

Open `teacher1.py` in the folder `apps` (in the editor: open the folder `apps` and click the file).

```python
"""Step 1: the smallest page that uses the risk service.

    streamlit run teacher1.py          then open  http://localhost:8501
"""
import json
from pathlib import Path

import requests
import streamlit as st

API = "http://127.0.0.1:8000"
student = json.loads((Path(__file__).parent / "typical_student.json").read_text())      # a typical student to start from

st.title("Student risk")
student["failures"] = st.number_input("Past class failures (0 to 3)", min_value=0, max_value=3, value=student["failures"])
student["absences"] = st.number_input("Absences so far", min_value=0, max_value=100, value=student["absences"])

if st.button("Estimate the risk"):
    answer = requests.post(API + "/predict", json=student, timeout=5)
    st.write(answer.json())
```

That is the whole page. `st.title` writes a heading. `st.number_input` shows a box for a number **and returns what the
user typed**: so `student["failures"]` always holds the current content of the box. `st.button` shows a
button and returns `True` in the moment it is clicked. The last two lines are the request of Lab 7.

**Start the page.** Open a second terminal, the application window (window 4):

```
source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
cd /Users/longin/ML-ToT/apps
python -m streamlit run teacher1.py
```

**Check the prompt** before the last line: it must read `(.venv) apps %`. You should see:

```text
You can now view your Streamlit app in your browser.

  URL: http://localhost:8501

  Stopping...
```

In the browser, open `http://localhost:8501`. Set the past failures to 3 and click **Estimate the risk**:

![The smallest page, after a click on the button](img/lab8_teacher1.png)

The risk of Your turn 1, 0.695, this time on a web page. Three things to understand about Streamlit:

- **The script runs again, from top to bottom, every time the user does something**: changes a number, clicks
  a button. There is no "page" that waits; there is a script that is run again and again, and whose `st.`
  lines draw what is on the screen. This is unusual, and it is why the program is so short.
- **The page is a client of the service**, like `curl` and like your notebook. Look at window 2: the click has
  left a line `"POST /predict HTTP/1.1" 200 OK`. No model is loaded in window 4.
- **Save, and the page follows.** Change the text of the title in `teacher1.py` and save the file. The page
  shows *Source file changed* in its top right corner: click **Always rerun**. From now on, every time you
  save the file the page shows the new version.

### A page a teacher could use

The smallest page shows raw JSON, breaks if the service is down, and says nothing about what the number means.
Stop it (**Ctrl + C** in window 4) and open `teacher2.py`:

```python
"""Step 2: a page that a teacher could use.

    streamlit run teacher2.py          then open  http://localhost:8501

The page contains no model. It collects the answers, sends them to the risk
service, and explains the answer in words.
"""
import json
from pathlib import Path

import requests
import streamlit as st

student = json.loads((Path(__file__).parent / "typical_student.json").read_text())
EDUCATION = {0: "none", 1: "primary, 4 years", 2: "primary, 9 years", 3: "secondary", 4: "higher"}
STUDY = {1: "less than 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "more than 10 hours"}

st.set_page_config(page_title="Student risk", page_icon="🎓")
st.title("Who may need support this year?")
st.write("Fill in what you know about the student. The estimate uses the results of earlier students of the two schools.")
api = st.sidebar.text_input("Address of the risk service", "http://127.0.0.1:8000")

with st.form("student"):
    left, right = st.columns(2)
    student["school"] = left.selectbox("School", ["GP", "MS"],
                                       format_func={"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}.get)
    student["failures"] = left.number_input("Past class failures (0 to 3)", min_value=0, max_value=3, value=0)
    student["absences"] = left.number_input("Absences so far", min_value=0, max_value=100, value=2)
    student["studytime"] = left.select_slider("Study time per week", options=[1, 2, 3, 4], value=2, format_func=STUDY.get)
    student["higher"] = right.radio("Wants to go on to higher education", ["yes", "no"], horizontal=True)
    student["Fedu"] = right.select_slider("Father's education", options=[0, 1, 2, 3, 4], value=2, format_func=EDUCATION.get)
    student["Dalc"] = right.slider("Alcohol on school days (1 very low, 5 very high)", 1, 5, 1)
    asked = st.form_submit_button("Estimate the risk", type="primary")

with st.expander("The other 23 answers"):
    st.write("They are those of a typical student. A real page would not ask a teacher for them: "
             "it would read them from the school's register. That is Part 2 of the lab.")
    st.json({name: value for name, value in student.items()
             if name not in ["school", "failures", "absences", "studytime", "higher", "Fedu", "Dalc"]}, expanded=False)

if asked:
    try:
        answer = requests.post(api + "/predict", json=student, timeout=5)
    except requests.exceptions.RequestException:
        st.error(f"The risk service does not answer at {api}. Ask the person who runs it to start it, then try again.")
        st.stop()
    if answer.status_code == 422:                               # the service refused the input, and says why
        st.error("The risk service refused these answers:")
        for problem in answer.json()["detail"]:
            st.write(f"- **{problem['loc'][-1]}**: {problem['msg']}")
        st.stop()
    if answer.status_code != 200:
        st.error(f"The risk service answered with the status code {answer.status_code}. Tell the person who runs it.")
        st.stop()

    result = answer.json()
    st.metric("Estimated risk of failing the final exam", f"{result['risk']:.0%}")
    if result["flagged"]:
        st.warning(f"This is above the school's threshold of {result['threshold']:.0%}. "
                   "Propose this student for the support programme.")
    else:
        st.success(f"This is below the school's threshold of {result['threshold']:.0%}. No action is proposed.")
    st.caption("The risk is an estimate from the results of earlier students. It is a reason to talk to the "
               "student, not a judgement. In the test of the model, 12 of 40 proposed students were really at "
               "risk of failing, and 8 of the 20 students at risk were not proposed.")
```

Start it in window 4:

```
python -m streamlit run teacher2.py
```

Reload `http://localhost:8501`, set the past failures to 2 and the absences to 14, and click the button:

![The page for teachers](img/lab8_teacher2.png)

Read the script again with the page next to it. What has been added is not about machine learning:

- **Seven questions, in words.** The school by its name, and not "GP"; the father's education as "secondary",
  and not 3 (`format_func` translates). The seven are the answers that the model gives most weight to. The
  other 23 come from the typical student, and the page says so.
- **`st.form`.** Inside a form, the script is not run again at every change, only when the button is clicked.
  One request per decision, and not one per keystroke.
- **The answer in words.** A percentage, the threshold, and what the school does with it. Not `true`.
- **What the number is worth.** The grey text gives the result of the test of Day 2: of 40 students proposed,
  12 were really at risk, and 8 of the 20 at risk were missed. A user who is shown "55%" without this will
  trust it too much.
- **Three kinds of failure**, each with a message for the teacher: the service does not answer; the service
  refuses the input (the 422 of Lab 7, shown field by field); anything else.

### Try it

1. **Stop the service.** In window 2, press Ctrl + C. On the page, click **Estimate the risk** again.

   ![The page when the service is down](img/lab8_teacher2_down.png)

   The page keeps working and says what to do. With `teacher1.py`, the teacher would have seen a red page of
   Python error text. **Start the service again** (in window 2: the **↑** key, then Enter).

2. **One more question.** In `teacher2.py`, add this line below the line that asks for `Dalc`, with the same
   four spaces in front, and save:

   ```python
    student["Walc"] = right.slider("Alcohol at weekends (1 very low, 5 very high)", 1, 5, 2)
   ```

   A new slider appears. Move it from 1 to 5 for the typical student, and click the button each time: the
   risk is 6%, and stays at 6%. The model gives almost no weight to this answer. Adding a
   question to a page is one line; whether the question deserves a place on it is the real decision.
   Remove the line again.

3. **Look at window 2** after a few clicks. Every estimate is a line in the log of the service. The service
   cannot tell whether a request came from this page, from `curl` or from a notebook.

---

## Part 2 — The model inside an existing application

*about 35 minutes*

The page of Part 1 has a weakness that no design can cure: the teacher types in what the school already
knows. The school has a **register**, an application in which the office keeps one record for every student.
It was there long before anybody thought of a model. The useful place for the risk is inside that
application, next to each student, computed from the school's own records.

This is what "deploying a model" means in most organisations: not a new program, but a new column in an old
one.

**Meet the register.** In window 4, stop the Streamlit page (**Ctrl + C**), and start the register:

```
python -m uvicorn register1:app --port 8001
```

```text
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8001 (Press CTRL+C to quit)
```

Open `http://127.0.0.1:8001` in the browser:

![The school register, without the model](img/lab8_register1.png)

This year's 130 students of Secondary 5. Click a class, click a student number. It is an ordinary web
application: a database file (`register.db`), a few pages. Its program, `register1.py`, is 23 lines long,
and none of them mentions a model:

```python
"""The school register: an ordinary web application with a database. It knows nothing about any model.

    python -m uvicorn register1:app --port 8001          then open  http://127.0.0.1:8001
"""
from fastapi import FastAPI, HTTPException, Request

from register_base import GROUPS, read_student, read_students, templates

app = FastAPI(title="School register", docs_url=None, redoc_url=None)


@app.get("/")
def student_list(request: Request, group: str = ""):
    students = read_students(group)
    return templates.TemplateResponse(request, "list.html", {"students": students, "groups": GROUPS, "group": group})


@app.get("/student/{student_id}")
def student_page(request: Request, student_id: str):
    student = read_student(student_id)
    if student is None:
        raise HTTPException(status_code=404, detail="No such student")
    return templates.TemplateResponse(request, "student.html", {"student": student})
```

(It happens to be written in Python, because that is what your laptop has. It could be PHP, Java or C#: for
what follows, only one thing matters, that it can send a web request.)

The plan: for every student of the list, ask the risk service, and show the answer in a new column. First in
the notebook, where it is easy to try things; then in the application.

### Step 2.1 — Read the records of the register

**Why.** The register keeps its students in a database file. `sqlite3` opens it, and one line of SQL reads
the table `students`. Each record becomes a Python dictionary, which is what the register's own program
works with too.

**Do.** Run this cell:

```python
database = sqlite3.connect(APPS / "register.db")
database.row_factory = sqlite3.Row
records = [dict(row) for row in database.execute("SELECT * FROM students ORDER BY student_id")]
database.close()

print(len(records), "records, each with", len(records[0]), "fields")
print(records[0])
```

**You should see.**

```text
130 records, each with 33 fields
{'student_id': '2026-0001', 'class_group': 'S5A', 'school': 'Gabriel Pereira', 'sex': 'M', 'age': 15, 'address': 'U', 'famsize': 'GT3', 'Pstatus': 'T', 'Medu': 4, 'Fedu': 0, 'Mjob': 'teacher', 'Fjob': 'other', 'reason': 'course', 'guardian': 'mother', 'traveltime': 2, 'studytime': 4, 'failures': 0, 'schoolsup': 0, 'famsup': 0, 'paid': 0, 'activities': 1, 'nursery': 1, 'higher': 1, 'internet': 1, 'romantic': 0, 'famrel': 3, 'freetime': 4, 'goout': 3, 'Dalc': 1, 'Walc': 1, 'health': 1, 'absences': 0, 'updated': '2026-09-14'}
```

**Notice.** 130 records with 33 fields: three more than the 30 of the model. Read the first record with the
contract of Lab 7 in mind, and you will see that the register has its own habits. A number and a class
(`student_id`, `class_group`) and a date (`updated`) that the model knows nothing of. The school by its
full name, where the model was trained on "GP" and "MS". And the yes/no answers as 1 and 0. Nobody did
anything wrong: the register was built for the office, not for a model. Every existing application is
like this.

### Step 2.2 — Send a record to the service as it is

**Why.** The simplest integration: take the record as the register has it, and send it.

**Do.** Run this cell:

```python
answer = requests.post(API + "/predict", json=records[0])

print("status code:", answer.status_code)
problems = answer.json()["detail"]
print(len(problems), "problems:")
for problem in problems:
    print(f"  {problem['loc'][-1]:12s} {problem['msg']}")
```

**You should see.**

```text
status code: 422
12 problems:
  school       Input should be 'GP' or 'MS'
  schoolsup    Input should be 'yes' or 'no'
  famsup       Input should be 'yes' or 'no'
  paid         Input should be 'yes' or 'no'
  activities   Input should be 'yes' or 'no'
  nursery      Input should be 'yes' or 'no'
  higher       Input should be 'yes' or 'no'
  internet     Input should be 'yes' or 'no'
  romantic     Input should be 'yes' or 'no'
  student_id   Extra inputs are not permitted
  class_group  Extra inputs are not permitted
  updated      Extra inputs are not permitted
```

**Notice.** Refused, with the status code 422 and twelve reasons: the school is not "GP" or "MS", eight
answers are not "yes" or "no", and three fields are not permitted at all. Be glad of it. Without the
contract of Lab 7, the service would have accepted this record, ignored what it did not understand, and
returned a risk: a wrong one, for every student of the school, with nobody the wiser. The contract
turned a silent error into a list of things to do. That list is the integration work.

### Step 2.3 — Translate a record into what the service expects

**Why.** One function repairs the twelve problems. It leaves out the three fields that are not for the
model, replaces the name of the school by its code, and turns 1 and 0 into "yes" and "no". A value that
is not known (`None`) is left alone: the contract allows it for four fields, and the pipeline fills
it in.

**Do.** Run this cell:

```python
SCHOOL_CODES = {"Gabriel Pereira": "GP", "Mousinho da Silveira": "MS"}
YES_NO = ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]
NOT_FOR_THE_MODEL = ["student_id", "class_group", "updated"]


def to_contract(record):
    """One record of the register, rewritten the way the risk service expects it."""
    student = {name: value for name, value in record.items() if name not in NOT_FOR_THE_MODEL}
    student["school"] = SCHOOL_CODES.get(student["school"], student["school"])
    for name in YES_NO:
        if student[name] is not None:
            student[name] = "yes" if student[name] == 1 else "no"
    return student


answer = requests.post(API + "/predict", json=to_contract(records[0]))
print(answer.status_code, answer.json())
```

**You should see.**

```text
200 {'risk': 0.034, 'flagged': False, 'threshold': 0.2089}
```

**Notice.** Status 200, and a risk of 0.034. You have met this student: the register's first record is the
first student of the test set, and 0.034 is the risk the notebook gave in Lab 7. `to_contract` is
short, and it is the most important function of this lab. It is the place where two worlds meet: the
way the school writes things down, and the way the model was trained. If it translates wrongly (say,
1 as "no"), no error appears anywhere, and every prediction is wrong. It deserves a test of its own.

### Your turn 2

The register does not know everything about everybody. How many records have at least one
unknown value (`None`)? Send the first of them through `to_contract` to the service. Is it accepted?

*Hint.* `[record for record in records if None in record.values()]` gives the records. For the fields that
are unknown in a record: `[name for name, value in record.items() if value is None]`.

*Answer: at the end of this guide.*

### Step 2.4 — Ask for all the students at once

**Why.** The register shows a list of students, so it needs many risks at once. Lab 7 built the address for
that, `/predict_batch`, and showed that one request for a hundred students is far faster than a hundred
requests.

**Do.** Run this cell:

```python
everybody = [to_contract(record) for record in records]
answer = requests.post(API + "/predict_batch", json=everybody)

print("status code:", answer.status_code)
for problem in answer.json()["detail"]:
    print(problem["loc"], problem["msg"], "| received:", problem["input"])
```

**You should see.**

```text
status code: 422
['body', 59, 'absences'] Input should be less than or equal to 100 | received: 120
```

**Notice.** Refused. One record, number 59 in the list, has 120 absences, and the contract allows 100 at
most. One typing error in the office, and **nobody** gets a risk: the service checks the whole list and
sends the whole list back. For the service this is the right behaviour; half an answer would be worse.
For the register it is a disaster waiting to happen: sooner or later there is always one bad record.
An application that uses a service must decide what it does when the service says no.

### Step 2.5 — Write a function that never fails

**Why.** `assess` is what the register will call. It tries the fast way first: one request for everybody. If
the service refuses the list, it asks student by student, so that one bad record costs one risk and not
130. If the service does not answer at all, it says so for every student. Whatever happens, it returns
one result per record, and **it never raises an error**: for each student, either a risk or the reason
why there is none.

**Do.** Run this cell:

```python
def explain(answer):
    """The reasons a 422 answer gives, as one short text."""
    return "; ".join(f"{problem['loc'][-1]}: {problem['msg']}" for problem in answer.json()["detail"])


def assess(records, api=API):
    """The risk of every record. Never fails: a record without a risk gets the reason instead.

    Returns one dictionary per record: {"risk": ..., "flagged": ...} or {"problem": "..."}.
    """
    students = [to_contract(record) for record in records]
    try:
        answer = requests.post(api + "/predict_batch", json=students, timeout=5)
        if answer.status_code == 200:                       # the usual case: one request for everybody
            return [{"risk": one["risk"], "flagged": one["flagged"]} for one in answer.json()]
        results = []                                        # something is wrong with somebody: ask one by one
        for student in students:
            answer = requests.post(api + "/predict", json=student, timeout=5)
            if answer.status_code == 200:
                results.append({"risk": answer.json()["risk"], "flagged": answer.json()["flagged"]})
            elif answer.status_code == 422:
                results.append({"problem": explain(answer)})
            else:
                results.append({"problem": f"the risk service answered {answer.status_code}"})
        return results
    except requests.exceptions.RequestException:
        return [{"problem": "the risk service is not available"} for _ in records]


start = time.perf_counter()
risks = assess(records)
seconds = time.perf_counter() - start

flagged = sum(risk.get("flagged") is True for risk in risks)
not_flagged = sum(risk.get("flagged") is False for risk in risks)
refused = [(record["student_id"], risk["problem"]) for record, risk in zip(records, risks) if "problem" in risk]
print(f"{flagged} proposed for support, {not_flagged} not, {len(refused)} not assessed")
print(refused)
print("took less than 10 seconds:", seconds < 10)
```

**You should see.**

```text
40 proposed for support, 89 not, 1 not assessed
[('2026-0060', 'absences: Input should be less than or equal to 100')]
took less than 10 seconds: True
```

**Notice.** 40 students proposed for support, 89 not, 1 not assessed, with the reason. 40: the number of
Lab 4 and of Lab 7, now computed from the school's own records. (The student with the typing error was
not among the 40.) Notice `timeout=5` in every request. Without it, a service that hangs would make the
register hang with it, for every user. An application must never wait for ever for something it can
live without.

### Your turn 3

The office corrects the typing error: student 2026-0060 has 12 absences, not 120. Make a corrected
copy of the record (do not change the database) and assess it. Is the student proposed for support?

*Hint.* `wrong = next(record for record in records if record["student_id"] == "2026-0060")`, then
`assess([{**wrong, "absences": 12}])`.

*Answer: at the end of this guide.*

### Your turn 4

The school decides that this term it can follow only **20** students. The service flags 40. Use
the risks you already have to list the 20 students with the highest risk. Which risk does the 20th
have? Did you need to change the service?

*Hint.* Pair each record with its result, keep those that have a risk, and sort:
`sorted(pairs, key=lambda pair: -pair[1]["risk"])[:20]`.

*Answer: at the end of this guide.*

### Step 2.6 — See what happens when the service is down

**Why.** **Stop the service first: click in window 2 and press Ctrl + C.** Then run the cell. Services stop:
a computer is restarted, a cable is pulled, somebody closes a window. This cell shows what the register
would experience.

**Do.** Run this cell:

```python
stop_app()        # in window 2, press Ctrl + C. (This line only helps when the notebook started the service itself.)

if running_app() is None:
    try:
        requests.post(API + "/predict", json=to_contract(records[0]), timeout=5)
    except requests.exceptions.ConnectionError:
        print("requests.post raised a ConnectionError")
    print(assess(records[:2]))
else:
    print("The service is still running. Stop it (Ctrl + C in window 2) and run this cell again.")
```

**You should see.**

```text
requests.post raised a ConnectionError
[{'problem': 'the risk service is not available'}, {'problem': 'the risk service is not available'}]
```

**Notice.** The plain request raises an error, a `ConnectionError`. In the register, that error would turn
the list of students into an error page: the office could not even look up a telephone number, because
a prediction was missing. `assess` returns, for each student, the sentence "the risk service is not
available". The rule behind it: **the model is an addition to the application, never a condition for
it.** The register worked before the model existed, and it must keep working when the model is away.

### Step 2.7 — Start the service again

**Why.** In window 2: the **↑** key brings back the command `python -m uvicorn app4_batch:app --port 8000`;
press Enter. Then run this cell to check.

**Do.** Run this cell:

```python
use_app("app4_batch")
```

**You should see.**

```text
app4_batch is answering at http://127.0.0.1:8000
```

### From the notebook into the application

The two functions you have just run, `to_contract` and `assess`, are in the file `risk_client.py` of the
folder `apps`, word for word. Now look at `register2.py`, and compare it with `register1.py`:

```python
"""The school register, now showing the risk estimated by the risk service.

    python -m uvicorn register2:app --port 8001          then open  http://127.0.0.1:8001

Compare with register1.py: the lines marked  # new  are the whole integration.
"""
from fastapi import FastAPI, HTTPException, Request

from register_base import GROUPS, read_student, read_students, templates
from risk_client import assess                                                              # new

app = FastAPI(title="School register", docs_url=None, redoc_url=None)


@app.get("/")
def student_list(request: Request, group: str = "", flagged_first: bool = False):
    students = read_students(group)
    for student, risk in zip(students, assess(students)):                                   # new
        student["risk"] = risk                                                              # new
    if flagged_first:                                                                       # new
        students.sort(key=lambda student: -student["risk"].get("risk", -1))                 # new
    return templates.TemplateResponse(request, "list.html", {"students": students, "groups": GROUPS, "group": group,
                                                             "with_risk": True, "flagged_first": flagged_first})


@app.get("/student/{student_id}")
def student_page(request: Request, student_id: str):
    student = read_student(student_id)
    if student is None:
        raise HTTPException(status_code=404, detail="No such student")
    student["risk"] = assess([student])[0]                                                  # new
    return templates.TemplateResponse(request, "student.html", {"student": student, "with_risk": True})
```

Six lines are marked `# new`. One imports `assess`. Two, in the list of students, ask for the risks and
attach each to its student. Two more sort the list. One does the same for the page of a single student.
That is the whole integration. The pages themselves (the folder `templates`) got one more column.

**Start it.** In window 4: **Ctrl + C**, then

```
python -m uvicorn register2:app --port 8001
```

Reload `http://127.0.0.1:8001` and click **highest risk first**:

![The register with the risk of each student](img/lab8_register2.png)

The model is now where its users are. Nobody in the office opens a notebook, starts a service or types an
address: they open the register, as on every other day, and there is a new column. Look at four things.

1. **The sentence above the table**: 40 of 130 proposed, 1 not assessed. The numbers of the notebook.
2. **The words.** "propose for support", not "at risk" and not "will fail"; and under the table, what the
   estimate is worth. The people who read this page were not in this course.
3. **The student with the typing error.** Click **all classes**, find number 2026-0060, and open the record:

   ![A record that the service refused](img/lab8_register2_student.png)

   The register says why there is no risk, in the words of the contract of Lab 7.
4. **Window 2.** Each time the list is loaded, the log of the service shows what `assess` did: one
   `POST /predict_batch` refused with 422, then 130 times `POST /predict`. Because of one bad record, the
   fast way is never used. Correcting the record in the database would be worth it.

**Now stop the service** (Ctrl + C in window 2) and reload the list:

![The register when the service is down](img/lab8_register2_down.png)

The register works as usual, and says that the estimates are missing. **Start the service again** and
reload: the column is back. Nothing had to be restarted in window 4.

---

## Part 3 — One service for the whole room

*about 15 minutes*

Until now everything has happened on one laptop. In a school, the service runs on **one** computer, and the
teachers' pages and the register, on other computers, use it. No cloud is needed for that, and no money: a
computer of the lab that stays switched on is enough.

### Step A — Open the service to the network

A service started as in Lab 7 answers only to programs on the same computer. One option changes that. In
window 2, stop the service and start it again with `--host 0.0.0.0`:

```
python -m uvicorn app4_batch:app --host 0.0.0.0 --port 8000
```

```text
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

`0.0.0.0` means "every network address of this computer". **macOS may now ask whether Python may accept incoming network connections: click Allow.** (In Lab 7 the service answered only to its own computer, so macOS had no reason to ask. Today other computers are meant to reach it.)

### Step B — Find the address of your computer

In window 4 (stop the register first, or open another terminal), type `ipconfig getifaddr en0` (Wi-Fi; if nothing is printed, try `en1`, or look under System Settings → Network) and note the address, for example `192.168.1.23`.

### Step C — Let your neighbour use your model

Give the address to your neighbour, who types on his or her own laptop, with your address in place of the
example:

```text
neighbour % curl http://192.168.1.23:8000/health
{"status":"ok","model":"tuned logistic regression","threshold":0.2089,"sciki...
```

Your neighbour can also open `http://192.168.1.23:8000/docs` in a browser, or start `teacher2.py` and type
your address into the box **Address of the risk service** on the left of the page. That box is there for
this purpose. Watch your window 2 while your neighbour clicks: the requests of another computer arrive in
your log, with its address at the start of the line.

If it does not work: both laptops must be on the same network; some networks (guest Wi-Fi, a telephone used
as hotspot) do not let computers talk to each other; and the firewall question of Step A must have been
answered with Allow. This is the daily bread of deployment, and it has nothing to do with machine learning.

**Afterwards, go back to the safe setting**: stop the service, and start it without `--host` when you need
it again. A service that is open to a network can be called by everybody on that network. For a classroom
exercise this is the point; for real student data, it needs a decision about who may ask (the last session
of today).

### A lab computer as a server

The folder `service` contains a small file, `start_service.sh`. On the computer that is to serve the model, type `bash start_service.sh` in a terminal: it activates the environment and starts the service for the network. Adding the file to *System Settings → General → Login Items* makes it start when the computer starts. That is a complete, free deployment for a school: one computer, one file, one login item.

Its limits are worth saying aloud to students: one computer, so no service when it is off; one process, so
it serves a room, not a country; and whoever has the computer has the model and the log. For a class project
and for a school office, that is enough. Knowing when it stops being enough is part of the subject.

### Optional: the same service as a container (Docker)

*For those who have Docker Desktop installed; otherwise read it and go on.* A container image is a file that
holds the service **together with** its Python and its libraries. A computer that has Docker can run it
without installing anything else: no Miniforge, no `conda`, no version to get wrong. The folder `service`
contains the recipe for such an image, the `Dockerfile`:

```dockerfile
# The risk service as a container image (optional part of Lab 8; needs Docker Desktop).
#
#   docker build -t risk-service .
#   docker run --rm -p 8000:8000 risk-service
#
FROM python:3.11-slim
WORKDIR /service
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt
COPY app3_validated.py app4_batch.py local_docs.py ./
COPY static ./static
COPY models ./models
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app4_batch:app", "--host", "0.0.0.0", "--port", "8000"]
```

Read it as a list of orders: start from an official Python 3.11; install the seven libraries of
`requirements-service.txt` (the versions of this course, and only what the service needs: no TensorFlow, no
Jupyter); copy the programs, the page files and the model; and say how to start. In a terminal in
`/Users/longin/ML-ToT/service`, with Docker Desktop running and an internet connection for the first build:

```
docker build -t risk-service .
docker run --rm -p 8000:8000 risk-service
```

The first command builds the image (a few minutes the first time). The second runs it; the service then
answers at `http://127.0.0.1:8000`, exactly as before, and `python test_service.py` of Lab 7 passes against
it. The image can be copied to any computer with Docker, or to a cloud provider, and behaves the same there.
That is what containers are for: "it works on my machine" becomes "it works on every machine". Optional
video 14 goes further.

**Reaching the container from another computer.** When you started the service directly (Step A), macOS asked whether *Python* may accept incoming connections, and you allowed it. The port of a container is opened by Docker Desktop, not by Python. Docker Desktop publishes the port itself, so on a Mac usually nothing more is needed; if macOS asks whether *Docker* may accept incoming connections, click Allow. If the container answers on its own computer but not on another, look under System Settings → Network → Firewall, and allow Docker there.


Your neighbour can use `http://192.168.1.23:8000` (with your address) as in Step C. When the exercise is over, stop the container with **Ctrl + C**.


On the computer that runs the container, `docker ps` should show `0.0.0.0:8000->8000/tcp` in the column PORTS. If it does, the container is offered to the network, and what stands between it and your neighbour is the firewall.

### Step 3.1 — Stop everything

**Why.** Two programs are still running. Stop both, so that the ports are free for tomorrow.

**Do.** Run this cell:

```python
stop_app()
print("Window 2: Ctrl + C stops the prediction service. Window 4: Ctrl + C stops the register.")
```

**You should see.**

```text
Window 2: Ctrl + C stops the prediction service. Window 4: Ctrl + C stops the register.
```

**Notice.** Think back over the day. This morning: a file with a fitted pipeline. Now: a service with a
contract and tests, a page for teachers, a column in the school's register, and a way to offer all of
it to a room. The model has not changed since Day 2. Everything that was built today is ordinary
software around it, and that is where most of the work of machine learning in practice is.

---

## What you did

1. **Built a page for teachers** with Streamlit: seven questions, an answer in words, and a message for
   each way the service can fail.
2. **Met an existing application**, the school register, whose records did not fit the service.
3. **Wrote the translation** between the two, `to_contract`, guided by the error messages of the contract.
4. **Made the integration robust**: one bad record costs one risk, and a service that is down costs none
   of the register.
5. **Put the risk into the register**, with six new lines, and found the 40 students of Day 2 there.
6. **Opened the service to the room**, and saw two ways to package it: a start file, and a container.

Six rules to take away:

- A page for users asks for little, answers in words, and says what its number is worth.
- The model belongs where its users already are. Usually that is an existing application.
- Between an application and a service there is always a translation. Test it: a wrong translation
  gives no error, only wrong predictions.
- Let the contract refuse. A refusal is a list of things to repair; an acceptance of nonsense is not.
- The model is an addition to the application, never a condition for it. Time-outs, and a sentence for
  every failure.
- Return the risk with the flag, and treat every change of the threshold as a decision.

**Check your understanding** (discuss with your neighbour):

1. The page of Part 1 and the register of Part 2 both show a risk for a student. For which of the two
   would you rather be the student, and why?
2. A colleague proposes to copy the model file into the register's program, "to save the network
   request". What is gained, and what is lost?
3. `to_contract` once translated 1 as "no" and 0 as "yes" for the field `higher`. Which test would have
   caught it? Would the service have complained?
4. The register shows "40 of 130 proposed for support". What does the class teacher who reads this
   need to know before acting on it?
5. The service runs on a PC of the computer lab. List three things that can make the column of the
   register go empty on a Monday morning.

---

## Answers to the Your-turn exercises

### Your turn 1

```python
for change in [{"failures": 3}, {"school": "MS"}, {"absences": 30}, {"studytime": 1}, {"higher": "no"}, {"romantic": "yes"}]:
    risk = requests.post(API + "/predict", json={**typical, **change}).json()["risk"]
    print(f"{str(change):24s} risk {risk:.3f}")
```

Output:

```text
{'failures': 3}          risk 0.695
{'school': 'MS'}         risk 0.141
{'absences': 30}         risk 0.202
{'studytime': 1}         risk 0.093
{'higher': 'no'}         risk 0.074
{'romantic': 'yes'}      risk 0.062
```

Three past failures lift the risk from 0.062 to 0.695; 30 absences, to 0.202; the other school,
to 0.141. Study time and the wish for higher education move it a little. A romantic relationship does
not move it at all: 0.062, as before. The tuned logistic regression of Day 2 set the weight of that
answer, and of 17 others, to exactly zero (Lab 3, Step 1.4: only 14 of the 56 coefficients are not zero,
and they belong to 12 of the 30 answers). A form should ask for what the model uses. Asking a teacher
for 30 answers of which 18 change nothing would be a waste of the teacher's time, and an invitation to
believe that they matter.

### Your turn 2

```python
incomplete = [record for record in records if None in record.values()]
print(len(incomplete), "records have an unknown value")

first = incomplete[0]
print(first["student_id"], "unknown:", [name for name, value in first.items() if value is None])
answer = requests.post(API + "/predict", json=to_contract(first))
print(answer.status_code, answer.json())
```

Output:

```text
16 records have an unknown value
2026-0011 unknown: ['Medu']
200 {'risk': 0.195, 'flagged': False, 'threshold': 0.2089}
```

16 of the 130 records have a gap, and the service accepts them: status 200, with a risk. This was
decided in Lab 7, where the contract made four fields optional, and before that in Lab 1, where the
imputers were put inside the pipeline. A register always has gaps. A service that refused every
incomplete record would be useless to it, and a service that accepted gaps anywhere would be dangerous.
The contract says exactly where a gap is allowed.

### Your turn 3

```python
wrong = next(record for record in records if record["student_id"] == "2026-0060")
print("absences in the register:", wrong["absences"])
print(assess([{**wrong, "absences": 12}]))
```

Output:

```text
absences in the register: 120
[{'risk': 0.1, 'flagged': False}]
```

With 12 absences the risk is 0.1, below the threshold: not proposed. Think about what would have
happened without the contract. The service of `app2_predict.py` would have accepted 120 absences and
returned a high risk, and the student would have been called in for a typing error. With the contract,
the register shows "not assessed" and the reason, and the office finds a mistake in its own data that
it did not know about. A model in use checks the data it is fed; this is one of the quiet benefits of
deploying one.

### Your turn 4

```python
assessed = [(record["student_id"], risk["risk"]) for record, risk in zip(records, risks) if "risk" in risk]
top = sorted(assessed, key=lambda pair: -pair[1])[:20]
print([student for student, risk in top[:5]], "...")
print("highest risk:", top[0][1], "| risk of the 20th student:", top[-1][1])
```

Output:

```text
['2026-0006', '2026-0122', '2026-0094', '2026-0047', '2026-0129'] ...
highest risk: 0.932 | risk of the 20th student: 0.333
```

The 20 students are found by sorting, in the application, and the service was not touched. This
works because the service returns the **risk** and not only the flag. The flag is the school's standing
decision (Lab 4: one student in five); the risk lets each application make its own. Keep this in mind
when you design a service: return the number the decision is made from, with the decision. But notice
also what has just happened: the threshold of Day 2, chosen with care, has been replaced in one line by
somebody who "only wanted a shorter list". In a real school, that change needs the same care as the
first choice.

---

## If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `RuntimeError: The service 'app4_batch' is not answering` | The prediction service is not running, or another one is. | Read the last lines of the message: they give the command to type in window 2. Then run the cell again. |
| Window 4: `Error: Invalid value: File does not exist: teacher1.py` | The application window is not in the folder `apps`. | Type `cd /Users/longin/ML-ToT/apps` and repeat the command. |
| Window 4: `Error loading ASGI app. Could not import module "register1"` | The same: the window is not in the folder `apps`, or the name is misspelt. | Type `cd /Users/longin/ML-ToT/apps`, check the name, and repeat the command. |
| Window 4: `No module named streamlit` (or `uvicorn`) | The dataanalysis environment is not active in this window. | Type `source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate`. Every new terminal needs it. |
| Window 4: `Port 8501 is already in use` (or `error while attempting to bind on address ('127.0.0.1', 8001)`) | An earlier page or register is still running in another window. | Find that window and press **Ctrl + C**. |
| The page at `localhost:8501` says `FileNotFoundError: ... typical_student.json` | Step 1.1 of the notebook has not been run on this laptop, and the ready-made file is missing. | Run Step 1.1, then reload the page. |
| The Streamlit page does not change after you saved the file | The page waits for you. | Click **Rerun** or **Always rerun** in its top right corner, or reload the page. |
| The register shows "Risk estimates are not available" although the service runs | The service was started on another port, or it is not `app4_batch`. | In window 2, check the last line: `Uvicorn running on http://127.0.0.1:8000`. |
| The browser says that the site cannot be reached | The program for that address is not running: port 8501 is the Streamlit page, 8001 the register, 8000 the prediction service. | Look at the window of that program. The address starts with `http://`, not `https://`. |
| The container answers on its own computer, but not from another one (Part 3, Docker) | The macOS firewall allows Python, not Docker Desktop. | Allow Docker under System Settings → Network → Firewall (needs an administrator). |
| Your neighbour cannot reach your service (Part 3) | Different networks, a network that isolates its computers, or the macOS firewall. | See the paragraph after Step C. Do not lose more than five minutes on it: pair up with somebody for whom it works. |
| `NameError: name '...' is not defined` | A cell further up has not been run in this session (for example after restarting the kernel). | Click the cell with the error, then choose **Run → Run All Above Selected Cell**, and run the cell again. |
| `FileNotFoundError` mentioning `student_raw.csv` | The notebook was not opened from `/Users/longin/ML-ToT/labs`, so its folder is not `labs`. | Open the notebook from that folder, as shown at the top of this guide, and run the cell again. |
| `ModuleNotFoundError` | The notebook is not using the **dataanalysis** kernel. | Choose **dataanalysis (3.13.1)** as the kernel (top right of the notebook), restart the kernel and run the cell again. In a terminal that runs a service, the environment must be active: `source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate`. |
| A number differs from this guide in more than the last digit | A cell was run twice or out of order, so a variable no longer holds what the text assumes. | Choose **Kernel → Restart Kernel…**, then run the cells again from the top, one by one. When you reach Step 2.6, stop the service as the step says, and start it again for Step 2.7. (To run the whole notebook in one go: stop the service in window 2, add a cell at the very top with `import os; os.environ["LAB7_AUTOSTART"] = "1"`, and choose **Kernel → Restart Kernel and Run All Cells…**. The notebook then starts and stops the service itself.) |
| The cell number stays `[*]` for a long time | The cell is still running. | Wait. No cell in this lab takes more than a few seconds; if it does, choose **Kernel → Interrupt Kernel** and run it again. |

---

## Teaching this lab to your own students

Students who can train a model often believe that deployment means "making a web page for it". This lab
separates three things that they tend to mix: the service (Lab 7), a user interface (Part 1), and an
integration (Part 2). The second part is the one they will meet in working life, and the one they have
never seen. Protect its time: if the room is slow, shorten Part 1, not Part 2.

**Mistakes you will see, and what to say**

| What students do | Why they do it | What works |
|---|---|---|
| Load the model file inside the Streamlit script | It is the shortest way to a working page. | Ask: and the register, and the mobile app? Three copies of a model are three models. One service, many clients. |
| Show the user `{"risk": 0.55, "flagged": true}` | It is what the service returns. | Have a classmate from another department read the page aloud and say what they would do. |
| Put all 30 fields on the form | "The model needs them." | Your turn 1: 18 of them change nothing. Then Part 2: the application already has them. |
| Change the service to fit the application (drop `extra="forbid"`, accept 1 and 0) | It makes the errors go away. | The errors were the useful part. A contract that accepts everything protects nobody. Translate on the application's side. |
| Write the translation without a test | It is "only a dictionary". | Check-your-understanding question 3. Ask for one test record with a known risk, kept with the code. |
| No time-out, no `try` | It works on their laptop. | Step 2.6, live: stop the service while their page is open. |
| Hide the refused record | An empty cell looks tidier than an error. | The refusal found a mistake in the school's data. Show it to the person who can correct it. |
| Change the threshold in the application | "The list was too long." | Your turn 4. Who decided the threshold on Day 2, with which numbers? Who decides now? |

**Running the lab with a class**

- Start with the service already running on every laptop (Part 0), and check it before you say anything
  about Streamlit. A room where a third of the services are down cannot follow Part 1.
- Part 1 invites play: colours, emojis, more sliders. Give it ten minutes of freedom and then stop it.
  The lesson is the last third of `teacher2.py`, the three failures, not the widgets.
- Before Step 2.2, ask the room: "the register has the students, the service has the model; what could
  possibly go wrong if we connect them?" Write the guesses on the board and tick them off as the steps
  find them.
- Step 2.6 and the last picture of Part 2 need the service to be stopped and started. Do it together,
  on your signal; otherwise half the room is in the wrong state for the next cell.
- Part 3, Step C needs a network on which laptops can reach each other. **Test it in the room before the
  course.** If the network does not allow it, do Steps A to C as a demonstration with two computers
  connected to your own hotspot or by cable, and let participants read the rest.
- Docker is a demonstration by the trainer at most, and only where Docker Desktop is installed and an
  internet connection is available for the first build. The lab is complete without it. To show the container to other computers you may also need administrator rights, to allow Docker through the firewall.
- In an RP computer lab without administrator rights, everything of Parts 0 to 2 works: all three
  programs listen on the laptop's own address, which needs no permission.

**An assessment idea.** Give students the register (`register1.py` and its database) and a running
service, and ask them to add the risk column. Mark four things, each by a test you run: the list shows
the right number of flagged students; a record that the service refuses is shown with its reason; the
list still loads when you stop the service; and the list loads in under five seconds for 130 students.
Then ask one question in writing: which sentence did you put under the table, and why? This task, with
the service task of Lab 7, is the assignment for Activity #12.

**Link to the rest of the week.** The next session asks what has to be watched now that the model is
used: the log lines you saw in window 2 all afternoon are its raw material. On Day 5, each team
deploys its own model in one of the two ways of this lab, as a page or as a column.
