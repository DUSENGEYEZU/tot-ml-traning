---
noteId: "1f83e750fa2811f1947d87be7834a9d9"
tags: []

---

# Day 5 — Team project: step-by-step brief

Friday 18 December 2026, 09:00–15:00 · teams of three or four · notebook: `project/Day5_project.ipynb`

**Goal.** Take one model the whole way in one morning: from the data to an optimized model (Activity #10), to an
interpretation that a non-technical reader can use (Activity #8), to a running service (Activity #12). Then show
it, and teach one step of it to the room.

**What is new.** Nothing. Every step of today was done in a lab this week. What is new is that nobody tells
you which step comes next, and that the choices are yours.

## What your team hands in

| # | What | Where it is | Ready by |
|---|---|---|---|
| 1 | The **notebook**, from the data to the final model | `project/Day5_project.ipynb` | 10:30 |
| 2 | The **record** of the final model, written before the test set was opened | `project/my_final_model.json` | 10:30 |
| 3 | A **one-page report** for a reader who will never open a notebook | paper, or a text file | 11:25 |
| 4 | A **running service** that passes its tests and gives the answers of the notebook | `project/my_service` | 12:10 |
| 5 | **Three sentences**: who may ask the service, whom its mistakes fall on, who answers for the decision | on the report | 12:10 |

A high score is not on this list. A model with a modest score, an honest record and a service that refuses
nonsense is a complete project. A model with a brilliant score and no record is not.

## The day

| Time | What | At the end |
|---|---|---|
| 09:00–09:15 | Briefing; form teams; choose a track; give out the roles | everybody knows what to do first |
| 09:15–10:30 | **Part 1**: data and optimization | deliverables 1 and 2: the test set has been opened, once |
| 10:30–10:45 | Break | |
| 10:45–11:25 | **Part 2a**: interpretation and the report | deliverable 3 |
| 11:25–12:10 | **Part 2b**: deployment | deliverables 4 and 5 |
| 12:10–12:30 | **Part 2c**: prepare the demo and the teaching segment | who says what, and in which order |
| 13:30–15:00 | Presentations: for each team a live demo, a teaching segment, and feedback | |

The times are tight on purpose, as in the mini-challenge of Lab 4. When a part ends, stop and go on with what
you have: a simple model that reaches the service is worth more than a refined one that does not.

**Roles.** Give them out at 09:00 and change them at the break if you like.

| Role | Does |
|---|---|
| Driver | types; the team's notebook runs on this laptop |
| Navigator | has this brief and the lab guides open, and says which step to reuse |
| Recorder | writes down every attempt and its score, keeps the time, and writes the report |
| Teacher (from 11:25) | prepares the teaching segment while the others deploy |

In a team of three, the recorder also prepares the teaching segment.

## Choose your track

**Track A — the mid-year model (recommended).** The school of this week comes back in January: "The grades of
the first period are in. Can your model use them, to tell us who needs support for the rest of the year?" The
data are the table you know, with one more column: `G1`, the grade of the first period, from 0 to 20. Every
step below is written for this track and was run on a computer before the course.

**Track B — your own dataset.** For teams that brought an anonymised dataset from their own teaching. The parts
and the deliverables are the same. The steps below then show the way, but nobody has run them on your data: plan
more time for Part 1, and read "Track B" at the end of this brief before you choose. If you are not sure that
your data are ready, take track A.

---

## Part 1 — Data and optimization (09:15–10:30)

Open JupyterLab, go to the folder `project`, and open `Day5_project.ipynb`.

Run its cells one by one, as on Day 4. This notebook is not made for *Run All Cells*: some cells wait for your
work, and one needs a service that you start yourself.

### Step 1.1 — Load the data

**Do.** Run the first two code cells.

**You should see.**

```text
Course data found: True
Record of the Day 2 model found: True
```

```text
519 students to learn from (80 at risk), 130 locked away
31 columns; the new one: G1, from 0 to 19, median 11
```

**Notice.** The same 519 and 130 students as all week: the split has not changed, so the test set is still the
one you opened on Day 2 for another model. For today's model it is closed again until Step 1.6.

### Step 1.2 — Two starting points

**Do.** Run the third code cell. It takes a few seconds.

**You should see.**

```text
the model of Day 2 (without G1)            ROC-AUC 0.846 (standard deviation 0.034)
the same settings, with G1                 ROC-AUC 0.949 (standard deviation 0.019)
```

**Notice.** The first line is the model of Day 2. The second is the same model with the new column. One column
has done more than all the tuning of Day 2. Before you start to optimize, ask the question of Lab 2: what is the
simplest thing that could work here? The answer may change what your report recommends.

### Step 1.3 — Baselines and a search (about 30 minutes)

**Do.** In the empty cells, with code from the labs:

| What | Take it from |
|---|---|
| A baseline that is not a model: for example, rank the students by `G1` alone | Lab 2, Part 1 (baselines); `roc_auc_score(y, -X["G1"])` |
| A search for at least one model, inside the pipeline | Lab 3, Part 1 (grid), Part 2 (randomized) or Part 3 (Optuna) |
| Every result with its standard deviation; every gain compared with the noise | Lab 3, Part 4; the function `measure` of this notebook |
| A table of all attempts, kept by the recorder | Lab 4, Part 4 (`attempt`) |

**Rules.** They are those of Day 2: the search runs inside the pipeline; every comparison is made by
cross-validation on the 519 training students; the test set takes no part.

### Step 1.4 — Choose one final model (10:05 at the latest)

Write three sentences in a markdown cell: what you tried, what you chose, and why. "It has the highest number"
is not a reason if the difference is smaller than the noise. A simpler model with the same score is the better
choice: it is easier to explain, to deploy and to check.

### Step 1.5 — Choose the threshold with the user

The school said on Day 2: "Our counsellors can follow one student in five." Ask the trainer, who plays the
school, whether that is still so, and choose your threshold from the answer, as in Lab 4, Part 3
(`cross_val_predict`, then the risk of the student in the position that the school can afford). Describe the
result in the school's units: so many students called in, so many of them really at risk.

### Step 1.6 — Write the record, then open the test set, once

**Do.** Fill in the three lines of the cell under "Step 1.6" and run it. Then run the next cell, **once**.

**You should see** one line, with your numbers. With the plainest choices (the grid of Lab 3, Part 1, and one
student in five) it is:

```text
test ROC-AUC 0.921 | flagged 38 of 130 | found 19 of the 20 at risk
```

**Notice.** The record `my_final_model.json` now exists, with the time at which it was written. From this
moment the model is not changed: not its settings, not its threshold. If your test result is lower than
cross-validation promised, report it as it is, with the reason you think most likely. You know from Day 2 that
130 students leave room for chance.

**Checkpoint, 10:30.** Deliverables 1 and 2 exist. Show the trainer the line of Step 1.6.

---

## Part 2a — Interpretation and the one-page report (10:45–11:25)

### Step 2a.1 — What does the model rely on, and how do you know?

**Do.** Use at least one of these, and write down what it shows:

| What | Take it from |
|---|---|
| The weights of a logistic regression that are not zero | Lab 6, Your turn 6 |
| Permutation importance on the test set | Lab 6, Step 5.2 |
| SHAP for the whole test set, and for one student | Lab 6, Steps 5.3 and 5.4 |

Then make **one experiment that changes one thing**, as in Lab 6, Step 4.3. For example: take one test student,
change only `G1`, and watch the risk. A statement about what the model uses is a claim; the experiment is the
evidence.

### Step 2a.2 — The mistakes, one by one and group by group

**Do.** List the students at risk whom your model missed, and look at their rows (Lab 6, Part 3). Then compare
the two schools: of the students who **passed**, how many were flagged at each school (Lab 8b, Step 4.1)?
Is the difference between the schools larger or smaller than the one you found yesterday for the model of Day 2?

### Step 2a.3 — The report

One page, five parts, at most 150 words and one picture or table, for the head teacher (Day 3, last session):

| Part | What it says |
|---|---|
| 1 The model and its test | what it is for, and on which students it was tested |
| 2 Results | in counts: so many called in, so many of them rightly, so many missed |
| 3 The mistakes | the most common kind, and whom they fall on |
| 4 What it relies on | a statement, and the experiment behind it |
| 5 What we recommend | use, limits, the next step; and whether a model is needed at all |

Counts, not rates. One sentence for each finding. And what the result does not show.

**Checkpoint, 11:25.** Deliverable 3 exists, on paper or in a file.

---

## Part 2b — Deployment (11:25–12:10)

From here on you need the **four windows** of Lab 7. Close every service that is still running from yesterday
(**Ctrl + C** in its window).

### Step 2.1 — Your own copy of the service

**Do.** Run the cell under "Step 2.1".

**You should see** (with your model's name and threshold):

```text
my_service contains: ['app1_hello.py', 'app2_predict.py', 'app3_validated.py', 'app4_batch.py', 'app5_logged.py']
the label says: {'model': 'mid-year model of the reference team', 'threshold': 0.2213, 'scikit-learn': '1.9.1', 'trained on': '519 students'} | columns: 31
```

**Notice.** `project/my_service` is a copy of the folder `service` of Day 4, with **your** model file and
**your** label in its folder `models`. The service of Day 4 is untouched. The label has 31 columns: the model
now expects `G1`.

### Step 2.2 — One example student

**Do.** Run the cell under "Step 2.2".

**You should see** (the numbers depend on your model):

```text
student.json: a student with G1 = 0, failures = 0; risk in the notebook 0.934
wrong.json: the same student with G1 = 25
```

### Step 2.3 — By hand: one more line in the contract

The contract of Lab 7 does not know `G1`, and it forbids unknown fields. In JupyterLab, open
`project/my_service/app3_validated.py` (double-click), and find the last line of the class `Student`:

```python
    absences: int | None = Field(default=None, ge=0, le=100)  # may be unknown
```

Add this line below it, with the same four spaces in front, and save (**Ctrl + S**):

```python
    G1: int = Field(ge=0, le=20)                              # the grade of the first period
```

`ge=0, le=20` says that a grade below 0 or above 20 is refused. That is all the service needs: its other
programs take the contract from this file.

### Step 2.4 — Start your service

**Do.** In window 2 (a Miniforge Prompt):

```
conda activate mltot
cd C:\ML-ToT\project\my_service
python -m uvicorn app5_logged:app --port 8000
```

**You should see.**

```text
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

The prompt must show `C:\ML-ToT\project\my_service`, **not** `C:\ML-ToT\service`: from the other folder you
would start the model of Day 2. `app5_logged` is the service with the log (Lab 8b), so your service keeps a log
from its first request on.

### Step 2.5 — Does the service give the answers of the notebook?

**Do.** Back in the notebook, run the cell under "Step 2.5".

**You should see** (with your numbers; the last line must say `True`):

```text
the service says: mid-year model of the reference team | threshold 0.2213
130 predictions, 38 students flagged (in the notebook: 38)
the same risks as in the notebook: True
```

**Notice.** The first line shows the name of **your** model: you are talking to the right service. If it shows
"tuned logistic regression", the service of Day 4 is running: stop it and repeat Step 2.4. The same number of
students flagged as in Step 1.6, and the same risks: that identity, checked and not assumed, is what "the
model is deployed" means.

### Step 2.6 — Test it, and send it what it should refuse

**Do.** In window 4 (a second Miniforge Prompt), go to the same folder and run the tests of Lab 7:

```
conda activate mltot
cd C:\ML-ToT\project\my_service
python test_service.py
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

**Do.** The cell of Step 2.2 also wrote `wrong.json`: the same student with a grade of 25. Send both files:

```
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @student.json
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @wrong.json
```

**You should see** two answers. The first has **your** numbers: the risk that the cell of Step 2.2 printed for
this student, and the threshold you chose. With the model of the reference run they are 0.934 and 0.2213:

```text
{"risk":0.934,"flagged":true,"threshold":0.2213}
{"detail":[{"type":"less_than_equal","loc":["body","G1"],"msg":"Input should be less than or equal to 20","input":25,"ctx":{"le":20}}]}
```

**Notice.** A grade of 25 is refused with a sentence that names the field. You added one line to the contract,
and the service already protects the new input.

### Step 2.7 — Optional: a page for teachers

*If it is before 11:55. Otherwise go on to Step 2.8: the service is the deliverable, the page is an extra.*

**Do.** Run the cell under "Step 2.7". Then open `project/my_page/teacher2.py` in JupyterLab, find the line

```python
    student["Dalc"] = right.slider("Alcohol on school days (1 very low, 5 very high)", 1, 5, 1)
```

add this line below it, with the same four spaces in front, and save:

```python
    student["G1"] = right.slider("Grade of the first period (0 to 20)", 0, 20, 11)
```

In window 4:

```
cd C:\ML-ToT\project\my_page
python -m streamlit run teacher2.py
```

Open `http://localhost:8501`. Move the new slider and click **Estimate the risk**. For the model of the
reference run, the typical student has a risk of 51% with a grade of 6, and of 2% with a
grade of 15.

**Then put the page right.** Its last sentence still gives the test result of the Day 2 model ("12 of 40
proposed students…"). Replace it with **your** result of Step 1.6. A page that quotes another model's test is
worse than a page that quotes none.

### Step 2.8 — The log, and three sentences

**Do.** In JupyterLab, open `project/my_service/logs/predictions.jsonl`: every student your service has
assessed is there, with the name of your model, and every refusal with its reason.

Then write, under your report, one sentence for each of the last three rows of yesterday's checklist:

1. **Who may ask** this service, and how would you make sure?
2. **Whom do the mistakes fall on?** (You measured it in Step 2a.2.)
3. **Who answers for the decision** when a flagged student is called in, and can that person overrule the model?

**Checkpoint, 12:10.** Deliverables 4 and 5 exist. Leave the service running, or note the command of Step 2.4:
you will start it again for the demo.

---

## Part 2c — Prepare the demo and the teaching segment (12:10–12:30)

Each team has **25 minutes** this afternoon:

| Minutes | What | By |
|---|---|---|
| 5 | **Live demo**: the result of Step 1.6 in one sentence; then the running service: one correct request, one wrong one, and the log | the driver |
| 15 | **Teaching segment**: teach the room **one step** of your project, as you would teach it to your own students | the teacher |
| 5 | The other teams fill in the two feedback forms; questions from the room | everybody |

**The teaching segment.** Choose one step from one of the three activities: for example, why the search runs
inside the pipeline (#10), how to read which mistakes a model makes (#8), or why a service needs a contract
(#12). Fifteen minutes, with your own project as the example. The forms in `Day5_forms.md` say what the room will
look for: one aim that is said at the start; a real output, not a slide about one; one mistake that students
make, and what works against it; one question to the room **before** the result is shown; and the time kept.
You are not asked to present your project a second time, and not to cover a whole activity.

---

## Track B — your own dataset

The parts, the times and the five deliverables are the same. What changes:

| Step | With your own data |
|---|---|
| 1.1 | Load your table in place of the second code cell. Remove every column that would not be known when the prediction is made (Lab 1, Part 3): this is where most projects with new data go wrong. Split once, with a fixed `random_state`, and do not look at the test part. |
| 1.2 | `make_model` works for any table with numbers and categories. If your target is not 0 or 1, make it so first, and say in the report what 1 means. |
| 1.5 | You need a user, and a need of that user in numbers. Invent one if you must, and write it down. |
| 2.3 | The contract is yours to write: replace the fields of the class `Student` in `my_service/app3_validated.py` by one line for each of your columns, with its type and its limits (Lab 7, Part 4). Keep `extra="forbid"`. |
| 2.6 | `test_service.py` sends `failures`, `school` and `absences`: change these three tests to fields of your own data. |
| 2.7 | Skip the page. |

If, at 10:30, your data are not yet in a state in which a model can be trained, change to track A: open the
notebook again from the top. A complete project on the course data is worth more than half a project on your
own.

---

## If something goes wrong

| What you see | Likely cause | What to do |
|---|---|---|
| `AssertionError: Fill in the cell above, and run it, first.` | `final_model` or `threshold` is still `None` | Fill in the cell of Step 1.6 and run it, then run the test cell again. |
| In Step 2.5: `ConnectionError` | No service is running | Step 2.4, in window 2. |
| In Step 2.5: `AssertionError: The service refused the request (422): G1: Extra inputs are not permitted` | The service of Day 4 is running, not yours; or the line of Step 2.3 was not saved | Stop the service (Ctrl + C). Check the folder in the prompt, check Step 2.3, start again. |
| The service does not start: `IndentationError` or `SyntaxError`, with `app3_validated.py` in the last lines | The new line of Step 2.3 has too few or too many spaces in front | It must begin exactly under the line above it: four spaces. |
| `error while attempting to bind on address ('127.0.0.1', 8000)` | Another service still has port 8000 | Find its window and press Ctrl + C. |
| Step 2.5 says `False` in its last line | The model was changed after the cell of Step 2.1 was run | Run the cells of Steps 2.1 and 2.2 again, then restart the service (Ctrl + C, then Step 2.4): a service reads its model once, when it starts. |
| `curl: Failed to open wrong.json` | The prompt is in another folder, or the cell of Step 2.2 was not run | `cd C:\ML-ToT\project\my_service`; run the cell of Step 2.2. |
| You want to start again from nothing | | In File Explorer, delete the folders `project\my_service` and `project\my_page` and the file `my_final_model.json`, then run the notebook from the top. |
