# Lab 4 — Imbalanced data, the threshold and the final model: step-by-step guide

Day 2, 13:30–15:00 (Parts 0 to 3) and 15:15–16:30 (Parts 4 and 5) · about 120 minutes · notebook: `Lab4_imbalance_and_final_model.ipynb`

**Goal.** Deal with a rare class without fooling yourself: compare class weights and SMOTE with simply moving
the threshold, choose the threshold with the user, improve a reference model within a fixed budget, and
open the test set once.

**Before you start.** Lab 3, or at least the file `results/lab3_best_params.json` (it is included ready-made).

**What this lab produces.** The final model of the week, with its threshold and its test result, written to
`results/lab4_final_model.json`. Day 4 deploys this model.

## How to use this guide

1. Open **Miniforge Prompt** (or Anaconda Prompt) and type:
   ```
   conda activate mltot
   cd C:\ML-ToT
   jupyter lab
   ```
2. In JupyterLab, double-click `labs` in the file list on the left, then `Lab4_imbalance_and_final_model.ipynb`.
3. Work through the notebook from top to bottom. For every step: read the text, click the grey
   code cell, press **Shift + Enter**, and compare what appears with **You should see** in this guide.

Each step below gives the code (the same as in the notebook), **Why** you run it, what **You should
see**, and what to **Notice**. Small differences in the last decimal place are normal. A different
number, a missing table or a red error message is not: see *If something goes wrong* at the end.

The **Your turn** boxes are short exercises. They do not block you: the notebook runs to the end
even if you skip them. Their answers are at the end of this guide.

## Contents

- Part 0 — Set up (5 min)
- Part 1 — A rare class: what it does, and three answers (25 min)
- Part 2 — The SMOTE trap (15 min)
- Part 3 — Choose the threshold with the user (20 min)
- Part 4 — Mini-challenge: improve the reference (40 min)
- Part 5 — Open the test set, once (15 min)
- Answers to the Your-turn exercises
- If something goes wrong
- Teaching this lab to your own students

---

## Part 0 — Set up

*about 5 minutes*

Lab 3 left us with three tuned models that the data cannot tell apart, all with a ROC-AUC of about 0.84. A
ROC-AUC says how well a model *ranks* students. It does not say how many students the model will actually
flag. Lab 2 showed the problem: with the default threshold, most at-risk students were missed, because only
15% of students are at risk. This lab deals with that, and then finishes the work of Days 1 and 2.

### Step 0.1 — Import the libraries and find the folders

**Why.** New today is the library **imbalanced-learn** (imported as `imblearn`). It provides SMOTE, and its
own `Pipeline`, which we use from now on in place of scikit-learn's. The reason comes in Part 1.

**Do.** Run this cell:

```python
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline            # like scikit-learn's Pipeline, but it accepts a resampling step
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

pd.set_option("display.width", 140)
plt.rcParams["figure.figsize"] = (6, 4)
plt.rcParams["figure.dpi"] = 110

DATA = Path.cwd().parent / "data"
RESULTS = Path.cwd().parent / "results"
RANDOM_STATE = 42

print("Data folder found:", DATA.exists())
print("Settings of Lab 3 found:", (RESULTS / "lab3_best_params.json").exists())
```

**You should see.**

```text
Data folder found: True
Settings of Lab 3 found: True
```

### Step 0.2 — Load the data and rebuild the pipeline

**Why.** The same data, split and folds as before. `make_model` has two small changes. It accepts an
optional `sampler`, a step that changes the number of rows, placed between the preparation and the model.
And it finds the numeric and the categorical columns by itself (`make_column_selector`) and no longer
from two fixed lists, so that a pipeline still works if you add a column of your own in Part 4.

**Do.** Run this cell:

```python
clean = pd.read_csv(DATA / "student" / "student_clean.csv")
X = clean.drop(columns=["G1", "G2", "G3", "passed"])
passed = clean["passed"]

X_train, X_test, passed_train, passed_test = train_test_split(
    X, passed, test_size=0.2, stratify=passed, random_state=RANDOM_STATE)       # exactly as in Labs 1 to 3
y_train, y_test = 1 - passed_train, 1 - passed_test                              # 1 = at risk
at_risk = (y_train == 1).to_numpy()


def make_model(estimator, sampler=None):
    """The preprocessing of Lab 1, an optional resampling step, then any model."""
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
         make_column_selector(dtype_exclude="number")),
    ])
    steps = [("preprocess", preprocess)]
    if sampler is not None:
        steps.append(("balance", sampler))
    steps.append(("model", estimator))
    return Pipeline(steps)


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
repeated3 = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)

print(f"training set: {len(X_train)} students, {at_risk.sum()} at risk ({at_risk.mean():.1%})")
print(f"test set:     {len(X_test)} students (closed until Part 5)")
```

**You should see.**

```text
training set: 519 students, 80 at risk (15.4%)
test set:     130 students (closed until Part 5)
```

### Step 0.3 — Load the tuned models of Lab 3

**Why.** The searches of Lab 3 are not repeated. Their results are read from the file that Lab 3 wrote, and
three small functions build the tuned models from it. `**extra` lets us add one more setting later, for
example `tuned_lr(class_weight="balanced")`.

**Do.** Run this cell:

```python
saved = json.loads((RESULTS / "lab3_best_params.json").read_text())


def tuned_lr(**extra):
    return LogisticRegression(random_state=RANDOM_STATE, **saved["logistic regression"], **extra)


def tuned_rf(**extra):
    return RandomForestClassifier(random_state=RANDOM_STATE, **saved["random forest"], **extra)


def tuned_gb(**extra):
    return HistGradientBoostingClassifier(random_state=RANDOM_STATE, **saved["gradient boosting"], **extra)


def measure(pipeline):
    """Mean and standard deviation of ROC-AUC over 15 validation folds (5 folds, 3 repeats)."""
    scores = cross_val_score(pipeline, X_train, y_train, cv=repeated3, scoring="roc_auc")
    return scores.mean(), scores.std()


for name, model in [("logistic regression", tuned_lr()), ("random forest", tuned_rf()), ("gradient boosting", tuned_gb())]:
    mean, std = measure(make_model(model))
    print(f"{name:20s} ROC-AUC {mean:.3f} ± {std:.3f}")
```

**You should see.**

```text
logistic regression  ROC-AUC 0.846 ± 0.034
random forest        ROC-AUC 0.844 ± 0.043
gradient boosting    ROC-AUC 0.839 ± 0.036
```

**Notice.** 0.846, 0.844 and 0.839: the numbers at the end of Lab 3, reproduced from a text file. The three
models are within 0.007 of each other, with a standard deviation of about 0.04. For Parts 1 to 3 we work
with the **logistic regression**: it is the simplest of the three, it uses only 14 columns, and a teacher
can read it. Nothing in the scores speaks against it.

---

## Part 1 — A rare class: what it does, and three answers

*about 25 minutes*

A model fitted on 439 students who passed and 80 who failed learns, correctly, that failing is unlikely. For
almost every student its estimated risk stays below 0.5, so with the default threshold almost nobody is
flagged. Three answers are commonly given:

1. **Class weights**: tell the model that a mistake on an at-risk student costs more.
2. **Resampling**: change the training data until the classes are balanced, for example with **SMOTE**,
   which invents new at-risk students.
3. **Move the threshold**: leave the model alone and flag students from a lower risk.

Textbooks present the first two as the solution to imbalance. We measure all three.

### Step 1.1 — See the problem: the tuned model at threshold 0.5

**Why.** Two helpers for the whole lab. `out_of_fold_risk` is the `cross_val_predict` of Lab 2: every
student gets a risk from a model that has not seen him or her. `describe` turns those risks and a
threshold into the numbers that matter: how many students are **flagged**, how many of the 80 at-risk
students are **found**, recall, precision, and the average risk the model gives.

**Do.** Run this cell:

```python
def out_of_fold_risk(pipeline):
    """For every training student, the risk given by a model that was fitted without that student."""
    return cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]


def describe(risk, threshold=0.5):
    """What happens when every student whose risk reaches the threshold is flagged."""
    flagged = risk >= threshold
    found = int((flagged & at_risk).sum())
    return {"ROC-AUC": roc_auc_score(y_train, risk), "threshold": threshold, "flagged": int(flagged.sum()),
            "found": found, "recall": found / at_risk.sum(), "precision": found / max(flagged.sum(), 1),
            "mean risk": risk.mean()}


risk_plain = out_of_fold_risk(make_model(tuned_lr()))

table = {"tuned logistic regression": describe(risk_plain)}
pd.DataFrame.from_dict(table, orient="index").round(3)
```

**You should see.**

```text
                           ROC-AUC  threshold  flagged  found  recall  precision  mean risk
tuned logistic regression    0.846        0.5       25     18   0.225       0.72      0.153
```

**Notice.** A ROC-AUC of 0.846, and the model flags 25 students out of 519 and finds 18 of the 80 at risk: a
recall of 0.225. When it does flag a student it is usually right (precision 0.72), but it stays silent
about three at-risk students in four. One more number, for later: the **mean risk** is 0.153, and the
real share of at-risk students is 0.154. The model's risks are honest probabilities.

### Step 1.2 — Answer 1: class weights

**Why.** `class_weight="balanced"` makes every at-risk student count as much as 5.5 passing students while
the model is fitted (439 / 80), so that the two classes weigh the same in total. Nothing else changes:
same data, same pipeline, same folds.

**Do.** Run this cell:

```python
risk_weighted = out_of_fold_risk(make_model(tuned_lr(class_weight="balanced")))

table["with class_weight='balanced'"] = describe(risk_weighted)
pd.DataFrame.from_dict(table, orient="index").round(3)
```

**You should see.**

```text
                              ROC-AUC  threshold  flagged  found  recall  precision  mean risk
tuned logistic regression       0.846        0.5       25     18   0.225      0.720      0.153
with class_weight='balanced'    0.837        0.5      132     56   0.700      0.424      0.368
```

**Notice.** Now 132 students are flagged and 56 of the 80 are found: recall 0.70. That looks like a great
improvement. Look at the other columns before believing it. The **ROC-AUC went down**, from 0.846 to
0.837: the model does not rank the students any better, slightly worse in fact. And the **mean risk** is
now 0.368. This model claims that an average student has a 37% risk of failing; the truth is 15%. Its
outputs can still be compared with each other, but they are no longer probabilities.

### Step 1.3 — Answer 2: SMOTE, inside the pipeline

**Why.** **SMOTE** (Synthetic Minority Over-sampling Technique) creates new at-risk students. It takes a
real at-risk student, picks one of his or her nearest at-risk neighbours, and places a new, invented
student somewhere on the line between the two. The first four lines show what that does to our training
set. The last three lines are how SMOTE must be used: as a step **inside the pipeline**
(`sampler=SMOTE(...)`). Then it is applied to the training folds only, and each validation fold keeps
its real students. This is what imbalanced-learn's `Pipeline` is for; scikit-learn's own pipeline does
not accept a step that changes the number of rows.

**Do.** Run this cell:

```python
prepared = make_model(tuned_lr()).named_steps["preprocess"].fit_transform(X_train)
resampled_X, resampled_y = SMOTE(random_state=RANDOM_STATE).fit_resample(prepared, y_train)
print(f"before SMOTE: {prepared.shape[0]} students, {int(y_train.sum())} at risk")
print(f"after SMOTE:  {resampled_X.shape[0]} students, {int(resampled_y.sum())} at risk")

risk_smote = out_of_fold_risk(make_model(tuned_lr(), sampler=SMOTE(random_state=RANDOM_STATE)))

table["with SMOTE"] = describe(risk_smote)
pd.DataFrame.from_dict(table, orient="index").round(3)
```

**You should see.**

```text
before SMOTE: 519 students, 80 at risk
after SMOTE:  878 students, 439 at risk
                              ROC-AUC  threshold  flagged  found  recall  precision  mean risk
tuned logistic regression       0.846        0.5       25     18   0.225      0.720      0.153
with class_weight='balanced'    0.837        0.5      132     56   0.700      0.424      0.368
with SMOTE                      0.825        0.5      128     54   0.675      0.422      0.336
```

**Notice.** SMOTE adds 359 invented students, so that both classes have 439. The result is close to that of
the class weights: 128 flagged, 54 found, recall 0.675, and again a lower ROC-AUC (0.825) and an inflated
mean risk (0.336). Two methods that sound very different do almost the same thing: both make the model
behave as if half of the students were at risk.

### Step 1.4 — Answer 3: leave the model alone and move the threshold

**Why.** A fair comparison flags the same number of students. The model with class weights flagged 132. We
go back to the plain model of Step 1.1, sort its risks, and take as threshold the risk of the student in
position 132 from the top. Nothing is refitted.

**Do.** Run this cell:

```python
same_number = table["with class_weight='balanced'"]["flagged"]
lower_threshold = float(np.sort(risk_plain)[-same_number])

table[f"plain model, threshold {lower_threshold:.3f}"] = describe(risk_plain, lower_threshold)
pd.DataFrame.from_dict(table, orient="index").round(3)
```

**You should see.**

```text
                              ROC-AUC  threshold  flagged  found  recall  precision  mean risk
tuned logistic regression       0.846      0.500       25     18   0.225      0.720      0.153
with class_weight='balanced'    0.837      0.500      132     56   0.700      0.424      0.368
with SMOTE                      0.825      0.500      128     54   0.675      0.422      0.336
plain model, threshold 0.174    0.846      0.174      132     59   0.738      0.447      0.153
```

**Notice.** The plain model, with a threshold of 0.174, flags the same 132 students' worth of work and
finds **59** of the 80: recall 0.738, precision 0.447. That is better than the class weights (56 found)
and better than SMOTE (54 found, with 128 flagged), and its risks are still honest probabilities. On this
data, class weights and SMOTE are a complicated way of lowering the threshold, and a slightly worse one.
This is not a law. On other data, with other models, resampling sometimes helps the ranking. But it has
to *show* that it helps, in the ROC-AUC or in recall at an equal number of flagged students, and never
in recall at 0.5 alone.

### Your turn 1

Do Steps 1.1 and 1.2 for the **tuned random forest**: its out-of-fold risks without and with
`class_weight="balanced"`, described at the threshold 0.5. How many students does the plain forest
flag?

*Hint.* `out_of_fold_risk(make_model(tuned_rf()))` and `out_of_fold_risk(make_model(tuned_rf(class_weight="balanced")))`.
Put the two `describe(...)` results in a new dictionary and show it with
`pd.DataFrame.from_dict(..., orient="index").round(3)`.

*Answer: at the end of this guide.*

---

## Part 2 — The SMOTE trap

*about 15 minutes*

SMOTE is the resampling method students meet first, and the one most often used wrongly. The wrong way looks
natural: balance the data, *then* evaluate. It is the mistake of Lab 1 again, in its most damaging form.

### Step 2.1 — The wrong way: SMOTE first, then cross-validation

**Why.** `resampled_X` and `resampled_y` are the balanced training set of Step 1.3: 519 real students and
359 invented ones. Here we do what many tutorials do: hand this balanced table to `cross_val_score`. We
use the tuned random forest, because the effect is strongest for models that can memorise.

**Do.** Run this cell:

```python
wrong = cross_val_score(tuned_rf(), resampled_X, resampled_y, cv=cv, scoring="roc_auc")

print(f"students in the cross-validation: {resampled_X.shape[0]}, of which invented: {resampled_X.shape[0] - len(X_train)}")
print(f"ROC-AUC, SMOTE before the cross-validation: {wrong.mean():.3f}")
```

**You should see.**

```text
students in the cross-validation: 878, of which invented: 359
ROC-AUC, SMOTE before the cross-validation: 0.969
```

**Notice.** 0.969. The same forest scored 0.844 at the start of this lab. Nothing about the model has
improved. Remember how SMOTE works: every invented student lies **between two real at-risk students**.
When the 878 rows are cut into folds, an invented student lands in the training part while one of the
two students he or she was made from lands in the validation part. The model is tested on students whose
near-copies it has seen. In the validation folds, half of the "students" are invented too, so the score
does not even describe real students.

### Step 2.2 — The right way: SMOTE inside the pipeline

**Why.** The same forest and the same SMOTE, but as a step of the pipeline. In each of the five rounds,
SMOTE now sees only the four training folds; the fifth fold is validated as it is, with real students
and the real share of 15% at risk.

**Do.** Run this cell:

```python
right = cross_val_score(make_model(tuned_rf(), sampler=SMOTE(random_state=RANDOM_STATE)),
                        X_train, y_train, cv=cv, scoring="roc_auc")

without = cross_val_score(make_model(tuned_rf()), X_train, y_train, cv=cv, scoring="roc_auc")

print(f"ROC-AUC, SMOTE inside the pipeline: {right.mean():.3f}")
print(f"ROC-AUC, no SMOTE at all:           {without.mean():.3f}")
```

**You should see.**

```text
ROC-AUC, SMOTE inside the pipeline: 0.848
ROC-AUC, no SMOTE at all:           0.850
```

**Notice.** 0.848 in place of 0.969. The difference, 0.12, was produced by the order of two operations and
by nothing else. A student who reports 0.97 has not cheated; the code ran without any warning. The
model would then meet real students and perform at about 0.85. The third line completes the picture:
without any SMOTE the forest scores 0.850 on the same folds, so SMOTE, used correctly, brought nothing
here. Three rules follow. Resample
**inside** the pipeline. **Never** resample validation or test data. And be suspicious of any jump in
the score that appears when balancing is introduced.

### Your turn 2

Repeat the two measurements of Part 2 with the **tuned logistic regression** in place of the
forest. Is the trap as deep for a linear model?

*Hint.* `cross_val_score(tuned_lr(), resampled_X, resampled_y, cv=cv, scoring="roc_auc")` is the wrong way.
For the right way, give `make_model(tuned_lr(), sampler=SMOTE(random_state=RANDOM_STATE))`, `X_train` and
`y_train` to `cross_val_score`.

*Answer: at the end of this guide.*

---

## Part 3 — Choose the threshold with the user

*about 20 minutes*

Part 1 ended with a simple conclusion: keep the plain model, and choose the threshold. But *which* threshold?
The data cannot answer that. A lower threshold finds more at-risk students and flags more students who would
have passed. How many false alarms are acceptable depends on what a flag triggers and what it costs, and that
is known to the school, not to the data scientist. Your job is to show the school what each choice means.

### Step 3.1 — Show what each choice means

**Why.** A threshold is hard to discuss with a head teacher: "0.21" means nothing to him or her. The
**number of students** who will be flagged does. So the table is organised by workload: what happens if
the 10%, 15%, ... 30% of students with the highest risks are flagged. The plot shows the same for every
possible number.

**Do.** Run this cell:

```python
choices = {}
for share in [0.10, 0.15, 0.20, 0.25, 0.30]:
    n = round(share * len(risk_plain))
    choices[f"flag {share:.0%} of students"] = describe(risk_plain, float(np.sort(risk_plain)[-n]))
print(pd.DataFrame.from_dict(choices, orient="index")[["threshold", "flagged", "found", "recall", "precision"]].round(3))

order = np.argsort(-risk_plain)                       # students from the highest risk to the lowest
found_so_far = np.cumsum(at_risk[order])
number_flagged = np.arange(1, len(order) + 1)
plt.plot(number_flagged, found_so_far / at_risk.sum(), label="recall")
plt.plot(number_flagged, found_so_far / number_flagged, label="precision")
plt.axhline(at_risk.mean(), linestyle="--", color="grey", label="flagging at random")
plt.xlabel("number of students flagged, highest risks first")
plt.xlim(0, 300)
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
plt.show()
```

**You should see.**

A table with five lines, then a plot with a rising recall curve and a falling precision curve.

```text
                      threshold  flagged  found  recall  precision
flag 10% of students      0.357       52     33   0.412      0.635
flag 15% of students      0.257       78     39   0.488      0.500
flag 20% of students      0.209      104     45   0.562      0.433
flag 25% of students      0.179      130     57   0.712      0.438
flag 30% of students      0.149      156     62   0.775      0.397
```

![Output of step 3.1](img/lab4_3_1.png)

**Notice.** Each line is a different agreement between the model and the school. Flagging 20% (104
students) finds 45 of the 80 at risk. Flagging 25% (130 students) finds 57: the 26 extra students
contain 12 who are really at risk, so precision does not fall (0.433 and 0.438). Beyond that, each extra
student flagged brings less. In the plot, precision stays far above the dashed line, which is what
flagging students at random would achieve. A table like this one, not a ROC-AUC, is what you bring to
the meeting with the school.

### Step 3.2 — Fix the threshold

**Why.** Suppose the school answers: "Our counsellors can follow one student in five." That sentence fixes
the threshold. We take the risk of the student in position 104 of 519 and keep it. From now on the
threshold is a number, 0.209, and it is part of the model: it will be saved with it and deployed with
it.

**Do.** Run this cell:

```python
capacity = round(0.20 * len(risk_plain))                 # the school can follow one student in five
threshold = float(np.sort(risk_plain)[-capacity])
chosen = describe(risk_plain, threshold)

print(f"threshold {threshold:.3f}: flags {chosen['flagged']} students and finds {chosen['found']} of the {at_risk.sum()} at risk")
print(f"recall {chosen['recall']:.3f}   precision {chosen['precision']:.3f}")
print(f"{chosen['flagged']} students chosen at random would contain about {chosen['flagged'] * at_risk.mean():.0f} at risk")
```

**You should see.**

```text
threshold 0.209: flags 104 students and finds 45 of the 80 at risk
recall 0.562   precision 0.433
104 students chosen at random would contain about 16 at risk
```

**Notice.** With the threshold 0.209 the model flags 104 students and finds 45 of the 80 at risk. Without a
model, 104 students chosen at random would contain about 16. That comparison, 45 against 16, is the
value of the whole project in one line, and it is a sentence the school understands. Compare it with
where we started in Step 1.1: the same model, with the threshold 0.5, found 18.

### Your turn 3

The school changes its mind: "We must find at least three at-risk students in four." How many
students have to be flagged to reach a recall of 0.75, at which threshold, and with what precision?

*Hint.* Use `order`, `found_so_far` and `number_flagged` from Step 3.1. Three in four of 80 is 60.
`np.argmax(found_so_far >= 60)` is the position of the first student at which 60 have been found. The
threshold is the risk of that student: `risk_plain[order][position]`.

*Answer: at the end of this guide.*

### Your turn 4

We chose the logistic regression because the three ROC-AUC values cannot be told apart. Check
the choice at the school's own operating point: for each of the three tuned models, how many at-risk
students are among the 104 highest risks? Do it for five different ways of cutting the folds
(`random_state` 0 to 4) and print the five counts for each model.

*Hint.* Write a loop over the three models and, inside, a loop over `seed in range(5)`. In it:
`folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`, then
`risk = cross_val_predict(make_model(model), X_train, y_train, cv=folds, method="predict_proba")[:, 1]`,
then `at_risk[np.argsort(-risk)[:104]].sum()`.

*Answer: at the end of this guide.*

---

## Part 4 — Mini-challenge: improve the reference

*about 40 minutes*

You now have a reference: the tuned logistic regression, ROC-AUC 0.846 ± 0.034. For the next half hour, work
in teams of two or three and try to do better.

**The rules**

1. **30 minutes.** Stop when the trainer says so, wherever you are.
2. Every idea is scored with `attempt(name, pipeline)`, the function of Step 4.1. It uses the same 15
   validation folds for everybody and writes each attempt into the table. **At most 8 attempts.**
3. The **test set is not touched**. It is opened in Part 5: once for the reference model, and once for the
   one model your team chooses.
4. At the end, choose your final model and write **three sentences**: what you tried, what you chose, and
   why. "It has the highest number" is not a reason if the difference is smaller than the noise.

**Ideas, from cheap to expensive**

- *Another threshold policy, class weights or SMOTE.* You have measured these: do they change the ROC-AUC?
- *New columns.* Total alcohol consumption (`Dalc + Walc`), the parents' education together (`Medu + Fedu`),
  a flag for many absences. Add them inside the pipeline with a `FunctionTransformer` (see the hint).
- *Fewer columns.* The logistic regression kept 14 of 56. Does a forest improve on those columns only?
- *Another model family.* The support vector machine was second in Lab 2 and has never been tuned.
- *A wider search.* In Lab 3 the best learning rate of gradient boosting sat on the edge of its range.
- *Several models together.* `VotingClassifier(..., voting="soft")` averages the risks of several models.

### Step 4.1 — Set up the scoreboard

**Why.** A challenge needs a referee. `attempt` measures every idea in the same way (5 folds, 3 repeats, the
cuts of Lab 3) and keeps a record of everything that was tried, including what did not work. The first
line of the table is the reference; `gain` is the difference from it, and `gain / std` relates the gain
to the noise, as in Lab 3.

**Do.** Run this cell:

```python
attempts = {}


def attempt(name, pipeline):
    """Score one idea on the 15 validation folds and add it to the scoreboard."""
    scores = cross_val_score(pipeline, X_train, y_train, cv=repeated3, scoring="roc_auc")
    attempts[name] = {"ROC-AUC": scores.mean(), "std": scores.std()}
    board = pd.DataFrame.from_dict(attempts, orient="index")
    board["gain"] = board["ROC-AUC"] - board["ROC-AUC"].iloc[0]
    board["gain / std"] = board["gain"] / board["std"]
    return board.round(3)


attempt("reference: tuned logistic regression", make_model(tuned_lr()))
```

**You should see.**

```text
                                      ROC-AUC    std  gain  gain / std
reference: tuned logistic regression    0.846  0.034   0.0         0.0
```

**Notice.** The scoreboard is also your experiment log. A team that tries twenty things and reports the
best one is doing the search of Lab 3 by hand, with the same optimism about its best result. That is the
reason for the limit of 8 attempts: think first, then measure.

### Your turn 5

**The challenge.** Score your team's ideas with `attempt(...)`, one cell per idea (add cells with
the **+** button in the toolbar). When the time is up, write your three sentences in a new text cell.

*Hint.* A new column, added inside the pipeline:

```python
from sklearn.preprocessing import FunctionTransformer

def add_columns(X):
return X.assign(alcohol=X["Dalc"] + X["Walc"])

idea = make_pipeline(FunctionTransformer(add_columns), make_model(tuned_lr()))
attempt("alcohol column", idea)
```

Several models together:

```python
from sklearn.ensemble import VotingClassifier

together = VotingClassifier([("lr", tuned_lr()), ("rf", tuned_rf())], voting="soft")
attempt("logistic regression + forest", make_model(together))
```

*Answer: at the end of this guide.*

---

## Part 5 — Open the test set, once

*about 15 minutes*

Since Lab 1, 130 students have been set aside. Every decision of two days was taken without them: the
cleaning, the pipeline, the metric, the models, their settings, the threshold. Now they are used, for the only
thing a test set is good for: one honest measurement of the finished model.

The order matters. **First** write down what the final model is and what you expect. **Then** open the test
set. A result that is known before the choice is made will influence the choice, whether you want it or not.

### Step 5.1 — Write down the final model and what you expect, before looking

**Why.** This cell freezes the decision. It names the final model of the course, the reference, recomputes
its threshold for the school's capacity, collects what cross-validation promises, and **writes all of it
to a file before the test set is touched**. Afterwards nobody, including yourself, can quietly adjust
the model to the test result. (If your team chose another model in Part 4, it gets its own turn in Your
turn 6. Leave this cell as it is: Day 4 builds on the file it writes.)

**Do.** Run this cell:

```python
final_name = "tuned logistic regression"
final_settings = saved["logistic regression"]
final_pipeline = make_model(tuned_lr())

final_risk = out_of_fold_risk(final_pipeline)
final_threshold = float(np.sort(final_risk)[-capacity])
expected_auc, expected_std = measure(final_pipeline)
expected = describe(final_risk, final_threshold)

record = {
    "model": final_name,
    "settings": final_settings,
    "threshold": round(final_threshold, 4),
    "threshold chosen as": "risk of the student in position 104 of 519 (the school follows one student in five)",
    "expected from cross-validation": {"ROC-AUC": round(float(expected_auc), 3), "std": round(float(expected_std), 3),
                                       "recall": round(float(expected["recall"]), 3),
                                       "precision": round(float(expected["precision"]), 3)},
}
(RESULTS / "lab4_final_model.json").write_text(json.dumps(record, indent=2))

print(f"final model: {final_name}, threshold {final_threshold:.3f}")
print(f"expected on new students: ROC-AUC {expected_auc:.3f} ± {expected_std:.3f}, "
      f"recall {expected['recall']:.3f}, precision {expected['precision']:.3f}")
```

**You should see.**

```text
final model: tuned logistic regression, threshold 0.209
expected on new students: ROC-AUC 0.846 ± 0.034, recall 0.562, precision 0.433
```

**Notice.** The promise: on students the model has never seen, a ROC-AUC of about 0.85, give or take 0.03;
about 56% of the at-risk students found, and about 43% of the flagged students really at risk. Say the
numbers aloud before running the next cell.

### Step 5.2 — Open the test set

**Why.** The final pipeline is fitted on the whole training set, with no folds: there is nothing left to
choose, so all 519 students can be used to learn. Then it predicts the 130 students of the test set, who
took no part in anything so far, and the frozen threshold decides who is flagged.

**Do.** Run this cell:

```python
final_pipeline.fit(X_train, y_train)                         # fitted on all 519 training students
risk_test = final_pipeline.predict_proba(X_test)[:, 1]

test_at_risk = (y_test == 1).to_numpy()
flagged = risk_test >= final_threshold
found = int((flagged & test_at_risk).sum())
test_auc = roc_auc_score(y_test, risk_test)

print(f"test set: {len(X_test)} students, {test_at_risk.sum()} at risk")
print(f"ROC-AUC {test_auc:.3f}")
print(f"flagged {flagged.sum()}, found {found} of {test_at_risk.sum()}: recall {found / test_at_risk.sum():.3f}, "
      f"precision {found / flagged.sum():.3f}")
print(f"{flagged.sum()} students chosen at random would contain about {flagged.sum() * test_at_risk.mean():.0f} at risk")
```

**You should see.**

```text
test set: 130 students, 20 at risk
ROC-AUC 0.745
flagged 40, found 12 of 20: recall 0.600, precision 0.300
40 students chosen at random would contain about 6 at risk
```

**Notice.** **ROC-AUC 0.745.** We expected 0.846. The model flags 40 of the 130 students, not the 26 that one
in five would be, and finds 12 of the 20 at risk: recall 0.60, precision 0.30. It is still useful: 40
students chosen at random would contain about 6 at risk, and the model's 40 contain 12. But it is clearly
less good than promised. Do not explain this away, and do not go back and change the model. The number
stands. The next two steps ask what it means.

### Step 5.3 — Ask how precise the test result is

**Why.** A test set is a sample, and a small one: 130 students, of whom 20 are at risk. Another 130 students
would have given another score. The **bootstrap** estimates how much: draw 130 students from the test
set at random, with replacement, compute the ROC-AUC, and repeat 2,000 times. The middle 95% of the
2,000 scores is an interval for the test result.

**Do.** Run this cell:

```python
rng = np.random.default_rng(RANDOM_STATE)
resampled_scores = []
for _ in range(2000):
    pick = rng.integers(0, len(risk_test), len(risk_test))          # 130 test students, drawn with replacement
    if 0 < test_at_risk[pick].sum() < len(pick):
        resampled_scores.append(roc_auc_score(test_at_risk[pick], risk_test[pick]))
low, high = np.percentile(resampled_scores, [2.5, 97.5])

print(f"test ROC-AUC {test_auc:.3f}, 95% interval from {low:.3f} to {high:.3f}")
```

**You should see.**

```text
test ROC-AUC 0.745, 95% interval from 0.631 to 0.841
```

**Notice.** The interval runs from 0.63 to 0.84. With 20 at-risk students, the test set cannot say more
than "somewhere between mediocre and good". The expected 0.846 lies just above its upper end. So the
disappointment is real, and it is also imprecise. A test set this small can confirm that a model works;
it cannot rank models, and it cannot measure a ROC-AUC to two decimals.

### Step 5.4 — Ask whether it was the model or the split

**Why.** Our test set is the result of one random cut, made in Lab 1 with `random_state=42`. Now that the
measurement is done and written down, we may study the cut itself. This cell cuts the 649 students into
training and test sets in 40 other ways, and each time fits the tuned logistic regression on the one
part and scores it on the other. It does the same for the untuned model of Lab 2. This is the
experiment of Lab 2, Step 4.1, on a larger scale. It is **not** a new evaluation of our model, and its
result must not replace the test score: the settings were tuned on our training set, which overlaps with
these test sets.

**Do.** Run this cell:

```python
tuned_scores, default_scores = [], []
for seed in range(40):
    X_a, X_b, passed_a, passed_b = train_test_split(X, passed, test_size=0.2, stratify=passed, random_state=seed)
    for scores, model in [(tuned_scores, tuned_lr()), (default_scores, LogisticRegression(max_iter=1000))]:
        fitted = make_model(model).fit(X_a, 1 - passed_a)
        scores.append(roc_auc_score(1 - passed_b, fitted.predict_proba(X_b)[:, 1]))
tuned_scores, default_scores = np.array(tuned_scores), np.array(default_scores)

print(f"tuned model on 40 other splits:   mean {tuned_scores.mean():.3f}, lowest {tuned_scores.min():.3f}, highest {tuned_scores.max():.3f}")
print(f"default model on the same splits: mean {default_scores.mean():.3f}")
print(f"tuned better than default in {(tuned_scores > default_scores).sum()} of 40 splits")
print(f"splits with a score as low as ours ({test_auc:.3f}): {(tuned_scores <= test_auc).sum()} of 40")
```

**You should see.**

```text
tuned model on 40 other splits:   mean 0.831, lowest 0.730, highest 0.905
default model on the same splits: mean 0.804
tuned better than default in 34 of 40 splits
splits with a score as low as ours (0.745): 1 of 40
```

**Notice.** On 40 other splits the tuned model scores 0.831 on average, from 0.730 to 0.905. Only one split
in 40 gives a score as low as ours. So the model is about as good as cross-validation said, and **our
test set happens to be one of the hardest cuts**. The tuning was real too: the tuned model beats the
default (0.804 on average) in 34 of the 40 splits. This is what Lab 2 warned about: one split of 130
students can say 0.73 or 0.90 about the same model. It is uncomfortable when the unlucky split is the
official one. The honest report gives both numbers and their meaning: *0.85 ± 0.03 in cross-validation;
0.75 on the test set of 130 students, 95% interval 0.63 to 0.84.* It does not choose the nicer one.

### Step 5.5 — Complete the record

**Why.** The test result is added to the file written in Step 5.1, next to the expectation. The file now
describes the final model completely: what it is, how its threshold was chosen, what was promised and
what was measured.

**Do.** Run this cell:

```python
record["test set"] = {"students": int(len(X_test)), "at risk": int(test_at_risk.sum()),
                      "ROC-AUC": round(float(test_auc), 3),
                      "ROC-AUC 95% interval": [round(float(low), 3), round(float(high), 3)],
                      "flagged": int(flagged.sum()), "found": found,
                      "recall": round(found / int(test_at_risk.sum()), 3),
                      "precision": round(found / int(flagged.sum()), 3)}
(RESULTS / "lab4_final_model.json").write_text(json.dumps(record, indent=2))

print(json.dumps(record, indent=2))
```

**You should see.**

```text
{
  "model": "tuned logistic regression",
  "settings": {
    "solver": "saga",
    "max_iter": 5000,
    "C": 0.1,
    "l1_ratio": 0.5
  },
  "threshold": 0.2089,
  "threshold chosen as": "risk of the student in position 104 of 519 (the school follows one student in five)",
  "expected from cross-validation": {
    "ROC-AUC": 0.846,
    "std": 0.034,
    "recall": 0.562,
    "precision": 0.433
  },
  "test set": {
    "students": 130,
    "at risk": 20,
    "ROC-AUC": 0.745,
    "ROC-AUC 95% interval": [
      0.631,
      0.841
    ],
    "flagged": 40,
    "found": 12,
    "recall": 0.6,
    "precision": 0.3
  }
}
```

**Notice.** This file is the handover to Day 4, where the model is rebuilt from it and put behind a web
service. Notice one thing the test set has shown about real use: the threshold flagged 40 of 130
students, 31%, although it was chosen to flag 20%. A fixed threshold does not guarantee a fixed
workload when the next group of students differs from the last. Somebody has to watch that number once
the model runs. That is **monitoring**, a subject of Day 4.

### Your turn 6

If your team chose a different final model in Part 4: write down the ROC-AUC you expect, then
open the test set for it, **once**. If your team kept the reference, do it for the combination of all
three tuned models, and compare with 0.745.

*Hint.* Fit your pipeline on `X_train, y_train`, take `predict_proba(X_test)[:, 1]`, and give it to
`roc_auc_score(y_test, ...)`. For the combination:
`VotingClassifier([("lr", tuned_lr()), ("rf", tuned_rf()), ("gb", tuned_gb())], voting="soft")` inside
`make_model(...)`.

*Answer: at the end of this guide.*

---

## What you did

1. **Saw** what a rare class does: a model with ROC-AUC 0.85 that flags 25 students of 519.
2. **Compared** class weights and SMOTE with moving the threshold, at an equal number of flagged
   students, and kept the plain model.
3. **Measured the SMOTE trap**: 0.97 when SMOTE is applied before cross-validation, 0.85 inside the
   pipeline.
4. **Chose the threshold** from the school's capacity, and described the model in the school's terms:
   45 found, against 16 by chance.
5. **Tried to improve** the reference within a budget, and recorded every attempt.
6. **Opened the test set once**, after writing down the model and the expectation, and reported a
   result lower than expected, with its interval.

Six rules to take away:

- Judge a balancing method by ROC-AUC, or by recall at an equal number flagged. Never by recall at 0.5.
- Resample inside the pipeline. Never resample validation or test data.
- The threshold is part of the model, and it is chosen with the user, in the user's units.
- Every attempt is recorded, and a gain is compared with the noise.
- Write the final model down before the test set is opened. Open it once.
- Report the test result as it is, with an interval. A small test set gives a wide one.

**Check your understanding** (discuss with your neighbour):

1. A report says: "After SMOTE, recall rose from 0.22 to 0.68." Which two questions do you ask?
2. A student applies SMOTE to the whole dataset and then splits it into training and test sets. The
   test score is 0.96. What is wrong, and what would you expect the real score to be?
3. The school doubles its number of counsellors. What changes in the model?
4. Your test score is 0.10 lower than your cross-validation score. Name two possible reasons, and say
   how you would find out which one applies.
5. After seeing the test results, a colleague suggests using the model with the highest test score.
   What do you answer?

---

## Answers to the Your-turn exercises

### Your turn 1

```python
risk_rf = out_of_fold_risk(make_model(tuned_rf()))
risk_rf_weighted = out_of_fold_risk(make_model(tuned_rf(class_weight="balanced")))

forest_table = {"tuned random forest": describe(risk_rf),
                "with class_weight='balanced'": describe(risk_rf_weighted)}
print(pd.DataFrame.from_dict(forest_table, orient="index").round(3))
```

Output:

```text
                              ROC-AUC  threshold  flagged  found  recall  precision  mean risk
tuned random forest             0.843        0.5        1      1   0.012      1.000      0.153
with class_weight='balanced'    0.840        0.5      164     62   0.775      0.378      0.377
```

The plain forest flags **one** student out of 519. A model with a ROC-AUC of 0.843, used with
its default threshold, is useless to the school. A forest averages the votes of 200 trees, and on a
rare class the average almost never passes one half. With class weights it flags 164 students and finds
62. The ROC-AUC is the same in both lines (0.843 and 0.840): the ranking was good all along, and only
the cut was in the wrong place. A student who reports "recall 0.01, so the random forest does not work
on this data" has measured the threshold, not the model.

### Your turn 2

```python
wrong_lr = cross_val_score(tuned_lr(), resampled_X, resampled_y, cv=cv, scoring="roc_auc")
right_lr = cross_val_score(make_model(tuned_lr(), sampler=SMOTE(random_state=RANDOM_STATE)),
                           X_train, y_train, cv=cv, scoring="roc_auc")

print(f"logistic regression, SMOTE before the cross-validation: {wrong_lr.mean():.3f}")
print(f"logistic regression, SMOTE inside the pipeline:         {right_lr.mean():.3f}")
```

Output:

```text
logistic regression, SMOTE before the cross-validation: 0.890
logistic regression, SMOTE inside the pipeline:         0.826
```

0.890 against 0.826: the trap is there, but less deep than for the forest (0.969 against
0.848). A logistic regression draws one straight boundary and cannot memorise individual students, so
near-copies in the validation fold help it less. A forest, a nearest-neighbour model or a neural network
can memorise, and for them the false score can approach 1.0. The more flexible the model, the more
dangerous the mistake, and flexible models are exactly what students like to use.

### Your turn 3

```python
position = int(np.argmax(found_so_far >= 0.75 * at_risk.sum()))
needed = describe(risk_plain, float(risk_plain[order][position]))

print(f"threshold {needed['threshold']:.3f}: flags {needed['flagged']} students, finds {needed['found']}")
print(f"recall {needed['recall']:.3f}   precision {needed['precision']:.3f}")
```

Output:

```text
threshold 0.167: flags 137 students, finds 60
recall 0.750   precision 0.438
```

137 students must be flagged, 26% of the school, with a threshold of 0.167. Precision is 0.438:
of the 137, 77 would have passed anyway. Whether that is acceptable is, again, the school's decision. If
a flag means a letter to the parents, 77 unnecessary letters cost little. If it means a weekly hour with
a counsellor, they cost a great deal. The same model serves both policies; only the threshold differs.
This is why the threshold must never be hidden inside the code as a default.

### Your turn 4

```python
for name, build in [("logistic regression", tuned_lr), ("random forest", tuned_rf), ("gradient boosting", tuned_gb)]:
    counts = []
    for seed in range(5):
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        risk = cross_val_predict(make_model(build()), X_train, y_train, cv=folds, method="predict_proba")[:, 1]
        counts.append(int(at_risk[np.argsort(-risk)[:104]].sum()))
    print(f"{name:20s} found among the 104 highest risks: {counts}   mean {np.mean(counts):.1f}")
```

Output:

```text
logistic regression  found among the 104 highest risks: [44, 49, 48, 45, 48]   mean 46.8
random forest        found among the 104 highest risks: [49, 46, 49, 49, 45]   mean 47.6
gradient boosting    found among the 104 highest risks: [52, 49, 51, 51, 49]   mean 50.4
```

Logistic regression finds about 47 of the 80, the random forest about 48, gradient boosting
about 50. The counts move by up to 5 from one cut to the next, so the first two cannot be told apart.
Gradient boosting is ahead in four of the five cuts, by three or four students. That is a small but
fairly steady advantage at exactly the point the school cares about, and the ROC-AUC did not show it.
So there is a real choice here, and no number makes it for you: three or four more students found, or a
model with 14 coefficients that a teacher can read and question. We keep the logistic regression as the
reference, for its transparency. In Part 4 your team may decide otherwise. What matters is that the
reason is written down **before** the test set is opened.

### Your turn 5

```python
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC


def add_columns(X):
    return X.assign(alcohol=X["Dalc"] + X["Walc"], parents_edu=X["Medu"] + X["Fedu"],
                    many_absences=(X["absences"] > 10).astype(float))


attempt("three new columns", make_pipeline(FunctionTransformer(add_columns), make_model(tuned_lr())))
attempt("class weights", make_model(tuned_lr(class_weight="balanced")))
attempt("support vector machine", make_model(SVC()))
all_three = VotingClassifier([("lr", tuned_lr()), ("rf", tuned_rf()), ("gb", tuned_gb())], voting="soft")
attempt("all three models together", make_model(all_three))
```

Output:

```text
                                      ROC-AUC    std   gain  gain / std
reference: tuned logistic regression    0.846  0.034  0.000       0.000
three new columns                       0.845  0.034 -0.000      -0.012
class weights                           0.839  0.037 -0.006      -0.172
support vector machine                  0.818  0.036 -0.027      -0.751
all three models together               0.852  0.037  0.006       0.159
```

These are four attempts a team might make; yours will differ. Three new columns: 0.845, no
gain. The model already had the ingredients, and a sum of two columns adds nothing a linear model
cannot build itself. Class weights: 0.839, slightly worse, as in Part 1. An untuned support vector
machine: 0.818. All three tuned models together: 0.852, the best line of the table, with a gain of 0.006,
which is a sixth of one standard deviation.

**Three sentences for this table.** *We tried new columns, class weights, another model family and an
average of our three models. The average scored highest, but its gain of 0.006 is far inside the noise
(0.037), and it is three models to maintain and explain where there was one. We keep the tuned logistic
regression.*

Most teams will end here: between 0.84 and 0.86, with nothing clearly above the reference. That is not
a failed challenge. It is the most common result of real optimisation work on a small table: after
sensible preparation and tuning, the remaining differences are smaller than the noise, and only more
data, or better data, would move the score. Knowing when to stop is part of the skill.

### Your turn 6

```python
from sklearn.ensemble import VotingClassifier

team_pipeline = make_model(VotingClassifier([("lr", tuned_lr()), ("rf", tuned_rf()), ("gb", tuned_gb())], voting="soft"))
team_pipeline.fit(X_train, y_train)

print(f"all three models together, test ROC-AUC: {roc_auc_score(y_test, team_pipeline.predict_proba(X_test)[:, 1]):.3f}")
```

Output:

```text
all three models together, test ROC-AUC: 0.783
```

0.783 for the three models together, against 0.745 for the logistic regression. Is the
combination better after all? Its interval is as wide as the other one: with 20 at-risk students, a
difference of 0.04 on this test set is noise. When the teams in the room compare their test scores, they
will range from about 0.72 to 0.85, and the ranking will have little to do with the quality of the work.

Here is the temptation, in its purest form. You now know that another model scores higher on the test
set. If you switch to it *because* of that, the test set has been used to choose, and its score is no
longer an honest estimate of anything. A team that takes the best of five test scores is doing a search
on 130 students. The only clean way to use what you have just seen is to collect new data and test
again. This is why the model was written down in Step 5.1.

---

## If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `NameError: name '...' is not defined` | A cell further up has not been run in this session (for example after restarting JupyterLab). | Click the cell with the error, then choose **Run → Run All Above Selected Cell**, and run the cell again. |
| `FileNotFoundError` mentioning `student_raw.csv` | JupyterLab was not started from `C:\ML-ToT`, or the notebook is not in the `labs` folder. | Shut JupyterLab down and start it again as shown at the top of this guide. |
| `ModuleNotFoundError` | The `mltot` environment is not active. | Close JupyterLab, type `conda activate mltot`, and start it again. |
| `UnicodeDecodeError: 'cp932' codec can't decode byte ...` (or another `cp...` codec) | Python is not in UTF-8 mode (Step 5 of the setup guide). | Shut JupyterLab down. In the prompt: `conda activate mltot`, `conda env config vars set PYTHONUTF8=1`, `conda deactivate`, `conda activate mltot`. Start JupyterLab again. |
| A number differs from this guide in more than the last digit | A cell was run twice or out of order, so a variable no longer holds what the text assumes. | Choose **Kernel → Restart Kernel and Run All Cells…** to start cleanly. |
| The cell number stays `[*]` for a long time | The cell is still running. | Wait. The slowest cells of this lab take up to half a minute on a slow laptop. If a cell has run for more than three minutes, choose **Kernel → Interrupt Kernel** and run it again. |

---

## Teaching this lab to your own students

This lab closes the first half of the week. It carries the two ideas that students resist most. The
first is that the popular remedies for imbalance (class weights, SMOTE) often do nothing that a
threshold does not do better. The second is that the test set gives one number, which you may not like
and may not change.

**Mistakes you will see, and what to say**

| What students do | Why they do it | What works |
|---|---|---|
| Apply SMOTE (or any resampling) before splitting or before cross-validation | Tutorials show "balance the data" as a preparation step, like cleaning. | Part 2. Let them produce the 0.97 themselves, then the 0.85. Ask where the invented students of the validation fold come from. |
| Report that balancing "improved recall" | Recall at 0.5 really does rise. | Step 1.4: flag the same number with the plain model. Ask for the ROC-AUC before and after. |
| Treat the output of a balanced model as a probability | `predict_proba` has "proba" in its name. | Show the mean risk column: 0.37 for a class that makes up 15%. |
| Leave the threshold at 0.5, or tune it to maximise F1 | 0.5 is the default; F1 is "the metric for imbalance". | Step 3.1. Ask who pays for a false alarm and who pays for a miss. A threshold needs a user. |
| Try many things and report the best | Each attempt is cheap, and the best number is tempting. | The scoreboard and the limit of 8 attempts. Every gain is read next to the noise. |
| Change the model after seeing the test score | The test score is disappointing and a fix seems obvious. | Step 5.1 and Your turn 6. The record written before the test makes the change visible. |
| Read a small test set to three decimals | It is "the real score". | Step 5.3: the interval. Step 5.4: 40 other splits. |

**Running the lab with a class**

- Parts 0 to 3 belong to the session at 13:30. Every cell runs in a few seconds, so the time goes into
  discussion. In Step 1.2, let the class enjoy the recall of 0.70 before asking for the other columns.
- Step 3.2 works best as a role play. One participant is the head teacher and is not allowed to say
  "threshold". The others must get a decision from him or her using only the table of Step 3.1.
- The mini-challenge needs a visible clock. Announce the 8-attempt limit and hold to it. Walk around
  and ask each team the same question: "why do you expect this to help?" Ten minutes before the end,
  ask for the three sentences.
- Expect most teams to finish within ± 0.01 of the reference. Say in advance that this is likely, so
  that nobody reads it as failure. The teams that learn most are often those whose ideas did not work
  and who can say why.
- A team may prefer gradient boosting on the grounds of Your turn 4 (three or four more students found
  at the school's capacity). That is a defensible choice. Accept it if the reason is written down
  before Part 5.
- In Part 5, have everybody run Step 5.1 first and say the expected numbers aloud. Then open the test
  set together. The 0.745 will disappoint the room. Do not soften it. Steps 5.3 and 5.4 are the
  discussion. Then collect the teams' test scores on the board (Your turn 6): the spread between teams,
  on the same 130 students, makes the point about small test sets better than any explanation.
- If somebody asks why the course did not choose a split with a nicer result: because choosing the
  split by its result is the mistake this lab is about. The split was fixed in Lab 1, before any model
  existed.

**An assessment idea.** Give students an imbalanced table, a reference pipeline and a budget of ten
scored attempts. Ask for the scoreboard, a threshold chosen for a stated user with the table that
justifies it, a record written before testing, the test result with an interval, and one paragraph on
the difference between expectation and result. Marks go to the reasoning and to the discipline, not to
the score: a student who reports a disappointing test result honestly, and explains it, should score
higher than one who reports 0.97. The assignment and marking rubric for Activity #10 follow this
pattern; the last half hour of the afternoon is for adapting them to your own classes.

**Link to the rest of the week.** Day 3 moves to neural networks, where the same questions return
with new tools: Lab 5 reads training curves in place of validation curves, and Lab 6 explains
individual predictions. Day 4 takes `lab4_final_model.json`, rebuilds this model with its threshold,
and serves it as a web service; the 40 flagged students of Step 5.2 are the first thing its monitoring
would have to notice.
