# Lab 2 — Model evaluation and model selection: step-by-step guide

Day 1, 13:30–15:00 · about 90 minutes · notebook: `Lab2_model_evaluation.ipynb`

**Goal.** Judge a model the way its users will: choose a metric that fits the purpose, compare with a baseline,
know how far a score can be trusted, read learning and validation curves, and pick candidate models for a
reason.

**Before you start.** Lab 1, or at least the file `data/student/student_clean.csv` (it is included ready-made).

**What this lab produces.** A short list of candidate models for Day 2, and the metric we will optimise them for.

## How to use this guide

1. Open **Miniforge Prompt** (or Anaconda Prompt) and type:
   ```
   conda activate mltot
   cd C:\ML-ToT
   jupyter lab
   ```
2. In JupyterLab, double-click `labs` in the file list on the left, then `Lab2_model_evaluation.ipynb`.
3. Work through the notebook from top to bottom. For every step: read the text, click the grey
   code cell, press **Shift + Enter**, and compare what appears with **You should see** in this guide.

Each step below gives the code (the same as in the notebook), **Why** you run it, what **You should
see**, and what to **Notice**. Small differences in the last decimal place are normal. A different
number, a missing table or a red error message is not: see *If something goes wrong* at the end.

The **Your turn** boxes are short exercises. They do not block you: the notebook runs to the end
even if you skip them. Their answers are at the end of this guide.

## Contents

- Part 0 — Set up (5 min)
- Part 1 — Start with a baseline (10 min)
- Part 2 — What kind of mistakes? The confusion matrix (25 min)
- Part 3 — When the target is a number: MAE and RMSE (10 min)
- Part 4 — How far can you trust one number? (15 min)
- Part 5 — Is the model too simple or too complex? Two curves (15 min)
- Part 6 — Choosing candidate models (10 min)
- Answers to the Your-turn exercises
- If something goes wrong
- Teaching this lab to your own students

---

## Part 0 — Set up

*about 5 minutes*

Lab 1 ended with a pipeline and one number: a ROC-AUC of 0.80. This lab asks what that number means, whether
it is the right number to look at, and how much it would change if we measured again.

### Step 0.1 — Import the libraries and find the data folder

**Why.** The same start as Lab 1, plus `matplotlib` for the figures of this lab and the scikit-learn pieces
you met at the end of Lab 1.

**Do.** Run this cell:

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

pd.set_option("display.width", 120)
plt.rcParams["figure.figsize"] = (6, 4)
plt.rcParams["figure.dpi"] = 110

DATA = Path.cwd().parent / "data"
RANDOM_STATE = 42

print("Data folder found:", DATA.exists())
```

**You should see.**

```text
Data folder found: True
```

### Step 0.2 — Load the clean table, rebuild the split, and turn the target round

**Why.** The first four lines rebuild exactly the training and test sets of Lab 1. The last two change what
"1" means. In Lab 1 the target was `passed`. But the students the school wants to **find** are the ones
who fail. Metrics such as precision and recall are computed for the class labelled 1, called the
**positive class**. By convention, the positive class is the one you are looking for: the disease, the
fraud, the student at risk. So from now on **1 means "at risk"**.

**Do.** Run this cell:

```python
clean = pd.read_csv(DATA / "student" / "student_clean.csv")
X = clean.drop(columns=["G1", "G2", "G3", "passed"])
passed = clean["passed"]

X_train, X_test, passed_train, passed_test = train_test_split(
    X, passed, test_size=0.2, stratify=passed, random_state=RANDOM_STATE)       # exactly as in Lab 1

y_train = 1 - passed_train          # 1 = at risk (failed), 0 = passed
y_test = 1 - passed_test

print("training set:", X_train.shape)
print(f"at risk: {y_train.sum()} of {len(y_train)} ({y_train.mean():.1%})")
```

**You should see.**

```text
training set: (519, 30)
at risk: 80 of 519 (15.4%)
```

**Notice.** 80 of the 519 training students are at risk: 15.4%. The same students as in Lab 1, counted from
the other side.

### Step 0.3 — Rebuild the pipeline of Lab 1 as a function

**Why.** This lab tries several models with the same preprocessing. Wrapping the pipeline in a function,
`make_model(...)`, lets us write `make_model(LogisticRegression())` or `make_model(RandomForestClassifier())`
instead of repeating ten lines each time. The content is the pipeline of Lab 1, unchanged.

**Do.** Run this cell:

```python
numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
categorical_columns = X_train.select_dtypes(exclude="number").columns.tolist()


def make_model(estimator):
    """The preprocessing of Lab 1, followed by any model."""
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_columns),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")), categorical_columns),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
model = make_model(LogisticRegression(max_iter=1000))

auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
print(f"ROC-AUC, mean of 5 folds: {auc.mean():.3f}")
```

**You should see.**

```text
ROC-AUC, mean of 5 folds: 0.800
```

**Notice.** 0.800, the number Lab 1 ended with. Turning the target round did not change it: ROC-AUC measures
how well the model separates the two groups, whichever of them is called 1.

---

## Part 1 — Start with a baseline

*about 10 minutes*

A score means nothing on its own. "85% accuracy" can be excellent or worthless; you only know which when
you have seen what a model that has learned **nothing** scores on the same data. Such a model is called a
**baseline**, and computing it is the first step of every evaluation.

### Step 1.1 — Score the simplest possible model

**Why.** `DummyClassifier(strategy="most_frequent")` ignores the features and always predicts the most common
class, here "not at risk". **Accuracy** is the share of predictions that are right.

**Do.** Run this cell:

```python
from sklearn.dummy import DummyClassifier

baseline = DummyClassifier(strategy="most_frequent")
baseline_accuracy = cross_val_score(baseline, X_train, y_train, cv=cv, scoring="accuracy")

print(f"accuracy of 'nobody is at risk': {baseline_accuracy.mean():.3f}")
```

**You should see.**

```text
accuracy of 'nobody is at risk': 0.846
```

**Notice.** 0.846. A model that never identifies a single student at risk is right 84.6% of the time,
because 84.6% of the students pass. It is also perfectly useless to the school.

### Step 1.2 — Compare the real model with the baseline

**Why.** The same five folds and the same metric, now for the logistic-regression pipeline.

**Do.** Run this cell:

```python
model_accuracy = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")

print(f"accuracy of logistic regression: {model_accuracy.mean():.3f}")
print(f"gain over the baseline:          {model_accuracy.mean() - baseline_accuracy.mean():+.3f}")
```

**You should see.**

```text
accuracy of logistic regression: 0.854
gain over the baseline:          +0.008
```

**Notice.** 0.854 against 0.846: a gain of 0.008, less than one percentage point. Reported alone, "85%
accurate" sounds like a good model. Next to the baseline it says almost nothing. Yet we know from the
ROC-AUC of 0.80 that the model has learned something real. Accuracy cannot see it, because with
imbalanced classes accuracy is dominated by the large class. We need metrics that look at the small
one.

### Your turn 1

What is the **ROC-AUC** of the baseline? Predict the answer before you run the code.

*Hint.* The same line as in the step above, with `baseline` instead of `model` and `scoring="roc_auc"`.

*Answer: at the end of this guide.*

---

## Part 2 — What kind of mistakes? The confusion matrix

*about 25 minutes*

Accuracy counts mistakes without asking which kind. For the school the two kinds are very different:

- a student at risk whom the model **misses** gets no support and fails;
- a student who would have passed anyway and is **flagged** gets support he or she did not need.

The **confusion matrix** counts each kind separately. Every other classification metric is calculated
from its four numbers.

### Step 2.1 — Get a prediction for every training student

**Why.** `cross_val_predict` uses the same five folds as before, but instead of a score it returns the
predictions: each student is predicted by the model that was trained **without** that student's fold.
These are called *out-of-fold* predictions. They are honest predictions for all 519 students, and the
test set stays locked.

**Do.** Run this cell:

```python
from sklearn.model_selection import cross_val_predict

predicted = cross_val_predict(model, X_train, y_train, cv=cv)

print("students flagged as at risk:", predicted.sum(), "of", len(predicted))
```

**You should see.**

```text
students flagged as at risk: 48 of 519
```

**Notice.** The model flags 48 students. There are 80 at risk. Whatever else we find, the model is too
cautious.

### Step 2.2 — Build the confusion matrix

**Why.** `confusion_matrix` compares the true classes (rows) with the predicted ones (columns).
`ravel()` unpacks the four cells in the order scikit-learn uses: true negatives, false positives,
false negatives, true positives.

**Do.** Run this cell:

```python
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

matrix = confusion_matrix(y_train, predicted)
tn, fp, fn, tp = matrix.ravel()

print(matrix)
print(f"TN = {tn}   FP = {fp}   FN = {fn}   TP = {tp}")

ConfusionMatrixDisplay(matrix, display_labels=["passed", "at risk"]).plot(cmap="Blues", colorbar=False)
plt.title("Logistic regression, threshold 0.5")
plt.show()
```

**You should see.**

```text
[[417  22]
 [ 54  26]]
TN = 417   FP = 22   FN = 54   TP = 26
```

![Output of step 2.2](img/lab2_2_2.png)

**Notice.** Read it row by row. Of the 439 students who passed, 417 were correctly left alone (**TN**) and
22 were flagged by mistake (**FP**, false alarms). Of the 80 students at risk, the model found 26
(**TP**) and **missed 54** (**FN**). Two students at risk out of three are not found. That is the
fact hidden inside "85% accurate".

### Step 2.3 — Calculate the metrics by hand

**Why.** Each metric answers one question. **Precision**: when the model raises the alarm, how often is it
right? **Recall**: of the cases that exist, how many does it find? **F1** combines the two into one
number (their harmonic mean), which is low when either of them is low. Doing the arithmetic once by
hand is the best way to remember which is which.

**Do.** Run this cell:

```python
accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp)        # of the students we flagged, how many were really at risk?
recall = tp / (tp + fn)           # of the students really at risk, how many did we flag?
f1 = 2 * precision * recall / (precision + recall)

print(f"accuracy  {accuracy:.3f}")
print(f"precision {precision:.3f}")
print(f"recall    {recall:.3f}")
print(f"F1        {f1:.3f}")
```

**You should see.**

```text
accuracy  0.854
precision 0.542
recall    0.325
F1        0.406
```

**Notice.** Precision 0.542: about half of the flagged students were really at risk. Recall 0.325: the
model finds one at-risk student in three. Compare with the accuracy of 0.854 and ask which of these
numbers the head teacher needs to hear.

### Step 2.4 — Let scikit-learn do the same

**Why.** `classification_report` prints precision, recall and F1 for **each** class, and the number of
students in each (`support`). In practice you use this; now you know where every number comes from.

**Do.** Run this cell:

```python
from sklearn.metrics import classification_report

print(classification_report(y_train, predicted, target_names=["passed", "at risk"], digits=3))
```

**You should see.**

```text
              precision    recall  f1-score   support

      passed      0.885     0.950     0.916       439
     at risk      0.542     0.325     0.406        80

    accuracy                          0.854       519
   macro avg      0.714     0.637     0.661       519
weighted avg      0.832     0.854     0.838       519
```

**Notice.** The line `at risk` repeats what you calculated: 0.542, 0.325, 0.406. The line `passed` looks
excellent (recall 0.950), because predicting "passed" is easy when most students pass. Always read the
line of the class you care about, not the averages at the bottom.

### Step 2.5 — Change the threshold

**Why.** The model does not really say "at risk" or "not at risk". It gives each student a **probability**
of being at risk, which `method="predict_proba"` returns (column 1 is the probability of class 1). The
yes/no answer comes from comparing that probability with a **threshold**, 0.5 unless you say otherwise.
Nothing forces you to use 0.5. This cell recomputes the confusion matrix for four thresholds.

**Do.** Run this cell:

```python
risk = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
at_risk = (y_train == 1).to_numpy()

rows = []
for threshold in [0.5, 0.3, 0.2, 0.1]:
    flagged = risk >= threshold
    found = (flagged & at_risk).sum()
    rows.append({"threshold": threshold, "flagged": flagged.sum(), "found (TP)": found,
                 "missed (FN)": at_risk.sum() - found, "false alarms (FP)": flagged.sum() - found,
                 "precision": found / flagged.sum(), "recall": found / at_risk.sum(),
                 "accuracy": (flagged == at_risk).mean()})

pd.DataFrame(rows).round(3)
```

**You should see.**

```text
   threshold  flagged  found (TP)  missed (FN)  false alarms (FP)  precision  recall  accuracy
0        0.5       48          26           54                 22      0.542   0.325     0.854
1        0.3       83          38           42                 45      0.458   0.475     0.832
2        0.2      117          49           31                 68      0.419   0.612     0.809
3        0.1      191          61           19                130      0.319   0.762     0.713
```

**Notice.** Lowering the threshold from 0.5 to 0.2 raises recall from 0.325 to 0.612: the model now finds
49 of the 80 students at risk instead of 26. The price is 68 false alarms instead of 22, and precision
falls to 0.419. Accuracy *falls* to 0.809, below the do-nothing baseline of 0.846, although the model
has become far more useful. **The model is the same in all four lines.** Only the decision rule
changed. Choosing the threshold is a decision about costs, and it belongs to the school, not to the
algorithm. Day 2 comes back to it.

### Step 2.6 — See all thresholds at once: the ROC curve

**Why.** The **ROC curve** draws recall (vertical axis, "true positive rate") against the share of passing
students flagged by mistake (horizontal axis, "false positive rate") for **every** possible threshold.
The four black dots are the four lines of the table above. **ROC-AUC** is the area under this curve.

**Do.** Run this cell:

```python
from sklearn.metrics import RocCurveDisplay, roc_auc_score

RocCurveDisplay.from_predictions(y_train, risk, name="logistic regression")
plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="guessing (AUC = 0.5)")
for threshold in [0.5, 0.3, 0.2, 0.1]:
    flagged = risk >= threshold
    false_alarm_rate = (flagged & ~at_risk).sum() / (~at_risk).sum()
    recall_here = (flagged & at_risk).sum() / at_risk.sum()
    plt.scatter(false_alarm_rate, recall_here, color="black", zorder=3)
    plt.annotate(f"  {threshold}", (false_alarm_rate, recall_here), va="top")
plt.legend(loc="lower right")
plt.show()

print(f"ROC-AUC of the out-of-fold probabilities: {roc_auc_score(y_train, risk):.3f}")
```

**You should see.**

```text
ROC-AUC of the out-of-fold probabilities: 0.801
```

![Output of step 2.6](img/lab2_2_6.png)

**Notice.** A model that guesses lies on the dashed diagonal, with an area of 0.5; a perfect model goes
straight up the left edge, with an area of 1. Ours is in between, at 0.801. Because the curve contains
all thresholds, the area does not depend on any of them: **ROC-AUC measures the model, the confusion
matrix measures the model plus a threshold.** That is why we compare models by ROC-AUC and choose the
threshold afterwards. (0.801 here, 0.800 before: here all 519 probabilities are scored together;
before, the five folds were scored separately and averaged.)

### Your turn 2

The school has staff to support **100** students. Which 100 should it choose, and how many of
the 80 students at risk will be among them? Compare with choosing 100 students at random.

*Hint.* Take the 100 students with the highest `risk`. `np.argsort(-risk)[:100]` gives their positions;
`at_risk[positions].sum()` counts how many of them are really at risk. At random, you would expect
15.4% of 100.

*Answer: at the end of this guide.*

### Which metric for which purpose

| metric | question it answers | use it when |
|---|---|---|
| accuracy | How often is the prediction right? | the classes are balanced and both kinds of error cost about the same |
| recall | Of the real cases, how many do we find? | missing a case is expensive (a sick patient, a student who fails) |
| precision | When we raise the alarm, how often are we right? | a false alarm is expensive (blocking a customer's card) |
| F1 | Are precision and recall both acceptable? | you need one number and care about the positive class |
| ROC-AUC | How well does the model rank cases above non-cases? | comparing models, before a threshold has been chosen |

For the at-risk students we will **compare models by ROC-AUC** and **report recall and precision** at the
threshold the school chooses.

---

## Part 3 — When the target is a number: MAE and RMSE

*about 10 minutes*

Not every question is yes or no. Suppose the school asks instead: "What final **grade** will this student
get?" The target is now a number from 0 to 20, the task is called **regression**, and it needs its own
metrics. Everything else, including the baseline habit, stays the same.

### Step 3.1 — Predict the final grade and measure the error

**Why.** `G3` is the final grade of the training students. `DummyRegressor` is the baseline for regression:
it always predicts the mean grade. `Ridge` is linear regression with a little regularisation, put
behind the same preprocessing. **MAE**, the mean absolute error, is the average size of the error.
**RMSE**, the root mean squared error, squares the errors before averaging, so large errors count
more. Both are in grade points. scikit-learn's scorers follow the rule "higher is better", so errors
are returned as negative numbers; the minus signs turn them back.

**Do.** Run this cell:

```python
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate

grade_train = clean.loc[X_train.index, "G3"]
cv_regression = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

rows = []
for name, regressor in [("always predict the mean grade", DummyRegressor()),
                        ("ridge regression", make_model(Ridge()))]:
    result = cross_validate(regressor, X_train, grade_train, cv=cv_regression,
                            scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error"])
    rows.append({"model": name,
                 "MAE": -result["test_neg_mean_absolute_error"].mean(),
                 "RMSE": -result["test_neg_root_mean_squared_error"].mean()})

pd.DataFrame(rows).round(2)
```

**You should see.**

```text
                           model   MAE  RMSE
0  always predict the mean grade  2.39  3.23
1               ridge regression  1.98  2.70
```

**Notice.** The baseline is wrong by 2.39 grade points on average, the model by 1.98: the model helps, but
modestly. RMSE is clearly larger than MAE for both (3.23 and 2.70). When RMSE is much larger than MAE,
a few predictions are badly wrong. The exercise finds out which.

### Your turn 3

13 students in the training set have a final grade of **0**: they did not sit the exam. Compute
MAE and RMSE of the ridge regression again **without** them. What happens to the gap between the two?

*Hint.* `keep = grade_train > 0` marks the students to keep. Pass `X_train[keep]` and `grade_train[keep]`
to `cross_validate`, with the same `make_model(Ridge())`, `cv_regression` and `scoring` as above.

*Answer: at the end of this guide.*

---

## Part 4 — How far can you trust one number?

*about 15 minutes*

Back to the at-risk students. Every score so far came from splitting the training data in one particular
way. Split it differently and the score changes. Before comparing two models, you need to know how large
that change is: a difference smaller than it means nothing.

### Step 4.1 — Measure the same model on 20 different single splits

**Why.** This is the simplest validation: set aside 20% of the training set once, train on the rest, score
on the part set aside. We do it 20 times with 20 different random splits. The model, the data and the
method never change; only **which** students happen to be in the validation part.

**Do.** Run this cell:

```python
single = []
for seed in range(20):
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=seed)
    fitted = make_model(LogisticRegression(max_iter=1000)).fit(X_fit, y_fit)
    single.append(roc_auc_score(y_val, fitted.predict_proba(X_val)[:, 1]))
single = np.array(single)

print("ROC-AUC of 20 single splits:", single.round(2))
print(f"lowest {single.min():.3f}   highest {single.max():.3f}   difference {single.max() - single.min():.3f}")
```

**You should see.**

```text
ROC-AUC of 20 single splits: [0.78 0.81 0.76 0.8  0.82 0.81 0.72 0.81 0.81 0.83 0.75 0.88 0.77 0.86
 0.82 0.9  0.75 0.8  0.83 0.72]
lowest 0.723   highest 0.901   difference 0.178
```

**Notice.** The same model scores anywhere from 0.72 to 0.90. If you had run only one of these, you would
have reported one of those numbers without knowing which end you were at. A colleague who "improved"
the model from 0.78 to 0.83 with a single split may have improved nothing.

### Step 4.2 — Do the same with 5-fold cross-validation

**Why.** **k-fold cross-validation** cuts the training set into 5 parts and lets each part be the validation
part once, so every student is used for validation exactly once. The score is the mean of the 5.
"Stratified" keeps the share of at-risk students equal in all parts. We repeat it with 20 different
ways of cutting.

**Do.** Run this cell:

```python
kfold = np.array([
    cross_val_score(model, X_train, y_train, scoring="roc_auc",
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)).mean()
    for seed in range(20)])

print(f"5-fold means: lowest {kfold.min():.3f}   highest {kfold.max():.3f}   "
      f"difference {kfold.max() - kfold.min():.3f}")

plt.boxplot([single, kfold], orientation="horizontal", widths=0.6)
plt.yticks([1, 2], ["one split", "mean of 5 folds"])
plt.xlabel("ROC-AUC of the same model, 20 different random splits")
plt.show()
```

**You should see.**

```text
5-fold means: lowest 0.773   highest 0.843   difference 0.070
```

![Output of step 4.2](img/lab2_4_2.png)

**Notice.** The 5-fold means lie between 0.77 and 0.84. The range is 0.07 instead of 0.18: less than half
as wide as with a single split, at five times the computing cost. It is still not zero. With this
dataset, **a difference of 0.02 between two models is within the noise.** Remember that in Part 6.

### Step 4.3 — Repeat the cross-validation and report mean and spread

**Why.** `RepeatedStratifiedKFold` does 5-fold cross-validation 10 times with different cuts and returns all
50 scores. Their mean is the most stable estimate we can get from the training set, and their standard
deviation shows how much a single fold varies. For small datasets like this one, it is the method to
prefer.

**Do.** Run this cell:

```python
from sklearn.model_selection import RepeatedStratifiedKFold

repeated = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
scores = cross_val_score(model, X_train, y_train, cv=repeated, scoring="roc_auc")

print(f"{len(scores)} scores   mean {scores.mean():.3f}   standard deviation {scores.std():.3f}")
```

**You should see.**

```text
50 scores   mean 0.802   standard deviation 0.054
```

**Notice.** Mean 0.802, standard deviation 0.054. This is how a score should be reported: **0.80 ± 0.05
(5-fold cross-validation repeated 10 times)**, not "0.80".

### Your turn 4

Would 10 folds be better than 5? Run **10-fold** cross-validation once and print the ten
scores. How many at-risk students are in each validation fold?

*Hint.* `StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)` as `cv`. There are 80
at-risk students in the training set.

*Answer: at the end of this guide.*

---

## Part 5 — Is the model too simple or too complex? Two curves

*about 15 minutes*

A model can fail in two opposite ways. It can be too simple to capture the pattern (**underfitting**): then
it is mediocre on the training data *and* on new data. Or it can fit the training data so closely that it
learns its accidents (**overfitting**): then it is excellent on the training data and poor on new data.
The cure is different in each case, so you need to know which one you have. Two curves tell you.

### Step 5.1 — Learning curves: score against the amount of training data

**Why.** `learning_curve` trains the model on 20%, 40%, … 100% of the available training data and records,
by cross-validation, the score on the data it was trained on ("training") and on data it has not seen
("validation"). The gap between the two lines is the measure of overfitting. We draw it for two
models: the logistic regression, and a decision tree that is allowed to grow without limit.

**Do.** Run this cell:

```python
from sklearn.model_selection import learning_curve
from sklearn.tree import DecisionTreeClassifier

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (name, estimator) in zip(axes, [
        ("logistic regression", LogisticRegression(max_iter=1000)),
        ("decision tree, no depth limit", DecisionTreeClassifier(random_state=RANDOM_STATE))]):
    sizes, train_scores, val_scores = learning_curve(
        make_model(estimator), X_train, y_train, cv=cv, scoring="roc_auc",
        train_sizes=np.linspace(0.2, 1.0, 5))
    ax.plot(sizes, train_scores.mean(axis=1), marker="o", label="training")
    ax.plot(sizes, val_scores.mean(axis=1), marker="o", label="validation")
    ax.set_title(name)
    ax.set_xlabel("number of training students")
    print(f"{name:30s} training {train_scores.mean(axis=1)[-1]:.2f}   validation {val_scores.mean(axis=1)[-1]:.2f}")
axes[0].set_ylabel("ROC-AUC")
axes[0].legend()
plt.tight_layout()
plt.show()
```

**You should see.**

```text
logistic regression            training 0.91   validation 0.80
decision tree, no depth limit  training 1.00   validation 0.62
```

![Output of step 5.1](img/lab2_5_1.png)

**Notice.** **Right, the tree:** the training score is 1.00 at every size. The tree has memorised the
training students. The validation score stays near 0.62 however much data it gets. A large, permanent
gap is the signature of **overfitting**. **Left, logistic regression:** the gap is much smaller (0.91
against 0.80), and the validation line is still rising at the right-hand edge: more students would
probably still help. A model that underfits would show two lines close together and both low.

### Step 5.2 — Validation curve: score against the complexity of the model

**Why.** `validation_curve` keeps the data fixed and changes one setting of the model, here the maximum
depth of the tree: a tree of depth 1 asks one question, a tree of depth 15 can ask fifteen in a row.
`"model__max_depth"` means "the `max_depth` of the step called `model` in the pipeline"; the double
underscore is how scikit-learn reaches inside a pipeline.

**Do.** Run this cell:

```python
from sklearn.model_selection import validation_curve

depths = [1, 2, 3, 4, 5, 6, 8, 10, 15]
train_scores, val_scores = validation_curve(
    make_model(DecisionTreeClassifier(random_state=RANDOM_STATE)), X_train, y_train,
    param_name="model__max_depth", param_range=depths, cv=cv, scoring="roc_auc")

print(pd.DataFrame({"max_depth": depths, "training": train_scores.mean(axis=1),
                    "validation": val_scores.mean(axis=1)}).round(2).to_string(index=False))

plt.plot(depths, train_scores.mean(axis=1), marker="o", label="training")
plt.plot(depths, val_scores.mean(axis=1), marker="o", label="validation")
plt.xlabel("max_depth of the decision tree")
plt.ylabel("ROC-AUC")
plt.legend()
plt.show()
```

**You should see.**

```text
 max_depth  training  validation
         1      0.71        0.71
         2      0.81        0.74
         3      0.85        0.75
         4      0.89        0.74
         5      0.94        0.67
         6      0.97        0.68
         8      1.00        0.61
        10      1.00        0.61
        15      1.00        0.62
```

![Output of step 5.2](img/lab2_5_2.png)

**Notice.** The picture every machine-learning course draws on the board, here from real data. The training
score climbs steadily to 1.00. The validation score rises to 0.75 at depth 3 and then **falls**, to
0.61 for deep trees. Left of depth 3 the tree is too simple (both scores low: underfitting). Right of
it the tree is too complex (training high, validation falling: overfitting). The best setting is where
the *validation* line peaks, never where the training line does. `max_depth` is a
**hyperparameter**, and finding such peaks systematically is the subject of Day 2.

### Your turn 5

Draw the validation curve of the **logistic regression** for its hyperparameter `C`, with the
values 0.001, 0.01, 0.1, 1, 10 and 100. Small `C` means strong regularisation (a simpler model). Is the
default `C=1`, which we have used all day, the best choice?

*Hint.* Copy the cell above. Use `make_model(LogisticRegression(max_iter=5000))`, `param_name="model__C"`
and `param_range=[0.001, 0.01, 0.1, 1, 10, 100]`. Add `plt.xscale("log")` before `plt.show()`, because
the values are spread over five powers of ten.

*Answer: at the end of this guide.*

### Reading the two curves

| what you see | diagnosis | what to try |
|---|---|---|
| training score high, validation score much lower | **overfitting** (too complex for the data) | simpler model, stronger regularisation, fewer features, more data |
| both scores low and close together | **underfitting** (too simple) | more flexible model, better features, weaker regularisation |
| both high and close together | a good fit | stop tuning; measure once on the test set |
| validation still rising at the right of the learning curve | more data would help | collect more, if you can |

---

## Part 6 — Choosing candidate models

*about 10 minutes*

Which models should you try? Not all of them. Before comparing scores, shortlist models that suit the
**task**, the **data** and the **way the model will be used**. For our case:

| question | our case | what it suggests |
|---|---|---|
| What is predicted? | a class (at risk or not), with a probability | classifiers that give probabilities |
| What kind of data? | a table of mixed numeric and categorical columns | linear models and tree ensembles; a neural network has no advantage on a small table |
| How much data? | 519 rows, 80 positives | simple or well-regularised models; little room for complex ones |
| Who must understand it? | teachers and parents will ask "why this student?" | models that can be explained: logistic regression, small trees, or an ensemble plus an explanation method (Day 3) |
| Where will it run? | a school PC, a few hundred predictions a year | anything; speed and size are not a constraint |

That gives a short list: logistic regression as the simple, interpretable reference; a small decision
tree because it can be read by anyone; and two ensembles of trees, random forest and gradient boosting,
which are usually the strongest models on tables. We add k-nearest neighbours and a support vector machine
from Round 2 for comparison.

### Step 6.1 — Compare the candidates on equal terms

**Why.** A fair comparison gives every model the same preprocessing (`make_model`), the same folds
(`repeated3`: 5 folds, 3 repeats, so 15 scores each) and the same metric. All models use their default
settings; nothing has been tuned yet. This cell takes a little longer than the others, up to a minute
on a slow laptop.

**Do.** Run this cell:

```python
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

candidates = {
    "logistic regression": LogisticRegression(max_iter=1000),
    "decision tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
    "k-nearest neighbours (k=15)": KNeighborsClassifier(n_neighbors=15),
    "support vector machine": SVC(),
    "random forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "gradient boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
}

repeated3 = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)

rows = []
for name, estimator in candidates.items():
    scores = cross_val_score(make_model(estimator), X_train, y_train, cv=repeated3, scoring="roc_auc")
    rows.append({"model": name, "ROC-AUC": scores.mean(), "std": scores.std()})

comparison = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
comparison.round(3)
```

**You should see.**

```text
                         model  ROC-AUC    std
0                random forest    0.833  0.036
1       support vector machine    0.818  0.036
2          logistic regression    0.806  0.039
3            gradient boosting    0.795  0.041
4  k-nearest neighbours (k=15)    0.770  0.072
5      decision tree (depth 3)    0.758  0.057
```

**Notice.** Random forest is first with 0.833, then the support vector machine (0.818), logistic regression
(0.806) and gradient boosting (0.795); the single small tree is last. Now look at the `std` column:
about 0.04 for the leading models. The first three are **within that noise of each other**. An untuned
comparison like this is not for crowning a winner. It is for dropping what clearly does not work and
deciding where to spend tuning effort. Our shortlist for Day 2: **logistic regression** (simple,
explainable, and the validation curve showed that regularisation still has something to give),
**random forest** (the best without any tuning) and **gradient boosting** (its default settings are
made for much larger tables, so it has the most to gain from tuning).

### Your turn 6

Which candidates are **within the noise** of the best one? Add a column to `comparison` that is
`True` when a model's mean ROC-AUC is within one standard deviation of the best model's mean.

*Hint.* `comparison.iloc[0]` is the best model, because the table is sorted. The condition is
`comparison["ROC-AUC"] >= best["ROC-AUC"] - best["std"]`. Assign it to a new column.

*Answer: at the end of this guide.*

---

## What you did

1. **Compared with a baseline** and found that 85.4% accuracy was 0.8 points better than doing nothing.
2. **Opened the confusion matrix** and saw what accuracy hid: 54 of 80 at-risk students missed.
3. **Calculated** precision, recall and F1 by hand, and saw them move when the **threshold** moves.
4. **Read a ROC curve** and understood ROC-AUC as "all thresholds at once".
5. **Measured a regression** with MAE and RMSE, and saw what a gap between them means.
6. **Measured the noise** of a score: 0.72 to 0.90 for single splits, 0.77 to 0.84 for 5-fold means.
7. **Diagnosed** overfitting and underfitting from a learning curve and a validation curve.
8. **Shortlisted** three models for a reason, without declaring a winner.

Four rules to take away:

- No score without a baseline.
- Choose the metric from the cost of each kind of mistake, before looking at any result.
- Report a score with its spread; a difference smaller than the spread is not a difference.
- Tune and choose on the validation curve, never on the training curve, and not on the test set.

**Check your understanding** (discuss with your neighbour):

1. A model for a rare disease (1 patient in 100) reaches 99% accuracy. What do you ask next?
2. Lowering the threshold raised recall and lowered accuracy. Is the model better or worse?
3. Two models score 0.81 and 0.83 in 5-fold cross-validation on this data. Which is better?
4. A learning curve shows training 0.72 and validation 0.70, both flat. Will more data help? What will?

---

## Answers to the Your-turn exercises

### Your turn 1

```python
baseline_auc = cross_val_score(baseline, X_train, y_train, cv=cv, scoring="roc_auc")
print(f"ROC-AUC of the baseline: {baseline_auc.mean():.3f}")
```

Output:

```text
ROC-AUC of the baseline: 0.500
```

0.500, the value for guessing. The baseline gives every student the same score, so it cannot
rank an at-risk student above a passing one. ROC-AUC has a fixed, known baseline of 0.5 whatever the class
balance; accuracy has a baseline that depends on the data (0.846 here). That is one reason ROC-AUC is
convenient for comparing models.

### Your turn 2

```python
top100 = np.argsort(-risk)[:100]
print("at-risk students among the 100 highest risks:", at_risk[top100].sum())
print("expected among 100 students chosen at random:", round(100 * at_risk.mean(), 1))
```

Output:

```text
at-risk students among the 100 highest risks: 44
expected among 100 students chosen at random: 15.4
```

44 of the 100, against about 15 at random: nearly three times as many. With a fixed budget you do not need a threshold at
all: you rank the students by risk and help from the top. This is the practical meaning of a ROC-AUC of
0.80, and usually the best way to explain the model to the people who will use it.

### Your turn 3

```python
keep = grade_train > 0
result = cross_validate(make_model(Ridge()), X_train[keep], grade_train[keep], cv=cv_regression,
                        scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error"])
print("students kept:", keep.sum())
print(f"MAE  {-result['test_neg_mean_absolute_error'].mean():.2f}")
print(f"RMSE {-result['test_neg_root_mean_squared_error'].mean():.2f}")
```

Output:

```text
students kept: 506
MAE  1.77
RMSE 2.25
```

Without the 13 students who scored 0, MAE falls from 1.98 to 1.77 and RMSE from 2.70 to 2.25: the
gap between them shrinks from 0.72 to 0.48. A grade of 0 is about twelve points away from anything the
model predicts from a student's background, and RMSE squares that. **RMSE is sensitive to a few large errors; MAE is not.** Report MAE
when every grade point of error matters equally, RMSE when large errors are especially harmful, and
both when you want to know whether a few cases dominate. Note what we did *not* decide here: whether
those 14 students should be in the data. That is a question for the school, not for the metric.

### Your turn 4

```python
ten = cross_val_score(model, X_train, y_train, scoring="roc_auc",
                      cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE))
print(ten.round(2))
print(f"lowest {ten.min():.2f}   highest {ten.max():.2f}   mean {ten.mean():.3f}")
```

Output:

```text
[0.87 0.81 0.83 0.69 0.88 0.91 0.82 0.82 0.8  0.72]
lowest 0.69   highest 0.91   mean 0.813
```

With 10 folds each validation part contains only 8 at-risk students, so each of the ten scores
rests on very few cases, and they scatter from 0.69 to 0.91. Their mean, 0.81, is within the noise of
what we had before. More folds give
each model more training data but make each score noisier; with a rare class, 5 folds repeated several
times is the better use of the same computing time.

### Your turn 5

```python
C_values = [0.001, 0.01, 0.1, 1, 10, 100]
train_scores, val_scores = validation_curve(
    make_model(LogisticRegression(max_iter=5000)), X_train, y_train,
    param_name="model__C", param_range=C_values, cv=cv, scoring="roc_auc")

print(pd.DataFrame({"C": C_values, "training": train_scores.mean(axis=1),
                    "validation": val_scores.mean(axis=1)}).round(3).to_string(index=False))

plt.plot(C_values, train_scores.mean(axis=1), marker="o", label="training")
plt.plot(C_values, val_scores.mean(axis=1), marker="o", label="validation")
plt.xscale("log")
plt.xlabel("C of the logistic regression (small = strong regularisation)")
plt.ylabel("ROC-AUC")
plt.legend()
plt.show()
```

Output:

```text
      C  training  validation
  0.001     0.850       0.823
  0.010     0.868       0.829
  0.100     0.896       0.827
  1.000     0.907       0.800
 10.000     0.910       0.791
100.000     0.910       0.784
```

![Output of exercise 5](img/lab2_E5.png)

No. The validation score is highest around `C = 0.01` (0.829) and falls as `C` grows: 0.800 at
the default, lower still beyond it, while the training score keeps rising. The default model overfits
a little, as the learning curve already suggested, and stronger regularisation helps. Notice the size
of the gain, about 0.03: larger than the noise we measured in Part 4, but not by much. Day 2 shows how
to search for such settings without fooling yourself.

### Your turn 6

```python
best = comparison.iloc[0]
comparison["within noise of the best"] = comparison["ROC-AUC"] >= best["ROC-AUC"] - best["std"]
print(comparison[["model", "ROC-AUC", "within noise of the best"]].round(3).to_string(index=False))
```

Output:

```text
                      model  ROC-AUC  within noise of the best
              random forest    0.833                      True
     support vector machine    0.818                      True
        logistic regression    0.806                      True
          gradient boosting    0.795                     False
k-nearest neighbours (k=15)    0.770                     False
    decision tree (depth 3)    0.758                     False
```

Three of the six: random forest, the support vector machine and logistic regression. Gradient
boosting misses by 0.002. This is a rough rule, not a statistical test, but it is the right reflex: a
ranking by mean score alone invites you to believe differences that the data cannot support. Note
that the shortlist is not simply the top of this table. We leave out the support vector machine (it
gives no probabilities by default and is harder to explain than the others) and keep gradient
boosting (untuned, it is the model most likely to change). A shortlist is a judgement about the task,
the data and the users; the table is only one input to it.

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

Students arrive believing that evaluation means "print the accuracy". This lab replaces that with four
habits. Each is easiest to teach by letting students be wrong first.

**Mistakes you will see, and what to say**

| What students do | Why they do it | What works |
|---|---|---|
| Report accuracy on imbalanced data | It is the default `score()` and the word everyone knows. | Always ask for the baseline first. Let them compute the "always no" model themselves. |
| Confuse precision and recall | The definitions are symmetric and abstract. | Tie each to a person: recall is the missed student, precision is the false alarm. Have them compute both by hand once (Step 2.3). |
| Treat 0.5 as part of the model | `predict()` hides the threshold. | Show the threshold table (Step 2.5): one model, four confusion matrices. |
| Compare models by one train/validation split | It is one line and it is fast. | Run the 20-split experiment (Step 4.1). The range of 0.72 to 0.90 ends the discussion. |
| Pick the model with the best training score | The number is higher. | Put the validation curve (Step 5.2) on the board and ask where they would stop. |
| Declare a winner by 0.01 | A ranking feels like a result. | Require every reported score to carry its standard deviation. |

**Running the lab with a class**

- Before Step 1.1, ask the class what accuracy they would call "good" for this problem. Write the
  answers on the board. Most will say 80 to 90%. Then run the baseline.
- In Part 2, split the room into "the school has one counsellor" and "the school only sends a letter
  home", and let each group choose a threshold from the table in Step 2.5. They will choose
  differently, and both will be right.
- Step 6.1 is slow on old laptops. Start it, and discuss the shortlist table above it while it runs.

**An assessment idea.** Give students the out-of-fold probabilities of a model on a new imbalanced
dataset and three sentences from an imaginary project report: "The model is 91% accurate", "Model B
(0.84) is better than model A (0.83)", "We used a threshold of 0.5". Ask them to say what is wrong or
missing in each, and to rewrite the report in five lines. The marking scheme is the four rules above.

**Link to the rest of the week.** The threshold comes back in Lab 4 (imbalanced data), the validation
curve becomes hyperparameter search in Lab 3, and the confusion matrix is the starting point of the
neural-network interpretation in Lab 6.
