# Lab 3 — Hyperparameter tuning in pipelines: step-by-step guide

Day 2, 10:45–12:30 · about 105 minutes · notebook: `Lab3_hyperparameter_tuning.ipynb`

**Goal.** Tune three model families inside leakage-free pipelines, with grid search, randomized search and
Bayesian search (Optuna); judge honestly whether the tuning helped; and record what you did so that
somebody else can repeat it.

**Before you start.** Lab 2, or at least the file `data/student/student_clean.csv` (it is included ready-made).

**What this lab produces.** Three tuned candidate models, and two files in the folder `results`: `lab3_tuning_log.csv`
(what was searched and what came out) and `lab3_best_params.json` (the settings, ready to be loaded in
Lab 4).

## How to use this guide

1. Open **Miniforge Prompt** (or Anaconda Prompt) and type:
   ```
   conda activate mltot
   cd C:\ML-ToT
   jupyter lab
   ```
2. In JupyterLab, double-click `labs` in the file list on the left, then `Lab3_hyperparameter_tuning.ipynb`.
3. Work through the notebook from top to bottom. For every step: read the text, click the grey
   code cell, press **Shift + Enter**, and compare what appears with **You should see** in this guide.

Each step below gives the code (the same as in the notebook), **Why** you run it, what **You should
see**, and what to **Notice**. Small differences in the last decimal place are normal. A different
number, a missing table or a red error message is not: see *If something goes wrong* at the end.

The **Your turn** boxes are short exercises. They do not block you: the notebook runs to the end
even if you skip them. Their answers are at the end of this guide.

## Contents

- Part 0 — Set up (5 min)
- Part 1 — Grid search: try every combination (25 min)
- Part 2 — Randomized search: when the grid is too large (20 min)
- Part 3 — Bayesian search with Optuna: a search that learns (30 min)
- Part 4 — Did the tuning help? (10 min)
- Part 5 — Record the experiment (15 min)
- Answers to the Your-turn exercises
- If something goes wrong
- Teaching this lab to your own students

---

## Part 0 — Set up

*about 5 minutes*

Lab 2 ended with a short list of three models: logistic regression, random forest and gradient boosting. All
three were used with their **default settings**. Those defaults were chosen by the authors of scikit-learn to
be reasonable on many datasets; nobody chose them for 519 students. This lab looks for better settings, and
then asks whether "better" is real.

### Step 0.1 — Import the libraries and find the folders

**Why.** The same start as Lab 2. New today: the three search tools (`GridSearchCV`, `RandomizedSearchCV`
and the library `optuna`), two models from `sklearn.ensemble`, and a folder `results`, next to `data`,
where this lab writes its record.

**Do.** Run this cell:

```python
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import sklearn
from scipy.stats import randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

pd.set_option("display.width", 120)
plt.rcParams["figure.figsize"] = (6, 4)
plt.rcParams["figure.dpi"] = 110
optuna.logging.set_verbosity(optuna.logging.WARNING)      # otherwise Optuna prints one line per trial

DATA = Path.cwd().parent / "data"
RESULTS = Path.cwd().parent / "results"
RESULTS.mkdir(exist_ok=True)
RANDOM_STATE = 42

print("Data folder found:", DATA.exists())
print("scikit-learn", sklearn.__version__, "| Optuna", optuna.__version__)
```

**You should see.**

```text
Data folder found: True
scikit-learn 1.9.1 | Optuna 5.1.0
```

**Notice.** The two version numbers are printed on purpose. They go into the record at the end of the lab:
a result that cannot be traced to the versions that produced it cannot be repeated.

### Step 0.2 — Load the data and rebuild the pipeline of Lab 2

**Why.** Nothing new: the split, the target (1 = at risk) and `make_model` are copied from Lab 2. Two ways
of cutting the training set are prepared. `cv` (5 folds) is what every search in this lab will use.
`repeated3` (5 folds, repeated 3 times with other cuts) is kept for Part 4, to measure the tuned models
again on folds that the searches have not seen.

**Do.** Run this cell:

```python
clean = pd.read_csv(DATA / "student" / "student_clean.csv")
X = clean.drop(columns=["G1", "G2", "G3", "passed"])
passed = clean["passed"]

X_train, X_test, passed_train, passed_test = train_test_split(
    X, passed, test_size=0.2, stratify=passed, random_state=RANDOM_STATE)       # exactly as in Labs 1 and 2
y_train = 1 - passed_train          # 1 = at risk (failed), 0 = passed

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


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)                    # to search
repeated3 = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)      # to re-measure

print("training set:", X_train.shape, "| at risk:", int(y_train.sum()))
```

**You should see.**

```text
training set: (519, 30) | at risk: 80
```

**Notice.** `X_test` is created and then not used. The test set stays closed for the whole of this lab. It
is opened once, at the end of Lab 4.

### Step 0.3 — Write down the starting point

**Why.** Before improving anything, record where you start. `measure` is the comparison of Lab 2, Step 6.1,
wrapped in a function, because we will need it again in Part 4.

**Do.** Run this cell:

```python
def measure(estimator):
    """Mean and standard deviation of ROC-AUC over 15 validation folds (5 folds, 3 repeats)."""
    scores = cross_val_score(make_model(estimator), X_train, y_train, cv=repeated3, scoring="roc_auc")
    return scores.mean(), scores.std()


defaults = {
    "logistic regression": LogisticRegression(max_iter=1000),
    "random forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "gradient boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
}
before = pd.DataFrame({name: measure(estimator) for name, estimator in defaults.items()},
                      index=["ROC-AUC", "std"]).T
before.round(3)
```

**You should see.**

```text
                     ROC-AUC    std
logistic regression    0.806  0.039
random forest          0.833  0.036
gradient boosting      0.795  0.041
```

**Notice.** The three numbers of Lab 2: 0.806, 0.833 and 0.795, each with a standard deviation of about 0.04.
These are the scores to beat. Keep the 0.04 in mind too: it is the size of a difference that means
nothing.

---

## Part 1 — Grid search: try every combination

*about 25 minutes*

A model has two kinds of numbers. **Parameters** are learned from the data by `fit`: the coefficients of a
logistic regression, the splits of a tree. **Hyperparameters** are set by you *before* `fit`: how strongly to
regularise, how deep a tree may grow. No formula gives the best hyperparameters. You try values and measure,
and the measuring is done by cross-validation, exactly as in Lab 2.

In Lab 2 (Your turn 5) you drew a validation curve for `C` by hand. `GridSearchCV` does the same thing for
you, for any number of hyperparameters at once.

### Step 1.1 — Find the names of the hyperparameters

**Why.** A search needs to know *which* setting to change, and our model is a pipeline with steps inside
steps. scikit-learn names every setting by the path that leads to it, with two underscores between the
levels: `model__C` is the setting `C` of the step called `model`.

**Do.** Run this cell:

```python
model = make_model(LogisticRegression(max_iter=1000))
names = list(model.get_params())

print("settings in this pipeline:", len(names))
print("of the model:      ", [n for n in names if n.startswith("model__")][:6], "...")
print("of the preparation:", [n for n in names if n.endswith("strategy")])
```

**You should see.**

```text
settings in this pipeline: 64
of the model:       ['model__C', 'model__class_weight', 'model__dual', 'model__fit_intercept', 'model__intercept_scaling', 'model__l1_ratio'] ...
of the preparation: ['preprocess__numeric__simpleimputer__strategy', 'preprocess__categorical__simpleimputer__strategy']
```

**Notice.** 64 settings can be reached by name, and not only those of the model:
`preprocess__numeric__simpleimputer__strategy` is the strategy of the imputer inside the numeric branch
of the step `preprocess`. Because the preparation is *inside* the pipeline, its choices can be tuned too,
and without leakage: every candidate is refitted on the training folds only.

### Step 1.2 — Search one hyperparameter

**Why.** `grid` lists the values to try. `GridSearchCV` wraps the pipeline: its `fit` runs a 5-fold
cross-validation for each value, keeps the scores, and finally refits the best candidate on the whole
training set. `C` is the *inverse* of the regularisation strength: a small `C` regularises strongly.

**Do.** Run this cell:

```python
grid = {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]}

search = GridSearchCV(model, grid, cv=cv, scoring="roc_auc")
search.fit(X_train, y_train)

print("best setting:", search.best_params_)
print(f"best ROC-AUC: {search.best_score_:.3f}")
print("models fitted:", len(search.cv_results_["params"]) * cv.get_n_splits())
```

**You should see.**

```text
best setting: {'model__C': 0.01}
best ROC-AUC: 0.829
models fitted: 30
```

**Notice.** The best value is `C = 0.01`, with a ROC-AUC of 0.829. The default, `C = 1`, gave 0.800 on the
same folds. Thirty models were fitted to find this out: 6 values times 5 folds.

### Step 1.3 — Read all the results, not only the best one

**Why.** `best_params_` shows one line of a table. The whole table is in `cv_results_`, and it tells you
more: how sharp the optimum is, and how sure you can be of it.

**Do.** Run this cell:

```python
results = pd.DataFrame(search.cv_results_)
results[["param_model__C", "mean_test_score", "std_test_score", "rank_test_score"]].round(3)
```

**You should see.**

```text
   param_model__C  mean_test_score  std_test_score  rank_test_score
0           0.001            0.823           0.048                3
1           0.010            0.829           0.045                1
2           0.100            0.827           0.047                2
3           1.000            0.800           0.049                4
4          10.000            0.791           0.049                5
5         100.000            0.784           0.046                6
```

**Notice.** Three values of `C` (0.001, 0.01 and 0.1) score between 0.823 and 0.829, and each has a standard
deviation of 0.03 to 0.05. The search has found a *region* (strong regularisation) and not a point. Say
"small values of C work best", not "the best C is 0.01".

### Step 1.4 — Search two hyperparameters together

**Why.** There are two ways to regularise a logistic regression. **L2** shrinks all coefficients a little.
**L1** pushes the least useful coefficients to exactly zero, so it also *selects features*. `l1_ratio`
mixes the two, and `solver="saga"` is the fitting method that supports the mixture. With two
hyperparameters the grid is a table: 5 values times 3 values, 15 candidates, 75 models.

**Do.** Run this cell:

```python
elastic = make_model(LogisticRegression(solver="saga", max_iter=5000, random_state=RANDOM_STATE))
grid = {"model__C": [0.01, 0.03, 0.1, 0.3, 1],
        "model__l1_ratio": [0, 0.5, 1]}            # 0 = L2 only, 1 = L1 only, 0.5 = half of each

search_lr = GridSearchCV(elastic, grid, cv=cv, scoring="roc_auc")
search_lr.fit(X_train, y_train)

results = pd.DataFrame(search_lr.cv_results_)
print(results.pivot(index="param_model__C", columns="param_model__l1_ratio", values="mean_test_score").round(3))
print("best setting:", search_lr.best_params_, f"  ROC-AUC {search_lr.best_score_:.3f}")
```

**You should see.**

```text
param_model__l1_ratio    0.0    0.5    1.0
param_model__C                            
0.01                   0.829  0.715  0.500
0.03                   0.833  0.827  0.715
0.10                   0.827  0.849  0.849
0.30                   0.813  0.835  0.843
1.00                   0.801  0.806  0.813
best setting: {'model__C': 0.1, 'model__l1_ratio': 0.5}   ROC-AUC 0.849
```

**Notice.** The best cell is `C = 0.1` with `l1_ratio = 0.5`: 0.849, clearly above the 0.829 that tuning `C`
alone could reach. The first column (`l1_ratio = 0`) is the search of the previous step. Now look at the
cell at the top right: 0.500. With pure L1 and very strong regularisation, *every* coefficient is zero,
and the model is the "nobody is at risk" baseline. Hyperparameters interact: the best `C` depends on the
`l1_ratio`. That is why they must be searched together, and not one after the other.

### Step 1.5 — Look inside the best model

**Why.** `best_estimator_` is the winning pipeline, refitted on all 519 training students and ready to
predict. Its last step holds one coefficient for each of the 56 prepared columns. We count how many of
them the L1 part has left different from zero.

**Do.** Run this cell:

```python
best_lr = search_lr.best_estimator_                 # already refitted on the whole training set
coefficients = pd.Series(best_lr.named_steps["model"].coef_[0],
                         index=best_lr.named_steps["preprocess"].get_feature_names_out())
kept = coefficients[coefficients != 0]

print(f"columns after preparation: {len(coefficients)}   coefficients that are not zero: {len(kept)}")
print(kept.sort_values(key=abs, ascending=False).head(8).round(2).to_string())
```

**You should see.**

```text
columns after preparation: 56   coefficients that are not zero: 14
numeric__failures          0.64
categorical__school_GP    -0.45
categorical__school_MS     0.45
numeric__studytime        -0.36
numeric__absences          0.22
numeric__Fedu             -0.19
numeric__Dalc              0.12
categorical__higher_yes   -0.09
```

**Notice.** Only 14 of the 56 coefficients are not zero. The tuned model is **simpler** than the default one
and scores **higher**: on a small dataset, most of the 56 columns were adding noise. The largest
coefficient belongs to `failures`, the number of classes failed in the past. This feature selection
happened inside the cross-validation, so it is leakage-free. (Lab 6 comes back to reading
coefficients.)

### Your turn 1

The imputer of the numeric columns replaces a missing value by the **median**. Would the
**mean** be better? Add the imputer's strategy to the grid as a third hyperparameter, with the values
`"median"` and `"mean"`. Use `C` in `[0.03, 0.1, 0.3]` and `l1_ratio` in `[0.5, 1]`. How many models are
fitted? What is the best score for each strategy?

*Hint.* The name of the setting was printed in Step 1.1: `preprocess__numeric__simpleimputer__strategy`.
Add it to the dictionary as a third key. After `fit`, turn `cv_results_` into a DataFrame and use
`groupby` on the column `param_preprocess__numeric__simpleimputer__strategy`.

*Answer: at the end of this guide.*

---

## Part 2 — Randomized search: when the grid is too large

*about 20 minutes*

A grid grows by multiplication. Three hyperparameters with ten values each are 1,000 candidates; five are
100,000. And a grid wastes most of its work when only one or two of the hyperparameters really matter, because
it repeats the same few values of the important ones again and again.

**Randomized search** draws a fixed number of candidates at random from the ranges you give. You decide the
budget; the size of the search space no longer decides it for you.

### Step 2.1 — Count what a grid would cost for the random forest

**Why.** We will tune three hyperparameters of the random forest. `max_depth` limits how deep each tree may
grow. `min_samples_leaf` is the smallest number of students allowed in a leaf. `max_features` is the
share of the columns each split may choose from. The number of trees, `n_estimators`, is not tuned: more
trees never hurt the score, they only cost time, so we fix it at 200. This cell measures how long one
candidate takes, and multiplies.

**Do.** Run this cell:

```python
forest = make_model(RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))

start = time.perf_counter()
forest_default = cross_val_score(forest, X_train, y_train, cv=cv, scoring="roc_auc").mean()
seconds = time.perf_counter() - start

combinations = 14 * 20 * 16       # max_depth 2 to 15, min_samples_leaf 1 to 20, max_features 0.05 to 0.80 in steps of 0.05
print(f"ROC-AUC with the default settings: {forest_default:.3f}")
print(f"one 5-fold cross-validation takes {seconds:.1f} seconds on this computer")
print(f"a full grid: {combinations:,} candidates, {combinations * 5:,} models, about {combinations * seconds / 60:.0f} minutes")
```

**You should see.**

```text
ROC-AUC with the default settings: 0.836
one 5-fold cross-validation takes 1.4 seconds on this computer
a full grid: 4,480 candidates, 22,400 models, about 102 minutes
```

**Notice.** 4,480 candidates and 22,400 models. The time is measured on your own computer, so your two time
values differ from the ones printed here; expect something between one and several hours. Nobody waits
that long for three hyperparameters of one model.

### Step 2.2 — Draw 20 candidates at random

**Why.** Instead of lists of values, `space` gives **distributions** to draw from. `randint(2, 16)` draws
whole numbers from 2 to 15 (the upper end is excluded). `uniform(0.05, 0.75)` draws decimals from 0.05 to
0.80: its two numbers are the start and the *width* of the range, not the start and the end. `n_iter=20`
is the budget: 20 candidates, 100 models. `random_state` fixes the draw, so that everybody in the room
gets the same 20 candidates. This cell takes about half a minute.

**Do.** Run this cell:

```python
space = {"model__max_depth": randint(2, 16),              # a whole number from 2 to 15
         "model__min_samples_leaf": randint(1, 21),       # a whole number from 1 to 20
         "model__max_features": uniform(0.05, 0.75)}      # a share of the columns, from 0.05 to 0.80

search_rf = RandomizedSearchCV(forest, space, n_iter=20, cv=cv, scoring="roc_auc", random_state=RANDOM_STATE)
search_rf.fit(X_train, y_train)

for name, value in search_rf.best_params_.items():
    print(f"{name:24s} {value:.3g}")
print(f"best ROC-AUC: {search_rf.best_score_:.3f}   (default settings: {forest_default:.3f})")
```

**You should see.**

```text
model__max_depth         11
model__max_features      0.167
model__min_samples_leaf  11
best ROC-AUC: 0.850   (default settings: 0.836)
```

**Notice.** With 20 candidates out of 4,480, less than half a percent of the grid, the score goes from 0.836
to 0.850. The best candidate uses few columns per split (`max_features` 0.167) and leaves at least 11
students in every leaf: both make the trees simpler than the defaults do.

### Step 2.3 — Look at all 20 candidates

**Why.** As with the grid, the best line is the least interesting part of the result. The table shows the
six best candidates; each plot shows the score of all 20 against one hyperparameter.

**Do.** Run this cell:

```python
results = pd.DataFrame(search_rf.cv_results_).rename(columns=lambda c: c.replace("param_model__", ""))
columns = ["max_depth", "min_samples_leaf", "max_features", "mean_test_score"]
print(results.sort_values("rank_test_score")[columns].head(6).round(3).to_string(index=False))
print(f"all 20 candidates: lowest {results['mean_test_score'].min():.3f}   highest {results['mean_test_score'].max():.3f}")

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, name in zip(axes, columns[:3]):
    ax.scatter(results[name].astype(float), results["mean_test_score"])
    ax.set_xlabel(name)
axes[0].set_ylabel("ROC-AUC (mean of 5 folds)")
plt.tight_layout()
plt.show()
```

**You should see.**

A table of six candidates and one line of text, then three scatter plots side by side.

```text
 max_depth  min_samples_leaf  max_features  mean_test_score
        11                11         0.167            0.850
         5                 7         0.231            0.849
        10                10         0.268            0.848
         3                 2         0.547            0.848
         3                 2         0.339            0.847
        15                10         0.440            0.847
all 20 candidates: lowest 0.826   highest 0.850
```

![Output of step 2.3](img/lab3_2_3.png)

**Notice.** The six best candidates score between 0.847 and 0.850, with depths from 3 to 15. In the plots,
`max_depth` shows no pattern at all. `max_features` shows a clear one: the scores fall when each split
may choose from more than about half of the columns. A random search gives you 20 *different* values of
every hyperparameter, so you can see which one matters. A grid of the same size would have given you two
or three values of each. Now read the vertical axis. All 20 candidates lie between 0.826 and 0.850, and
the default forest had 0.836. On this dataset the random forest is not sensitive to its settings: a
good thing to know about a model, and a reason not to expect much from tuning it.

### Your turn 2

How much does the result depend on luck? Run the same randomized search with
`random_state=0`, which draws 20 other candidates. Compare the best setting and the best score with
those of Step 2.2.

*Hint.* Copy the lines of Step 2.2 that create, fit and print `search_rf`, call the new search
`search_e2`, and change only `random_state`.

*Answer: at the end of this guide.*

---

## Part 3 — Bayesian search with Optuna: a search that learns

*about 30 minutes*

Grid search and randomized search decide all their candidates **before** seeing any result. A person would
not work like that. After ten tries you would look at what worked, and try the next values near the good
ones.

**Optuna** does this. After each trial it uses all the results so far to propose the next candidate: mostly
in regions that have scored well, sometimes elsewhere, in case something better is hiding there. The method
it uses by default is called TPE (Tree-structured Parzen Estimator); it is one kind of *Bayesian
optimisation*.

With Optuna you do not describe a grid. You write a **function** that receives a `trial`, asks it for
values, and returns a score.

### Step 3.1 — Write the objective function

**Why.** Gradient boosting builds many small trees one after another, each correcting the errors of those
before it. It has more hyperparameters that matter than the other two models: how much each tree may
correct (`learning_rate`), how many trees (`max_iter`), how large they are (`max_leaf_nodes`,
`min_samples_leaf`) and a penalty (`l2_regularization`). `trial.suggest_float` and `trial.suggest_int`
ask Optuna for a value in a range; `log=True` makes it search by orders of magnitude, which is right for
settings like a learning rate, where 0.01 and 0.02 differ as much as 0.1 and 0.2. The last two lines
call the function once by hand, with values close to the defaults, to check that it works.

**Do.** Run this cell:

```python
def objective(trial):
    settings = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_iter": trial.suggest_int("max_iter", 50, 300),                          # number of trees
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 3, 31),                # size of each tree
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
        "l2_regularization": trial.suggest_float("l2_regularization", 0.001, 10, log=True),
    }
    boosting = make_model(HistGradientBoostingClassifier(random_state=RANDOM_STATE, **settings))
    return cross_val_score(boosting, X_train, y_train, cv=cv, scoring="roc_auc").mean()


one_try = optuna.trial.FixedTrial({"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31,
                                   "min_samples_leaf": 20, "l2_regularization": 0.001})
print(f"ROC-AUC with settings close to the defaults: {objective(one_try):.3f}")
```

**You should see.**

```text
ROC-AUC with settings close to the defaults: 0.773
```

**Notice.** The objective is an ordinary Python function: settings in, one number out. Everything you have
learned stays inside it, unchanged: the pipeline, the 5 folds, the metric. Because it is ordinary code,
it can contain anything, an `if` for example. Your turn 4 uses that. With settings close to the defaults
the score is 0.773: gradient boosting is the weakest of our three models, as in Lab 2.

### Step 3.2 — Run 40 trials

**Why.** A **study** is one search. `direction="maximize"` says that a higher return value is better.
`optimize` calls your objective 40 times; after each call the sampler chooses the next candidate. The
`seed` makes the search repeatable. This cell takes about half a minute.

**Do.** Run this cell:

```python
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study.optimize(objective, n_trials=40)

print(f"best ROC-AUC: {study.best_value:.3f}   found in trial {study.best_trial.number + 1} of {len(study.trials)}")
for name, value in study.best_params.items():
    print(f"  {name:18s} {value:.4g}")
```

**You should see.**

```text
best ROC-AUC: 0.838   found in trial 28 of 40
  learning_rate      0.01048
  max_iter           143
  max_leaf_nodes     6
  min_samples_leaf   36
  l2_regularization  0.02153
```

**Notice.** From 0.773 to 0.838 in 40 trials. The best settings describe a **slow, careful** model: a
learning rate of about 0.01, small trees with 6 leaves, at least 36 students per leaf. The defaults (a
learning rate of 0.1, trees with 31 leaves) are meant for tables with many thousands of rows; on 519
students they overfit. Look at the learning rate once more: 0.0105 is at the very edge of the range we
allowed, 0.01 to 0.3. When the best value sits on a boundary, the range was probably too narrow, and a
wider one is worth a second search.

### Step 3.3 — Watch the search learn

**Why.** `trials_dataframe()` returns the whole history of the study as a table: one row per trial, with
its settings and its score. We plot the score of each trial and the best score reached so far.

**Do.** Run this cell:

```python
trials = study.trials_dataframe()
best_so_far = trials["value"].cummax()

plt.scatter(trials["number"] + 1, trials["value"], label="each trial")
plt.step(trials["number"] + 1, best_so_far, where="post", color="tab:orange", label="best so far")
plt.xlabel("trial")
plt.ylabel("ROC-AUC (mean of 5 folds)")
plt.legend(loc="lower right")
plt.show()

print("best so far after 10, 20, 30 and 40 trials:", best_so_far.iloc[[9, 19, 29, 39]].round(3).tolist())
```

**You should see.**

A scatter plot of the 40 trials with an orange "best so far" staircase, then one line of text.

```text
best so far after 10, 20, 30 and 40 trials: [0.828, 0.828, 0.838, 0.838]
```

![Output of step 3.3](img/lab3_3_3.png)

**Notice.** The first ten trials are scattered from 0.77 to 0.83: Optuna starts with random draws,
because it has nothing to learn from yet. After that, most trials land high. The best-so-far line climbs
in a few steps (0.828 after 10 trials, 0.838 after 30) and is flat for the last ten. A flat end is the
usual sign that more trials on the same ranges would bring little.

### Step 3.4 — Ask which hyperparameters mattered

**Why.** From the 40 trials Optuna can estimate how much of the variation in the score is explained by each
hyperparameter. The five values add up to 1.

**Do.** Run this cell:

```python
importance = optuna.importance.get_param_importances(
    study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=RANDOM_STATE))

print(pd.Series(importance).round(2).to_string())
```

**You should see.**

```text
learning_rate        0.57
min_samples_leaf     0.27
l2_regularization    0.06
max_leaf_nodes       0.05
max_iter             0.05
```

**Notice.** The learning rate explains more than half of the differences between trials, and
`min_samples_leaf` about a quarter. The other three hardly matter. This is typical: a model has many
settings, and two or three decide the result. It also tells you where to spend the next search: on a
wider range for the learning rate, and not on `max_iter`.

### Your turn 3

Is the "learning" worth anything? Run a second study on the same objective with the same
budget of 40 trials, but with a sampler that only draws at random:
`optuna.samplers.RandomSampler(seed=RANDOM_STATE)`. Compare its best score with the 0.838 of the TPE
sampler.

*Hint.* Copy the two lines of Step 3.2 that create the study and call `optimize`. Call the new study
`study_random` and change only the sampler. Print `study_random.best_value`.

*Answer: at the end of this guide.*

### Your turn 4

*(If you have time.)* An objective is ordinary code, so it can choose the **model family**
too. Write `objective_all(trial)`: it first asks for
`trial.suggest_categorical("model", ["logistic regression", "random forest", "gradient boosting"])`, then,
depending on the answer, asks for the hyperparameters of that model and returns its cross-validated
ROC-AUC. Run 40 trials. Which family wins, and how many of the 40 trials did Optuna spend on each?

*Hint.* Use `if family == "logistic regression": ... elif family == "random forest": ... else: ...`. Give
the hyperparameters of each family their own names, for example `lr_C`, `rf_max_depth`,
`gb_learning_rate`. After the search, `study_all.trials_dataframe()` has a column `params_model`; use
`groupby("params_model")["value"].agg(["count", "max"])`.

*Answer: at the end of this guide.*

---

## Part 4 — Did the tuning help?

*about 10 minutes*

Each search reported its best score. Those scores have a weakness: each is the **highest of many** candidates
measured on the same five folds. Some of that height is skill and some is luck, in the same way that the
luckiest of 20 single splits in Lab 2 reached 0.90. To separate the two, measure the three tuned models once
more, on folds that were not used to choose them.

### Step 4.1 — Measure the tuned models again, on other folds

**Why.** `tuned` collects the three winners: for the two scikit-learn searches the model step of
`best_estimator_`, for Optuna a new model built from `study.best_params`. `measure` is the function of
Step 0.3: 5 folds, repeated 3 times with cuts different from those the searches used. (It makes a fresh,
unfitted copy of each model for every fold.) The column `default` is the starting point of Step 0.3.

**Do.** Run this cell:

```python
tuned = {
    "logistic regression": search_lr.best_estimator_.named_steps["model"],
    "random forest": search_rf.best_estimator_.named_steps["model"],
    "gradient boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE, **study.best_params),
}
in_search = {"logistic regression": search_lr.best_score_, "random forest": search_rf.best_score_,
             "gradient boosting": study.best_value}

rows = []
for name, estimator in tuned.items():
    mean, std = measure(estimator)
    rows.append({"model": name, "default": before.loc[name, "ROC-AUC"], "tuned": mean, "std": std,
                 "gain": mean - before.loc[name, "ROC-AUC"], "score in the search": in_search[name]})
after = pd.DataFrame(rows).set_index("model")
after.round(3)
```

**You should see.**

```text
                     default  tuned    std   gain  score in the search
model                                                                 
logistic regression    0.806  0.846  0.034  0.040                0.849
random forest          0.833  0.844  0.043  0.011                0.850
gradient boosting      0.795  0.839  0.036  0.044                0.838
```

**Notice.** Read the table column by column. **tuned**: 0.846, 0.844 and 0.839. **gain**: logistic
regression and gradient boosting each gained about 0.04, the random forest 0.01. The models whose
defaults suited this small dataset least gained most. **score in the search**: for logistic regression
and the random forest the re-measured score is a little lower than the score the search reported (0.846
against 0.849, 0.844 against 0.850). That small drop is the luck of having been chosen as the best.
**std**: still about 0.04. After tuning, the three models are within 0.007 of each other. The data cannot
tell them apart.

### Your turn 5

Which gains are larger than the noise? Add a column to `after` that divides each model's `gain`
by its `std`, and print the table sorted by that column.

*Hint.* `after["gain / std"] = after["gain"] / after["std"]`, then
`after.sort_values("gain / std", ascending=False)`. A value above 1 means that the gain is larger than
one standard deviation of the fold scores.

*Answer: at the end of this guide.*

---

## Part 5 — Record the experiment

*about 15 minutes*

In three weeks somebody will ask: which settings did you use, how were they found, and how good is the model?
Perhaps that somebody is you. A notebook that has been run in pieces, changed and run again does not answer
those questions reliably. A small **experiment log**, written at the moment the result exists, does.

A useful log answers five questions: *which data, which search, which measure, which result, which
versions*.

### Step 5.1 — Write the log and the best settings to files

**Why.** Two files, for two readers. The **log** (a CSV file, one row per search) is for people: it opens in
Excel and says what was done. The **settings** (a JSON file) are for programs: Lab 4 will load them
instead of repeating the searches. `best_params` adds to each search result the settings that were fixed
and not searched (`solver`, `max_iter`, `n_estimators`), because without them the model cannot be
rebuilt.

**Do.** Run this cell:

```python
def plain(settings):
    """Search results contain NumPy numbers; a JSON file wants ordinary Python numbers."""
    return {name.replace("model__", ""): (value.item() if hasattr(value, "item") else value)
            for name, value in settings.items()}


best_params = {
    "logistic regression": {"solver": "saga", "max_iter": 5000, **plain(search_lr.best_params_)},
    "random forest": {"n_estimators": 200, **plain(search_rf.best_params_)},
    "gradient boosting": plain(study.best_params),
}
methods = {"logistic regression": ("grid search", 15), "random forest": ("randomized search", 20),
           "gradient boosting": ("Optuna TPE", 40)}

log = pd.DataFrame([{
    "model": name,
    "method": methods[name][0],
    "candidates": methods[name][1],
    "searched with": "5-fold stratified CV, ROC-AUC, random_state 42",
    "score in the search": round(float(after.loc[name, "score in the search"]), 3),
    "re-measured": round(float(after.loc[name, "tuned"]), 3),
    "std": round(float(after.loc[name, "std"]), 3),
    "re-measured with": "5-fold stratified CV repeated 3 times, random_state 42",
    "settings": json.dumps(best_params[name]),
    "data": "student_clean.csv, 519 training rows, split random_state 42, target 1 = at risk",
    "versions": f"scikit-learn {sklearn.__version__}, Optuna {optuna.__version__}",
} for name in best_params])

log.to_csv(RESULTS / "lab3_tuning_log.csv", index=False)
(RESULTS / "lab3_best_params.json").write_text(json.dumps(best_params, indent=2))

print(log[["model", "method", "candidates", "re-measured", "std"]].to_string(index=False))
print("saved:", sorted(path.name for path in RESULTS.glob("lab3_*")))
```

**You should see.**

```text
              model            method  candidates  re-measured   std
logistic regression       grid search          15        0.846 0.034
      random forest randomized search          20        0.844 0.043
  gradient boosting        Optuna TPE          40        0.839 0.036
saved: ['lab3_best_params.json', 'lab3_tuning_log.csv']
```

**Notice.** Open the folder `results` (next to `data` and `labs`) in the file browser on the left and
double-click the two files. Everything in them was known the moment the searches finished, and costs
twenty lines to write down. Larger projects use dedicated tools for this, MLflow for example; the idea
is the same, and a CSV file is enough to teach it.

### Step 5.2 — Prove that the record is enough: rebuild a model from the file

**Why.** A record is only worth something if the result can be reproduced from it. This cell forgets the
searches: it reads the settings of the logistic regression back from the file, builds a new model from
them, and measures it.

**Do.** Run this cell:

```python
saved = json.loads((RESULTS / "lab3_best_params.json").read_text())

rebuilt = LogisticRegression(random_state=RANDOM_STATE, **saved["logistic regression"])
mean, std = measure(rebuilt)

print("settings read from the file:", saved["logistic regression"])
print(f"re-measured now: {mean:.3f}   written in the log: {log.loc[0, 're-measured']}")
```

**You should see.**

```text
settings read from the file: {'solver': 'saga', 'max_iter': 5000, 'C': 0.1, 'l1_ratio': 0.5}
re-measured now: 0.846   written in the log: 0.846
```

**Notice.** 0.846, the number in the log. The model was rebuilt from four values in a text file, without
repeating the 75 fits of the grid search. In the same way Lab 4 will start from this file, and so will
the deployment on Day 4.

### Your turn 6

The Optuna search used a `seed`. Check that the seed really makes it repeatable: run a new
study with the same sampler and the same seed for 10 trials, and compare its 10 scores with the first
10 scores of `study`.

*Hint.* Create the study exactly as in Step 3.2 and call `optimize(objective, n_trials=10)`. The scores
of a study are in `study.trials_dataframe()["value"]`. Compare with `np.allclose(first, second)`.

*Answer: at the end of this guide.*

---

## What you did

1. **Named** the hyperparameters of a pipeline, including those of the preparation steps.
2. **Grid-searched** a logistic regression over two hyperparameters and raised it from 0.80 to 0.85,
   with a model that uses 14 columns instead of 56.
3. **Counted** what a grid would cost for a random forest, and replaced it by a **randomized search** of
   20 candidates.
4. **Wrote an objective function** and let **Optuna** tune gradient boosting in 40 trials.
5. **Re-measured** the three tuned models on fresh folds, and compared each gain with the noise.
6. **Recorded** the searches in a log, saved the settings, and rebuilt a model from the file.

Five rules to take away:

- Tune inside the pipeline, with cross-validation. The test set takes no part in it.
- Read the whole table of results, not only the best line. Look for a region, not a point.
- Choose the method by the size of the problem: a grid for one or two hyperparameters, randomized or
  Bayesian search for more.
- The best score of a search is a little too good. Re-measure the winner on other folds.
- Write the record when the result exists: data, search, measure, result, versions, seeds.

**Check your understanding** (discuss with your neighbour):

1. A student tunes `C` on the test set "because it is faster" and reports the best test score. What is
   wrong with the number?
2. A grid search returns the largest value in the list as the best one. What do you do next?
3. Two randomized searches return very different "best" settings with the same score. Which is right?
4. After tuning, three models score 0.846, 0.844 and 0.839, each ± 0.04. How do you choose?

---

## Answers to the Your-turn exercises

### Your turn 1

```python
grid = {"model__C": [0.03, 0.1, 0.3],
        "model__l1_ratio": [0.5, 1],
        "preprocess__numeric__simpleimputer__strategy": ["median", "mean"]}

search_e1 = GridSearchCV(elastic, grid, cv=cv, scoring="roc_auc")
search_e1.fit(X_train, y_train)

results = pd.DataFrame(search_e1.cv_results_)
print("models fitted:", len(results) * cv.get_n_splits())
print(results.groupby("param_preprocess__numeric__simpleimputer__strategy")["mean_test_score"].max().round(3))
```

Output:

```text
models fitted: 60
param_preprocess__numeric__simpleimputer__strategy
mean      0.849
median    0.849
Name: mean_test_score, dtype: float64
```

60 models: 3 × 2 × 2 candidates, 5 folds each. The best score is 0.849 with either strategy.
Very few cells are missing (80 in the whole table of 649 students), so how they are filled hardly matters
here. Two lessons. A
preparation choice can be tested like any hyperparameter, because it is inside the pipeline. And every
hyperparameter you add **multiplies** the size of the grid: the cost of this useless third dimension was
a doubling of the work.

### Your turn 2

```python
search_e2 = RandomizedSearchCV(forest, space, n_iter=20, cv=cv, scoring="roc_auc", random_state=0)
search_e2.fit(X_train, y_train)

for name, value in search_e2.best_params_.items():
    print(f"{name:24s} {value:.3g}")
print(f"best ROC-AUC: {search_e2.best_score_:.3f}")
```

Output:

```text
model__max_depth         4
model__max_features      0.392
model__min_samples_leaf  3
best ROC-AUC: 0.849
```

The best *score* is almost the same: 0.849 instead of 0.850. The best *setting* is completely
different: depth 4 instead of 11, leaves of 3 instead of 11, more than twice as many columns per split.
Both searches are right. Many different forests are equally good on this data, and the search stops at
whichever of them it happens to draw. So do not read meaning into "the best hyperparameters" of one
search, and do not teach students to report them as a finding. The finding is the score, and how it
compares with the starting point.

### Your turn 3

```python
study_random = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=RANDOM_STATE))
study_random.optimize(objective, n_trials=40)

print(f"random sampler: {study_random.best_value:.3f}   TPE sampler: {study.best_value:.3f}")
```

Output:

```text
random sampler: 0.828   TPE sampler: 0.838
```

Random sampling reaches 0.828, TPE 0.838. TPE is ahead by 0.01, and an honest reading has to
add: that is one run of each, and a difference of 0.01 is well inside the noise of these scores (about
0.04). On a small problem like this one, with five hyperparameters and 40 cheap trials, random search is
a strong competitor. The advantage of Bayesian search grows when each trial is expensive (a neural
network that trains for an hour) and when there are many hyperparameters, because then every trial
saved counts. Teach both, and teach students to check a claim like "Bayesian search is better" on their
own problem, as you just did.

### Your turn 4

```python
def objective_all(trial):
    family = trial.suggest_categorical("model", ["logistic regression", "random forest", "gradient boosting"])
    if family == "logistic regression":
        estimator = LogisticRegression(solver="saga", max_iter=5000, random_state=RANDOM_STATE,
                                       C=trial.suggest_float("lr_C", 0.01, 1, log=True),
                                       l1_ratio=trial.suggest_float("lr_l1_ratio", 0, 1))
    elif family == "random forest":
        estimator = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE,
                                           max_depth=trial.suggest_int("rf_max_depth", 2, 15),
                                           min_samples_leaf=trial.suggest_int("rf_min_samples_leaf", 1, 20),
                                           max_features=trial.suggest_float("rf_max_features", 0.05, 0.8))
    else:
        estimator = HistGradientBoostingClassifier(random_state=RANDOM_STATE,
                                                   learning_rate=trial.suggest_float("gb_learning_rate", 0.01, 0.3, log=True),
                                                   max_leaf_nodes=trial.suggest_int("gb_max_leaf_nodes", 3, 31),
                                                   min_samples_leaf=trial.suggest_int("gb_min_samples_leaf", 5, 50))
    return cross_val_score(make_model(estimator), X_train, y_train, cv=cv, scoring="roc_auc").mean()


study_all = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study_all.optimize(objective_all, n_trials=40)

print(f"best ROC-AUC: {study_all.best_value:.3f} with {study_all.best_params['model']}")
print(study_all.trials_dataframe().groupby("params_model")["value"].agg(["count", "max"]).round(3))
```

Output:

```text
best ROC-AUC: 0.852 with random forest
                     count    max
params_model                     
gradient boosting        6  0.819
logistic regression      7  0.837
random forest           27  0.852
```

The random forest wins with 0.852, and Optuna spent 27 of its 40 trials on it, 7 on logistic
regression and 6 on gradient boosting. After a few trials of each family the forest looked best, so the
search concentrated there. That is efficient, and it is also a risk: with only 6 or 7 trials, the other
two families never got a fair search. In Parts 1 and 3, searched on their own, logistic regression
reached 0.849 and gradient boosting 0.838; here they stop at lower values. A search over everything at
once is convenient for a first look. For a fair comparison of families, tune each one separately, with
its own budget, as we did.

### Your turn 5

```python
after["gain / std"] = after["gain"] / after["std"]
print(after.sort_values("gain / std", ascending=False)[["default", "tuned", "gain", "std", "gain / std"]].round(3))
```

Output:

```text
                     default  tuned   gain    std  gain / std
model                                                        
gradient boosting      0.795  0.839  0.044  0.036       1.223
logistic regression    0.806  0.846  0.040  0.034       1.158
random forest          0.833  0.844  0.011  0.043       0.248
```

For gradient boosting and logistic regression the gain is about 1.2 standard deviations: a real
improvement, though not a dramatic one. For the random forest it is a quarter of a standard deviation:
the tuned forest is not distinguishable from the default one. This is a rough rule, as in Lab 2, not a
statistical test. The practical conclusion: tuning was worth the effort for two of the three models, and
all three now stand at about 0.84. When scores cannot separate the candidates, other reasons decide.
The tuned logistic regression uses 14 columns and can be read coefficient by coefficient; that counts
for a model whose users are teachers and parents. We keep all three for Lab 4, where the classes are
balanced and the threshold is chosen, and decide there.

### Your turn 6

```python
study_again = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study_again.optimize(objective, n_trials=10)

first = study.trials_dataframe()["value"].head(10)
second = study_again.trials_dataframe()["value"]
print("first study: ", first.round(3).tolist())
print("second study:", second.round(3).tolist())
print("identical:", np.allclose(first, second))
```

Output:

```text
first study:  [0.77, 0.824, 0.808, 0.814, 0.788, 0.765, 0.816, 0.781, 0.828, 0.775]
second study: [0.77, 0.824, 0.808, 0.814, 0.788, 0.765, 0.816, 0.781, 0.828, 0.775]
identical: True
```

The ten scores are identical. With the seed, the sampler proposes the same candidates in the
same order, and the pipeline, the folds and the model all have their own fixed `random_state`. Remove
any one of these and the search still works, but it gives a slightly different answer each time, and
nobody can check your result. A search that learns from its own history is only repeatable if *every*
source of randomness is fixed: the split, the folds, the model and the sampler. That list belongs in
the log.

---

## If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `NameError: name '...' is not defined` | A cell further up has not been run in this session (for example after restarting JupyterLab). | Click the cell with the error, then choose **Run → Run All Above Selected Cell**, and run the cell again. |
| `FileNotFoundError` mentioning `student_raw.csv` | JupyterLab was not started from `C:\ML-ToT`, or the notebook is not in the `labs` folder. | Shut JupyterLab down and start it again as shown at the top of this guide. |
| `ModuleNotFoundError` | The `mltot` environment is not active. | Close JupyterLab, type `conda activate mltot`, and start it again. |
| `UnicodeDecodeError: 'cp932' codec can't decode byte ...` (or another `cp...` codec) | Python is not in UTF-8 mode (Step 5 of the setup guide). | Shut JupyterLab down. In the prompt: `conda activate mltot`, `conda env config vars set PYTHONUTF8=1`, `conda deactivate`, `conda activate mltot`. Start JupyterLab again. |
| A number differs from this guide in more than the last digit | A cell was run twice or out of order, so a variable no longer holds what the text assumes. | Choose **Kernel → Restart Kernel and Run All Cells…** to start cleanly. |
| The cell number stays `[*]` for a long time | The cell is still running. | Wait. Some cells of this lab train many models and take a minute or more, longer on a slow laptop. Only if a cell has run for more than ten minutes, choose **Kernel → Interrupt Kernel** and run it again. |

---

## Teaching this lab to your own students

Students treat tuning as a ritual: copy a grid from a tutorial, run it, report `best_params_`. This lab
tries to replace the ritual with three questions. What am I searching, and why these ranges? What did
the whole search show? Was the gain real?

**Mistakes you will see, and what to say**

| What students do | Why they do it | What works |
|---|---|---|
| Tune on the test set | It gives the highest number, and no extra code. | Ask what is left to measure the final model with. Refer to the rule of Lab 2: the test set is opened once. |
| Scale or impute the whole table, then run the search | The preparation was written first, as separate cells. | Show Step 1.1: the search can only refit what is inside the pipeline. Anything outside leaks into every fold. |
| Report `best_params_` as the result | It is the attribute with "best" in its name. | Your turn 2: two searches, two different "best" settings, one score. Ask for the table and the score instead. |
| Copy a grid from a tutorial without looking at the ranges | They do not know what the hyperparameter does. | Ask for one sentence per hyperparameter before any search is run. Check for best values on the boundary (Step 3.2). |
| Add hyperparameters to a grid until it runs for hours | Each addition looks small. | Step 2.1: make them calculate the number of fits before pressing Shift + Enter. |
| Claim an improvement of 0.01 | The tuned number is higher. | Your turn 5: every gain is reported next to the standard deviation. |
| Use Optuna "because it is modern" | It sounds more advanced than a grid. | Your turn 3: compare with random search on the same budget before believing it. |

**Running the lab with a class**

- Part 1 is fast (every cell takes a few seconds). Use the time for the table of Step 1.4: ask what
  the 0.500 in the corner means before explaining it.
- Steps 2.2 and 3.2 take about half a minute each, and Your turns 2, 3 and 4 as long again. Ask a
  question while the cells run. Good ones: "what do you expect `max_depth` to do?" (Step 2.2), "where
  will the first ten trials land?" (Step 3.2).
- Your turn 4 is optional. Faster participants do it while the others finish Part 3. Discuss its
  answer with everybody: the uneven split of the 40 trials is the interesting part.
- If a laptop is very slow, reduce `n_iter` or `n_trials` to 10. The numbers will then differ from the
  guide; the conclusions will not.
- Everybody's numbers should agree with the guide to the third decimal, because every source of
  randomness is fixed. If one laptop differs, compare the versions printed in Step 0.1 first.

**An assessment idea.** Give students a pipeline and a budget ("at most 60 model fits"). Ask for a
search, a table of results, and five sentences: what was searched and why, what the table shows, the
gain compared with the default and with the noise, what they would search next, and the log entry.
Mark the reasoning, not the score: a student who reports "no real gain, the default was already good"
with evidence has done the assignment well. The marking scheme for Activity #10 is built on this.

**Link to the rest of the week.** Lab 4 loads `lab3_best_params.json`, deals with the imbalance of
the classes and opens the test set once. Lab 5 meets hyperparameters again in neural networks
(learning rate, batch size), where each trial is expensive and the choice of search method matters
more. Lab 7 deploys the tuned pipeline.
