# Lab 1 — Dataset preparation: step-by-step guide

Day 1, 10:45–12:30 · about 105 minutes · notebook: `Lab1_dataset_preparation.ipynb`

**Goal.** Turn a raw table with real-world defects into a clean table, a locked-away test set and a
preprocessing pipeline that cannot leak information, and see with your own eyes what leakage does to a score.

**Before you start.** Your environment check (`env/verify_env.ipynb`) says `ALL CHECKS PASSED`.

**What this lab produces.** `data/student/student_clean.csv`, the table every later lab starts from, and a preprocessing
pipeline you will reuse in Labs 2, 3, 4 and 7.

## How to use this guide

1. Open **Miniforge Prompt** (or Anaconda Prompt) and type:
   ```
   conda activate mltot
   cd C:\ML-ToT
   jupyter lab
   ```
2. In JupyterLab, double-click `labs` in the file list on the left, then `Lab1_dataset_preparation.ipynb`.
3. Work through the notebook from top to bottom. For every step: read the text, click the grey
   code cell, press **Shift + Enter**, and compare what appears with **You should see** in this guide.

Each step below gives the code (the same as in the notebook), **Why** you run it, what **You should
see**, and what to **Notice**. Small differences in the last decimal place are normal. A different
number, a missing table or a red error message is not: see *If something goes wrong* at the end.

The **Your turn** boxes are short exercises. They do not block you: the notebook runs to the end
even if you skip them. Their answers are at the end of this guide.

## Contents

- Part 0 — Set up (5 min)
- Part 1 — Look before you touch (20 min)
- Part 2 — Fix what is certainly wrong (15 min)
- Part 3 — Decide what to predict, and from what (10 min)
- Part 4 — Split first (10 min)
- Part 5 — What leakage does: an experiment with pure noise (15 min)
- Part 6 — Build the preprocessing pipeline (25 min)
- Part 7 — Save your work (5 min)
- Answers to the Your-turn exercises
- If something goes wrong
- Teaching this lab to your own students

---

## Part 0 — Set up

*about 5 minutes*

The case study for the whole week: a secondary school wants to know, **at the start of the school year**,
which students are at risk of failing the final exam, so that teachers can support them early.
We have the records of past students. `data/DATA_README.md` describes every column.

### Step 0.1 — Import the libraries and find the data folder

**Why.** `pandas` handles tables and `numpy` handles numbers. `Path.cwd().parent / "data"` means "go up one
folder from where this notebook is, then into `data`", so the same notebook works on every laptop.
A fixed `RANDOM_STATE` makes every random choice in this lab repeatable.

**Do.** Run this cell:

```python
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 120)        # let wide tables use the width of the screen
pd.set_option("display.max_columns", 40)

DATA = Path.cwd().parent / "data"          # the notebook is in ML-ToT/labs, the data in ML-ToT/data
RANDOM_STATE = 42                          # one fixed seed, so that everyone gets the same numbers

print("Data folder found:", DATA.exists())
```

**You should see.**

```text
Data folder found: True
```

**Notice.** If this prints `False`, stop: JupyterLab was not started from the `ML-ToT` folder.
See *If something goes wrong* in the guide.

---

## Part 1 — Look before you touch

*about 20 minutes*

A model will train on almost any table without complaining. Nothing in scikit-learn tells you that an age of
180 is impossible or that `GP` and `gp` are the same school. Finding such things is your job, and it comes
first. In this part you only **look**. You change nothing.

### Step 1.1 — Load the table and check its size

**Why.** `read_csv` reads the file into a table (a *DataFrame*). `shape` gives (rows, columns). Always check
it first: it tells you at once whether the file was read the way you expect.

**Do.** Run this cell:

```python
raw = pd.read_csv(DATA / "student" / "student_raw.csv")
raw.shape
```

**You should see.**

```text
(656, 33)
```

**Notice.** 656 rows and 33 columns. The documentation of the dataset says 649 students. Keep that
difference of 7 in mind.

### Step 1.2 — See a few rows

**Why.** `head(3)` takes the first three rows. With 33 columns the table is too wide to read, so `.T` turns
it on its side: each column of the data becomes a line, and the three students become three columns.

**Do.** Run this cell:

```python
raw.head(3).T
```

**You should see.**

```text
                     0         1         2
school              GP        MS        MS
sex                  F         M         F
age                 17        18        15
address              U         U         U
famsize            LE3       LE3       GT3
Pstatus              T         T         T
Medu               3.0       1.0       2.0
Fedu                 3         2         2
Mjob             other   at_home     other
Fjob             other  services  services
reason      reputation      home    course
guardian        mother    mother    mother
traveltime           1         2         2
studytime            2         1         3
failures             0         0         0
schoolsup           no        no        no
famsup             yes       yes       yes
paid                no        no        no
activities         yes        no       yes
nursery            yes        no       yes
higher             yes       yes       yes
internet           yes        no        no
romantic           yes        no        no
famrel             5.0       4.0       5.0
freetime             3         1         3
goout                3         4         2
Dalc                 2         5         1
Walc                 3         5         1
health               1         1         4
absences          32.0       8.0       0.0
G1                  14        10        12
G2                  13        11        13
G3                  14        11        14
```

**Notice.** Three kinds of column: text (`school`, `sex`, `Mjob`, the `yes`/`no` columns), small whole numbers
that are codes for levels (`Medu`, `studytime`, `famrel`), and real counts or measurements (`age`,
`absences`, the grades `G1`, `G2`, `G3`).

### Step 1.3 — Check the type of each column and how many values are present

**Why.** `info()` lists, for every column, how many values are **not** missing and which type pandas gave
it. A column of whole numbers that pandas shows as `float64`, or a column of numbers shown as text,
is a first sign that something in it is not what it should be.

**Do.** Run this cell:

```python
raw.info()
```

**You should see.**

```text
<class 'pandas.DataFrame'>
RangeIndex: 656 entries, 0 to 655
Data columns (total 33 columns):
 #   Column      Non-Null Count  Dtype  
---  ------      --------------  -----  
 0   school      656 non-null    str    
 1   sex         656 non-null    str    
 2   age         656 non-null    int64  
 3   address     656 non-null    str    
 4   famsize     656 non-null    str    
 5   Pstatus     656 non-null    str    
 6   Medu        637 non-null    float64
 7   Fedu        656 non-null    int64  
 8   Mjob        656 non-null    str    
 9   Fjob        656 non-null    str    
 10  reason      656 non-null    str    
 11  guardian    656 non-null    str    
 12  traveltime  656 non-null    int64  
 13  studytime   656 non-null    int64  
 14  failures    656 non-null    int64  
 15  schoolsup   656 non-null    str    
 16  famsup      656 non-null    str    
 17  paid        656 non-null    str    
 18  activities  656 non-null    str    
 19  nursery     656 non-null    str    
 20  higher      656 non-null    str    
 21  internet    636 non-null    str    
 22  romantic    656 non-null    str    
 23  famrel      643 non-null    float64
 24  freetime    656 non-null    int64  
 25  goout       656 non-null    int64  
 26  Dalc        656 non-null    int64  
 27  Walc        656 non-null    int64  
 28  health      656 non-null    int64  
 29  absences    629 non-null    float64
 30  G1          656 non-null    int64  
 31  G2          656 non-null    int64  
 32  G3          656 non-null    int64  
dtypes: float64(3), int64(13), str(17)
memory usage: 203.2 KB
```

**Notice.** Four columns have fewer than 656 values: `Medu`, `internet`, `famrel` and `absences`. Three of
them hold whole numbers and yet are `float64`: pandas switches a whole-number column to decimals as
soon as one value is missing, because a missing value cannot be stored as a whole number.

### Step 1.4 — Count the missing values

**Why.** `isna()` marks every missing cell as `True`; `sum()` counts the `True` values in each column. The
second line keeps only the columns where the count is above zero.

**Do.** Run this cell:

```python
missing = raw.isna().sum()
missing[missing > 0]
```

**You should see.**

```text
Medu        19
internet    20
famrel      13
absences    27
dtype: int64
```

**Notice.** 79 cells are missing in total (19 + 20 + 13 + 27), in four columns. That is 0.4% of all cells,
which sounds like nothing. The exercise below shows why that way of counting is misleading.

### Your turn 1

How many **rows** contain at least one missing value, and what percentage of the table is that?
This is what you would lose if you simply deleted every incomplete row.

*Hint.* `raw.isna().any(axis=1)` is `True` for each row that has at least one missing value. `.sum()` counts
them and `.mean()` gives the proportion.

*Answer: at the end of this guide.*

### Step 1.5 — Look for duplicate rows

**Why.** `duplicated()` marks a row as `True` when an identical row appeared earlier. With `keep=False` it
marks both the original and its copy, so that we can see them side by side. `iloc` then shows the first
six of those rows and only eight of the columns, to keep the table readable.

**Do.** Run this cell:

```python
print("duplicate rows:", raw.duplicated().sum())

copies = raw[raw.duplicated(keep=False)]
copies.sort_values(["school", "age", "absences", "G3"]).iloc[:6, [0, 1, 2, 3, 29, 30, 31, 32]]
```

**You should see.**

```text
duplicate rows: 7
    school sex  age address  absences  G1  G2  G3
104     GP   M   16       U       6.0  12  12  12
587     GP   M   16       U       6.0  12  12  12
139     GP   F   17       R       0.0  11  10  11
301     GP   F   17       R       0.0  11  10  11
84      GP   F   17       U       0.0  13  12  13
350     GP   F   17       U       0.0  13  12  13
```

**Notice.** 7 rows are exact copies of another row: all 33 values are equal, which does not happen by chance
with this many columns. That explains 656 instead of 649. A duplicate is worse than it looks: if one
copy ends up in the training set and the other in the test set, the model is tested on a row it has
already seen.

### Step 1.6 — List the values of every text column

**Why.** For a text column, the question is "which different values occur?". `unique()` answers it. The loop
prints the answer for every column that is not numeric. This one cell finds most spelling problems.

**Do.** Run this cell:

```python
for column in raw.select_dtypes(exclude="number").columns:
    print(f"{column:11s}", sorted(raw[column].dropna().unique()))
```

**You should see.**

```text
school      ['GP', 'MS', 'gp', 'ms']
sex         ['F', 'Female', 'M', 'Male']
address     ['R', 'U']
famsize     ['GT3', 'LE3']
Pstatus     ['A', 'T']
Mjob        [' at_home ', ' other ', ' services ', ' teacher ', 'at_home', 'health', 'other', 'services', 'teacher']
Fjob        ['at_home', 'health', 'other', 'services', 'teacher']
reason      ['course', 'home', 'other', 'reputation']
guardian    ['father', 'mother', 'other']
schoolsup   ['no', 'yes']
famsup      ['no', 'yes']
paid        ['no', 'yes']
activities  ['no', 'yes']
nursery     ['no', 'yes']
higher      ['no', 'yes']
internet    ['no', 'yes']
romantic    ['no', 'yes']
```

**Notice.** Three columns are not clean. `school` has four values where there are two schools (`GP`, `MS`,
`gp`, `ms`). `sex` has four values (`F`, `M`, `Female`, `Male`). `Mjob` has entries such as
`' teacher '` with spaces around the word, which Python treats as a different value from `'teacher'`.
To a model, each spelling would be a separate category.

### Step 1.7 — Check the range of every numeric column

**Why.** For a numeric column the question is "are the smallest and largest values possible?". `describe()`
computes them; `.T` turns the result on its side so that each column of the data is a line.

**Do.** Run this cell:

```python
raw.describe().T[["count", "min", "max", "mean"]].round(1)
```

**You should see.**

```text
            count   min    max  mean
age         656.0  15.0  180.0  17.0
Medu        637.0   0.0    4.0   2.5
Fedu        656.0   0.0    4.0   2.3
traveltime  656.0   1.0    4.0   1.6
studytime   656.0   1.0    4.0   1.9
failures    656.0   0.0    3.0   0.2
famrel      643.0   1.0    5.0   3.9
freetime    656.0   1.0    5.0   3.2
goout       656.0   1.0    5.0   3.2
Dalc        656.0   1.0    5.0   1.5
Walc        656.0   1.0    5.0   2.3
health      656.0   1.0    5.0   3.5
absences    629.0  -4.0   32.0   3.7
G1          656.0   0.0   19.0  11.4
G2          656.0   0.0   19.0  11.6
G3          656.0   0.0   19.0  11.9
```

**Notice.** Two values cannot be true: a student aged **180** and a student with **-4** absences. Everything
else is within the documented ranges. Note that the mean hides such errors (the mean age is still 17);
only `min` and `max` show them.

### Your turn 2

Display the rows that contain the two impossible values, showing only the columns `school`,
`sex`, `age`, `absences` and `G3`.

*Hint.* Select rows with a condition in square brackets. Combine two conditions with `|` ("or") and put
each one in parentheses: `raw[(raw["age"] > 30) | (...)]`. Then add `[[...]]` with the list of columns.

*Answer: at the end of this guide.*

### What Part 1 found

| problem | where | how we found it |
|---|---|---|
| missing values | `absences`, `internet`, `Medu`, `famrel` | `info()`, `isna().sum()` |
| duplicate rows | 7 rows | `duplicated()` |
| inconsistent spelling | `school`, `sex`, `Mjob` | `unique()` on each text column |
| impossible values | `age` = 180, `absences` = -4 | `describe()`: `min` and `max` |

None of these would have produced an error message during training.

---

## Part 2 — Fix what is certainly wrong

*about 15 minutes*

There are two very different kinds of data preparation, and mixing them up is the most common mistake in
student projects.

**Corrections.** A duplicate, a misspelled category, an impossible value. Each one can be fixed by a rule
that looks at **one row at a time** and would be the same whatever the rest of the data contained.
Corrections learn nothing from the data. They can safely be done now, on the whole table.

**Fitted steps.** Filling a gap with the median, scaling by the mean and standard deviation, listing the
categories for encoding. These **learn a number or a list from the data**. They must learn it from the
training rows only, so they have to wait until after the split. That is Part 6.

In this part we do the corrections, and only the corrections.

### Step 2.1 — Remove the duplicate rows

**Why.** `drop_duplicates()` keeps the first of each group of identical rows. `reset_index(drop=True)`
renumbers the rows 0, 1, 2, … without gaps. The result goes into a new table, `clean`; `raw` stays as
it was, so you can always compare.

**Do.** Run this cell:

```python
clean = raw.drop_duplicates().reset_index(drop=True)
clean.shape
```

**You should see.**

```text
(649, 33)
```

**Notice.** 649 rows: the number of students the documentation promised.

### Step 2.2 — Make the spelling of the categories consistent

**Why.** `.str.upper()` puts text in capitals, `.str.strip()` removes spaces at both ends, and `replace`
swaps the values listed in the dictionary. Each line is a rule you could apply to a single row without
seeing any other row. The loop prints the values again to confirm the result.

**Do.** Run this cell:

```python
clean["school"] = clean["school"].str.upper()                        # gp -> GP
clean["Mjob"] = clean["Mjob"].str.strip()                            # ' teacher ' -> 'teacher'
clean["sex"] = clean["sex"].replace({"Female": "F", "Male": "M"})    # Female -> F

for column in ["school", "sex", "Mjob"]:
    print(f"{column:7s}", sorted(clean[column].unique()))
```

**You should see.**

```text
school  ['GP', 'MS']
sex     ['F', 'M']
Mjob    ['at_home', 'health', 'other', 'services', 'teacher']
```

**Notice.** Two schools, two sexes, five jobs: the values listed in `DATA_README.md`.

### Step 2.3 — Turn the impossible values into missing values

**Why.** We do not know the real age of the student recorded as 180. Guessing would be inventing data, and
deleting the row would lose 32 correct values. The honest choice is to say "this value is unknown":
`mask(condition)` replaces the values where the condition is true with a missing value and leaves the
others unchanged.

**Do.** Run this cell:

```python
clean["age"] = clean["age"].mask(clean["age"] > 30)
clean["absences"] = clean["absences"].mask(clean["absences"] < 0)

clean[["age", "absences"]].describe().loc[["count", "min", "max"]]
```

**You should see.**

```text
         age  absences
count  648.0     622.0
min     15.0       0.0
max     22.0      32.0
```

**Notice.** `age` now runs from 15 to 22 and `absences` from 0 to 32, as documented. `count` shows 648
ages: one is now missing.

### Your turn 3

How many missing values does `clean` contain now, in each column?

*Hint.* The same two lines as the step "Count the missing values" in Part 1, with `clean` instead of `raw`.

*Answer: at the end of this guide.*

---

## Part 3 — Decide what to predict, and from what

*about 10 minutes*

Before any modelling, write down the question in one sentence: **"At the start of the school year, will
this student pass the final exam?"** Both halves of that sentence matter. "Pass the final exam" defines the
target. "At the start of the school year" decides which columns the model is allowed to see.

### Step 3.1 — Create the target column

**Why.** `G3` is the final grade, from 0 to 20, and 10 is the pass mark. The comparison gives `True` or
`False` for each student; `.astype(int)` turns that into 1 (passed) and 0 (failed), which is the form
scikit-learn expects for a target.

**Do.** Run this cell:

```python
clean["passed"] = (clean["G3"] >= 10).astype(int)

print(clean["passed"].value_counts())
print("pass rate:", round(clean["passed"].mean(), 3))
```

**You should see.**

```text
passed
1    549
0    100
Name: count, dtype: int64
pass rate: 0.846
```

**Notice.** 549 students passed and 100 failed: 84.6% against 15.4%. The classes are **imbalanced**. A
"model" that answers "pass" for everybody, without looking at any data, is right 84.6% of the time.
Remember this number when you see an accuracy in Lab 2.

### Step 3.2 — See how closely the three grades follow each other

**Why.** `G1` and `G2` are the grades of the first and second term in the same course. `corr()` measures,
from -1 to 1, how closely two columns move together.

**Do.** Run this cell:

```python
clean[["G1", "G2", "G3"]].corr().round(2)
```

**You should see.**

```text
      G1    G2    G3
G1  1.00  0.86  0.83
G2  0.86  1.00  0.92
G3  0.83  0.92  1.00
```

**Notice.** `G2` and `G3` have a correlation of 0.92: the second-term grade almost tells you the final
grade. A model given `G2` would look brilliant. But the school wants a warning at the **start of the
year**, when `G1` and `G2` do not exist yet. Using them would be **target leakage**: giving the model
information that will not be available when it is really used. We measure its effect in Part 6.

### Step 3.3 — Separate the features from the target

**Why.** By convention `X` holds the columns the model may use (the *features*) and `y` the column it must
predict (the *target*). We drop the three grades because of the question we wrote down, and `passed`
because it is the answer itself.

**Do.** Run this cell:

```python
X = clean.drop(columns=["G1", "G2", "G3", "passed"])
y = clean["passed"]

print("X:", X.shape, "   y:", y.shape)
```

**You should see.**

```text
X: (649, 30)    y: (649,)
```

**Notice.** 30 features for 649 students.

---

## Part 4 — Split first

*about 10 minutes*

From here on, the data is in two parts that are treated completely differently. The **training set** is
for learning: models, medians, scales, categories, everything. The **test set** stands for the students of
future years. It is used once, at the very end, to measure how good the final model is.

### Step 4.1 — Split into a training set and a test set

**Why.** `test_size=0.2` puts one student in five into the test set. `stratify=y` keeps the proportion of
passes and fails the same in both parts. `random_state` fixes which students go where, so that the split
is the same every time the cell is run, today and in every later lab.

**Do.** Run this cell:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

print("train:", X_train.shape, " pass rate:", round(y_train.mean(), 3), " failed:", (y_train == 0).sum())
print("test: ", X_test.shape, " pass rate:", round(y_test.mean(), 3), " failed:", (y_test == 0).sum())
```

**You should see.**

```text
train: (519, 30)  pass rate: 0.846  failed: 80
test:  (130, 30)  pass rate: 0.846  failed: 20
```

**Notice.** 519 students for training and 130 for testing, with the same pass rate of 84.6% in both. The
test set contains exactly 20 students who failed.

### Your turn 4

Why `stratify`? Split ten times **without** it, using `random_state` 0, 1, …, 9, and print how
many failed students land in the test set each time.

*Hint.* Put `train_test_split(X, y, test_size=0.2, random_state=seed)` inside `for seed in range(10):`.
The fourth returned value is the test target; count its zeros with `(y_test_try == 0).sum()`. Use other
variable names than `X_train`, `X_test`, … so that you do not overwrite the real split.

*Answer: at the end of this guide.*

**The test set is now locked away.** We do not look at `X_test` or `y_test` again in this lab. Whenever we
need to compare two ways of doing something, we will use **cross-validation inside the training set**
(Lab 2 explains it in detail). The reason is in the next part.

---

## Part 5 — What leakage does: an experiment with pure noise

*about 15 minutes*

"Split first" sounds like a formality. This experiment shows that it is not. We will build a table of
**random numbers**, which by construction have nothing to do with passing or failing, and measure how well
a model "predicts" the students' results from them.

The honest answer is known in advance. The score we use, ROC-AUC, is 0.5 for a model that is guessing and
1.0 for a perfect one (Lab 2 covers it properly). Random numbers must give about **0.5**.

### Step 5.1 — Create 2,000 columns of random numbers

**Why.** `default_rng(0)` is a random number generator with a fixed seed. `normal` draws numbers around 0.
We ask for one row per student and 2,000 columns. No column knows anything about any student.

**Do.** Run this cell:

```python
rng = np.random.default_rng(0)
noise = rng.normal(size=(len(y), 2000))

noise.shape
```

**You should see.**

```text
(649, 2000)
```

**Notice.** 649 rows, 2,000 columns of noise.

### Step 5.2 — The wrong way: choose the best columns using all the rows, then validate

**Why.** This is what a typical student notebook does. `SelectKBest` keeps the 20 columns that are most
related to `y`. Then `cross_val_score` splits the rows into five parts, trains on four, tests on the
fifth, and repeats so that every part is the test part once. It looks careful: there *is* a test part.
But the 20 columns were chosen using every row, including the rows later used for testing.

**Do.** Run this cell:

```python
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

best20 = SelectKBest(f_classif, k=20).fit_transform(noise, y)       # looks at ALL 649 rows

wrong = cross_val_score(LogisticRegression(max_iter=1000), best20, y, cv=cv, scoring="roc_auc")
print(f"ROC-AUC on pure noise, columns chosen BEFORE splitting: {wrong.mean():.3f}")
```

**You should see.**

```text
ROC-AUC on pure noise, columns chosen BEFORE splitting: 0.797
```

**Notice.** About **0.80**, from random numbers. Among 2,000 random columns, some are related to `y` by
pure chance in these particular 649 students. `SelectKBest` found exactly those, and it found them
using the test rows too. The test rows were no longer unseen: information **leaked** from them into the
preparation.

### Step 5.3 — The right way: put the selection inside the pipeline

**Why.** A **pipeline** chains preparation steps and a model into one object. When `cross_val_score` trains
it on four parts, the *whole chain* is fitted on those four parts: the 20 columns are chosen without
seeing the fifth part. Same data, same selection method, same model as the cell above. The only
difference is *where* the selection is fitted.

**Do.** Run this cell:

```python
from sklearn.pipeline import make_pipeline

honest = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))

right = cross_val_score(honest, noise, y, cv=cv, scoring="roc_auc")
print(f"ROC-AUC on pure noise, columns chosen INSIDE each fold: {right.mean():.3f}")
```

**You should see.**

```text
ROC-AUC on pure noise, columns chosen INSIDE each fold: 0.516
```

**Notice.** About **0.52**: guessing, as it should be (with only 100 failed students, a few hundredths above
or below 0.5 is chance). The wrong way reported 0.80 for a model that knows nothing. Had this been a
real project, that 0.80 would have gone into the report.

### Your turn 5

Repeat the **wrong way** with 200 columns of noise and with 10,000. How does the misleading
score change with the number of columns, and why?

*Hint.* Wrap the three lines (make the noise, select 20 columns, cross-validate) in
`for n_columns in [200, 2000, 10000]:` and use `rng.normal(size=(len(y), n_columns))`. Create the
generator once, before the loop.

*Answer: at the end of this guide.*

### The rule

> **Anything that is fitted must be fitted on training rows only.**

"Fitted" means: has a `.fit()` method, learns something from the data. That includes feature selection,
but also the imputer (it learns the median), the scaler (the mean and standard deviation), the encoder
(the list of categories), and, on Day 2, SMOTE. For an imputer or a scaler the effect on the score is
usually much smaller than in this experiment. It is still the same mistake, and you cannot know in advance
how large the effect will be. The safe habit costs nothing: **put every fitted step in a pipeline.**

---

## Part 6 — Build the preprocessing pipeline

*about 25 minutes*

Now the fitted steps for the student data. Numbers and text need different treatment, so we describe one
recipe for each and let a `ColumnTransformer` send every column to the right recipe.

| | numeric columns | text columns |
|---|---|---|
| fill the gaps | with the **median** of the column | with the **most frequent** value |
| then | **scale** to mean 0, standard deviation 1 | **one-hot encode**: one 0/1 column per category |

### Step 6.1 — Sort the columns into numeric and categorical

**Why.** `select_dtypes` picks columns by type, so we do not have to type 30 names, and the lists stay
correct if the table changes.

**Do.** Run this cell:

```python
numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
categorical_columns = X_train.select_dtypes(exclude="number").columns.tolist()

print(len(numeric_columns), "numeric:    ", numeric_columns)
print(len(categorical_columns), "categorical:", categorical_columns)
```

**You should see.**

```text
13 numeric:     ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences']
17 categorical: ['school', 'sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob', 'reason', 'guardian', 'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic']
```

**Notice.** 13 numeric and 17 categorical columns. The numeric list contains level codes such as `Medu`
(0 to 4) and `famrel` (1 to 5). Their levels are ordered, so treating them as numbers is a reasonable
simplification here. It is a choice, and you should be able to say that you made it.

### Step 6.2 — Write one recipe for each kind of column

**Why.** **Median** rather than mean, because a few extreme values (one student with 32 absences) pull the
mean but not the median. **Scaling** puts `age` (15 to 22) and `absences` (0 to 32) on the same footing;
logistic regression, the model we use below, works better and more fairly that way. **One-hot
encoding** turns `Mjob` into five columns of 0 and 1, one per job, because the jobs have no order and a
model cannot calculate with words. `handle_unknown="ignore"` means that a category never seen in
training (a new job, next year) gives all zeros instead of an error.

**Do.** Run this cell:

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric_steps = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler())

categorical_steps = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))

preprocess = ColumnTransformer([
    ("numeric", numeric_steps, numeric_columns),
    ("categorical", categorical_steps, categorical_columns),
])
preprocess
```

**You should see.**

A diagram of the `ColumnTransformer` with two branches, `numeric` (SimpleImputer → StandardScaler)
and `categorical` (SimpleImputer → OneHotEncoder):

![The ColumnTransformer diagram shown by JupyterLab](img/lab1_6_2_diagram.png)

**Notice.** Nothing has been calculated yet. This cell only *describes* what to do. The diagram shows the
two branches; click on a box to see its settings.

### Step 6.3 — Fit on the training set only, and see what was learned

**Why.** `fit(X_train)` is the moment the recipes learn their numbers: 13 medians, 13 means and standard
deviations, the most frequent value and the list of categories of 17 text columns. The second line
reaches inside the fitted object and takes out the medians, to show that nothing is hidden.

**Do.** Run this cell:

```python
preprocess.fit(X_train)

medians = preprocess.named_transformers_["numeric"].named_steps["simpleimputer"].statistics_
pd.Series(medians, index=numeric_columns, name="median learned from the training set")
```

**You should see.**

```text
age           17.0
Medu           2.0
Fedu           2.0
traveltime     1.0
studytime      2.0
failures       0.0
famrel         4.0
freetime       3.0
goout          3.0
Dalc           1.0
Walc           2.0
health         4.0
absences       2.0
Name: median learned from the training set, dtype: float64
```

**Notice.** These medians come from the 519 training students. They will fill the gaps in the test set at
the end of the week, and in the deployed model on Day 4. **The test set did not contribute to any of
them.** That is what "no leakage" means in practice.

### Step 6.4 — Transform the training set and look at the result

**Why.** `transform` applies what was learned: fills, scales, encodes. `get_feature_names_out()` gives the
names of the columns that come out; we print the first 18.

**Do.** Run this cell:

```python
X_train_ready = preprocess.transform(X_train)

print("before:", X_train.shape, "  after:", X_train_ready.shape)
print("missing values left:", int(np.isnan(X_train_ready).sum()))
print(preprocess.get_feature_names_out()[:18])
```

**You should see.**

```text
before: (519, 30)   after: (519, 56)
missing values left: 0
['numeric__age' 'numeric__Medu' 'numeric__Fedu' 'numeric__traveltime'
 'numeric__studytime' 'numeric__failures' 'numeric__famrel'
 'numeric__freetime' 'numeric__goout' 'numeric__Dalc' 'numeric__Walc'
 'numeric__health' 'numeric__absences' 'categorical__school_GP'
 'categorical__school_MS' 'categorical__sex_F' 'categorical__sex_M'
 'categorical__address_R']
```

**Notice.** 30 columns went in and 56 came out, without a single missing value. The 13 numeric columns
keep their names. Each text column has become several 0/1 columns named `column_value`, for example
`categorical__school_GP` and `categorical__school_MS`.

### Your turn 6

30 columns became 56. How many new columns did each of the 17 text columns produce? Which
produced the most?

*Hint.* `X_train[categorical_columns].nunique()` counts the different values in each text column of the
training set. Add `.sort_values(ascending=False)` to put the largest first, and `.sum()` to check the total.

*Answer: at the end of this guide.*

### Step 6.5 — Add a model: the complete pipeline, validated without leakage

**Why.** The pipeline now holds everything from raw columns to prediction. `cross_val_score` refits **all of
it** five times, each time on four fifths of the training set: medians, scales, categories and the
logistic regression. Each fold is scored on students that nothing in the chain has seen. Leakage is
impossible by construction, and we never touched the test set.

**Do.** Run this cell:

```python
from sklearn.pipeline import Pipeline

model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1000)),
])

scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
print("ROC-AUC in each of the 5 folds:", scores.round(3))
print(f"mean: {scores.mean():.3f}")
```

**You should see.**

```text
ROC-AUC in each of the 5 folds: [0.832 0.783 0.879 0.767 0.741]
mean: 0.800
```

**Notice.** A mean ROC-AUC of **0.80**. This is our first honest number: from background information
alone, available on the first day of school, the model ranks a failing student below a passing one four
times out of five. Two more things to see. The five separate values range from 0.74 to 0.88: with 519
students, one fold is not a reliable measurement, and Lab 2 is about that. And 0.80 is what the
random numbers of Part 5 "achieved" when they were handled the wrong way. A leaky score can look
exactly like a real one.

### Step 6.6 — Measure target leakage: put the earlier grades back

**Why.** The same pipeline and the same students, with two more columns: the grades of the first and
second term. The pipeline is leak-free in the sense of Part 5. This cell shows the *other* kind of
leakage, which no pipeline can protect you from.

**Do.** Run this cell:

```python
X_leaky = clean.drop(columns=["G3", "passed"]).loc[X_train.index]      # same students, with G1 and G2

leaky_model = Pipeline([
    ("preprocess", ColumnTransformer([
        ("numeric", numeric_steps, numeric_columns + ["G1", "G2"]),
        ("categorical", categorical_steps, categorical_columns),
    ])),
    ("classifier", LogisticRegression(max_iter=1000)),
])

leaky = cross_val_score(leaky_model, X_leaky, y_train, cv=cv, scoring="roc_auc")
print(f"ROC-AUC with G1 and G2 as features: {leaky.mean():.3f}")
print(f"ROC-AUC without them:               {scores.mean():.3f}")
```

**You should see.**

```text
ROC-AUC with G1 and G2 as features: 0.951
ROC-AUC without them:               0.800
```

**Notice.** About **0.95** instead of 0.80. A much better score, and a useless model: on the first day of
school the two columns it leans on are empty. **Target leakage** is a feature that will not be known at
the moment of prediction, usually because it is recorded later or is a consequence of the outcome.
Software cannot detect it. Only the question "*when* is this column known?" can. The warning sign is a
score that is too good.

---

## Part 7 — Save your work

*about 5 minutes*

The corrected table goes into a file, so that the next labs do not have to repeat Parts 1 and 2.

### Step 7.1 — Save the clean table

**Why.** `to_csv` writes the corrected table next to the raw one; `index=False` leaves out the row numbers.
Reading it back is a habit worth having: it confirms that the file on disk is what you think it is.

**Do.** Run this cell:

```python
clean.to_csv(DATA / "student" / "student_clean.csv", index=False)

check = pd.read_csv(DATA / "student" / "student_clean.csv")
print("saved and read back:", check.shape, "| missing values:", int(check.isna().sum().sum()))
```

**You should see.**

```text
saved and read back: (649, 34) | missing values: 80
```

**Notice.** 649 rows and 34 columns: the 33 original ones plus `passed`. The 80 missing values are still
there, on purpose. Filling them is the pipeline's job, each time it is fitted. `raw` was never changed,
and neither was `student_raw.csv`.

**Every later lab starts with these lines**, which rebuild exactly the same split:

```python
clean = pd.read_csv(DATA / "student" / "student_clean.csv")
X = clean.drop(columns=["G1", "G2", "G3", "passed"])
y = clean["passed"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
```

---

## What you did

1. **Audited** a raw table and found four kinds of defect that no error message would have reported.
2. **Corrected** what was certainly wrong, one row at a time, without learning anything from the data.
3. **Defined** the target and chose the features by asking when each column is known.
4. **Split** into training and test sets, stratified, with a fixed seed, and locked the test set away.
5. **Saw leakage** turn random numbers into a ROC-AUC of 0.80, and a pipeline bring it back to 0.52.
6. **Built** a preprocessing pipeline whose every number is learned from training rows only, and got
   a first honest score of 0.80.
7. **Measured target leakage**: 0.95 with two columns that will not exist when the model is used.

Three rules to take away:

- Corrections before the split; fitted steps after it, inside a pipeline.
- The test set is used once, at the end.
- For every feature, ask: *when is this known?*

**Check your understanding** (discuss with your neighbour):

1. A colleague fills missing values with the column mean and *then* splits into train and test. Which
   rule is broken? Would the pipeline of Part 6 have prevented it?
2. Why did we replace the age of 180 by a missing value instead of the median age straight away?
3. In the noise experiment, the wrong way *did* use cross-validation. Why was that not enough?
4. A hospital model predicts whether a patient has a disease. One feature is "was prescribed drug X".
   What would you want to know about that column?

---

## Answers to the Your-turn exercises

### Your turn 1

```python
incomplete = raw.isna().any(axis=1)
print("rows with a missing value:", incomplete.sum())
print("share of the table:       ", round(incomplete.mean() * 100, 1), "%")
```

Output:

```text
rows with a missing value: 77
share of the table:        11.7 %
```

77 rows, 11.7% of the table. The missing cells are spread over many different rows, so deleting
incomplete rows (`dropna()`) would throw away more than one student in nine, together with all the
correct values in those rows. Most students do exactly this. We will fill the gaps instead, in Part 6.

### Your turn 2

```python
raw[(raw["age"] > 30) | (raw["absences"] < 0)][["school", "sex", "age", "absences", "G3"]]
```

Output:

```text
    school sex  age  absences  G3
146     GP   M   16      -4.0  10
597     GP   M  180       0.0  10
```

Two different students. Apart from the one wrong value, their rows look normal, so it would be
a waste to delete them. In Part 2 we remove the wrong value and keep the row.

### Your turn 3

```python
missing = clean.isna().sum()
missing[missing > 0]
```

Output:

```text
age          1
Medu        19
internet    20
famrel      13
absences    27
dtype: int64
```

Five columns now, 80 missing values in all: `age` has gained one, and `absences` has 27 (26 were
left after removing the duplicates, plus the -4). We have not filled a single gap, and that is deliberate: the value used
to fill a gap is *learned from the data*, so it belongs to Part 6.

### Your turn 4

```python
counts = []
for seed in range(10):
    _, _, _, y_test_try = train_test_split(X, y, test_size=0.2, random_state=seed)
    counts.append(int((y_test_try == 0).sum()))
print("failed students in the test set:", counts)
```

Output:

```text
failed students in the test set: [16, 14, 16, 23, 25, 21, 17, 21, 22, 23]
```

Without `stratify` the number of failed students in the test set changes from split to split,
here between 14 and 25. Every score that concerns the failing students would then rest on a different,
sometimes very small, group. With only 100 failed students in total, we cannot afford that; `stratify`
gives 20 every time.

### Your turn 5

```python
rng = np.random.default_rng(0)
for n_columns in [200, 2000, 10000]:
    noise_try = rng.normal(size=(len(y), n_columns))
    best20_try = SelectKBest(f_classif, k=20).fit_transform(noise_try, y)
    score = cross_val_score(LogisticRegression(max_iter=1000), best20_try, y, cv=cv, scoring="roc_auc")
    print(f"{n_columns:6d} columns of noise -> ROC-AUC {score.mean():.3f}")
```

Output:

```text
   200 columns of noise -> ROC-AUC 0.691
  2000 columns of noise -> ROC-AUC 0.810
 10000 columns of noise -> ROC-AUC 0.844
```

0.69, 0.81, 0.84: the more columns there are to choose from, the higher the false score. (The
2,000-column result differs a little from the step above because these are other random numbers.)
With more candidates,
the best 20 are more strongly related to `y` by chance. This is why leakage is most dangerous exactly
where it is most tempting: wide tables with few rows, such as genetic data, sensor data or text.

### Your turn 6

```python
per_column = X_train[categorical_columns].nunique().sort_values(ascending=False)
print(per_column.head(6))
print("one-hot columns in total:", per_column.sum(), "+ numeric columns:", len(numeric_columns))
```

Output:

```text
Fjob        5
Mjob        5
reason      4
guardian    3
school      2
Pstatus     2
dtype: int64
one-hot columns in total: 43 + numeric columns: 13
```

`Mjob` and `Fjob` give five columns each, `reason` four, `guardian` three, and the thirteen
two-valued columns two each: 43 one-hot columns, plus 13 numeric ones, makes 56. One-hot encoding
multiplies columns; a text column with hundreds of different values (a town, a name) would need another
treatment.

---

## If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `NameError: name '...' is not defined` | A cell further up has not been run in this session (for example after restarting JupyterLab). | Click the cell with the error, then choose **Run → Run All Above Selected Cell**, and run the cell again. |
| `FileNotFoundError` mentioning `student_raw.csv` | JupyterLab was not started from `C:\ML-ToT`, or the notebook is not in the `labs` folder. | Shut JupyterLab down and start it again as shown at the top of this guide. |
| `ModuleNotFoundError` | The `mltot` environment is not active. | Close JupyterLab, type `conda activate mltot`, and start it again. |
| `UnicodeDecodeError: 'cp932' codec can't decode byte ...` (or another `cp...` codec) | Python is not in UTF-8 mode (Step 5 of the setup guide). | Shut JupyterLab down. In the prompt: `conda activate mltot`, `conda env config vars set PYTHONUTF8=1`, `conda deactivate`, `conda activate mltot`. Start JupyterLab again. |
| A number differs from this guide in more than the last digit | A cell was run twice or out of order, so a variable no longer holds what the text assumes. | Choose **Kernel → Restart Kernel and Run All Cells…** to start cleanly. |
| The cell number stays `[*]` for a long time | The cell is still running. | Wait. No cell in this lab takes more than a few seconds; if it does, choose **Kernel → Interrupt Kernel** and run it again. |

---

## Teaching this lab to your own students

This lab is short on new functions and long on habits. When you teach it, the habits are what students
resist, because the wrong way is shorter and gives better-looking numbers.

**Mistakes you will see, and what to say**

| What students do | Why they do it | What works |
|---|---|---|
| `df.dropna()` as the first line | It makes the errors go away. | Have them count what they lose first (Your turn 1: 11.7% of the rows). |
| `fillna(df.mean())` or `StandardScaler().fit_transform(X)` on the whole table, then split | Most online tutorials do it. | Ask one question of every preparation line: "Where was `fit` called, and on which rows?" |
| Encoding jobs as 0, 1, 2, 3, 4 | It is one line and it runs. | Ask what "services minus teacher" means. Numbers imply order and distance. |
| Looking at the test score after every change | They want to know if it helped. | Call the test set "next year's students". You cannot test on them until next year. |
| Keeping a leaky column | The score is excellent. | Require a one-line note per feature: when is it known? |
| Doing corrections inside the pipeline, or fitted steps outside | The two kinds look alike. | The test: "Could I do this to one row without seeing the others?" |

**Running the lab with a class**

- Do Part 1 as a hunt: give the raw file and five minutes, and ask how many problems each group can
  find *before* showing the four commands. Groups rarely find all four kinds.
- Run the noise experiment (Part 5) live and ask for predictions first. Most students expect 0.5 from
  the wrong way too, because "there is cross-validation". The surprise is what makes the rule stick.
- For Part 6, have students predict the number of output columns before running `transform`.

**An assessment idea.** Give students a 25-line script that reaches 0.97 on this dataset and contains
three faults: `G2` among the features, an imputer fitted before the split, and a duplicate row left in.
Ask them to find the faults, explain each in one sentence, and report the honest score. The marking
scheme is the three rules above.

**Adapting the data.** `prepare_data.py` in the `data` folder shows how the defects were added to the
original file. Change the seed or the counts there to produce a different raw file for each class or
each exam.
