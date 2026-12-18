# Day 5 — Two more datasets to choose from

For teams that want to work on new data and do not want to spend the morning finding it. Both datasets are
prepared in the same way as the two of this week: one table, one set of leaf photographs, small enough for a
laptop. `data/DATA_README.md`, section 3, says where they come from, what every column means, and what was
found while they were prepared. **Read it before you train anything.**

| | Dataset 1: student dropout | Dataset 2: tomato leaves |
|---|---|---|
| It is like | the student table of Days 1, 2 and 4 | the maize leaves of Day 3 |
| Size | 4,424 students, 36 columns to choose from | 800 photographs, 4 classes |
| You start from | `project/Day5_project.ipynb` | a copy of the notebook of Lab 5 |
| The first cells were run before the course | yes: the cells on this page | yes: all of Lab 5, and the cells on this page |
| Everything after them | not run by anybody: your work | not run by anybody: your work |

These datasets follow the rules of **track B** in `Day5_project_brief.md`: the parts, the times and the five
deliverables are the same, and nobody has run the whole day on them. Track A is still the safe choice. If at
10:30 no model has been trained, change to track A.

**Check that you have the files.** In the folder `data` there must be a folder `dropout` (2 files), a folder
`tomato_leaves` (4 folders with 200 images each) and a file `tomato_leaves.csv`.

---

## Dataset 1 — Student dropout

A polytechnic institute in Portugal, 4,424 students, 17 degrees. For each student: what the institute knew on
the day of enrolment (24 columns), the results of the first semester (6 columns) and of the second (6 columns),
and what became of the student: `Graduate`, `Dropout`, or still `Enrolled`. The column `dropout` is 1 for the
1,421 dropouts.

### Step 1 — Put the table into the notebook

**Do.** Open `Day5_project.ipynb` and run the first code cell. Then replace the **whole second code cell**
(Step 1.1, the one that reads `student_clean.csv`) by this, and run it:

```python
table = pd.read_csv(DATA / "dropout" / "dropout_students.csv")
later = [name for name in table.columns if name.startswith(("sem1_", "sem2_"))]     # not known on the day of enrolment
X = table.drop(columns=["outcome", "dropout"] + later)
y = table["dropout"]                                                                 # 1 = left without a degree
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

print(f"{len(X_train)} students to learn from ({int(y_train.sum())} dropouts), {len(X_test)} locked away")
print(f"{X.shape[1]} columns: {X.select_dtypes('number').shape[1]} with numbers, {X.select_dtypes(exclude='number').shape[1]} with words")
```

**You should see.**

```text
3539 students to learn from (1137 dropouts), 885 locked away
24 columns: 7 with numbers, 17 with words
```

**Notice.** `outcome` and `dropout` are both removed from `X`: `outcome` *is* the answer, in words. A model
that keeps it reaches a ROC-AUC of 1.000 and has learned nothing. This cell also removes the twelve semester
columns. Whether they come back is your first decision (below).

### Step 2 — Two starting points

**Do.** In the third code cell (Step 1.2), delete the last four lines, from `day2 = json.loads(...)` to the
end: they belong to the table of track A. Put these three in their place, and run the cell:

```python
simple = make_model(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))
measure("known on the day of enrolment", simple, X_train)
measure("... without the two payment columns", simple, X_train.drop(columns=["debtor", "tuition_up_to_date"]))
```

**You should see.**

```text
known on the day of enrolment              ROC-AUC 0.821 (standard deviation 0.011)
... without the two payment columns        ROC-AUC 0.765 (standard deviation 0.012)
```

**Notice.** `make_model` and `measure` are the tools of track A, unchanged: they work for any table with
numbers and words. Without two of its 24 columns the model loses 0.056: five times the standard deviation, so
this is not noise. That is your second decision.

### Three decisions to take before you search for a better model

Write each one into the report, with its reason. They change the result more than any setting of the model.

1. **On which day does the model speak?** On the day of enrolment it may use 24 columns. After the first
   semester it may also use the six `sem1_` columns, and the ROC-AUC goes from 0.821 to 0.904; with both
   semesters, 0.920. A later model is better and arrives later: after a year, many of those students have
   already left. This is `G1` again (Lab 1, Part 3). To let the first semester in, write
   `name.startswith("sem2_")` in the line of Step 1 that begins with `later`.
2. **Are `tuition_up_to_date` and `debtor` known on that day?** The source does not say when they were
   recorded. Of the 528 students whose fees are not up to date, 457 are dropouts. A student who has left stops
   paying: the column may be a result of the dropout, not a sign of it.
3. **What about the 794 students who are still enrolled?** `dropout` counts them as 0. You may also remove
   them: `table = table[table["outcome"] != "Enrolled"]`, as a new second line of the cell of Step 1.

### What changes in the rest of the brief

| Step | With the dropout table |
|---|---|
| 1.3 to 1.6 | As written. The threshold needs a user: for example a course director who can offer support to a fixed number of students. |
| 2a | In these data men, older students and students without a scholarship drop out more often, so a model will probably flag them more often. Check it, and say what a flag means for them. |
| 2.2 | The cell does not work as it is: it names `G1` and `failures`, and it turns every number into a whole number, so an admission grade of 127.3 would be sent as 127. Replace it by the cell below. |
| 2.3 | The contract is yours to write: one line for each column of your model (track B in the brief). With 24 columns that is long. A model with fewer columns is quicker to serve and easier to explain: eight columns (`course`, `attendance`, `application_mode`, `age_at_enrolment`, `sex`, `scholarship`, `admission_grade`, `previous_qualification_grade`) give 0.755. Measure before you choose. |
| 2.6, 2.7 | As for track B in the brief. |

The cell for Step 2.2:

```python
def as_record(row):
    """One row of the table as a plain dictionary: whole numbers, numbers with decimals, and text."""
    return {name: (value if isinstance(value, str) else float(value) if isinstance(value, float) else int(value))
            for name, value in row.items()}


student = as_record(X_test.iloc[int(np.argmax(risk_test))])
(MY_SERVICE / "student.json").write_text(json.dumps(student, indent=1))
(MY_SERVICE / "wrong.json").write_text(json.dumps({**student, "admission_grade": 250}, indent=1))     # the scale ends at 200
print(f"student.json: {student['course']}, admission grade {student['admission_grade']}; risk in the notebook {risk_test.max():.3f}")
print("wrong.json: the same student with an admission grade of 250")
```

---

## Dataset 2 — Tomato leaves

800 photographs of single tomato leaves from the PlantVillage collection, 200 for each class: `healthy`,
`early_blight`, `late_blight`, `leaf_mold`. Same size and same list file as the maize leaves, so the notebook
of Lab 5 runs on them.

### Step 1 — A copy of Lab 5, with three lines changed

**Do.**

1. Copy the notebook of Lab 5 into the folder `project` under a new name. In a terminal:
   ```
   cp /Users/longin/ML-ToT/labs/Lab5_reading_training_results.ipynb /Users/longin/ML-ToT/project/tomato_lab5.ipynb
   ```
   Open `tomato_lab5.ipynb` in your editor (VS Code or Cursor) with the kernel **dataanalysis (3.13.1)**, or in
   JupyterLab. (In the editor you can also copy and paste the file in the file list.)
2. In the first code cell, change the line that begins with `RESULTS`:

   ```python
   RESULTS = Path.cwd() / "my_results"
   ```

3. In the cell of Step 0.2, change `maize` to `tomato` twice:

   ```python
   files = pd.read_csv(DATA / "tomato_leaves.csv")
   ```
   ```python
       np.asarray(Image.open(DATA / "tomato_leaves" / name).convert("RGB").resize((SIZE, SIZE)), dtype="float32") / 255
   ```

4. Run the cells one by one, as on Day 3. The whole notebook needs about as long as Lab 5 did.

**Why the first change matters.** Without it, the notebook writes its files into the folder `results` of the
course, over `lab5_split.csv` of the maize leaves, and Labs 6, 6b and 9 no longer work on your laptop. With
it, everything goes into `project/my_results`.

**You should see**, in Step 0.2, in the split, and after the last training:

```text
images: (800, 64, 64, 3) | pixel values from 0.0 to 1.0
classes: ['early_blight', 'healthy', 'late_blight', 'leaf_mold']
images per class: [200 200 200 200]
```

```text
label       early_blight  healthy  late_blight  leaf_mold
part
test                  40       40           40         40
train                120      120          120        120
validation            40       40           40         40
photographs that appear in more than one part: 0
```

```text
stopped after 67 epochs; weights taken from epoch 59
validation loss 0.254, validation accuracy 0.900
```

The last digits can differ from one computer to another.

**Notice.** The code works; the **text** of the notebook is now wrong. It still speaks of maize, of rust, of
0.91. Every *Notice* was written by looking at the maize results. Writing the true ones for these images is
what a tutorial is, and it is your teaching segment.

### Step 2 — What does the network look at?

**Do.** Add a cell at the end of the notebook, and run it. The two tests are those of Lab 6 (Part 3) and
Lab 6b (Part 1).

```python
from sklearn.ensemble import RandomForestClassifier


def black_frame(batch, width):                                   # Lab 6, Part 3
    framed = batch.copy()
    framed[:, :width] = framed[:, -width:] = 0
    framed[:, :, :width] = framed[:, :, -width:] = 0
    return framed


def corners(batch):                                              # Lab 6b, Part 1: 12 numbers, and no leaf
    return batch[:, [0, 0, -1, -1], [0, -1, 0, -1]].reshape(len(batch), -1)


predicted = final.predict(X_val, verbose=0).argmax(axis=1)
framed_predicted = final.predict(black_frame(X_val, width=2), verbose=0).argmax(axis=1)
corner_model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE).fit(corners(X_train), y_train)
from_corners = corner_model.predict(corners(X_val))

print(f"validation accuracy {(predicted == y_val).mean():.3f} | with a black frame {(framed_predicted == y_val).mean():.3f} | "
      f"from four corner pixels only {(from_corners == y_val).mean():.3f} (guessing: 0.250)")
print(pd.crosstab(pd.Series(np.array(classes)[y_val], name="true class"),
                  pd.Series(np.array(classes)[framed_predicted], name="predicted, with a black frame")))
```

**You should see.**

```text
validation accuracy 0.900 | with a black frame 0.806 | from four corner pixels only 0.681 (guessing: 0.250)
predicted, with a black frame  early_blight  healthy  late_blight  leaf_mold
true class
early_blight                             30        0           10          0
healthy                                   0       38            2          0
late_blight                               1        2           37          0
leaf_mold                                 4        2           10         24
```

**Notice.** Four pixels in the corners, where there is no leaf, are enough to name the class of two images in
three. And with a black frame, 22 images of the other classes are called `late_blight`; without it, 8 were.
Look at the photographs of
`late_blight` in the Finder, and at section 3.2 of `DATA_README.md`, and explain both numbers. Then
decide what your report says about this network.

### Step 3 — The record, and the test images, once

**Do.** When your network is final, add this cell and run it **once**.

```python
import json

X_test, y_test = images[part == "test"], labels[part == "test"]
record = {"model": "tomato leaf network of team ...", "classes": classes,
          "validation accuracy": round(float((predicted == y_val).mean()), 3),
          "written": pd.Timestamp.now().isoformat(timespec="minutes")}
(Path.cwd() / "my_final_model.json").write_text(json.dumps(record, indent=2))

test_predicted = final.predict(X_test, verbose=0).argmax(axis=1)
print(f"test accuracy {(test_predicted == y_test).mean():.3f} on {len(X_test)} images")
```

### The five deliverables, for a team with images

| # | In the brief | For this dataset |
|---|---|---|
| 1 | the notebook | `project/tomato_lab5.ipynb`, with its text made true |
| 2 | the record | the cell of Step 3 |
| 3 | the one-page report | the same questions: what does the network rely on, where is it wrong, who should not use it |
| 4 | a running service | the page of Lab 9 with your network: see below |
| 5 | three sentences | the same |

**A page for your network.** Copy the folder `leaf_page` into `project` and rename the copy `my_leaf_page`.
Open `my_leaf_page/leaf_page.py` and change one line, the list of classes:

```python
CLASSES = ["early_blight", "healthy", "late_blight", "leaf_mold"]
```

Then start it as in Lab 9, Part 2, with one more line that says which network to load:

```
source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
cd /Users/longin/ML-ToT/project/my_leaf_page
LEAF_MODEL=/Users/longin/ML-ToT/project/my_results/lab5_my_cnn.keras python leaf_page.py
```

**You should see** `network: lab5_my_cnn.keras (loaded as it was saved)` and the address
`http://127.0.0.1:8010`. The page still says "maize" in its title and its texts: they are in the same file.
With the network of Step 1, the 160 validation images sent through this page gave an accuracy of 0.900; the
page answered for 91% of them (its threshold is 0.7) and was right in 93% of its answers.

### What was not tried

The notebooks of Labs 6, 6b and 9 were **not** run on these images. Lab 6 also needs the student table and
the two network files under their course names. Lab 6b finds the leaf with a colour rule that was made for
maize, and its code names maize classes. Take single cells from them, as in Step 2, not the whole notebooks.
