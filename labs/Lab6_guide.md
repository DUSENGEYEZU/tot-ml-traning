# Lab 6 — Interpreting and explaining predictions: step-by-step guide

Day 3, 13:30–15:00 · about 90 minutes · notebook: `Lab6_interpreting_predictions.ipynb`

**Goal.** Go beyond one score: read a confusion matrix for several classes, judge how far a model's confidence
can be trusted, study its mistakes, and ask what it bases its answers on, with Grad-CAM for the image
model and with permutation importance, SHAP and LIME for a model on the student table.

**Before you start.** Lab 5, or at least the files `lab5_cnn.keras`, `lab5_cnn_overfitted.keras` and `lab5_split.csv` in
the folder `results` (they are included ready-made).

**What this lab produces.** No new file. An answer to a question that no accuracy can give: *what is the model looking at?*

## How to use this guide

1. Open **Miniforge Prompt** (or Anaconda Prompt) and type:
   ```
   conda activate mltot
   cd C:\ML-ToT
   jupyter lab
   ```
2. In JupyterLab, double-click `labs` in the file list on the left, then `Lab6_interpreting_predictions.ipynb`.
3. Work through the notebook from top to bottom. For every step: read the text, click the grey
   code cell, press **Shift + Enter**, and compare what appears with **You should see** in this guide.

Each step below gives the code (the same as in the notebook), **Why** you run it, what **You should
see**, and what to **Notice**. Small differences in the last decimal place are normal. A different
number, a missing table or a red error message is not: see *If something goes wrong* at the end.

The **Your turn** boxes are short exercises. They do not block you: the notebook runs to the end
even if you skip them. Their answers are at the end of this guide.

## Contents

- Part 0 — Set up (5 min)
- Part 1 — Open the test set: which mistakes? (10 min)
- Part 2 — Does the model know when it is unsure? (10 min)
- Part 3 — Look at the mistakes (10 min)
- Part 4 — What is the network looking at? Grad-CAM (25 min)
- Part 5 — Explaining a model on a table: permutation importance, SHAP and LIME (25 min)
- Answers to the Your-turn exercises
- If something goes wrong
- Teaching this lab to your own students

---

## Part 0 — Set up

*about 5 minutes*

Lab 5 ended with a network that classifies maize leaves with a validation accuracy of about 0.91. This lab
opens the test set for it, and then asks the questions a careful user would ask before relying on it. Which
mistakes does it make? Does it know when it is unsure? And what, in a photograph, makes it decide?

Everybody works with the **same two networks**, the files that came with the course folder. So today your
numbers should again match this guide closely: predicting with a finished network does not depend on the
computer in the way that training does.

### Step 0.1 — Import the libraries and find the folders

**Why.** Three new libraries today. `tensorflow` is used directly, once, for a calculation that Keras does not
offer ready-made (Grad-CAM, in Part 4). `shap` and `lime` are the two explanation libraries of Part 5.
This cell takes 10 to 20 seconds.

**Do.** Run this cell:

```python
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"        # keep TensorFlow's start-up messages quiet

import json
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from keras import layers
from lime.lime_tabular import LimeTabularExplainer
from PIL import Image
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

pd.set_option("display.width", 140)
plt.rcParams["figure.dpi"] = 110

DATA = Path.cwd().parent / "data"
RESULTS = Path.cwd().parent / "results"
RANDOM_STATE = 42

print("Data folder found:", DATA.exists())
print("Networks of Lab 5 found:", (RESULTS / "lab5_cnn.keras").exists() and (RESULTS / "lab5_cnn_overfitted.keras").exists())
```

**You should see.**

```text
Data folder found: True
Networks of Lab 5 found: True
```

### Step 0.2 — Load the images, the split and the two networks

**Why.** The images are loaded exactly as in Lab 5, and `lab5_split.csv` says which image belongs to which
part, so the test set here is the one that was set aside there. Two networks are loaded: `model`, the
final network of Lab 5 (augmentation, dropout, early stopping), and `overfitted`, the network of Lab 5
Part 2 after its 50 epochs without any remedy.

**Do.** Run this cell:

```python
SIZE = 64
files = pd.read_csv(RESULTS / "lab5_split.csv")
classes = sorted(files["label"].unique())

images = np.stack([
    np.asarray(Image.open(DATA / "maize_leaves" / name).convert("RGB").resize((SIZE, SIZE)), dtype="float32") / 255
    for name in files["file"]])
labels = files["label"].map({name: number for number, name in enumerate(classes)}).to_numpy()

X_val, y_val = images[files["part"] == "validation"], labels[files["part"] == "validation"]
X_test, y_test = images[files["part"] == "test"], labels[files["part"] == "test"]

model = keras.saving.load_model(RESULTS / "lab5_cnn.keras")                    # trained with care
overfitted = keras.saving.load_model(RESULTS / "lab5_cnn_overfitted.keras")    # 50 epochs, no remedy

print("images in each part:", files["part"].value_counts().to_dict())
print("classes:", classes)
```

**You should see.**

```text
images in each part: {'train': 480, 'test': 160, 'validation': 160}
classes: ['common_rust', 'gray_leaf_spot', 'healthy', 'northern_leaf_blight']
```

---

## Part 1 — Open the test set: which mistakes?

*about 10 minutes*

As in Lab 4, the test set is opened once, for a model that is finished. With four classes, one accuracy hides
even more than it did with two: there are twelve different ways of being wrong.

### Step 1.1 — Measure the network on the test images

**Why.** `predict` returns, for each of the 160 test images, four probabilities that add up to 1. The
predicted class is the one with the highest probability (`argmax`). The loss is calculated by hand in
one line, to remind you what it is: minus the logarithm of the probability the network gave to the
*correct* class, averaged over the images.

**Do.** Run this cell:

```python
val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)

probabilities = model.predict(X_test, verbose=0)
predicted = probabilities.argmax(axis=1)
test_loss = -np.log(probabilities[np.arange(len(y_test)), y_test]).mean()

print(f"validation set (used to stop the training): accuracy {val_accuracy:.3f}, loss {val_loss:.3f}")
print(f"test set (opened now):                      accuracy {(predicted == y_test).mean():.3f}, loss {test_loss:.3f}")
print(f"errors on the test set: {(predicted != y_test).sum()} of {len(y_test)}")
```

**You should see.**

```text
validation set (used to stop the training): accuracy 0.913, loss 0.184
test set (opened now):                      accuracy 0.925, loss 0.169
errors on the test set: 12 of 160
```

**Notice.** Test accuracy 0.925, validation accuracy 0.913: the two agree, and the test loss is even a
little lower. Twelve of 160 images are wrong. On Day 2 the test result was a disappointment; today it
confirms what validation promised. By the standards of Days 1 and 2, this model has passed. Keep that
in mind for Part 4.

### Step 1.2 — Read the confusion matrix and the per-class metrics

**Why.** The confusion matrix of Lab 2, now with four rows and four columns. Each row is a true class; each
column is a predicted class. The diagonal holds the correct predictions, and every other cell is one
particular kind of mistake. `classification_report` gives precision and recall for each class.

**Do.** Run this cell:

```python
matrix = confusion_matrix(y_test, predicted)
ConfusionMatrixDisplay(matrix, display_labels=classes).plot(cmap="Blues", colorbar=False, xticks_rotation=30)
plt.title("Test set: true class (rows) and predicted class (columns)")
plt.show()

print(classification_report(y_test, predicted, target_names=classes, digits=3))
```

**You should see.**

A 4 × 4 matrix with a dark diagonal, then a table of precision and recall for each class.

```text
                      precision    recall  f1-score   support

         common_rust      0.976     1.000     0.988        40
      gray_leaf_spot      0.822     0.925     0.871        40
             healthy      1.000     0.975     0.987        40
northern_leaf_blight      0.914     0.800     0.853        40

            accuracy                          0.925       160
           macro avg      0.928     0.925     0.925       160
        weighted avg      0.928     0.925     0.925       160
```

![Output of step 1.2](img/lab6_1_2.png)

**Notice.** The mistakes are not spread evenly. Common rust and healthy leaves are recognised almost
perfectly. Nearly all errors are in one place: **gray leaf spot and northern leaf blight are taken for
each other**, in both directions. For northern leaf blight the recall is 0.80: one diseased leaf in
five is given the wrong disease. An overall accuracy of 0.925 describes none of the four classes. For a
user it matters which mistake it is: confusing two diseases that need different treatments is not the
same as confusing a diseased leaf with a healthy one.

### Your turn 1

How many of the 12 errors are confusions between gray leaf spot and northern leaf blight? Count
them from `y_test` and `predicted`.

*Hint.* The two classes have the numbers `classes.index("gray_leaf_spot")` and
`classes.index("northern_leaf_blight")`. An error of this kind is an image where `y_test` is one of the
two, `predicted` is one of the two, and they differ. `np.isin(array, [a, b])` tests membership.

*Answer: at the end of this guide.*

---

## Part 2 — Does the model know when it is unsure?

*about 10 minutes*

The network gives a probability with every answer. If a model says "northern leaf blight, 0.98", can the 0.98
be taken at its word? A model whose probabilities can be believed is called **calibrated**: among all the
answers it gives with a confidence of about 0.9, about nine in ten are right.

A calibrated model is far more useful than its accuracy suggests, because it tells you *which* answers to
check by hand.

### Step 2.1 — Compare confidence with accuracy

**Why.** The **confidence** of a prediction is the highest of its four probabilities. The function sorts the
160 test images into three groups by confidence and, in each group, compares what the model claimed
(`mean confidence`) with what happened (`accuracy`).

**Do.** Run this cell:

```python
def reliability(probabilities, truth):
    """Group the predictions by confidence; in each group, how often is the model right?"""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == truth
    rows = {}
    for low, high in [(0.0, 0.8), (0.8, 0.95), (0.95, 1.01)]:
        group = (confidence >= low) & (confidence < high)
        rows[f"confidence {low:.2f} to {min(high, 1.0):.2f}"] = {
            "images": int(group.sum()), "mean confidence": confidence[group].mean(), "accuracy": correct[group].mean()}
    return pd.DataFrame.from_dict(rows, orient="index").round(3)


reliability(probabilities, y_test)
```

**You should see.**

```text
                         images  mean confidence  accuracy
confidence 0.00 to 0.80      20            0.675     0.600
confidence 0.80 to 0.95      24            0.883     0.875
confidence 0.95 to 1.00     116            0.995     0.991
```

**Notice.** In the top group, 116 images, the model claims 0.995 and is right 0.991 of the time: when it is
sure, it can be believed. In the middle group the two numbers also agree. In the lowest group it is a
little too optimistic, but the important thing has happened: **the errors are where the confidence is
low**. A user could accept the 116 confident answers and look at the remaining 44 images personally.
That is a way of working with a model that an accuracy of 0.925 alone would never suggest. (The groups
are small, 20 and 24 images, so do not read their accuracies to the last digit.)

### Step 2.2 — Compare with the network that was trained too long

**Why.** In Lab 5 the validation loss of the first network rose while its accuracy stayed the same, and the
explanation given was "the same mistakes, made with more confidence". Here is the check, on the test
set, for both networks.

**Do.** Run this cell:

```python
def describe(network):
    chances = network.predict(X_test, verbose=0)
    confidence, answer = chances.max(axis=1), chances.argmax(axis=1)
    wrong = answer != y_test
    return {"accuracy": (~wrong).mean(), "loss": -np.log(chances[np.arange(len(y_test)), y_test]).mean(),
            "errors": int(wrong.sum()), "mean confidence when wrong": confidence[wrong].mean(),
            "errors with confidence >= 0.9": int((wrong & (confidence >= 0.9)).sum())}


pd.DataFrame.from_dict({"trained with care": describe(model), "trained too long": describe(overfitted)},
                       orient="index").round(3)
```

**You should see.**

```text
                   accuracy   loss  errors  mean confidence when wrong  errors with confidence >= 0.9
trained with care     0.925  0.169      12                       0.747                              1
trained too long      0.912  0.291      14                       0.911                              9
```

**Notice.** The accuracies are almost equal: 0.925 and 0.912, 12 errors and 14. By accuracy, you could not
choose between the two. Now the last two columns. When the careful network is wrong, its confidence is
0.75 on average, and only **one** of its errors comes with a confidence of 0.9 or more. When the
over-trained network is wrong, its confidence is 0.91, and **nine** of its 14 errors come with 0.9 or
more. It is wrong with assurance. Its confidence is useless as a warning, and that, not the two extra
errors, is the real damage of overfitting. The **loss** saw it (0.17 against 0.29); the accuracy did
not. This is why Lab 5 said: read the loss first.

### Your turn 2

Make the reliability table of Step 2.1 for the over-trained network. In which confidence group is
it most misleading?

*Hint.* `reliability(overfitted.predict(X_test, verbose=0), y_test)`.

*Answer: at the end of this guide.*

---

## Part 3 — Look at the mistakes

*about 10 minutes*

Numbers summarise the errors. They do not show them. The most valuable ten minutes of any evaluation are spent
looking at the cases the model got wrong, one by one. Students almost never do this.

### Step 3.1 — Show the twelve misclassified images

**Why.** All twelve errors on the test set, ordered from the most confident to the least. The title of each
image gives the true class, the class the network chose, and its confidence.

**Do.** Run this cell:

```python
confidence = probabilities.max(axis=1)
wrong = np.where(predicted != y_test)[0]
wrong = wrong[np.argsort(-confidence[wrong])]              # the most confident mistakes first

fig, axes = plt.subplots(2, 6, figsize=(11, 5.2))
for ax, i in zip(axes.ravel(), wrong):
    ax.imshow(X_test[i])
    ax.set_title(f"true: {classes[y_test[i]]}\nsaid: {classes[predicted[i]]}\nconfidence {confidence[i]:.2f}", fontsize=7)
    ax.axis("off")
plt.tight_layout(h_pad=2.5)
plt.show()
```

**You should see.**

Two rows of six small photographs, each with three lines of title.

![Output of step 3.1](img/lab6_3_1.png)

**Notice.** Look at them as an agronomist would. Several show long pale lesions *and* small spots: leaves on
which even a person would hesitate between the two diseases, at this resolution. Those errors say more
about the difficulty of the task than about the model. Now find the one error that is not between the
two diseases: a **healthy** leaf that the network called common rust. There is nothing rust-like on the
leaf. Look at the corner of that photograph, and remember what you noticed about the backgrounds in Lab
5.

---

## Part 4 — What is the network looking at? Grad-CAM

*about 25 minutes*

A network that is right 92% of the time may be right for the wrong reasons. **Grad-CAM** (gradient-weighted
class activation mapping) produces a picture of where, in an image, the network found its evidence for a
class. It uses the last convolution layer, which in our network still has a spatial layout of 16 × 16
positions, and asks: which positions, if they became more active, would raise the score of this class most?

The result is a heat map that is laid over the image: red where the evidence is, blue where there is none.

### Step 4.1 — Compute and show the heat maps

**Why.** `grad_cam` runs the network in two halves. The first half goes up to the last convolution layer and
gives its **activations**: for each of 16 × 16 positions, how strongly each of 64 pattern detectors
responds. The second half turns these into the score of a class. `GradientTape` records the calculation,
so that TensorFlow can say how the score would change if each activation changed (the **gradient**).
Detectors whose activation raises the score get a large weight; the weighted sum of the activations is
the heat map. It is then stretched from 16 × 16 to the size of the image. The figure shows, for each
class, three test images that were classified correctly, each followed by the same image with its heat
map.

**Do.** Run this cell:

```python
last_conv = [layer for layer in model.layers if isinstance(layer, layers.Conv2D)][-1]
cut = model.layers.index(last_conv) + 1


def grad_cam(batch, class_index=None):
    """For each image, a 64 x 64 map (0 to 1) of where the evidence for a class is."""
    with tf.GradientTape() as tape:
        activations = tf.convert_to_tensor(batch)
        for layer in model.layers[:cut]:                      # first half: up to the last convolution
            activations = layer(activations, training=False)
        tape.watch(activations)
        hidden = activations
        for layer in model.layers[cut:-1]:                    # second half, without the last layer
            hidden = layer(hidden, training=False)
        scores = tf.matmul(hidden, model.layers[-1].kernel) + model.layers[-1].bias     # before the softmax
        chosen_class = tf.argmax(scores, axis=1) if class_index is None else tf.constant(class_index, dtype=tf.int64)
        chosen_score = tf.gather(scores, chosen_class, axis=1, batch_dims=1)
    gradients = tape.gradient(chosen_score, activations)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)       # how much each pattern detector matters
    heat = tf.nn.relu(tf.reduce_sum(weights * activations, axis=-1)).numpy()
    heat = heat / (heat.max(axis=(1, 2), keepdims=True) + 1e-8)
    return np.stack([np.asarray(Image.fromarray(np.uint8(255 * h)).resize((SIZE, SIZE), Image.BILINEAR)) / 255
                     for h in heat])


heat = grad_cam(X_test)

fig, axes = plt.subplots(4, 6, figsize=(10, 7))
for row, name in enumerate(classes):
    examples = np.where((y_test == row) & (predicted == row))[0][:3]
    for k, i in enumerate(examples):
        axes[row, 2 * k].imshow(X_test[i])
        axes[row, 2 * k + 1].imshow(X_test[i])
        axes[row, 2 * k + 1].imshow(heat[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[row, 0].set_title(name, loc="left", fontsize=10)
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout()
plt.show()
```

**You should see.**

Four rows, one for each class: three photographs, each followed by the same photograph with a
coloured overlay.

![Output of step 4.1](img/lab6_4_1.png)

**Notice.** Go through the four rows. **Healthy:** the heat is on the leaf. **Northern leaf blight:** in the
first two examples the heat is on the long pale lesions. That is what an agronomist looks at; here the
network has learned the disease. In the third, much of the heat is on the grey surface beside the leaf.
**Gray leaf spot:** the heat is mostly at the edges of the image, on the grey surface behind the leaf.
**Common rust:** the heat is in the corners, on the **black background**, and the leaf itself is blue.
The class that the network recognises best, with a recall of 1.00, is the one for which it does not
look at the leaf.

### Step 4.2 — Measure what the pictures suggest

**Why.** Twelve pictures are an impression, not evidence. This cell measures it on all 160 test images. A
pixel counts as black when its red, green and blue values are all below 0.12. For each class we count
the images that have a black background at all, the share of the image that is black, and the share of
the Grad-CAM heat that falls on black pixels.

**Do.** Run this cell:

```python
dark = X_test.max(axis=-1) < 0.12                          # pixels that are almost black
share_of_heat = (heat * dark).sum(axis=(1, 2)) / heat.sum(axis=(1, 2))

rows = {}
for number, name in enumerate(classes):
    of_class = y_test == number
    rows[name] = {"images with a black background": int((dark[of_class].mean(axis=(1, 2)) > 0.05).sum()),
                  "share of the image that is black": dark[of_class].mean(),
                  "share of the heat on black pixels": share_of_heat[of_class].mean()}
pd.DataFrame.from_dict(rows, orient="index").round(2)
```

**You should see.**

```text
                      images with a black background  share of the image that is black  share of the heat on black pixels
common_rust                                       40                              0.28                               0.78
gray_leaf_spot                                     5                              0.01                               0.02
healthy                                            1                              0.00                               0.02
northern_leaf_blight                               0                              0.00                               0.00
```

**Notice.** All 40 test images of common rust have a black background. It covers 28% of the image, on
average, and that part holds 78% of the heat. The other classes have almost no black pixels at all. So the black background is
a nearly perfect signature of the class "common rust" in this collection: whoever photographed the rust
leaves used a black cloth. The network found the easiest rule that separates the classes, and the
easiest rule was the cloth.

### Step 4.3 — Test it: put a black frame around every image

**Why.** A heat map shows where the network looks. It does not prove that this decides the answer. An
**experiment** does: change only the suspected cause and see whether the answer changes. We paint a
black frame two pixels wide around every test image. Two pixels of 64: the leaf is untouched, and a
person would not even notice. Then the network predicts again.

**Do.** Run this cell:

```python
def black_frame(batch, width):
    framed = batch.copy()
    framed[:, :width] = framed[:, -width:] = 0
    framed[:, :, :width] = framed[:, :, -width:] = 0
    return framed


framed = black_frame(X_test, width=2)
framed_probabilities = model.predict(framed, verbose=0)
framed_predicted = framed_probabilities.argmax(axis=1)

print(pd.crosstab(pd.Series(np.array(classes)[y_test], name="true class"),
                  pd.Series(np.array(classes)[framed_predicted], name="predicted, with a black frame")))
print(f"accuracy with the frame: {(framed_predicted == y_test).mean():.3f}   (without: {(predicted == y_test).mean():.3f})")

example = np.where((y_test == classes.index("healthy")) & (predicted == y_test))[0][0]
print(f"the leaf in the picture: {classes[predicted[example]]} ({probabilities[example].max():.2f}) without the frame, "
      f"{classes[framed_predicted[example]]} ({framed_probabilities[example].max():.2f}) with it")
fig, axes = plt.subplots(1, 2, figsize=(5, 2.8))
for ax, picture, chances in [(axes[0], X_test[example], probabilities[example]),
                             (axes[1], framed[example], framed_probabilities[example])]:
    ax.imshow(picture)
    ax.set_title(f"{classes[chances.argmax()]}, confidence {chances.max():.2f}", fontsize=9)
    ax.axis("off")
plt.show()
```

**You should see.**

A table of true and predicted classes and two lines of text, then one leaf shown twice: as it is,
and with a thin black frame.

```text
predicted, with a black frame  common_rust  gray_leaf_spot  healthy
true class                                                         
common_rust                             40               0        0
gray_leaf_spot                          39               1        0
healthy                                 39               0        1
northern_leaf_blight                    40               0        0
accuracy with the frame: 0.263   (without: 0.925)
the leaf in the picture: healthy (1.00) without the frame, common_rust (1.00) with it
```

![Output of step 4.3](img/lab6_4_3.png)

**Notice.** With a two-pixel black frame, 158 of the 160 images are classified as **common rust**: healthy
leaves, gray leaf spot, northern leaf blight. The accuracy falls from 0.925 to 0.26, the level of
guessing. The healthy leaf in the picture, recognised with a confidence of 1.00, becomes "common rust",
also with a confidence of 1.00, because of a border it should not even care about. This network does not recognise
rust. It recognises black. Now think back over the day: the validation accuracy was 0.91, the test
accuracy 0.925, the calibration good. Every check of Days 1 and 2 was passed, **because the test images
come from the same collection and carry the same shortcut**. No split of this dataset could have
revealed it. In a farmer's field, where no leaf lies on a black cloth, this model would fail, and
nothing in its scores would have warned you.

### Your turn 3

Grad-CAM can be asked about any class, not only the predicted one. Take the healthy leaf that the
network called common rust (Part 3). Show it three times: as it is, with the heat map for the class the
network chose (common rust), and with the heat map for the true class (healthy).

*Hint.* Find the image: `i = np.where((y_test == classes.index("healthy")) & (predicted != y_test))[0][0]`.
`grad_cam(X_test[i:i + 1], class_index=[classes.index("common_rust")])` returns one map for one image;
take `[0]` of the result. Do the same for `"healthy"`.

*Answer: at the end of this guide.*

### Your turn 4

The opposite experiment: hide the **leaf** and keep the background. Replace the central 36 × 36
pixels of every test image by a flat grey, predict again, and print the accuracy for each class. For
which classes can the network still answer without seeing the middle of the image?

*Hint.* `hidden = X_test.copy()`, then `hidden[:, 14:-14, 14:-14] = X_test.mean()`. Predict with
`model.predict(hidden, verbose=0).argmax(axis=1)` and compare with `y_test` separately for each class
number.

*Answer: at the end of this guide.*

---

## Part 5 — Explaining a model on a table: permutation importance, SHAP and LIME

*about 25 minutes*

The same question, *what does the model base its answer on?*, can be asked of the models of Days 1 and 2. For
the logistic regression the answer could be read from 14 coefficients. A random forest of 200 trees cannot be
read. It is the "black box" of this part.

Three tools, from the general to the particular:

- **Permutation importance**: which columns does the model need, overall?
- **SHAP**: how much does each value of each student push the prediction up or down?
- **LIME**: for one student, which simple rule imitates the model in that student's neighbourhood?

### Step 5.1 — Build the black box: the tuned random forest

**Why.** The student data and the split of Days 1 and 2, and the random forest with the settings found in Lab
3. The preparation is simplified for readability: no scaling (a forest does not need it), and one column
for each yes/no feature (`drop="if_binary"`), so that "higher education: yes or no" is one column and
not two. The test set of the student data was opened in Lab 4. No decision depends on it any more, so we
may use its 130 students to study the model.

**Do.** Run this cell:

```python
clean = pd.read_csv(DATA / "student" / "student_clean.csv")
table = clean.drop(columns=["G1", "G2", "G3", "passed"])
table_train, table_test, passed_train, passed_test = train_test_split(
    table, clean["passed"], test_size=0.2, stratify=clean["passed"], random_state=RANDOM_STATE)     # as on Days 1 and 2
risk_train, risk_test = 1 - passed_train, 1 - passed_test                                         # 1 = at risk

saved = json.loads((RESULTS / "lab3_best_params.json").read_text())
prepare = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), make_column_selector(dtype_include="number")),
    ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary")),
     make_column_selector(dtype_exclude="number")),
], verbose_feature_names_out=False)
forest = Pipeline([("preprocess", prepare),
                   ("model", RandomForestClassifier(random_state=RANDOM_STATE, **saved["random forest"]))])
forest.fit(table_train, risk_train)

feature_names = forest.named_steps["preprocess"].get_feature_names_out()
risk_forest = forest.predict_proba(table_test)[:, 1]
print(f"columns after preparation: {len(feature_names)}")
print(f"test ROC-AUC of this forest: {roc_auc_score(risk_test, risk_forest):.3f}")
```

**You should see.**

```text
columns after preparation: 43
test ROC-AUC of this forest: 0.806
```

**Notice.** 43 columns, and a test ROC-AUC of 0.81, in the range of the models of Day 2. The forest consists
of 200 trees with up to 11 levels each. Nobody can read that. We need tools.

### Step 5.2 — Permutation importance: which columns does the model need?

**Why.** The idea is simple and works for any model. Take one column of the test data and **shuffle** it, so
that each student gets the value of some other student. The column now carries no information. Measure
how much the ROC-AUC falls. A large fall means that the model needed the column. The shuffling is
repeated 10 times for each of the 30 original columns; this takes a few seconds.

**Do.** Run this cell:

```python
result = permutation_importance(forest, table_test, risk_test, scoring="roc_auc", n_repeats=10,
                                random_state=RANDOM_STATE)
importance = pd.DataFrame({"drop in ROC-AUC": result.importances_mean, "std": result.importances_std},
                          index=table.columns).sort_values("drop in ROC-AUC", ascending=False)
importance.head(8).round(3)
```

**You should see.**

```text
          drop in ROC-AUC    std
school              0.074  0.022
failures            0.074  0.029
higher              0.046  0.013
goout               0.011  0.003
guardian            0.006  0.006
address             0.005  0.002
freetime            0.003  0.002
famrel              0.002  0.003
```

**Notice.** Three columns matter: `school`, `failures` (classes failed in the past) and `higher` (whether the
student wants to go on to higher education). Shuffling any one of them costs 0.05 to 0.07 of ROC-AUC.
After these three the list falls to almost nothing. Read the `std` column too: for the lower rows the
importance is no larger than its own standard deviation, so their order means nothing. With 20 at-risk
students in the test set, permutation importance can name the few columns that matter; it cannot rank
the rest.

### Step 5.3 — SHAP: the contribution of every value, for every student

**Why.** **SHAP** (SHapley Additive exPlanations) splits each prediction into contributions. It starts from
the average risk and says, for one student, how much each of his or her values moved the risk up or
down from there. The contributions of all 43 columns add up exactly to the model's prediction for that
student; the second printed line checks this. `TreeExplainer` is a fast, exact method for forests and
boosted trees. The **beeswarm** plot shows all students at once: one row per column, one dot per
student; the position of the dot is the contribution, and its colour the value (red = high, blue =
low).

**Do.** Run this cell:

```python
prepared_test = pd.DataFrame(forest.named_steps["preprocess"].transform(table_test),
                             columns=feature_names, index=table_test.index)
explanation = shap.TreeExplainer(forest.named_steps["model"])(prepared_test)[:, :, 1]      # class 1 = at risk

rebuilt = explanation.base_values + explanation.values.sum(axis=1)
print(f"average risk (the starting point of every explanation): {explanation.base_values[0]:.3f}")
print("starting point + contributions = the model's risk, for all 130 students:", np.allclose(rebuilt, risk_forest))

shap.plots.beeswarm(explanation, max_display=10, show=False)
plt.show()
```

**You should see.**

Two lines of text, then a plot with ten rows of coloured dots.

```text
average risk (the starting point of every explanation): 0.155
starting point + contributions = the model's risk, for all 130 students: True
```

![Output of step 5.3](img/lab6_5_3.png)

**Notice.** Read the first row. `failures`: the blue dots (no past failure) sit a little to the left of zero,
the red dots (one or more failures) far to the right. A past failure raises the predicted risk by about
0.15; its absence lowers it slightly. `school_MS`: students of the school MS (red) are pushed up, those
of GP down. `higher_yes`: the blue dots, students who do *not* plan higher education, are pushed up.
The same three columns as with permutation importance, and now with a direction and a size. Further
down: low study time, a low education of the father and many absences raise the risk. Nothing here
contradicts common sense, and that is worth something: it is the tabular counterpart of "the heat is on
the leaf".

### Step 5.4 — SHAP for one student

**Why.** A teacher does not ask about 130 students. He or she asks: why *this* student? The **waterfall** plot
answers for one student. It starts at the bottom from the average risk, E[f(X)], and adds one
contribution after another until it reaches the model's risk for this student, f(x), at the top. The
grey numbers on the left are the student's own values.

**Do.** Run this cell:

```python
student = int(np.argmax(risk_forest))                     # the test student with the highest predicted risk
print(f"predicted risk {risk_forest[student]:.3f} | really at risk: {bool(risk_test.iloc[student])}")

shap.plots.waterfall(explanation[student], max_display=9, show=False)
plt.show()
```

**You should see.**

One line of text, then a waterfall plot with nine bars.

```text
predicted risk 0.557 | really at risk: False
```

![Output of step 5.4](img/lab6_5_4.png)

**Notice.** This student has the highest risk the forest gives to anybody in the test set, 0.56. The
explanation is readable by a teacher: one past failure (+0.14), no plan for higher education (+0.06),
school MS (+0.04), parents with only primary education, 12 absences. Now the first printed line: this
student **passed**. The explanation is faithful, and the prediction was wrong. An explanation tells you
why the model said what it said. It does not tell you that the model is right, and it says nothing
about causes: the plot does not mean that moving the student to the other school would lower the
risk.

### Step 5.5 — LIME: a second opinion on the same student

**Why.** **LIME** (Local Interpretable Model-agnostic Explanations) takes another road. It creates a few
thousand imaginary students who resemble this one, with some values changed at random, asks the forest
for the risk of each, and fits a small **linear model** to those answers. The weights of that linear
model are the explanation. LIME needs only the model's `predict_proba`, so it works for any model. The
line with `yes_no_columns` tells LIME which columns hold only 0 and 1, so that it changes them as
categories and not as numbers.

**Do.** Run this cell:

```python
prepared_train = forest.named_steps["preprocess"].transform(table_train)
yes_no_columns = [k for k in range(len(feature_names)) if set(np.unique(prepared_train[:, k])) <= {0.0, 1.0}]

explainer = LimeTabularExplainer(prepared_train, feature_names=list(feature_names), class_names=["passed", "at risk"],
                                 categorical_features=yes_no_columns, random_state=RANDOM_STATE)
lime_result = explainer.explain_instance(prepared_test.iloc[student].to_numpy(),
                                         forest.named_steps["model"].predict_proba, num_features=8)
for rule, weight in lime_result.as_list():
    print(f"{rule:28s} {weight:+.3f}")
```

**You should see.**

```text
failures > 0.00              +0.169
higher_yes=0                 +0.091
school_MS=1                  +0.082
Fedu <= 1.00                 +0.040
absences > 6.00              +0.036
studytime <= 1.00            +0.021
Medu <= 2.00                 +0.017
Walc > 3.00                  +0.014
```

**Notice.** Compare with the waterfall. Both methods put **one past failure** first, by a wide margin, and
both name the school, the missing plan for higher education, the parents' education and the absences.
The sizes differ, and the order further down differs, because the two methods answer slightly different
questions with different approximations. When two independent methods agree on the main reasons, you
can report those reasons with some confidence. Where they disagree, on the small contributions, neither
should be quoted. LIME writes its rules as conditions (`failures > 0.00`), which many non-technical
readers find easier than SHAP's numbers.

### Your turn 5

LIME is built on random imaginary students. How stable is its answer? Explain the same student
again with a new explainer that uses `random_state=0`, and compare the two lists.

*Hint.* Create a second `LimeTabularExplainer` exactly as in Step 5.5 but with `random_state=0`, call
`explain_instance` in the same way, and print its `as_list()`.

*Answer: at the end of this guide.*

### Your turn 6

Does the black box tell the same story as the model we could read? Fit the tuned **logistic
regression** of Day 2 on the same training students and list its coefficients that are not zero, the
largest first. Compare with the ten rows of the beeswarm plot.

*Hint.* Build a pipeline as on Day 2 (with `StandardScaler` for the numeric columns and
`drop="if_binary"` in the encoder), with `LogisticRegression(random_state=RANDOM_STATE, **saved["logistic regression"])`
as the last step. After `fit`, the coefficients are in `named_steps["model"].coef_[0]` and their names
in `named_steps["preprocess"].get_feature_names_out()`.

*Answer: at the end of this guide.*

---

## What you did

1. **Opened the test set** for the image model, and found test and validation in agreement.
2. **Read a confusion matrix** with four classes: 11 of 12 errors between two diseases.
3. **Checked calibration**: a careful network whose errors come with low confidence, and an over-trained
   one that is wrong with assurance.
4. **Looked at every mistake**, and found the one that did not fit the pattern.
5. **Computed Grad-CAM maps** and saw that the best-recognised class was recognised by its background.
6. **Proved it by experiment**: a two-pixel black frame turns almost every leaf into common rust.
7. **Explained a forest** on the student table with permutation importance, SHAP and LIME, and compared
   it with the model that can be read.

Six rules to take away:

- A model can pass every test and be right for the wrong reason. A test set from the same source shares
  the same shortcut.
- Look at the mistakes, one by one, before computing anything else about them.
- Report per-class results. With several classes, the overall accuracy describes none of them.
- A probability deserves trust only if it has been checked against what happened.
- A heat map is a hint. An experiment that changes one thing is evidence.
- An explanation says why the model answered as it did. It does not say that the model is right, and it
  does not say what causes what.

**Check your understanding** (discuss with your neighbour):

1. A model for skin diseases reaches 95% on its test set. Later it turns out that many photographs of
   one disease contain a ruler. What do you expect, and how would you test it?
2. Two models have the same accuracy. One has a much lower loss. Which do you prefer for a system in
   which uncertain cases are passed to a person, and why?
3. SHAP says that `school_MS` raises a student's risk. A head teacher concludes that students should be
   moved to the other school. What is wrong with the conclusion?
4. LIME gives a different eighth rule each time it is run. Is LIME broken?
5. What would you change in the data collection to obtain a leaf classifier that works in a field?

---

## Answers to the Your-turn exercises

### Your turn 1

```python
pair = [classes.index("gray_leaf_spot"), classes.index("northern_leaf_blight")]
between = np.isin(y_test, pair) & np.isin(predicted, pair) & (y_test != predicted)
print(f"errors between gray leaf spot and northern leaf blight: {between.sum()} of {(y_test != predicted).sum()}")
```

Output:

```text
errors between gray leaf spot and northern leaf blight: 11 of 12
```

Eleven of the twelve. The model has, in practice, one weakness, and the overall accuracy does not
tell you where it is. This is also the most useful thing to know for improving the model: more images
of these two diseases, or a higher resolution (at 64 × 64 pixels the two kinds of lesion look alike),
would help; more images of healthy leaves would not.

### Your turn 2

```python
print(reliability(overfitted.predict(X_test, verbose=0), y_test))
```

Output:

```text
                         images  mean confidence  accuracy
confidence 0.00 to 0.80       3            0.703     0.667
confidence 0.80 to 0.95      16            0.886     0.500
confidence 0.95 to 1.00     141            0.997     0.965
```

The over-trained network puts 141 of the 160 images into the top group: it is almost always sure.
In the middle group, where it claims a confidence of about 0.89, it is right only half of the time. A
user who trusted "0.89" would be wrong about one such image in two. Calibration can be improved after
training (the best-known method is called temperature scaling), but the cheapest cure is the one of Lab
5: do not over-train in the first place.

### Your turn 3

```python
i = np.where((y_test == classes.index("healthy")) & (predicted != y_test))[0][0]
maps = {name: grad_cam(X_test[i:i + 1], class_index=[classes.index(name)])[0] for name in ["common_rust", "healthy"]}

fig, axes = plt.subplots(1, 3, figsize=(8, 2.9))
axes[0].imshow(X_test[i])
axes[0].set_title(f"said: {classes[predicted[i]]} ({confidence[i]:.2f})", fontsize=9)
for ax, (name, one_map) in zip(axes[1:], maps.items()):
    ax.imshow(X_test[i])
    ax.imshow(one_map, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.set_title("evidence for " + name, fontsize=9)
for ax in axes:
    ax.axis("off")
plt.show()
print(f"share of this image that is black: {dark[i].mean():.2f}")
```

Output:

```text
share of this image that is black: 0.07
```

![Output of exercise 3](img/lab6_E3.png)

The evidence for "common rust" sits in the dark corner of the photograph, where the leaf does not
fill the frame. That corner is 7% of the image. The evidence for "healthy" is on the leaf itself. So the network saw both, and the dark
corner won. This single image contains the whole story of Part 4: a healthy leaf, a patch of dark
background, and a confident wrong answer. Looking at one mistake carefully (Part 3) pointed to the
problem before any heat map was computed.

### Your turn 4

```python
hidden = X_test.copy()
hidden[:, 14:-14, 14:-14] = X_test.mean()
hidden_predicted = model.predict(hidden, verbose=0).argmax(axis=1)

for number, name in enumerate(classes):
    of_class = y_test == number
    print(f"{name:22s} recall with the centre hidden: {(hidden_predicted[of_class] == number).mean():.2f}")
print(f"accuracy with the centre hidden: {(hidden_predicted == y_test).mean():.3f}")
```

Output:

```text
common_rust            recall with the centre hidden: 1.00
gray_leaf_spot         recall with the centre hidden: 0.47
healthy                recall with the centre hidden: 0.35
northern_leaf_blight   recall with the centre hidden: 0.95
accuracy with the centre hidden: 0.694
```

With a third of the image, the whole centre, covered, the network still recognises **every**
common rust image: it never needed the middle of the leaf. Northern leaf blight is also still found
most of the time, while healthy leaves and gray leaf spot are now often called northern leaf blight:
the grey patch itself looks like a large lesion to the network. Overall the accuracy is 0.69 where
guessing would give 0.25. A model that scores far above chance on images with the object removed has
learned something other than the object. This "hide the object" test is cheap, needs no special
library, and can be asked of any image classifier a student presents.

### Your turn 5

```python
explainer_again = LimeTabularExplainer(prepared_train, feature_names=list(feature_names),
                                       class_names=["passed", "at risk"], categorical_features=yes_no_columns,
                                       random_state=0)
lime_again = explainer_again.explain_instance(prepared_test.iloc[student].to_numpy(),
                                              forest.named_steps["model"].predict_proba, num_features=8)
for rule, weight in lime_again.as_list():
    print(f"{rule:28s} {weight:+.3f}")
first, second = [rule for rule, _ in lime_result.as_list()], [rule for rule, _ in lime_again.as_list()]
print(f"rules that appear in both lists: {len(set(first) & set(second))} of 8; same first rule: {first[0] == second[0]}")
```

Output:

```text
failures > 0.00              +0.166
higher_yes=0                 +0.093
school_MS=1                  +0.082
Fedu <= 1.00                 +0.038
absences > 6.00              +0.036
studytime <= 1.00            +0.022
Medu <= 2.00                 +0.018
Walc > 3.00                  +0.012
rules that appear in both lists: 8 of 8; same first rule: True
```

Here LIME is stable: the same eight rules, in the same order, with weights that differ only in
the third decimal. The forest's answer for this student rests on a few strong reasons, and those are
easy to find. That is not guaranteed. LIME's explanation is an estimate from random samples, and it has
noise like any other estimate; when a prediction rests on many small effects, the lower rules of the
list change places from one run to the next. Two practical rules follow. Fix the `random_state`, so that the explanation you report can be reproduced.
And quote only the top few reasons, which are stable; do not present the eighth rule of a LIME list to
a parent as a fact about their child. SHAP's `TreeExplainer`, by contrast, is exact for a forest and
gives the same numbers every time.

### Your turn 6

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

readable = Pipeline([
    ("preprocess", ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
         make_column_selector(dtype_exclude="number"))], verbose_feature_names_out=False)),
    ("model", LogisticRegression(random_state=RANDOM_STATE, **saved["logistic regression"]))])
readable.fit(table_train, risk_train)

coefficients = pd.Series(readable.named_steps["model"].coef_[0],
                         index=readable.named_steps["preprocess"].get_feature_names_out())
print(coefficients[coefficients != 0].sort_values(key=abs, ascending=False).round(2).to_string())
```

Output:

```text
school_MS            0.77
failures             0.64
studytime           -0.37
absences             0.21
Fedu                -0.20
higher_yes          -0.14
Dalc                 0.13
guardian_mother      0.05
reason_reputation   -0.05
freetime             0.04
Walc                 0.02
famsize_LE3         -0.01
health               0.01
```

The logistic regression keeps a short list of columns, led by `school_MS`, `failures`,
`studytime`, `absences`, the father's education and `higher_yes`, with the same signs that SHAP shows
for the forest: failures and school MS raise the risk; study time, a plan for higher education and
educated parents lower it. Two models of completely different kinds, one read directly and one explained
with a tool, tell the same story about the same students. That agreement is the best evidence you can
get that the story is in the data and not in one model's imagination. It also shows what the simple
model was worth: on Day 2 we chose the logistic regression partly because it can be read, and what it
said then is what SHAP needs a library to say about the forest now.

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

This is the lab students remember. They have learned that a model is judged by its score, and here a
model with a very good score turns out to have learned the colour of a cloth. Let the discovery be
theirs: do not announce it in advance, and do not show Step 4.3 before they have looked at the heat maps
and argued about them.

**Mistakes you will see, and what to say**

| What students do | Why they do it | What works |
|---|---|---|
| Stop at the accuracy | It is high, and it is what was asked for. | Part 4. Afterwards, ask of every model they present: "what is it looking at, and how do you know?" |
| Never look at individual errors | Metrics feel more scientific than pictures. | Step 3.1 as a fixed part of every project report: a page with the misclassified cases. |
| Report one accuracy for a multi-class problem | One number is easier to compare. | Step 1.2: require the confusion matrix, and one sentence about its largest off-diagonal cell. |
| Present `predict_proba` as "the probability" | The name says so. | Step 2.2: two networks, the same accuracy, nine confident errors against one. |
| Treat a heat map as proof | It is a convincing picture. | Step 4.3 and Your turn 4: a claim about what the model uses must be tested by changing the input. |
| Read importance as causation | "Important" sounds like "causes". | The school example in Step 5.4. Ask what would happen if the student changed school. |
| Quote every line of a LIME or SHAP output | The tool printed it. | Your turn 5: only what is stable across methods and seeds is worth reporting. |
| Explain a model nobody has checked | The explanation tools are exciting. | Explanation comes after evaluation, never in its place. A faithful explanation of a wrong model is still wrong. |

**Running the lab with a class**

- The lab is dense for 90 minutes. If time is short, Part 5 can be shortened to Steps 5.1 to 5.4; LIME
  and the two exercises can then be homework.
- After Step 1.1, ask for a show of hands: "would you deploy this model?" Most will say yes. Ask again
  after Step 4.3.
- In Step 3.1, give the room two minutes of silence to look at the twelve images before anybody
  speaks. Somebody will point at the healthy leaf with the dark corner.
- Before Step 4.1, ask where an agronomist looks. Then show the maps, row by row, starting with
  northern leaf blight (the good case) and ending with common rust.
- Before running Step 4.3, ask for predictions: "what will a thin black frame do to the accuracy?" Few
  will guess 0.26.
- Then turn the discussion to their own teaching: which datasets used in ITLML801 could contain such
  a shortcut? Images collected class by class, on different days or with different cameras, are the
  usual suspects.
- The dataset is not at fault for existing; it was photographed under laboratory conditions and says
  so. The lesson concerns the claim that is made for the model. "92% on PlantVillage" is true. "Detects
  maize diseases" is not shown.

**An assessment idea.** Give students a trained image classifier and its test set, with a planted
shortcut that you know (a coloured corner mark on one class, for example). Ask for a one-page
evaluation: the per-class results, the three most informative mistakes, a statement of what the model
relies on, and the experiment that supports the statement. Marks go to the evidence. A student who
writes "the model uses the corner mark, because removing it lowers the recall of class B from 0.98 to
0.31" has learned what this lab teaches. The report template for Activity #8, used in the session
that follows, is built on these four items.

**Link to the rest of the week.** The session after this lab turns the findings into a short report
for a non-technical reader. Day 4 deploys the student model of Day 2; the explanation of a single
prediction (Step 5.4) is what a web page for teachers could show next to each risk. And the black
frame returns in the discussion of monitoring: a model in use meets inputs that its test set never
contained.
