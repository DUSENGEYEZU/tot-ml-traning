# Lab 5 — Reading training results: step-by-step guide

Day 3, 10:45–12:30 · about 105 minutes · notebook: `Lab5_reading_training_results.ipynb`

**Goal.** Train a small convolutional network on photographs of maize leaves and learn to read what its
training curves say: whether it is still learning, overfitting, or not training at all, and which remedy
fits which symptom.

**Before you start.** Pre-learning video 5 (training choices in neural networks). The folder `data/maize_leaves`.

**What this lab produces.** Two trained networks in the folder `results` (`lab5_my_cnn.keras`, trained with care, and
`lab5_my_cnn_overfitted.keras`, trained without), and the list of which image belongs to the training,
validation and test part (`lab5_split.csv`). Lab 6 continues from here.

## How to use this guide

1. Open **Miniforge Prompt** (or Anaconda Prompt) and type:
   ```
   conda activate mltot
   cd C:\ML-ToT
   jupyter lab
   ```
2. In JupyterLab, double-click `labs` in the file list on the left, then `Lab5_reading_training_results.ipynb`.
3. Work through the notebook from top to bottom. For every step: read the text, click the grey
   code cell, press **Shift + Enter**, and compare what appears with **You should see** in this guide.

Each step below gives the code (the same as in the notebook), **Why** you run it, what **You should
see**, and what to **Notice**. Small differences in the last decimal place are normal. A different
number, a missing table or a red error message is not: see *If something goes wrong* at the end.

The **Your turn** boxes are short exercises. They do not block you: the notebook runs to the end
even if you skip them. Their answers are at the end of this guide.

## Contents

- Part 0 — Set up (10 min)
- Part 1 — Split by photograph, not by image (10 min)
- Part 2 — A first network and its curves (25 min)
- Part 3 — Three ways in which training goes wrong (20 min)
- Part 4 — Remedies for overfitting (30 min)
- Part 5 — Train the final network and save it (10 min)
- Answers to the Your-turn exercises
- If something goes wrong
- Teaching this lab to your own students

---

## Part 0 — Set up

*about 10 minutes*

Days 1 and 2 worked on a table. Today the data are **photographs**: 800 maize leaves, healthy or with one of
three diseases. The model is a small **convolutional neural network** (CNN), built with Keras.

A neural network is not fitted in one step. It is trained in many small steps, and after each pass over the
data (an **epoch**) you can measure how good it is. Plotted over the epochs, these measurements are the
**training curves**. Reading them is the main diagnostic skill of deep learning, and the subject of this lab.

**About the numbers in this lab.** In Labs 1 to 4, your numbers matched this guide to the third decimal.
Today they may not. The training of a neural network involves millions of small calculations, and different
processors round them slightly differently; the differences grow from epoch to epoch. Your losses may differ
from the guide in the second decimal, and a "best epoch" may move by several epochs. The **shape** of each
curve and the **conclusion** drawn from it should be the same. If they are not, call the trainer. A table at
the end of Part 5 shows what the same notebook gave on two different computers.

### Step 0.1 — Import the libraries and find the folders

**Why.** `keras` is the library we build networks with; TensorFlow does the calculations underneath (the
"backend"). The first two lines only silence TensorFlow's technical messages at start-up. This cell can
take 10 to 20 seconds the first time: TensorFlow is large.

**Do.** Run this cell:

```python
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"        # keep TensorFlow's start-up messages quiet

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras import layers
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

pd.set_option("display.width", 140)
plt.rcParams["figure.dpi"] = 110

DATA = Path.cwd().parent / "data"
RESULTS = Path.cwd().parent / "results"
RESULTS.mkdir(exist_ok=True)
RANDOM_STATE = 42

print("Data folder found:", DATA.exists())
print("Keras", keras.__version__, "with the backend", keras.backend.backend())
```

**You should see.**

```text
Data folder found: True
Keras 3.15.1 with the backend tensorflow
```

### Step 0.2 — Load the photographs

**Why.** `maize_leaves.csv` lists the 800 image files with their class. Each file is opened, reduced from
128 × 128 to 64 × 64 pixels, and turned into numbers: three values (red, green, blue) for each pixel.
Dividing by 255 brings the values into the range 0 to 1, which networks train on more easily than 0 to
255. The classes become the numbers 0 to 3. We reduce the images so that every training run of this
lab takes well under a minute on a laptop without a GPU.

**Do.** Run this cell:

```python
SIZE = 64                                       # the images are reduced to 64 x 64 pixels

files = pd.read_csv(DATA / "maize_leaves.csv")
classes = sorted(files["label"].unique())

images = np.stack([
    np.asarray(Image.open(DATA / "maize_leaves" / name).convert("RGB").resize((SIZE, SIZE)), dtype="float32") / 255
    for name in files["file"]])
labels = files["label"].map({name: number for number, name in enumerate(classes)}).to_numpy()

print("images:", images.shape, "| pixel values from", images.min(), "to", images.max())
print("classes:", classes)
print("images per class:", np.bincount(labels))
```

**You should see.**

```text
images: (800, 64, 64, 3) | pixel values from 0.0 to 1.0
classes: ['common_rust', 'gray_leaf_spot', 'healthy', 'northern_leaf_blight']
images per class: [200 200 200 200]
```

**Notice.** `images` has the shape (800, 64, 64, 3): 800 images, 64 rows, 64 columns, 3 colours. That is
12,288 numbers per image. The four classes have 200 images each: this dataset is **balanced**, so
accuracy is a meaningful metric today, which it was not for the students at risk.

### Step 0.3 — Look at the data

**Why.** Before training anything on images, look at them, just as you looked at the table in Lab 1. One row
per class, six examples each, at the 64 × 64 resolution the network will see.

**Do.** Run this cell:

```python
fig, axes = plt.subplots(4, 6, figsize=(9, 6.4))
for row, name in enumerate(classes):
    for ax, i in zip(axes[row], np.where(labels == row)[0][:6]):
        ax.imshow(images[i])
        ax.axis("off")
    axes[row, 0].set_title(name, loc="left", fontsize=10)
plt.tight_layout()
plt.show()
```

**You should see.**

Four rows of six small photographs: one row for each class.

![Output of step 0.3](img/lab5_0_3.png)

**Notice.** Look past the leaves, at what is *behind* them. The healthy leaves fill the whole frame. Most
images of common rust have a black background. The two other diseases are mostly photographed on a grey
surface. A network could tell some classes apart without looking at the leaf at all. Keep this in mind:
Lab 6 checks whether ours does.

---

## Part 1 — Split by photograph, not by image

*about 10 minutes*

The rule of Lab 1 holds for images too: the validation data must be new to the model. With photographs there
is a special trap. Image collections often contain **several images made from the same photograph**: crops,
copies, rotations. If one of them is used for training and another for validation, the validation image is
not new.

### Step 1.1 — Count the images that share a photograph

**Why.** The column `photo_id` says which original photograph each image was cut from. The first line counts
how many photographs there are. The rest makes the split most tutorials make, `train_test_split` on the
images, and counts how many validation images have a "sibling" in the training set.

**Do.** Run this cell:

```python
per_photo = files.groupby("photo_id").size()
print(f"images: {len(files)} | different photographs: {len(per_photo)} | photographs with several images: {(per_photo > 1).sum()}")

naive_train, naive_val = train_test_split(np.arange(len(files)), test_size=0.2, stratify=labels,
                                          random_state=RANDOM_STATE)
in_both = files["photo_id"].iloc[naive_val].isin(set(files["photo_id"].iloc[naive_train]))
print(f"split by image: {in_both.sum()} of the {len(naive_val)} validation images come from a photograph "
      f"that is also in the training set")
```

**You should see.**

```text
images: 800 | different photographs: 655 | photographs with several images: 107
split by image: 42 of the 160 validation images come from a photograph that is also in the training set
```

**Notice.** 800 images come from only 655 photographs: 107 photographs appear several times. With an
ordinary split, about one validation image in four has a sibling in the training set. The network would
be validated partly on leaves it has, in effect, already seen. This is the leakage of Lab 1 in a new
form, and nothing in the code warns you.

### Step 1.2 — Split by photograph

**Why.** `StratifiedGroupKFold` cuts the images into five folds in such a way that all images of one
photograph (one *group*) stay in the same fold, and each fold keeps the four classes in equal numbers.
We take one fold as the **test set**, one as the **validation set**, and the remaining three for
training. The split is saved to a file, so that Lab 6 uses exactly the same one.

**Do.** Run this cell:

```python
part = np.full(len(files), "train", dtype=object)
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
for fold, (_, index) in enumerate(splitter.split(images, labels, groups=files["photo_id"])):
    if fold == 0:
        part[index] = "test"
    if fold == 1:
        part[index] = "validation"
files["part"] = part
files.to_csv(RESULTS / "lab5_split.csv", index=False)

X_train, y_train = images[part == "train"], labels[part == "train"]
X_val, y_val = images[part == "validation"], labels[part == "validation"]

print(files.groupby(["part", "label"]).size().unstack())
print("photographs that appear in more than one part:", (files.groupby("photo_id")["part"].nunique() > 1).sum())
```

**You should see.**

```text
label       common_rust  gray_leaf_spot  healthy  northern_leaf_blight
part                                                                  
test                 40              40       40                    40
train               120             120      120                   120
validation           40              40       40                    40
photographs that appear in more than one part: 0
```

**Notice.** 480 images for training, 160 for validation, 160 for testing, 40 or 120 of each class in each
part, and no photograph in two parts. As on Days 1 and 2, the test set is now closed. It is opened in
Lab 6. The validation set plays the role that cross-validation played before: a neural network takes too
long to train five times, so one fixed validation set is the usual practice. Remember from Lab 2 what
that costs: with 160 images, an accuracy can move by two or three points by chance alone.

---

## Part 2 — A first network and its curves

*about 25 minutes*

We now build a small CNN, train it for longer than is good for it, and read what happened. The network is
written as a function, with switches for the remedies of Part 4. All switches are off for now.

### Step 2.1 — Build the network

**Why.** The network is a stack of layers. Three times, a **convolution** layer looks for small patterns
(edges, spots, textures) and a **pooling** layer halves the image, so that the next convolution sees
larger structures. `Flatten` turns the result into one long row of numbers. A `Dense` layer of 64 units
combines them, and the last layer gives four numbers that add up to 1: the probabilities of the four
classes (`softmax`). `compile` chooses how to train: the optimiser Adam with its learning rate, and the
loss to minimise. These choices were the subject of video 5. The `if` lines, and the choice between two optimisers, are the switches for Part 4.
`set_random_seed` makes every network of this lab start from the same random weights, so that two runs
differ only in what we change on purpose.

**Do.** Run this cell:

```python
def build_cnn(dropout=0.0, augment=False, weight_decay=0.0, batch_norm=False, learning_rate=0.001):
    keras.utils.set_random_seed(RANDOM_STATE)                    # the same starting weights every time
    model = keras.Sequential([keras.Input(shape=(SIZE, SIZE, 3))])
    if augment:
        model.add(layers.RandomFlip("horizontal_and_vertical"))
        model.add(layers.RandomRotation(0.1))
        model.add(layers.RandomZoom(0.1))
    for filters in (16, 32, 64):                                 # three blocks: convolution, then pooling
        model.add(layers.Conv2D(filters, 3, padding="same"))
        if batch_norm:
            model.add(layers.BatchNormalization())
        model.add(layers.Activation("relu"))
        model.add(layers.MaxPooling2D())
    model.add(layers.Flatten())
    if dropout:
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(64, activation="relu"))
    if dropout:
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(len(classes), activation="softmax"))
    optimizer = (keras.optimizers.AdamW(learning_rate, weight_decay=weight_decay) if weight_decay
                 else keras.optimizers.Adam(learning_rate))
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


model = build_cnn()
for layer in model.layers:
    print(f"{layer.name:18s} {str(layer.output.shape):20s} {layer.count_params():>8,} weights")
print(f"total: {model.count_params():,} weights to learn from {len(X_train)} images")
```

**You should see.**

```text
conv2d             (None, 64, 64, 16)        448 weights
activation         (None, 64, 64, 16)          0 weights
max_pooling2d      (None, 32, 32, 16)          0 weights
conv2d_1           (None, 32, 32, 32)      4,640 weights
activation_1       (None, 32, 32, 32)          0 weights
max_pooling2d_1    (None, 16, 16, 32)          0 weights
conv2d_2           (None, 16, 16, 64)     18,496 weights
activation_2       (None, 16, 16, 64)          0 weights
max_pooling2d_2    (None, 8, 8, 64)            0 weights
flatten            (None, 4096)                0 weights
dense              (None, 64)            262,208 weights
dense_1            (None, 4)                 260 weights
total: 286,052 weights to learn from 480 images
```

**Notice.** Follow the shapes: the image shrinks from 64 × 64 to 32, 16 and 8, while the number of pattern
detectors grows from 16 to 64. Then look at the last line. The network has 286,052 weights, and 480
images to learn them from: about 600 weights per image. Almost all of them sit in one layer, the first
`Dense`. A model with far more parameters than examples *can* memorise its training data. Whether it
does is what the curves will show.

### Step 2.2 — Train it for 50 epochs

**Why.** `fit` trains the network. In one **epoch** it goes once through the 480 training images, 32 at a
time (a **batch**), and adjusts the weights after each batch: 15 adjustments per epoch. After every
epoch it measures loss and accuracy on the training images and on the validation images, and stores the
four numbers. `train` wraps this for the whole lab and returns the stored numbers as a table, one row
per epoch. Training 50 epochs takes about half a minute; a dot appears for each finished epoch.

**Do.** Run this cell:

```python
class Dots(keras.callbacks.Callback):
    """Print one dot per epoch, to show that the training is running."""
    def on_epoch_end(self, epoch, logs=None):
        print(".", end="", flush=True)


def train(model, epochs, callbacks=(), batch_size=32):
    """Train on the training images, measure on the validation images after every epoch."""
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
                        batch_size=batch_size, verbose=0, callbacks=[Dots(), *callbacks])
    print()
    return pd.DataFrame(history.history, index=range(1, len(history.history["loss"]) + 1)).rename_axis("epoch")


history_plain = train(model, epochs=50)
history_plain.iloc[[0, 4, 9, 19, 29, 49]].round(3)
```

**You should see.**

```text
..................................................
       accuracy   loss  val_accuracy  val_loss
epoch                                         
1         0.381  1.341         0.656     1.173
5         0.821  0.358         0.812     0.348
10        0.900  0.242         0.887     0.270
20        0.958  0.119         0.875     0.304
30        0.983  0.053         0.894     0.291
50        1.000  0.004         0.900     0.435
```

**Notice.** The table shows six of the 50 epochs. Read the columns `loss` and `val_loss` downwards. The
training loss falls all the way, to almost zero, and the training accuracy reaches 1.0: the network
classifies every training image correctly. The validation loss falls at first, and then **rises
again**. Four columns of numbers are hard to read. Plot them.

### Step 2.3 — Plot the curves and read them

**Why.** Two plots, always the same two: loss on the left, accuracy on the right, each with a dashed line
for the training images and a solid line for the validation images. `plot_history` will be used for
every run of this lab.

**Do.** Run this cell:

```python
def plot_history(history, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, name in zip(axes, ["loss", "accuracy"]):
        ax.plot(history.index, history[name], linestyle="--", label="training")
        ax.plot(history.index, history["val_" + name], label="validation")
        ax.set_xlabel("epoch")
        ax.set_title(name)
    axes[0].legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


plot_history(history_plain, "no remedy, 50 epochs")

best = history_plain["val_loss"].idxmin()
print(f"validation loss: lowest {history_plain.loc[best, 'val_loss']:.3f} in epoch {best}, "
      f"{history_plain['val_loss'].iloc[-1]:.3f} in epoch 50")
print(f"training loss in epoch 50: {history_plain['loss'].iloc[-1]:.3f}")
print(f"validation accuracy: {history_plain.loc[best, 'val_accuracy']:.3f} in epoch {best}, "
      f"{history_plain['val_accuracy'].iloc[-1]:.3f} in epoch 50")
```

**You should see.**

Two plots side by side, then three lines of text.

```text
validation loss: lowest 0.262 in epoch 13, 0.435 in epoch 50
training loss in epoch 50: 0.004
validation accuracy: 0.875 in epoch 13, 0.900 in epoch 50
```

![Output of step 2.3](img/lab5_2_3.png)

**Notice.** Read the **loss** plot in three phases. *Epochs 1 to about 10:* both lines fall together. The
network is learning things that hold for new images too. *Around epoch 13:* the validation loss reaches
its lowest point, 0.26. *After that:* the two lines part. The training loss goes on to 0.004, the
validation loss climbs back to 0.44. The network is now learning the training images by heart. This
widening gap is **overfitting**, and the moment the validation loss turns is where it begins. Now the
**accuracy** plot: the validation accuracy does not fall. It stays near 0.9 to the end. So is there no
problem? There is. The network makes about the same number of mistakes, but it makes them with more and
more confidence, and the loss punishes confident mistakes. Accuracy counts errors; loss also measures
how sure the model was. **Read the loss curve first.** Lab 6 looks at this over-confidence directly.

### Your turn 1

On Days 1 and 2 no score was read without a baseline. What is the baseline here? Calculate the
loss and the accuracy of a "model" that has learned nothing and gives every class the probability 1/4.
Compare with the first row of the table in Step 2.2.

*Hint.* The loss used here (cross-entropy) is minus the logarithm of the probability given to the correct
class: `-np.log(1 / 4)`. The accuracy of guessing among four equally frequent classes is 1/4.

*Answer: at the end of this guide.*

---

## Part 3 — Three ways in which training goes wrong

*about 20 minutes*

Overfitting is one of three patterns you must be able to recognise. The other two are training that goes too
slowly to get anywhere, and training that does not work at all. The setting that most often decides between
them is the **learning rate**: how far the weights move at each adjustment.

### Step 3.1 — Train with a learning rate that is too high, and one that is too low

**Why.** The same network is trained twice more for 20 epochs, with a learning rate 100 times larger than
the default and one 100 times smaller. For the default we reuse the first 20 epochs of Part 2. The plot
shows the three validation losses, and the dotted line is the baseline of Your turn 1.

**Do.** Run this cell:

```python
runs = {"0.001 (the default)": history_plain.head(20)}
for name, rate in [("0.1 (too high)", 0.1), ("0.00001 (too low)", 0.00001)]:
    print(f"learning rate {name} ", end="")
    runs[name] = train(build_cnn(learning_rate=rate), epochs=20)

for name, history in runs.items():
    plt.plot(history.index, history["val_loss"], label="learning rate " + name)
plt.axhline(np.log(4), linestyle=":", color="grey", label="a model that knows nothing")
plt.xlabel("epoch")
plt.ylabel("validation loss")
plt.ylim(0, 1.6)
plt.legend()
plt.show()

pd.DataFrame({name: {"training loss, epoch 1": history["loss"].iloc[0],
                     "training loss, epoch 20": history["loss"].iloc[-1],
                     "validation loss, epoch 20": history["val_loss"].iloc[-1],
                     "validation accuracy, epoch 20": history["val_accuracy"].iloc[-1]}
              for name, history in runs.items()}).T.round(3)
```

**You should see.**

Two lines of dots, a plot with three curves and a dotted line, then a table.

```text
learning rate 0.1 (too high) ....................
learning rate 0.00001 (too low) ....................
                     training loss, epoch 1  training loss, epoch 20  validation loss, epoch 20  validation accuracy, epoch 20
0.001 (the default)                   1.341                    0.119                      0.304                          0.875
0.1 (too high)                      702.354                    1.391                      1.387                          0.250
0.00001 (too low)                     1.387                    1.280                      1.276                          0.744
```

![Output of step 3.1](img/lab5_3_1.png)

**Notice.** Three curves, three stories. **0.001** falls quickly and levels off at about 0.3: healthy.
**0.00001** falls, but so slowly that after 20 epochs the loss is still about 1.28, barely under the
baseline. Nothing is broken; the steps are too small, and the training would need thousands of epochs.
**0.1** is the dangerous one. Look at its training loss in the first epoch: several hundred. The steps
were so large that the weights were thrown far away from any useful values. After that the loss sits at
exactly 1.39, the baseline, and the accuracy at 0.25: the network has collapsed into giving every image
the same answer, and it never recovers. In a plot this looks like a calm, flat line. It is the worst of
the three results.

### Reading training curves: a summary

| What you see | What it means | What to try |
|---|---|---|
| Training and validation loss fall together and are still falling at the end | still learning (stopped too early) | train longer |
| Both losses fall very slowly, or stay high and close together | **underfitting**: steps too small, or network too simple | higher learning rate, more epochs, a larger network |
| Training loss keeps falling, validation loss turns and rises | **overfitting** | early stopping, dropout, data augmentation, weight decay, more data |
| Loss jumps up and down from epoch to epoch | unstable: steps too large | lower learning rate, larger batch |
| Loss explodes, becomes `nan`, or sits exactly at the baseline | training has **failed** | much lower learning rate; check that the inputs are scaled |
| Validation loss lower than training loss from the start | not an error: dropout and augmentation make the training side harder | nothing |

Keep this table next to you for the rest of the lab.

### Your turn 2

The **batch size** is the other setting that changes how the weights move. Train the plain
network for 20 epochs with `batch_size=480`, so that each batch is the whole training set. Which of the
patterns in the table does the curve show, and why?

*Hint.* `train(build_cnn(), epochs=20, batch_size=480)`, then `plot_history(...)`. How many times are the
weights adjusted in one epoch when the batch holds all 480 images?

*Answer: at the end of this guide.*

---

## Part 4 — Remedies for overfitting

*about 30 minutes*

Back to the overfitting of Part 2. There are four families of remedies:

- **stop in time**: early stopping;
- **make memorising harder**: dropout, weight decay;
- **show more variety**: data augmentation;
- **get more data**: usually the best remedy, and usually not available.

We try three of them on the same network and compare the curves. Each run starts from the same weights, so
the differences come from the remedy alone.

### Step 4.1 — Early stopping: keep the best epoch

**Why.** `EarlyStopping` watches the validation loss during training. `patience=5` means: if the loss has not
improved for 5 epochs in a row, stop. `restore_best_weights=True` then puts the network back into the
state of its best epoch. Without that option you would keep the weights of the last epoch, five epochs
past the best one.

**Do.** Run this cell:

```python
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

model_stopped = build_cnn()
history_stopped = train(model_stopped, epochs=50, callbacks=[stop])

loss, accuracy = model_stopped.evaluate(X_val, y_val, verbose=0)
print(f"stopped after {len(history_stopped)} epochs; weights taken from epoch {stop.best_epoch + 1}")
print(f"validation loss {loss:.3f}, validation accuracy {accuracy:.3f}")
```

**You should see.**

```text
..................
stopped after 18 epochs; weights taken from epoch 13
validation loss 0.262, validation accuracy 0.875
```

**Notice.** The training stops by itself after 18 epochs and returns to epoch 13: validation loss 0.26, as
in Step 2.3, without the 32 epochs of useless training that followed. Early stopping costs nothing and
belongs in every training run. Notice what it does **not** do: it does not make the network better. It
only avoids making it worse. The best validation loss is still 0.26.

### Step 4.2 — Dropout: make memorising harder

**Why.** **Dropout** switches off a random half of the units of a layer (here: before and after the `Dense`
layer) at every adjustment, a different half each time. No unit can rely on a particular other unit
being there, so the network cannot build the fragile, very specific combinations that memorising needs.
Dropout is active only during training; for validation and prediction all units are used.

**Do.** Run this cell:

```python
history_dropout = train(build_cnn(dropout=0.5), epochs=50)
plot_history(history_dropout, "dropout 0.5")

best = history_dropout["val_loss"].idxmin()
print(f"validation loss: lowest {history_dropout.loc[best, 'val_loss']:.3f} in epoch {best}, "
      f"{history_dropout['val_loss'].iloc[-1]:.3f} in epoch 50")
print(f"training loss in epoch 50: {history_dropout['loss'].iloc[-1]:.3f}")
```

**You should see.**

Two plots side by side, then two lines of text.

```text
..................................................
validation loss: lowest 0.156 in epoch 37, 0.203 in epoch 50
training loss in epoch 50: 0.085
```

![Output of step 4.2](img/lab5_4_2.png)

**Notice.** Compare with the plot of Step 2.3. The training loss no longer runs to zero: it ends near 0.09.
The validation loss goes lower than before, to about 0.16 in place of 0.26, and stays low for much
longer. Its best epoch moves from 13 to 37 here; on another computer it may be later still, even the
very last epoch. The gap between the two lines is still there at the end, but it opens late and
slowly. You may also see the validation line *below* the training line in the
early epochs: that is the last row of the summary table, and not an error.

### Step 4.3 — Data augmentation: show more variety

**Why.** **Data augmentation** changes each training image a little, at random, every time the network sees
it: here it may be flipped, turned by up to 36 degrees, and zoomed by up to 10%. A leaf with rust is
still a leaf with rust when the photograph is turned. The network never sees exactly the same image
twice, so there is nothing fixed to memorise. The first lines show one training image and five of its
random variants. Like dropout, augmentation is active during training only; the validation images are
never changed. In `build_cnn`, `augment=True` puts the same three layers at the front of the network.

**Do.** Run this cell:

```python
augmenter = keras.Sequential([layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.1),
                              layers.RandomZoom(0.1)])
keras.utils.set_random_seed(RANDOM_STATE)
fig, axes = plt.subplots(1, 6, figsize=(10, 1.9))
axes[0].imshow(X_train[0])
axes[0].set_title("original", fontsize=9)
for ax in axes[1:]:
    ax.imshow(np.clip(augmenter(X_train[:1], training=True)[0].numpy(), 0, 1))
for ax in axes:
    ax.axis("off")
plt.show()

history_augment = train(build_cnn(augment=True), epochs=50)
best = history_augment["val_loss"].idxmin()
print(f"validation loss: lowest {history_augment.loc[best, 'val_loss']:.3f} in epoch {best}, "
      f"{history_augment['val_loss'].iloc[-1]:.3f} in epoch 50")
```

**You should see.**

A row of six small images (the original and five variants), a line of dots, then one line of text.

```text
..................................................
validation loss: lowest 0.180 in epoch 42, 0.229 in epoch 50
```

![Output of step 4.3](img/lab5_4_3.png)

**Notice.** The validation loss reaches about 0.18 (0.26 without any remedy) and its best epoch is late, in
the forties: the network was still improving when we stopped it. Augmentation costs time, since each epoch
takes a little longer and more epochs are needed. Which changes are allowed depends on the subject.
Turning a leaf is harmless. Turning a handwritten 6 makes it a 9. Choose the augmentations by asking
what could change in a new photograph without changing the answer.

### Step 4.4 — Compare the remedies

**Why.** All validation-loss curves in one plot, and one line per run in a table. `compare` reports, for
each run, the best epoch, the validation loss there and at the end, and the training loss at the end.

**Do.** Run this cell:

```python
def compare(runs):
    """One line per training run: where the validation loss was lowest, and what came after."""
    rows = {}
    for name, history in runs.items():
        best = history["val_loss"].idxmin()
        rows[name] = {"epochs": len(history), "best epoch": best,
                      "val loss at best": history.loc[best, "val_loss"],
                      "val loss at end": history["val_loss"].iloc[-1],
                      "val accuracy at best": history.loc[best, "val_accuracy"],
                      "train loss at end": history["loss"].iloc[-1]}
    return pd.DataFrame.from_dict(rows, orient="index").round(3)


remedies = {"no remedy": history_plain, "early stopping": history_stopped,
            "dropout 0.5": history_dropout, "augmentation": history_augment}

for name, history in remedies.items():
    plt.plot(history.index, history["val_loss"], label=name)
plt.xlabel("epoch")
plt.ylabel("validation loss")
plt.ylim(0, 0.8)
plt.legend()
plt.show()

compare(remedies)
```

**You should see.**

A plot with four curves, then a table with four rows.

```text
                epochs  best epoch  val loss at best  val loss at end  val accuracy at best  train loss at end
no remedy           50          13             0.262            0.435                 0.875              0.004
early stopping      18          13             0.262            0.295                 0.875              0.145
dropout 0.5         50          37             0.156            0.203                 0.919              0.085
augmentation        50          42             0.180            0.229                 0.894              0.160
```

![Output of step 4.4](img/lab5_4_4.png)

**Notice.** In the plot, "no remedy" turns upwards after epoch 13; "early stopping" is the same curve, cut
off (it lies under the first one); dropout and augmentation go lower and, with some wobbles, stay
lower. In the table, compare `val loss at best` (0.26,
0.26, 0.16, 0.18) and the last column: the further the training loss is from zero, the less the network
has memorised. Dropout and augmentation are close to each other, and on another computer their order
may be reversed; what does not change is that both are clearly below the first two lines. Be careful with the accuracy column. The four values lie between 0.87 and 0.92, and with
160 validation images a difference of 0.03 is five images. The loss tells the remedies apart; the
accuracy, on a validation set of this size, hardly does.

### Your turn 3

What happens if early stopping is too impatient? Train the plain network with `patience=1`. After
how many epochs does it stop, and what validation loss does it keep?

*Hint.* Create a new `EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)`, pass it to
`train(build_cnn(), epochs=50, callbacks=[...])`, and print the length of the history, `best_epoch + 1`
and the validation loss of that epoch.

*Answer: at the end of this guide.*

### Your turn 4

**Weight decay** is a relative of the remedy you know from Day 2: like a small `C` in logistic
regression, it pulls all weights towards zero. Train `build_cnn(weight_decay=0.01)` for 50 epochs, add
the run to `remedies` under the name `"weight decay 0.01"`, and show `compare(remedies)`. Did it help?

*Hint.* `history_decay = train(build_cnn(weight_decay=0.01), epochs=50)`, then
`remedies["weight decay 0.01"] = history_decay` and `compare(remedies)`.

*Answer: at the end of this guide.*

### Your turn 5

*(If you have time.)* **Batch normalisation** is often listed among the remedies for overfitting.
Train `build_cnn(batch_norm=True)` for 50 epochs, plot its history, and decide for yourself: does it
reduce the overfitting?

*Hint.* `history_bn = train(build_cnn(batch_norm=True), epochs=50)`, then `plot_history(history_bn, "batch normalisation")`.
Compare the training loss at the end, and the gap between the two lines, with Step 2.3.

*Answer: at the end of this guide.*

---

## Part 5 — Train the final network and save it

*about 10 minutes*

Dropout and augmentation both helped, and they work in different ways, so they can be combined. Early stopping
costs nothing. The final network of this lab uses all three.

### Step 5.1 — Combine the remedies

**Why.** Augmentation together with a milder dropout (0.3, since the two remedies add up), and early stopping
with a patience of 8 in a training that may run for up to 80 epochs. We do not have to guess the right
number of epochs any more: early stopping finds it.

**Do.** Run this cell:

```python
final = build_cnn(dropout=0.3, augment=True)
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
history_final = train(final, epochs=80, callbacks=[stop])

plot_history(history_final, "augmentation, dropout 0.3, early stopping")
loss, accuracy = final.evaluate(X_val, y_val, verbose=0)
print(f"stopped after {len(history_final)} epochs; weights taken from epoch {stop.best_epoch + 1}")
print(f"validation loss {loss:.3f}, validation accuracy {accuracy:.3f}")
```

**You should see.**

A line of dots, two plots side by side, then two lines of text.

```text
.......................................................
stopped after 55 epochs; weights taken from epoch 47
validation loss 0.184, validation accuracy 0.913
```

![Output of step 5.1](img/lab5_5_1.png)

**Notice.** The two loss lines now stay close together for the whole training: the picture of a network that
is learning and not memorising. The training stops by itself, after 55 epochs here, and returns to
its best epoch, 47, with a validation loss of about 0.18 and an accuracy of about 0.91. On another
computer it may stop ten or fifteen epochs earlier or later, with a validation loss between 0.18 and
0.20. Compare with where we started: the
same architecture, trained without care, had a validation loss of 0.44 at the end. We changed nothing
in the network's layers. We changed how it was trained, and we knew what to change because we read the
curves.

### The same notebook on two computers

This is what the note in Part 0 looks like in practice. The first column is the computer on which this guide
was produced (Linux). The second is a Windows 10 laptop on which the same notebook, with the same data, the
same versions and the same random seed, was run by the trainer.

| Step | Computer A | Computer B |
|---|---|---|
| 2.3 no remedy: lowest validation loss | 0.262 in epoch 13 | 0.257 in epoch 13 |
| 2.3 no remedy: validation loss in epoch 50 | 0.435 | 0.424 |
| 3.1 learning rate 0.1: training loss in epoch 1 | 702.354 | 702.355 |
| 4.1 early stopping | stopped after 18 epochs, kept epoch 13 | stopped after 18 epochs, kept epoch 13 |
| 4.2 dropout: lowest validation loss | 0.156 in epoch 37 | 0.169 in epoch 50 |
| 4.3 augmentation: lowest validation loss | 0.180 in epoch 42 | 0.171 in epoch 47 |
| 5.1 final network | stopped after 55 epochs, kept epoch 47; loss 0.184, accuracy 0.913 | stopped after 41 epochs, kept epoch 33; loss 0.200, accuracy 0.913 |

Read the table as you would read any result of this week. In the first epochs the two computers agree to
the third decimal. The differences grow with the length of the training, and they are largest where the
training itself contains chance: dropout and augmentation. A "best epoch" can move by ten epochs or more,
because the validation loss is nearly flat there and a tiny difference decides where its lowest point falls.
**No conclusion changes**: the plain network overfits after epoch 13, the learning rate 0.1 destroys the
training, dropout and augmentation both lower the validation loss clearly, and the final network reaches an
accuracy of 0.91 on both computers. When you teach this lab, expect every laptop in the room to show
slightly different numbers, and use it: a result that survives a change of computer is a result. One that
does not was noise.

### Step 5.2 — Save the network

**Why.** `save` writes the whole network to one file: its layers, its weights and its training settings. The
extension `.keras` is the current format of Keras; Day 4 says more about formats. The second line also
saves the network of Part 2, the one that was trained for 50 epochs without any remedy: Lab 6 compares
the two. The last lines load
the file again and check that the copy predicts exactly what the original does. A saved model that has
not been reloaded and tested is not yet a saved model.

**Do.** Run this cell:

```python
final.save(RESULTS / "lab5_my_cnn.keras")
model.save(RESULTS / "lab5_my_cnn_overfitted.keras")         # the network of Part 2, after its 50 epochs
history_final.to_csv(RESULTS / "lab5_my_history.csv")

reloaded = keras.saving.load_model(RESULTS / "lab5_my_cnn.keras")
same = np.allclose(final.predict(X_val, verbose=0), reloaded.predict(X_val, verbose=0))
print("saved:", sorted(path.name for path in RESULTS.glob("lab5_my_*")))
print("the reloaded network gives the same predictions:", same)
```

**You should see.**

```text
saved: ['lab5_my_cnn.keras', 'lab5_my_cnn_overfitted.keras', 'lab5_my_history.csv']
the reloaded network gives the same predictions: True
```

**Notice.** Your networks are in `results/lab5_my_cnn.keras` and `results/lab5_my_cnn_overfitted.keras`. The
folder also contains `lab5_cnn.keras` and `lab5_cnn_overfitted.keras`: the same two networks, trained
with this notebook on the trainer's computer. **Lab 6 uses those files**, so that everybody in the room
analyses exactly the same models and sees the same pictures. The test set of 160
images has not been used. It is opened in Lab 6.

### Your turn 6

*(If you have time.)* Does a neural network do better than Day 2's logistic regression on the
**student table**? Prepare the student data as on Day 2, keep a quarter of the training set for
validation, and train a small network with two `Dense` layers of 32 units for 100 epochs. Read its
curves. Then compare its validation ROC-AUC with that of the tuned logistic regression on the same
validation students.

*Hint.* This exercise is longer; the complete code is in the solutions. The steps: load `student_clean.csv`
and make the split of Day 2; split the training part again with `train_test_split(..., test_size=0.25)`;
fit the `ColumnTransformer` of Day 2 on the inner training part (use `OneHotEncoder(sparse_output=False)`)
and transform both parts; build `keras.Sequential([keras.Input((56,)), layers.Dense(32, activation="relu"),
layers.Dense(32, activation="relu"), layers.Dense(1, activation="sigmoid")])`, compile it with
`loss="binary_crossentropy"` and `metrics=[keras.metrics.AUC(name="auc")]`, and fit it with
`validation_data`.

*Answer: at the end of this guide.*

---

## What you did

1. **Loaded** 800 photographs as numbers and looked at them, backgrounds included.
2. **Split by photograph**, so that no validation or test image has a sibling in the training set.
3. **Built** a small CNN and counted its weights: 286,052 for 480 images.
4. **Read its training curves**: learning, the turning point, overfitting; and saw why the loss shows
   what the accuracy hides.
5. **Recognised failed training**: a learning rate too high (the loss stuck at the baseline) and too low
   (hardly moving).
6. **Tried remedies** and compared them by their curves: early stopping, dropout, augmentation.
7. **Trained and saved** a final network, and checked that the saved file works.

Five rules to take away:

- Split images by what they were made from: photograph, patient, field, day. Not by file.
- Plot the curves of every training run. Read the loss first, the accuracy second.
- Know the baseline loss, the logarithm of the number of classes. A curve that stays there has failed.
- Use early stopping always. Add other remedies one at a time, each for a reason, and check in the
  curves that it did what it was added for.
- A remedy is a hypothesis. Report the ones that did not help.

**Check your understanding** (discuss with your neighbour):

1. A student shows a training accuracy of 99% and a validation accuracy of 71%. What do you ask to see,
   and what do you suggest?
2. A loss curve is a flat line at 2.30 for a problem with ten classes. What has happened? (The natural
   logarithm of 10 is 2.30.)
3. Validation loss is rising, validation accuracy is constant. Is the model getting worse?
4. A dataset of X-ray images contains several images of each patient. How do you split it?
5. With dropout, the validation loss is lower than the training loss in the first epochs. Is that a bug?

---

## Answers to the Your-turn exercises

### Your turn 1

```python
print(f"loss of a model that knows nothing: {-np.log(1 / 4):.3f}")
print(f"accuracy of a model that knows nothing: {1 / 4:.2f}")
print(f"our network after one epoch: loss {history_plain['loss'].iloc[0]:.3f}, "
      f"validation loss {history_plain['val_loss'].iloc[0]:.3f}")
```

Output:

```text
loss of a model that knows nothing: 1.386
accuracy of a model that knows nothing: 0.25
our network after one epoch: loss 1.341, validation loss 1.173
```

The baseline loss is 1.386 (the natural logarithm of 4) and the baseline accuracy is 0.25. During
its first epoch our network had an average training loss of about 1.34, hardly below the baseline: it
started from random weights, knowing nothing. Remember the number 1.386. A loss curve that stays there
means that the network is not learning at all, and you will meet exactly that in Part 3. For any
classification problem with k balanced classes, the number to remember is the logarithm of k.

### Your turn 2

```python
history_big_batch = train(build_cnn(), epochs=20, batch_size=480)
plot_history(history_big_batch, "batch size 480")
print(f"validation loss after 20 epochs: {history_big_batch['val_loss'].iloc[-1]:.3f}  "
      f"(batch size 32: {history_plain['val_loss'].iloc[19]:.3f})")
```

Output:

```text
....................
validation loss after 20 epochs: 0.469  (batch size 32: 0.304)
```

![Output of exercise 2](img/lab5_E2.png)

The curve shows the first pattern of the table: both losses fall together, steadily, and are
still falling after 20 epochs, at about 0.47 where the batch size 32 had reached 0.30. Nothing is wrong
with the network. With 480 images per batch the weights are adjusted **once** per epoch; with 32 per
batch, 15 times. Twenty epochs are 20 adjustments in one case and 300 in the other. So "the number of
epochs" means little by itself: what counts is the number of adjustments and their size. This is why
batch size and learning rate are usually tuned together, and why a student who changes the batch size
"to make it faster" often finds that the model got worse.

### Your turn 3

```python
impatient = keras.callbacks.EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)
history_impatient = train(build_cnn(), epochs=50, callbacks=[impatient])

print(f"stopped after {len(history_impatient)} epochs; weights taken from epoch {impatient.best_epoch + 1}")
print(f"validation loss kept: {history_impatient['val_loss'].min():.3f}  (with patience 5: {history_stopped['val_loss'].min():.3f})")
```

Output:

```text
....
stopped after 4 epochs; weights taken from epoch 3
validation loss kept: 0.387  (with patience 5: 0.262)
```

It stops after 4 epochs and keeps epoch 3, with a validation loss of about 0.39 where patience 5
reached 0.26. The validation loss does not fall smoothly. It wobbles from one epoch to the next, because
it is measured on only 160 images and because each epoch adjusts the weights in a slightly different
order. One epoch without improvement is not a trend. The patience must be longer than these wobbles;
5 to 10 epochs is a common choice, and noisy curves need more.

### Your turn 4

```python
history_decay = train(build_cnn(weight_decay=0.01), epochs=50)
remedies["weight decay 0.01"] = history_decay
print(compare(remedies))
```

Output:

```text
..................................................
                   epochs  best epoch  val loss at best  val loss at end  val accuracy at best  train loss at end
no remedy              50          13             0.262            0.435                 0.875              0.004
early stopping         18          13             0.262            0.295                 0.875              0.145
dropout 0.5            50          37             0.156            0.203                 0.919              0.085
augmentation           50          42             0.180            0.229                 0.894              0.160
weight decay 0.01      50          20             0.225            0.464                 0.894              0.005
```

Hardly. The lowest validation loss is a little lower than without any remedy (0.23 against 0.26),
a difference that a second run could easily reverse. And the shape of the curve has not changed: the
training loss still ends at practically zero, and the validation loss still climbs, to 0.46. With this
strength, weight decay did not stop this network from memorising. A much stronger decay might; finding
out would be a hyperparameter search, as on Day 2. The lesson is the one of Lab 4: a remedy is a
hypothesis. Dropout and augmentation helped on this problem, weight decay at this strength did not, and
on another problem it may be the other way round. You find out by reading the curves, and you report
what did not work too. (In `build_cnn`, weight decay is applied by the optimiser, `AdamW`. The older way
is an L2 penalty added to the loss of each layer, `kernel_regularizer`; the two are closely related.)

### Your turn 5

```python
history_bn = train(build_cnn(batch_norm=True), epochs=50)
plot_history(history_bn, "batch normalisation")
print(compare({"no remedy": history_plain, "batch normalisation": history_bn}))
```

Output:

```text
..................................................
                     epochs  best epoch  val loss at best  val loss at end  val accuracy at best  train loss at end
no remedy                50          13             0.262            0.435                 0.875              0.004
batch normalisation      50          50             0.285            0.285                 0.894              0.001
```

![Output of exercise 5](img/lab5_E5.png)

No. With batch normalisation the training loss ends at practically zero, as before, and the
validation loss (0.29 at its best) is no lower than without it (0.26). Batch normalisation rescales the values that flow
between the layers. That makes training **faster and more stable**, and it lets deep networks train at
all; this is why it is in almost every modern architecture. But it is a remedy for slow or unstable
training (the second and fourth rows of the summary table), not for overfitting. It is worth knowing
which problem a technique solves. Students tend to add every technique they have heard of; teach them
to add one for a reason, and to check in the curves that it did what it was added for.

### Your turn 6

```python
import json
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

clean = pd.read_csv(DATA / "student" / "student_clean.csv")
table = clean.drop(columns=["G1", "G2", "G3", "passed"])
table_train, table_test, passed_train, passed_test = train_test_split(
    table, clean["passed"], test_size=0.2, stratify=clean["passed"], random_state=RANDOM_STATE)       # as on Days 1 and 2
inner_train, inner_val, risk_train, risk_val = train_test_split(
    table_train, (1 - passed_train).to_numpy(), test_size=0.25, stratify=1 - passed_train, random_state=RANDOM_STATE)

prepare = ColumnTransformer([
    ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
     inner_train.select_dtypes(include="number").columns.tolist()),
    ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
     inner_train.select_dtypes(exclude="number").columns.tolist())])
A_train = prepare.fit_transform(inner_train).astype("float32")
A_val = prepare.transform(inner_val).astype("float32")

keras.utils.set_random_seed(RANDOM_STATE)
mlp = keras.Sequential([keras.Input((A_train.shape[1],)), layers.Dense(32, activation="relu"),
                        layers.Dense(32, activation="relu"), layers.Dense(1, activation="sigmoid")])
mlp.compile(optimizer="adam", loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
fitted = mlp.fit(A_train, risk_train, validation_data=(A_val, risk_val), epochs=100, batch_size=32, verbose=0)
history_mlp = pd.DataFrame(fitted.history, index=range(1, 101))

plt.plot(history_mlp.index, history_mlp["loss"], linestyle="--", label="training")
plt.plot(history_mlp.index, history_mlp["val_loss"], label="validation")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.show()

saved = json.loads((RESULTS / "lab3_best_params.json").read_text())
logistic = LogisticRegression(random_state=RANDOM_STATE, **saved["logistic regression"]).fit(A_train, risk_train)
best = history_mlp["val_loss"].idxmin()
print(f"network: {mlp.count_params():,} weights, {len(A_train)} students to learn from")
print(f"network: lowest validation loss in epoch {best}; training loss in epoch 100: {history_mlp['loss'].iloc[-1]:.3f}, "
      f"validation loss in epoch 100: {history_mlp['val_loss'].iloc[-1]:.3f}")
print(f"validation ROC-AUC: network at its best epoch {history_mlp.loc[best, 'val_auc']:.2f}, "
      f"tuned logistic regression {roc_auc_score(risk_val, logistic.predict_proba(A_val)[:, 1]):.2f}")
```

Output:

```text
network: 2,913 weights, 389 students to learn from
network: lowest validation loss in epoch 9; training loss in epoch 100: 0.003, validation loss in epoch 100: 0.715
validation ROC-AUC: network at its best epoch 0.78, tuned logistic regression 0.83
```

![Output of exercise 6](img/lab5_E6.png)

The curves show the overfitting of Part 2 in a purer form. The training loss goes to zero: the
network, with 2,913 weights and 389 students, has learned the training students by heart. The validation
loss is lowest within the first ten epochs and then climbs far above its starting point. Even at its
best epoch, the network's validation ROC-AUC (0.78) stays below that of the tuned logistic regression
(0.83) on the same students. With dropout, or with a much smaller network, it comes close to the
logistic regression, but it does not clearly pass it.
This is the usual result on small tables, and the reason for the advice in video 1: on a table of a few
hundred rows, start with simple models and tree ensembles. Neural networks earn their place on images,
sound and text, where the patterns are in the arrangement of the raw values, and on very large
tables.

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

Students can usually write the code that trains a network; tutorials give it to them. What they cannot
do is say what happened during the training. They look at the last accuracy, and if it is low they
change something at random. This lab replaces that with a habit: plot, read, name the pattern, choose
the remedy that fits it.

**Mistakes you will see, and what to say**

| What students do | Why they do it | What works |
|---|---|---|
| Report only the final accuracy | It is the last line that Keras prints. | Require the two plots for every run. No plot, no result. |
| Report the training accuracy | It is the higher one. | Step 2.2: training accuracy 1.0, and the validation loss rising. Ask which number describes new images. |
| Train for a fixed number of epochs taken from a tutorial | They have no way of choosing. | Early stopping (Step 4.1): the data choose. |
| Read a flat loss as "converged" | Flat looks like finished. | Your turn 1: always compare with the baseline loss. Flat at the logarithm of the number of classes is failure. |
| Add dropout, batch normalisation and weight decay all at once | Each is "good practice". | One change at a time, from the same starting weights. Your turns 4 and 5: two of the famous techniques do not help here. |
| Split images at random | `train_test_split` is what they know. | Step 1.1: count the siblings. Ask what "a new image" will mean when the model is used. |
| Compare runs that started from different random weights | They do not know that the starting point matters. | `set_random_seed` inside `build_cnn`. Have them remove it once and train twice. |
| Apply augmentation to validation images | They augment the arrays before splitting. | Augmentation as layers inside the model: Keras then applies it during training only. |

**Running the lab with a class**

- Numbers will differ a little between laptops (see the note in Part 0). Say so at the start, and turn
  it into a point: ask two participants with different numbers whether their *conclusions* differ.
- Each training run takes between 10 and 40 seconds. That is the right length for one question to the
  room. For Step 2.2: "what do you expect the validation loss to do after epoch 20?"
- Before showing the plot of Step 2.3, have participants sketch the two loss curves from the table of
  Step 2.2. Those who can draw it from six rows have understood it.
- In Step 3.1, hide the legend and ask which curve belongs to which learning rate. Most will take the
  flat line of 0.1 for the best one, because it is the calmest.
- Your turns 4 and 5 give results that contradict what many participants were taught. Give them time.
  The point is not that weight decay and batch normalisation are bad; it is that every technique
  answers a particular problem.
- Your turn 6 (the network on the student table) takes about 15 minutes. It connects the two halves
  of the week, and is a good task for those who finish early.
- On a very slow laptop, set `SIZE = 32` in Step 0.2. Everything runs four times faster, and the
  curves keep their shapes.

**An assessment idea.** Give students four pairs of training curves without any code: an overfitting
run, a learning rate that is too low, a collapsed run, and a healthy one that was stopped too early.
For each, ask for one sentence that names the pattern, the evidence in the plot, and the first thing
they would change. Then give them the notebook that produced one of the plots and ask them to make the
change and show the new curves. This tests reading before coding, which is the order in which the
skill is used.

**Link to the rest of the week.** Lab 6 opens the test set for this network, looks at its mistakes and
its confidence, and asks with Grad-CAM what it looks at: the leaf or the background. Day 4 comes back
to the file formats (`.keras`, `.h5`) when models are saved for deployment.
