---
noteId: "8e9e8550fa0511f1947d87be7834a9d9"
tags: []

---

# Lab 9 — An image model on the web: step-by-step guide

Day 4, extension · about 90 minutes · notebook: `Lab9_an_image_model_on_the_web.ipynb`

**Goal.** Put an image model where people can use it. Take the leaf network of Lab 6b and deploy it three times:
as a web page on your own computer, on the same computer with a tunnel that makes the page reachable from
the internet, and on Google Colab with a public address. See what a photograph from a telephone needs
before a network can read it, and what each of the three ways opens, costs and forgets.

**Before you start.** Lab 7 (a service, a request, a status code) and the file `lab6b_cnn.keras` in the folder
`results` (it is included ready-made). Part 3 needs the internet and one small program, `cloudflared`; Part 4 needs
the internet and a Google account. Parts 0 to 2 need neither.

**What this lab produces.** A web page, served by your laptop, on which anybody you give the address to can
photograph a maize leaf and read the answer of your network. The file `lab9_my_phone_photo.jpg` in the folder
`results`.

## How to use this guide

1. Open `/Users/longin/ML-ToT/labs/Lab9_an_image_model_on_the_web.ipynb` in your editor (VS Code or Cursor) and, at the top right of the notebook,
   choose the kernel **dataanalysis (3.13.1)**. Or, in a terminal:
   ```
   /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
   cd /Users/longin/ML-ToT
   jupyter lab
   ```
   and in JupyterLab double-click `labs`, then `Lab9_an_image_model_on_the_web.ipynb`.
2. Work through the notebook from top to bottom. For every step: read the text, click the grey
   code cell, press **Shift + Enter**, and compare what appears with **You should see** in this guide.

Each step below gives the code (the same as in the notebook), **Why** you run it, what **You should
see**, and what to **Notice**. Small differences in the last decimal place are normal. A different
number, a missing table or a red error message is not: see *If something goes wrong* at the end.

The **Your turn** boxes are short exercises. They do not block you: the notebook runs to the end
even if you skip them. Their answers are at the end of this guide.

**About Parts 3 and 4.** They use services of other companies (Cloudflare, Google Colab, Gradio). These
change without notice, and what they print is not under our control. For those steps this guide describes
what you should see in words; it does not show a copy of the screen.

## Contents

- Part 0 — Set up (5 min)
- Part 1 — From a photograph to an answer (15 min)
- Part 2 — The network behind a page, on your own computer (20 min)
- Part 3 — Your own laptop on the internet: a tunnel (15 min)
- Part 4 — The same network on Google Colab, with a public address (20 min)
- Part 5 — Which one, when? And stop everything (10 min)
- Answers to the Your-turn exercises
- If something goes wrong
- Teaching this lab to your own students

---

## Part 0 — Set up

*about 5 minutes*

Lab 7 put a model for a table behind a web address, and Lab 8 gave it a page and a place in a school's
network. Today's model is of another kind: it takes a **photograph**. And its users are of another kind
too: they stand in a field with a telephone.

The network is the repaired leaf classifier of Lab 6b, `lab6b_cnn.keras`. You deploy it three times.

| | Where the network runs | Who can reach it | Needs the internet |
|---|---|---|---|
| Part 2 | your laptop | your laptop; with one option, the room | no |
| Part 3 | your laptop, behind a tunnel | everybody who has the address | yes |
| Part 4 | a computer of Google (Colab) | everybody who has the address | yes |

**The windows of this lab.**

| Window | What it is | What you do there |
|---|---|---|
| 1 | JupyterLab, with this notebook | run cells |
| 2 | the **page window**: a terminal in `/Users/longin/ML-ToT/leaf_page` | runs the leaf page, from Part 2 on |
| 3 | a web browser | look at the page; in Part 4, work in Google Colab |
| 4 | the **tunnel window**: a second terminal | runs the tunnel, in Part 3 only |

By default the notebook **starts and stops the leaf page itself**, so *Kernel → Restart Kernel and Run All Cells…* works from the first cell to the last. Only the two public parts need you: Part 3 (the tunnel) and Part 4 (Colab) wait for an address that you paste, and print a short message until you do. To start the page by hand instead, as the steps below describe, change `"1"` to `"0"` in the `LAB9_AUTOSTART` line of Step 0.1. The page needs port 8010 to itself.

> **The network of Lab 6b.** This folder has no `results/lab6b_cnn.keras` and no Lab 6b notebook. Until you have the file, the notebook uses the network of Lab 5 (`lab5_cnn.keras`, same input and same four answers) and prints a note. The page does the same, through the variable `LEAF_MODEL`. Every number that this guide quotes for Lab 6b (the fingerprint `0.0128 0.0000 0.9867 0.0004`, accuracy 0.844, `common_rust 0.875`) then comes out different. The steps are the same, and the Lab 5 network is less careful about things that are not leaves.

### Step 0.1 — Import the libraries and find the folders

**Why.** The libraries of Lab 7 and those of Day 3. Two folders are new: `leaf_page` holds the program of the page,
and `colab` a notebook for Part 4. `leaf_tools` does for this lab what `lab_tools` did in Lab 7: it checks
that the page is running.

**Do.** Run this cell:

```python
import io
import os
import sys
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"        # keep TensorFlow's start-up messages quiet

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps

pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 70)
plt.rcParams["figure.dpi"] = 110

DATA = Path.cwd().parent / "data"
RESULTS = Path.cwd().parent / "results"
LEAF = Path.cwd().parent / "leaf_page"
COLAB = Path.cwd().parent / "colab"

# The network of Lab 6b. This folder has no lab6b_cnn.keras, so the network of Lab 5 (same input, same four answers) stands in
# for it, and says so. The page of Part 2 loads the same file. Numbers then differ from the guide.
NETWORK = RESULTS / "lab6b_cnn.keras"
if not NETWORK.exists():
    NETWORK = RESULTS / "lab5_cnn.keras"
    os.environ["LEAF_MODEL"] = str(NETWORK)
    print("NOTE: lab6b_cnn.keras is missing; the network of Lab 5 stands in for it. Numbers differ from the guide.")
os.environ.setdefault("LAB9_AUTOSTART", "1")      # the notebook starts and stops the page itself, so Run All works

sys.path.insert(0, str(LEAF))
from leaf_tools import PAGE, page_running, stop_page, use_page

print("Network found:             ", NETWORK.name, NETWORK.exists())
print("Program of the page found:", (LEAF / "leaf_page.py").exists())
print("Notebook for Colab found: ", (COLAB / "leaf_demo_colab.ipynb").exists())
print("The page will be at:      ", PAGE)
```

**You should see.**

```text
Network of Lab 6b found:   True
Program of the page found: True
Notebook for Colab found:  True
The page will be at:       http://127.0.0.1:8010
```

**Notice.** Three times `True`. The address `http://127.0.0.1:8010` will come back all through the lab: `127.0.0.1` is
"this computer", and 8010 is the port of the leaf page. The risk service of Lab 7 used port 8000, so both
can run at the same time.

---

## Part 1 — From a photograph to an answer

*about 15 minutes*

The service of Lab 7 received 30 values and checked each of them against a contract. An image model
receives a file. Before any web address is involved, we need the path from that file to the 64 × 64
numbers the network was trained on. This path is where image deployments go wrong, and they go wrong
silently: no error, only wrong answers.

### Step 1.1 — Load the network, and take its fingerprint

**Why.** The network will soon run in three places: in this notebook, in a program on your laptop, and on a computer
of Google with another version of Keras. How will you know that it is the same network everywhere? Give it
one fixed input and keep the output. Four numbers are enough.

**Do.** Run this cell:

```python
CLASSES = ["common_rust", "gray_leaf_spot", "healthy", "northern_leaf_blight"]      # in the order of the labs
SIZE = 64

model = keras.saving.load_model(NETWORK, compile=False)

fixed_input = np.linspace(0, 1, SIZE * SIZE * 3, dtype="float32").reshape(1, SIZE, SIZE, 3)
fingerprint = model(fixed_input, training=False).numpy()[0]

print("Keras", keras.__version__)
print("output for the fixed input:", " ".join(f"{value:.4f}" for value in fingerprint))
```

**You should see.**

```text
Keras 3.15.1
output for the fixed input: 0.0128 0.0000 0.9867 0.0004
```

**Notice.** `0.0128 0.0000 0.9867 0.0004`. This is the fingerprint of `lab6b_cnn.keras`. Every place where the network
is loaded today prints it again, and you compare. It is the image model's version of Lab 7, Step 1.4, where
a new Python process had to give the risk 0.932.

### Step 1.2 — Make a photograph as a telephone sends it

**Why.** We have no telephone inside the notebook, so we build what one produces: a large, tall photograph of a
training leaf, stored the way telephones store it. A telephone held upright does not turn the pixels. It
writes them lying on their side and adds a small note to the file, the *orientation tag*, which says "turn
me before you show me".

**Do.** Run this cell:

```python
files = pd.read_csv(RESULTS / "lab5_split.csv")
validation = files[files["part"] == "validation"].reset_index(drop=True)
leaf_file = DATA / "maize_leaves" / validation["file"][0]

leaf = Image.open(leaf_file).resize((3000, 3000))                  # the leaf, as large as a telephone takes it
upright = Image.new("RGB", (3000, 4000), (40, 40, 40))             # a tall photograph: 3000 wide, 4000 high
upright.paste(leaf, (0, 500))
exif = upright.getexif()
exif[274] = 6                                                      # tag 274 is "Orientation"; 6 means: turn me a quarter turn
PHONE_PHOTO = RESULTS / "lab9_my_phone_photo.jpg"
upright.rotate(90, expand=True).save(PHONE_PHOTO, quality=90, exif=exif)       # stored lying on its side, as telephones do

stored = Image.open(PHONE_PHOTO)
print(f"file: {PHONE_PHOTO.name}, {PHONE_PHOTO.stat().st_size / 1e6:.1f} MB")
print("stored as:        ", stored.size, "pixels, orientation tag", stored.getexif().get(274))
print("a training image: ", Image.open(leaf_file).size, "pixels,", f"{leaf_file.stat().st_size / 1e3:.0f} kB")
print("the network takes:", (SIZE, SIZE), "pixels")

fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.3))
axes[0].imshow(stored)
axes[0].set_title("the file, as it is stored", fontsize=10)
axes[1].imshow(ImageOps.exif_transpose(stored))
axes[1].set_title("turned as the tag says", fontsize=10)
axes[2].imshow(Image.open(leaf_file))
axes[2].set_title("the training image", fontsize=10)
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()
```

**You should see.**

Four lines and three pictures:

```text
file: lab9_my_phone_photo.jpg, 0.5 MB
stored as:         (4000, 3000) pixels, orientation tag 6
a training image:  (128, 128) pixels, 6 kB
the network takes: (64, 64) pixels
```

![Output of step 1.2](img/lab9_1_2.png)

**Notice.** Three differences between what arrives and what the network knows. **Size**: 12 million pixels against
4096. **Shape**: a rectangle against a square. **Orientation**: the file lies on its side, and only the tag
6 says so. A program that ignores the tag gives the network a leaf turned by a quarter turn, and no error
appears anywhere. (A real telephone photograph has 2 to 6 MB. Ours has less because an enlarged small image
compresses well.)

### Step 1.3 — One function from any photograph to the input of the network

**Why.** `prepare` has four lines, one for each difference: turn the photograph as its tag says and make it RGB; cut
the largest square out of the centre; make it 64 × 64; divide by 255. The last two are exactly what Labs 5
to 6b did with the training images. Then the function is tested twice: on a training file it must give
what the labs gave, and on the telephone photograph it must give nearly the same.

**Do.** Run this cell:

```python
def prepare(photo):
    """A photograph of any size -> the 64 x 64 image with values 0 to 1 that the network expects."""
    photo = ImageOps.exif_transpose(photo).convert("RGB")           # upright, three colour channels
    side = min(photo.size)
    left, top = (photo.width - side) // 2, (photo.height - side) // 2
    square = photo.crop((left, top, left + side, top + side))       # the largest square in the centre
    return np.asarray(square.resize((SIZE, SIZE)), dtype="float32") / 255


as_in_the_labs = np.asarray(Image.open(leaf_file).convert("RGB").resize((SIZE, SIZE)), dtype="float32") / 255
from_training_file = prepare(Image.open(leaf_file))
from_telephone = prepare(Image.open(PHONE_PHOTO))

print("training image, prepared as in the labs and by prepare(): largest difference",
      f"{np.abs(from_training_file - as_in_the_labs).max():.3f}")
print("telephone photograph against the training image:          mean difference   ",
      f"{np.abs(from_telephone - as_in_the_labs).mean():.3f}")

for name, image in [("training image", as_in_the_labs), ("telephone photograph", from_telephone)]:
    chances = model(image[None], training=False).numpy()[0]
    print(f"{name:21s}", " ".join(f"{value:.3f}" for value in chances), "->", CLASSES[chances.argmax()])
```

**You should see.**

```text
training image, prepared as in the labs and by prepare(): largest difference 0.000
telephone photograph against the training image:          mean difference    0.001
training image        0.875 0.063 0.002 0.060 -> common_rust
telephone photograph  0.876 0.063 0.002 0.060 -> common_rust
```

**Notice.** For the training file the difference is 0.000: `prepare` is the preparation of the labs. For the telephone
photograph the answer is the same class with the same probabilities to two decimal places. The path from a
telephone file to the network is correct, and now we know it; we did not assume it.

This is the most important test of the lab. Whoever deploys an image model must be able to show that the
preparation in the service is the preparation of the training.

### Step 1.4 — From the bytes of a file to an answer with a rule

**Why.** A service does not receive a path on your disk. It receives **bytes**. `classify` takes the bytes of an image
file and returns a dictionary, ready to become JSON. It applies the rule of use of Lab 6b, Step 6.3: below a
confidence of 0.7, `sure` is `False` and the page will name no disease. The function is then run on all 160
validation files.

**Do.** Run this cell:

```python
THRESHOLD = 0.7


def classify(data):
    """The bytes of an image file -> the answer, as the page will give it."""
    image = prepare(Image.open(io.BytesIO(data)))
    chances = model(image[None], training=False).numpy()[0]
    best = int(chances.argmax())
    return {"sure": bool(chances[best] >= THRESHOLD), "best": CLASSES[best], "confidence": round(float(chances[best]), 3),
            "probabilities": {name: round(float(chance), 3) for name, chance in zip(CLASSES, chances)}}


print(classify(PHONE_PHOTO.read_bytes()), "\n")

answers = pd.DataFrame([classify((DATA / "maize_leaves" / name).read_bytes()) for name in validation["file"]])
right = answers["best"] == validation["label"]
print(f"160 validation files: accuracy {right.mean():.3f} | answers given: {answers['sure'].mean():.1%} | "
      f"right when it answers: {right[answers['sure']].mean():.1%}")
```

**You should see.**

```text
{'sure': True, 'best': 'common_rust', 'confidence': 0.876, 'probabilities': {'common_rust': 0.876, 'gray_leaf_spot': 0.063, 'healthy': 0.002, 'northern_leaf_blight': 0.06}} 

160 validation files: accuracy 0.844 | answers given: 70.0% | right when it answers: 94.6%
```

**Notice.** Accuracy 0.844: the figure of Lab 6b for the repaired network on the original validation images. With the
rule, an answer is given for 70% of the photographs, and 94.6% of these answers are right. The numbers of
the lab have survived the move into a function that takes bytes. This function is the heart of the page.

### Your turn 1

What does `classify` say about something that is not a leaf? Try a plain green rectangle, a plain grey one,
and a picture of coloured noise. For each, print whether the answer is "sure", the class and the confidence.

*Hint.* `Image.new("RGB", (800, 600), (70, 140, 60))` makes a green picture. To get bytes, save it into an
`io.BytesIO()` with `format="JPEG"` and take `.getvalue()`. Noise:
`Image.fromarray(np.random.default_rng(0).integers(0, 256, (600, 800, 3), dtype=np.uint8))`.

*Answer: at the end of this guide.*

### Your turn 2

The most common mistake when a model is moved into a service: the preparation is written a second time, and
one detail is lost. Write `prepare_wrongly`, a copy of `prepare` that forgets the division by 255, and
compute the accuracy on the 160 validation images with it. Print also the mean confidence and how often
each class is given.

*Hint.* Copy `prepare` and remove `/ 255`. Build the images with
`np.stack([prepare_wrongly(Image.open(DATA / "maize_leaves" / name)) for name in validation["file"]])`, give them
to `model(..., training=False).numpy()`, and compare `argmax(axis=1)` with `validation["label"]`.

*Answer: at the end of this guide.*

---

## Part 2 — The network behind a page, on your own computer

*about 20 minutes*

Now the service. In Lab 7 it answered programs; a page for people came in Lab 8, as a second program. Here
one small program does both: it serves a web page for people with telephones, and the page sends each
photograph to an address of the same program.

### The program of the page

Open `leaf_page.py` in the folder `leaf_page` (in the editor: open the folder `leaf_page` and click
the file). It is one file. Most of it you have just written: `prepare` and `classify` are there, almost
word for word. Around them is a service like those of Lab 7, with three addresses.

| Address | Method | What it does |
|---|---|---|
| `/` | GET | the web page itself: a button for the photograph, and a place for the answer |
| `/classify` | POST | takes the bytes of one image file, returns the answer as JSON |
| `/health` | GET | says which network is loaded |

This is the middle of the program:

```python
@app.post("/classify")
async def classify_photo(request: Request):
    """The body of the request is the image file itself (JPEG or PNG)."""
    data = bytearray()
    async for piece in request.stream():                            # stop reading as soon as it is too large
        data.extend(piece)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "The photograph is too large (more than 12 MB).")
    if not data:
        raise HTTPException(400, "No photograph was sent.")
    try:
        return await run_in_threadpool(classify, bytes(data))
    except ValueError as problem:
        raise HTTPException(400, str(problem))
```

Compare it with `app3_validated.py` of Lab 7. There the body of a request was JSON, and the contract said
which 30 fields it must have. Here the body is a file, and the contract has two lines: not larger than
12 MB, and readable as an image. A contract for an image cannot say more than that. It cannot say "must show
a maize leaf".

Two more things in the file are worth finding. The network is loaded **once**, when the program starts, as
the pipeline was in Lab 7. And the program writes nothing to the disk: a photograph is classified and
forgotten.

### Start the page

Open a terminal, the page window (window 2):

```
source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
cd /Users/longin/ML-ToT/leaf_page
python leaf_page.py
```

**Check the prompt** before the last line: it must start with `(.venv)` and show the folder name `leaf_page`. After some seconds
(TensorFlow is loading) you should see:

```text
network: lab6b_cnn.keras (loaded as it was saved), Keras 3.15.1
output for the fixed input: 0.0128 0.0000 0.9867 0.0004
expected:                   0.0128 0.0000 0.9867 0.0004   -> the same network

The page:            http://127.0.0.1:8010
Only this computer can open it. For the room, add --lan; for a public address, a tunnel (Lab 9, Part 3).
Stop with Ctrl + C.

INFO:     Started server process [577]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8010 (Press CTRL+C to quit)
```

The second and third line are the check of Step 1.1, done by the program itself every time it starts. If
it prints `DIFFERENT`, the page must not be used.

In the browser (window 3), open `http://127.0.0.1:8010`. Click **Take or choose a photograph**, go to
`/Users/longin/ML-ToT/data\maize_leaves\common_rust` and choose any file:

![The leaf page in the browser, after a photograph was chosen](img/lab9_page.png)

The answer, the four probabilities, and two pictures: your photograph, and the 64 × 64 image that the
network received. Now look at window 2. Every request has left a line:

```text
INFO:     127.0.0.1:34130 - "GET / HTTP/1.1" 200 OK
INFO:     127.0.0.1:34130 - "POST /classify HTTP/1.1" 200 OK
```

The first line is the browser asking for the page, the second is the photograph being sent. `200 OK`: the
status code of Lab 7.

### Step 2.1 — Check that the page is running

**Why.** From here on, the cells of the notebook talk to the program in window 2. This cell checks that it answers,
and asks `/health` which network it has loaded.

**Do.** Run this cell:

```python
use_page()
print(requests.get(PAGE + "/health").json())
```

**You should see.**

```text
the leaf page is answering at http://127.0.0.1:8010
{'service': 'Maize leaf page (teaching demonstration)', 'network': 'lab6b_cnn.keras', 'classes': ['common_rust', 'gray_leaf_spot', 'healthy', 'northern_leaf_blight'], 'threshold': 0.7, 'keras': '3.15.1'}
```

**Notice.** If you see an error here, read its last lines: they contain the commands for window 2. `/health` names the
network file, the four answers and the threshold: enough for somebody who operates the page to know what is
running.

### Step 2.2 — Send a photograph from Python

**Why.** The page sends a photograph with JavaScript. Any program can do the same: `requests.post(..., data=...)` puts
the bytes of the file into the body of the request. The answer of the page is compared with the answer of
`classify` in this notebook.

**Do.** Run this cell:

```python
answer = requests.post(PAGE + "/classify", data=leaf_file.read_bytes())
reply = answer.json()
picture = reply.pop("seen")

print("status code:", answer.status_code)
print("the page says:    ", reply)
print("the notebook says:", classify(leaf_file.read_bytes()))
print("and a picture:    ", picture[:36] + "...", f"({len(picture)} characters)")
```

**You should see.**

```text
status code: 200
the page says:     {'sure': True, 'best': 'common_rust', 'confidence': 0.875, 'threshold': 0.7, 'probabilities': {'common_rust': 0.875, 'gray_leaf_spot': 0.063, 'healthy': 0.002, 'northern_leaf_blight': 0.06}}
the notebook says: {'sure': True, 'best': 'common_rust', 'confidence': 0.875, 'probabilities': {'common_rust': 0.875, 'gray_leaf_spot': 0.063, 'healthy': 0.002, 'northern_leaf_blight': 0.06}}
and a picture:     data:image/png;base64,iVBORw0KGgoAAA... (9342 characters)
```

**Notice.** Status 200, and the same answer from the program in window 2 and from the notebook: common rust, 0.875. Two
processes, one network. The service returns one thing more, `seen`: the 64 × 64 image as a PNG file,
written as text so that it fits into JSON. The page shows it next to the photograph.

### Step 2.3 — Send it what it should refuse

**Why.** Lab 7, Step 3.3 sent six wrong inputs to a service without a contract, and it accepted five of them. This
service has its two-line contract. Five things are sent: nothing, a sentence, a Python program, 13 MB of
zeros, and the telephone photograph of Step 1.2.

**Do.** Run this cell:

```python
to_send = {"nothing at all": b"",
           "a sentence": "This is a healthy leaf, believe me.".encode(),
           "a Python program": (LEAF / "leaf_page.py").read_bytes(),
           "13 MB of zeros": bytes(13 * 1024 * 1024),
           "the telephone photograph": PHONE_PHOTO.read_bytes()}

rows = []
for name, body in to_send.items():
    answer = requests.post(PAGE + "/classify", data=body)
    reply = answer.json()
    rows.append({"what was sent": name, "bytes": len(body), "status": answer.status_code,
                 "answer": reply.get("detail") or f"{reply['best']} ({reply['confidence']})"})
pd.DataFrame(rows)
```

**You should see.**

```text
              what was sent     bytes  status                                          answer
0            nothing at all         0     400                         No photograph was sent.
1                a sentence        35     400    This file could not be read as a photograph.
2          a Python program     17309     400    This file could not be read as a photograph.
3            13 MB of zeros  13631488     413  The photograph is too large (more than 12 MB).
4  the telephone photograph    493013     200                             common_rust (0.876)
```

**Notice.** Four refusals, each with a status code that says whose fault it is (4xx: the caller's) and a sentence a
person can read. **413** is new: "content too large". The telephone photograph, half a megabyte lying on
its side, is accepted and answered like the training image.

Now remember Your turn 1. A green rectangle is a perfectly valid image: the contract lets it through, and
the network calls it healthy. A contract protects the service. It does not make the answers true.

### Step 2.4 — All 160 validation photographs through the page

**Why.** One request worked. Before a room full of telephones uses the page, send it the whole validation set, check
that every answer agrees with the notebook, and measure the time.

**Do.** Run this cell:

```python
start = time.perf_counter()
through_the_page = [requests.post(PAGE + "/classify", data=(DATA / "maize_leaves" / name).read_bytes()).json()
                    for name in validation["file"]]
seconds = time.perf_counter() - start

same = sum(reply["best"] == best for reply, best in zip(through_the_page, answers["best"]))
print(f"160 photographs through the page in {seconds:.1f} s: {1000 * seconds / 160:.0f} ms each")
print(f"the same answer as the notebook for {same} of 160")
```

**You should see.**

Two lines. The time depends on your computer:

```text
160 photographs through the page in 2.4 s: 15 ms each
the same answer as the notebook for 160 of 160
```

**Notice.** 160 of 160 answers agree. And a photograph takes some hundredths of a second, on a laptop without a
graphics card. A small network needs no special computer to serve a room; the photograph on its way through
a mobile network will take far longer than the network does.

### Your turn 3

A telephone photograph is large, and a mobile connection is slow. The page therefore makes every photograph
small **in the browser**, before sending it. Do the same in Python: write `shrink(path)`, which returns the
bytes of an upright JPEG whose longer side has 640 pixels. Send the telephone photograph of Step 1.2 once as
it is and once through `shrink`. Compare the number of bytes, the answer and the time.

*Hint.* `ImageOps.exif_transpose(Image.open(path)).convert("RGB")`, then `photo.thumbnail((640, 640))`, then save into an
`io.BytesIO()` with `format="JPEG", quality=90`.

*Answer: at the end of this guide.*

### Your turn 4

Can the page serve a whole room? Send the 160 validation photographs again, this time from several
"telephones" at once: 1, then 8, then 30 at the same time. Print the time and the photographs per second.

*Hint.* `from concurrent.futures import ThreadPoolExecutor`. With `ThreadPoolExecutor(30) as room`, the line
`list(room.map(send, bodies))` calls `send` for every body, 30 at a time. `send` posts one body to
`PAGE + "/classify"` and returns the status code.

*Answer: at the end of this guide.*

### The room, without the internet

So far only your own laptop can open the page. One option changes that, as `--host 0.0.0.0` did in Lab 8,
Part 3. In window 2, stop the page with **Ctrl + C** and start it again:

```
python leaf_page.py --lan
```

The program now prints a second address, the address of your laptop on the network of the room, for example
`http://192.168.1.23:8010`. **macOS may ask whether Python may accept incoming network connections: click Allow.**

Take your telephone, connect it to the **same Wi-Fi** as the laptop, and type that address into its browser.
The button now offers the camera. Photograph a leaf, or the leaf on your neighbour's screen.

![The leaf page on a telephone, with an answer that is refused](img/lab9_phone.png)

Watch window 2 while you do it: the request of the telephone arrives with the telephone's address at the
start of the line.

If the telephone cannot open the address: both must be on the same network; some networks (guest Wi-Fi) do
not let their devices talk to each other; and the firewall question must have been answered with Allow. A
telephone used as hotspot for the laptop usually works. Do not lose more than five minutes on it: Part 3
reaches the same telephone by another road.

**Afterwards, go back to the safe setting**: stop the page and start it again without `--lan`. Part 3
needs it that way.

---

## Part 3 — Your own laptop on the internet: a tunnel

*about 15 minutes*

The page of Part 2 stops at the wall of the room: with `--lan`, the telephones on the same network can open
it, and nobody else. A **tunnel** takes it through the wall. Nothing moves: the network stays on your laptop,
in the program of Part 2, with your versions and your `prepare`. What is new is a public address that leads
to it.

A tunnel is a small program on your computer. It calls a company on the internet, keeps that connection
open, and receives a public `https` address in return. Whoever opens the address reaches the company; the
company passes the request down the open connection to the small program; and the small program hands it to
your page on port 8010. You need no public IP address, and you change nothing on the router, because your
computer made the call.

### Step A — Get `cloudflared`

`cloudflared` is a small program of the company Cloudflare. For a temporary address it needs no account.
In a terminal, once:

```
brew install cloudflared
```

Then **close that terminal and open a new one**, so that it knows the new command. Check it with `cloudflared --version`.

### Step B — Open the tunnel

The page must be running in window 2, started **without** `--lan` (`python leaf_page.py`). Open a second
terminal, the tunnel window (window 4), and type:

```
cloudflared tunnel --url http://127.0.0.1:8010
```

`cloudflared` prints a number of lines. Among them, set apart from the others, is an address that ends in
`trycloudflare.com`, made of random words. That is the public address of the page on your laptop.
Leave window 4 open.

Write `127.0.0.1` in the command, not `localhost`: on some computers `localhost` leads to another
address of the same computer, and the tunnel then finds nothing there.

### Step C — Use your laptop from a telephone

Type the address into the browser of your telephone, **with mobile data, not the Wi-Fi of the room**: the
point is that it works from anywhere. Take a photograph. Then look at window 2: the request has arrived at
the program on your laptop, and the line starts with `127.0.0.1`, because the last step of its journey was
made by `cloudflared` on your own computer.

For a room, nobody wants to type random words into a telephone. Open `THE-PUBLIC-ADDRESS/qr` on the projector: the page
shows its own address as a QR code. (For the code, one small package is needed once, in window 2:
`pip install qrcode`, then start the page again. Without it, `/qr` shows the address in large letters.)

### Step 3.1 — Ask your own page through the internet

**Why.** Paste the address of Step B between the quotes. The cell sends the leaf of Step 1.2 to your page twice over:
directly, on port 8010, and through the tunnel, by the public address. Both requests end in the same program
in window 2.

**Do.** Run this cell:

```python
TUNNEL_ADDRESS = ""         # paste the address that ends in trycloudflare.com between the quotes, then run the cell


def ask(address, tries=5):
    """Send the leaf of Step 1.2 several times: the answer, and the middle one of the times."""
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        reply = requests.post(address.rstrip("/") + "/classify", data=leaf_file.read_bytes(), timeout=30).json()
        times.append(time.perf_counter() - start)
    return f"{reply['best']} ({reply['confidence']}), {1000 * np.median(times):.0f} ms per request"


use_page()
print("this computer, directly:", ask(PAGE))
if TUNNEL_ADDRESS:
    print("through the tunnel:     ", ask(TUNNEL_ADDRESS))
else:
    print("No tunnel address yet. Do Steps A and B, paste the address above, and run this cell again.")
```

**You should see.**

Without a tunnel address, the first line and a reminder (below; your time will differ). With the address, a
second line: the same answer, **common_rust (0.875)**, and a time that is many times longer.

```text
the leaf page is answering at http://127.0.0.1:8010
this computer, directly: common_rust (0.875), 14 ms per request
No tunnel address yet. Do Steps A and B, paste the address above, and run this cell again.
```

**Notice.** The same answer by both roads, because it is the same program and the same network. The time is the
difference: directly, some hundredths of a second; through the tunnel, the request leaves the building,
crosses the network of Cloudflare and comes back. On a slow connection this, and not the network, is what
the user waits for. It is the reason the page makes photographs small before sending them (Your turn 3).

### Step D — Close the tunnel

In window 4, press **Ctrl + C**. The public address stops working at once: reload it on the telephone and
see. The page in window 2 is still running, and `http://127.0.0.1:8010` still works on your laptop. The
tunnel and the page are two programs, and each is stopped on its own. Leave the page running: Step 5.1
stops it.

**What is open while the tunnel runs.**

- Everybody who has the address can send photographs to your laptop, from anywhere, for as long as window 4
  is open. The address is hard to guess, and that is its only protection.
- They reach **one program**: `leaf_page.py`, on port 8010. Not your files, not JupyterLab, not the risk
  service on port 8000. Remember this the day you are tempted to put a tunnel in front of JupyterLab:
  whoever reaches a notebook can run any command on your computer.
- The address is temporary and comes without any promise that it stays up. Cloudflare offers it for trying
  things out. A page that must be there tomorrow needs an account, your own domain name, and a decision of
  your institution.
- Many schools and offices block tunnels on their networks, for good reasons. Ask before you use one on a
  network that is not yours.
- Nothing asks who the caller is. The risk service of Lab 8b could ask for a key (`app5_logged.py`); this
  page cannot. Never put a tunnel in front of a service that returns data about people.

---

## Part 4 — The same network on Google Colab, with a public address

*about 20 minutes*

The tunnel gave the page a public address by bringing the address to your laptop. It works for as long as
the laptop is on, with the page and the tunnel running. The other way is to move the network: to a computer
that is already on the internet. Google Colab lends you one, with Python and Keras installed, at no cost.
The folder `colab` holds a notebook made for this, `leaf_demo_colab.ipynb`.

This part happens in the browser, in Colab. The steps of the Colab notebook have their own numbers, 1 to 7;
the letters A to G below say which one is meant. The page in window 2 is not used in this part.

### Step A — Open the notebook in Colab

In the browser (window 3), go to `https://colab.research.google.com` and sign in with a Google account.
Choose **File → Upload notebook**, and pick `leaf_demo_colab.ipynb` in the folder `/Users/longin/ML-ToT/colab`.

You are now looking at a notebook like those of this course, but the computer that runs its cells is not
yours. It is a virtual machine of Google, somewhere else, lent to you for some hours.

### Step B — Install the tools (Step 1 of the Colab notebook)

Run the first code cell with **Shift + Enter**. Colab has TensorFlow and Keras already; the cell adds
`gradio`, which builds a web page from a Python function, and `qrcode`. It ends with one line that names
three versions: TensorFlow, Keras and Gradio.

**Compare the Keras version with yours** (Step 1.1 printed it: 3.15.1). It will probably differ. Nobody
asked you which version you wanted: this is what "a computer that is not yours" means.

### Step C — Bring the network to Colab (Step 2)

Run the cell, click **Choose Files**, and pick `lab6b_cnn.keras` in `/Users/longin/ML-ToT/results`. The file has
3.5 MB. The cell prints its name and size.

### Step D — Load it, and compare the fingerprint (Step 3)

Run the cell. It prints one of two things. Either

```text
loaded the network as it was saved
```

or, if the Keras of Colab is older than the one that saved the file,

```text
load_model failed here: TypeError
built the same network from code and loaded the saved weights into it
```

Both are fine. A `.keras` file holds a description of the layers and the weights. When another version of
Keras cannot read the description, the notebook builds the same layers from code and takes only the
weights from the file. (When this lab was prepared, Keras 3.10 and 3.12 could not read a description
written by Keras 3.15, and Keras 3.16 could.) Then come two lines:

```text
output for the fixed input:   0.0128 0.0000 0.9867 0.0004
expected for lab6b_cnn.keras: 0.0128 0.0000 0.9867 0.0004
```

**This is the moment the fingerprint of Step 1.1 was made for.** Another computer, another version of Keras,
perhaps layers built in another way: and the same four numbers. If they do not agree, stop. Do not go on to
Step F with a network that is not the one you tested.

### Step E — The function and the page (Steps 4 and 5)

Run the two cells. Step 4 defines `prepare` and `classify`, the functions of Part 1, and tries them on a
plain green rectangle:

```text
Answer: healthy | confidence 1.00
```

You know this answer from Your turn 1. Step 5 builds the page with Gradio and prints `page built`. Read the
cell: about ten lines of Gradio. It draws the box for the photograph, the probabilities and the picture; you
wrote no HTML. That is the trade between `leaf_page.py` and Gradio: full control, or a page in ten lines.

### Step F — Open the public address (Step 6)

Run the cell. After some seconds it prints a **public address** that ends in `gradio.live`, and draws it as
a QR code. The page itself also appears inside the notebook.

Open the address on your telephone (scan the code), take a photograph of a leaf, and read the answer. Then
give the address to your neighbour. Anybody, anywhere, who has this address can now use your network.

What happens when the telephone sends a photograph: it travels to a server of Gradio, from there through a
connection that your Colab notebook has opened to it, into the virtual machine of Google, where `classify`
runs; and the answer travels the same way back. In Part 3 every photograph ended on your laptop. Here your
laptop is not involved at all: you could close it, as long as the Colab tab stays open in some browser.

### Step 4.1 — Ask the page on Colab from your own notebook

**Why.** Back in the notebook on your laptop. Paste the public address of Step F between the quotes and run the cell:
your laptop is now one more visitor of the page on Colab, like the telephones.

**Do.** Run this cell:

```python
COLAB_ADDRESS = ""          # paste the address that ends in gradio.live between the quotes, then run the cell

if COLAB_ADDRESS:
    start = time.perf_counter()
    answer = requests.get(COLAB_ADDRESS, timeout=30)
    print("status code:", answer.status_code, f"| {time.perf_counter() - start:.2f} s | a page of {len(answer.text)} characters")
else:
    print("No address yet. Do Steps A to F in the browser, paste the address above, and run this cell again.")
```

**You should see.**

Without an address, the cell reminds you what to do (below). With the address, it prints one line: the
status code **200**, the time the request took, usually about a second, and the length of the page.

```text
No address yet. Do Steps A to F in the browser, paste the address above, and run this cell again.
```

With the address of the page on Colab, run on 17 December 2026 from the laptop on which this guide was revised (your time and page length will differ a little):

```text
status code: 200 | 1.08 s | a page of 24357 characters
```

That run came after the page had been deployed on Colab (Steps A to F), and Gradio had printed an address ending in `gradio.live`. The address is temporary and is not written in this guide: it works only while the Colab session runs.

**Notice.** Status 200, from a program that runs on a computer far away and was started by you five minutes ago. Compare
the time with the time per photograph of Step 2.4, and with the tunnel of Step 3.1: nearly all of it is
travel. The network is as fast there as here.

In the run above, the page on Colab took about **1.1 s** to answer, against **6 ms** per photograph from the page on this laptop (Step 2.4). The two numbers do not measure the same thing: Colab's is a request for the front page, through Gradio, over the internet. Still, the difference of a factor of a hundred and more is the price of a deployment far away. Status 200 shows only that the page is there. To see that the network works there too, open the address in a browser, choose a photograph from `data/maize_leaves`, and compare the answer with the one of Step 2.2.

### Step G — Close the address (Step 7)

Run the last cell of the Colab notebook: the address stops working at once. Then choose **Runtime →
Disconnect and delete runtime**. The virtual machine is given back, and with it the copy of your network
and every trace of the photographs.

**What to remember about Colab as a place to deploy.**

- The address lives only while the notebook runs. Colab ends a session after some hours, and sooner when
  nobody touches it. Every new start gives a new address.
- Colab is made for working in notebooks, and its rules do not allow using it as a permanent web server.
  A demonstration in a lesson, with you present, is the use this step is meant for.
- Every photograph is sent to a computer you do not control. Say so before you ask a room to send
  photographs.
- You did not choose the versions. The fingerprint is what made that acceptable.

---

## Part 5 — Which one, when? And stop everything

*about 10 minutes*

Three ways of putting the same network in front of people. They differ in where the network runs, who can
reach it, and what you have to trust.

### Three deployments of one network

| | Part 2: your laptop | Part 3: your laptop and a tunnel | Part 4: Colab |
|---|---|---|---|
| The network runs on | your laptop | your laptop | a computer of Google |
| Who can reach it | you; with `--lan`, the room | everybody with the address | everybody with the address |
| Needs the internet | no | yes | yes |
| You install | nothing | `cloudflared` | nothing (a Google account) |
| Versions of the libraries | yours | yours | Google's |
| A photograph travels to | the laptop | Cloudflare, then the laptop | Gradio, then Google |
| It lives | while the program runs | while both programs run | some hours at most |
| The address | fixed, on your network | new at every start | new at every start |
| Good for | a lesson in one room; a school office | showing a model to people far away, with your own program and your own versions | the same, with no laptop of your own running |

None of the three is a deployment in the sense of Lab 8b. There is no log, no key, no monitoring, and no
address that is still there next week. They are the right tools for a lesson, for a first trial with five
farmers, and for finding out what real photographs do to your model. For more, the roads are the ones
of Lab 8, Part 3: a computer that stays on, a container, and somebody who is responsible for it.

### With your own students

- **Part 2 works everywhere.** It needs no internet and no rights on the computer.
- **Part 3 needs** the internet, a way to get `cloudflared` onto the computers, and a network that lets
  tunnels through. In many laboratories it will be a demonstration by the teacher, from a telephone
  hotspot.
- **Part 4 needs** the internet and a Google account for every student or pair, and a network that lets
  Colab through.
- The services of Parts 3 and 4 belong to companies and change. **Do both parts once yourself, in the room
  and on its network, on the day before.**

### Step 5.1 — Stop everything

**Why.** Up to three things are still running, in three places: the notebook on Colab, perhaps the tunnel in window 4,
and the page in window 2. A deployment that nobody stops is a deployment that somebody forgot. Stop them in
this order: the public addresses first, the page last.

**Do.** Run this cell:

```python
stop_page()         # this line only helps when the notebook started the page itself

print("Colab:    run Step 7, then Runtime > Disconnect and delete runtime.")
print("Window 4: Ctrl + C closes the tunnel, if it is still open.")
print("Window 2: Ctrl + C stops the page. Do this last.")
print("the page still answers:", page_running())
```

**You should see.**

```text
Colab:    run Step 7, then Runtime > Disconnect and delete runtime.
Window 4: Ctrl + C closes the tunnel, if it is still open.
Window 2: Ctrl + C stops the page. Do this last.
the page still answers: False
```

**Notice.** `False`: nothing answers on port 8010 any more. Check the two public addresses on your telephone as well:
both must be dead. If one of them still answers, something is still running somewhere, and it is yours.

---

## What you did

1. **Wrote the path from a telephone photograph to the network**: turn it, cut the centre square, make it
   64 × 64, divide by 255. And tested it against the labs.
2. **Took a fingerprint** of the network, four numbers for one fixed input, and found it again in every
   place where the network was loaded.
3. **Served the network from your laptop**: a page for people and an address for programs, with a contract
   for size and file type, and measured that one laptop is enough for a room.
4. **Gave your own laptop a public address** with a tunnel, and closed it again.
5. **Moved the network to Google Colab**, to another version of Keras, and gave it a public address for
   some minutes.
6. **Compared the three**: where the network runs, who can reach it, where a photograph travels, and how
   long the address lives.

Six rules to take away:

- Write the preparation of the input once, in one function, and test that it is the preparation of the
  training. A wrong preparation gives no error, only wrong answers.
- Carry a fingerprint with every model: a fixed input and its output. Compare it wherever the model is
  loaded.
- A contract protects the service, not the truth of its answers. A valid image of the wrong thing gets a
  confident answer.
- Put the limits of the model on the page, where its user is, and let the page refuse to answer when the
  model is not sure.
- Know what is open: which program, to whom, for how long, and where the data travels.
- Whatever you open, you close. An address that is hard to guess is not a lock.

**Check your understanding** (discuss with your neighbour):

1. A colleague's leaf page works on her laptop and says "healthy" for every photograph on the server.
   Name three things you would check, in the order in which you would check them.
2. Why does the Colab notebook compare four numbers after loading the network, when `load_model` has
   already succeeded without an error?
3. A farmer sends a photograph through the page of Part 3 and another through the page of Part 4. For each,
   list the computers the photograph passes through, and say who owns them.
4. Your school wants the leaf page to be available to all agriculture teachers for a whole term. Which of
   the three ways would you propose? If none, what is missing?
5. The page answers "healthy, confidence 1.00" for a photograph of a hand. Is this a fault of the
   deployment or of the model? Who should repair it, and how?

---

## Answers to the Your-turn exercises

### Your turn 1

```python
def as_file(picture):
    """A picture in memory -> the bytes of a JPEG file."""
    file = io.BytesIO()
    picture.save(file, format="JPEG")
    return file.getvalue()


noise = Image.fromarray(np.random.default_rng(0).integers(0, 256, (600, 800, 3), dtype=np.uint8))
for name, picture in [("a green rectangle", Image.new("RGB", (800, 600), (70, 140, 60))),
                      ("a grey rectangle", Image.new("RGB", (800, 600), (128, 128, 128))),
                      ("coloured noise", noise)]:
    answer = classify(as_file(picture))
    print(f"{name:18s} sure: {answer['sure']!s:5s} {answer['best']:21s} {answer['confidence']}")
```

Output:

```text
a green rectangle  sure: True  healthy               0.998
a grey rectangle   sure: True  healthy               0.997
coloured noise     sure: True  healthy               0.996
```

Three pictures without a leaf, three times "healthy", each time with a confidence above 0.99 and
`sure: True`. The rule of 0.7 does not help here: the network is not unsure, it is wrong about what it is
looking at. Lab 6b, Step 5.4 found the reason: the network has four answers and no way to say "this is not
a leaf", and "healthy" is what it says when it finds no lesion.

For a page on the web this matters more than for a notebook. Its users will send hands, faces and
tables. The page cannot refuse them; it can only say clearly what it is for.

### Your turn 2

```python
def prepare_wrongly(photo):
    """prepare() with one small mistake: the division by 255 is forgotten."""
    photo = ImageOps.exif_transpose(photo).convert("RGB")
    side = min(photo.size)
    left, top = (photo.width - side) // 2, (photo.height - side) // 2
    return np.asarray(photo.crop((left, top, left + side, top + side)).resize((SIZE, SIZE)), dtype="float32")


wrong = np.stack([prepare_wrongly(Image.open(DATA / "maize_leaves" / name)) for name in validation["file"]])
chances = model(wrong, training=False).numpy()
said = pd.Series(np.array(CLASSES)[chances.argmax(axis=1)])

print(f"accuracy without the division: {(said == validation['label']).mean():.3f}   (with it: {right.mean():.3f})")
print(f"mean confidence: {chances.max(axis=1).mean():.3f}")
print(said.value_counts().to_string())
```

Output:

```text
accuracy without the division: 0.256   (with it: 0.844)
mean confidence: 1.000
healthy        158
common_rust      2
```

Accuracy 0.256: guessing. 158 of 160 photographs are called "healthy", with a mean confidence of 1.000. No
error message, no warning, and a rule of 0.7 that lets every answer through, because the network is
perfectly confident.

One missing `/ 255` turns a model with 84% accuracy into a machine that says "healthy" to every farmer.
This is why Step 1.3 compared `prepare` with the labs, and why the fingerprint of Step 1.1 is taken on
the input the network really receives. Write the preparation once, in one function, and use that function
everywhere.

### Your turn 3

```python
def shrink(path, longest=640):
    """What the page does in the browser: an upright JPEG whose longer side has 640 pixels."""
    photo = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    photo.thumbnail((longest, longest))
    file = io.BytesIO()
    photo.save(file, format="JPEG", quality=90)
    return file.getvalue()


for name, body in [("as the telephone stores it", PHONE_PHOTO.read_bytes()), ("made small first", shrink(PHONE_PHOTO))]:
    start = time.perf_counter()
    reply = requests.post(PAGE + "/classify", data=body).json()
    print(f"{name:27s} {len(body) / 1e3:7.0f} kB   {reply['best']} ({reply['confidence']})   {1000 * (time.perf_counter() - start):.0f} ms")
```

Output:

Your times will differ:

```text
as the telephone stores it      493 kB   common_rust (0.876)   172 ms
made small first                 33 kB   common_rust (0.878)   20 ms
```

About fifteen times fewer bytes, the same class, and a confidence that differs in the third decimal place.
The network uses 64 × 64 pixels; everything beyond that is weight on the line. With a real telephone
photograph of several megabytes the gain is larger still.

Notice where the work was moved: to the telephone. That is a deployment decision. It makes the page fast on
a poor connection, and it means that two programs now prepare the image, the browser and `prepare`. The
difference in the third decimal is the price, and it is known because you measured it.

### Your turn 4

```python
from concurrent.futures import ThreadPoolExecutor

bodies = [(DATA / "maize_leaves" / name).read_bytes() for name in validation["file"]]


def send(body):
    return requests.post(PAGE + "/classify", data=body).status_code


for telephones in [1, 8, 30]:
    start = time.perf_counter()
    with ThreadPoolExecutor(telephones) as room:
        codes = list(room.map(send, bodies))
    seconds = time.perf_counter() - start
    print(f"{telephones:2d} at the same time: 160 photographs in {seconds:.1f} s, {160 / seconds:.0f} per second, "
          f"all answered: {all(code == 200 for code in codes)}")
```

Output:

Your numbers will differ:

```text
 1 at the same time: 160 photographs in 2.6 s, 61 per second, all answered: True
 8 at the same time: 160 photographs in 2.6 s, 61 per second, all answered: True
30 at the same time: 160 photographs in 2.6 s, 61 per second, all answered: True
```

Every request is answered, and the page classifies about the same number of photographs per second whether
1 or 30 arrive together. The program lets one photograph at a time through the network (look for
`model_lock` in `leaf_page.py`), and the others wait some milliseconds.

Thirty participants who each take a photograph every ten seconds send 3 requests per second. The computer
on which this guide was made handled about 60. For a lesson, one laptop is a server.

---

## If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `RuntimeError: The leaf page is not answering` | The page is not running in window 2. | Read the last lines of the message: they give the commands to type in window 2. Then run the cell again. |
| Window 2: `can't open file ... leaf_page.py` | The page window is not in the folder `leaf_page`. | Type `cd /Users/longin/ML-ToT/leaf_page` and repeat the command. |
| Window 2: `No module named fastapi` (or `keras`) | The dataanalysis environment is not active in this window. | Type `source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate`. Every new terminal needs it. |
| Window 2: `The network file is missing` | `results/lab6b_cnn.keras` is not on this laptop. | Copy it into the folder `results`, or start the page with the network of Lab 5: `LEAF_MODEL=/Users/longin/ML-ToT/results/lab5_cnn.keras python leaf_page.py`. |
| Window 2: `-> DIFFERENT: do not use this page` | The network does not give the fingerprint of Step 1.1. | Check that the file is the one of the course and that the dataanalysis environment is active. |
| Window 2: `error while attempting to bind on address ('127.0.0.1', 8010)` | Port 8010 is in use, probably by a first copy of the page in another window. | Find that window and press **Ctrl + C**. |
| The browser says that the site cannot be reached | The program for that address is not running, or the address is mistyped. | Look at window 2. The local address starts with `http://`, not `https://`, and ends in `:8010`. |
| A telephone cannot open the `--lan` address | Different networks, a network that isolates its devices, or the macOS firewall. | See the end of Part 2. Do not lose more than five minutes on it. |
| The page says "It did not work: This file could not be read as a photograph." | The telephone sent a format that Pillow cannot read. | Take the photograph with the camera from the page, or choose a JPEG or PNG file. |
| `cloudflared` is not recognised as a command | The terminal was opened before the installation, or it is not installed. | Open a new terminal and type `cloudflared --version`; if it fails, run `brew install cloudflared`. |
| The tunnel address shows "Bad gateway" or error 502 | `cloudflared` runs but does not find the page. | Is the page still running in window 2? Is the port 8010 in the tunnel command? Did you write `127.0.0.1`? |
| `cloudflared` prints errors and no address | The network of the room blocks tunnels. | Use a telephone hotspot for the laptop, or watch the trainer's demonstration. |
| Colab: the cell of Step 2 shows no **Choose Files** button | A `.keras` file is already there from an earlier run, and the cell uses it. | Nothing: go on. To start fresh, choose **Runtime → Disconnect and delete runtime**. |
| Colab: the two lines of Step 3 do not agree | The network on Colab is not the network you tested. | Stop. Upload the file again; if they still differ, tell the trainer. Do not open a public address. |
| Colab: Step 6 prints "No public address was given" | Gradio could not open its connection. | Run the cell again. If it fails again, the network of the room may block it: use a telephone hotspot. |
| `NameError: name '...' is not defined` | A cell further up has not been run in this session (for example after restarting the kernel). | Click the cell with the error, then choose **Run → Run All Above Selected Cell**, and run the cell again. |
| `FileNotFoundError` mentioning `lab5_split.csv` | The notebook was not opened from `/Users/longin/ML-ToT/labs`, so its folder is not `labs`. | Open the notebook from that folder, as shown at the top of this guide, and run the cell again. |
| `ModuleNotFoundError` | The notebook is not using the **dataanalysis** kernel. | Choose **dataanalysis (3.13.1)** as the kernel (top right of the notebook), restart it and run the cell again. In a terminal that runs the page, the environment must be active: `/Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate`. |
| A number differs from this guide in more than the last digit | Times (Steps 2.4, 3.1 and 4.1, Your turns 3 and 4) depend on the computer: that is normal. Elsewhere, a cell was run twice or out of order. | Elsewhere: choose **Kernel → Restart Kernel…** and run the cells again from the top, one by one. (To run the whole notebook in one go: stop the page in window 2, add a cell at the very top with `import os; os.environ["LAB9_AUTOSTART"] = "1"`, and choose **Kernel → Restart Kernel and Run All Cells…**. The notebook then starts and stops the page itself.) |

---

## Teaching this lab to your own students

Students ask for this lab by name: "how do I put my model on the internet?" Give them what they ask for,
and use it to teach what they did not ask for. The public address takes one command in Part 3 and one line
in Part 4. The lab is about everything around that line: the preparation of the input, the check that the
model survived the move, and the question of what was opened.

**Before you teach Parts 3 and 4, do them once yourself, in the room, on its network, on the day before.**
They depend on Google Colab, Gradio and Cloudflare, which change their pages, their rules and their limits
without telling you. This guide was written in December 2026 from their documentation; the tunnel and the
public address of Colab could not be tried on the computer where the lab was built. If one of them does
not work on your network, Part 2 with `--lan` is a complete lesson.

**Mistakes you will see, and what to say**

| What students do | Why they do it | What works |
|---|---|---|
| Write the preparation a second time in the service, a little differently | "It is only a resize." | Your turn 2: one missing `/ 255`, accuracy 0.256, confidence 1.000, no error. |
| Ignore the orientation of telephone photographs | On their own laptop every test image is upright. | Step 1.2: show the file as it is stored. |
| Trust `load_model` because it gave no error | No error looks like success. | Step D of Part 4: the fingerprint. Ask what they would have noticed without it. |
| Think the contract makes the answers right | The service "validates" its input. | Step 2.3 next to Your turn 1: a green rectangle is a valid image. |
| Send the full telephone photograph | It works on the Wi-Fi of the room. | Your turn 3, and Step 3.1: the time is the journey. |
| Leave the tunnel or the Colab session open | The lesson is over, the laptop goes into the bag. | Step 5.1, done together, with the telephones as witnesses that the addresses are dead. |
| Put a tunnel in front of JupyterLab "to work from home" | It is one command. | The list at the end of Part 3: whoever reaches a notebook can run any command. Say it twice. |
| Present the page as a diagnosis tool | It has a web address, so it looks finished. | The warning on the page and the model card of Lab 6b. Ask who answers when a farmer sprays the wrong field. |

**Running the lab with a class**

- Part 1 is the lesson; protect its time. If the room is slow, do Part 3 or Part 4 as a demonstration, not
  both as exercises.
- Before Step 1.2, ask: "what is different about a photograph from your telephone and the images we
  trained on?" Collect the answers; the step finds three of them.
- Start the page together (Part 2) and check `http://127.0.0.1:8010` on every laptop before going on. As in
  Lab 8, a room where a third of the pages are down cannot follow.
- The best moment of the lab is a real telephone, a real leaf, and a wrong answer. Bring leaves, or printed
  photographs of leaves. Let the participants try to fool the page (a hand, a green shirt, a leaf on soil),
  and write the confident wrong answers on the board: this is the field test that Lab 6b asked for, in
  small.
- For Part 3, one tunnel for the room is enough: yours, with `/qr` on the projector. Thirty tunnels from
  one room add nothing and may get the room blocked.
- In an RP computer lab without administrator rights, Parts 0 to 2 work as they are. `--lan` may be
  stopped by the firewall; `cloudflared` works as a single file without installation, if the network
  allows it.
- Close everything together (Step 5.1), and have the room check the dead addresses on their telephones.

**An assessment idea.** Give students a trained image network of their own and ask for a page that a
classmate can open from a telephone, with a one-page note. Mark four things, each by a test you run: the
preparation in the service gives the same input as in training (you send a training image and compare);
the fingerprint is printed at start; a file that is not an image gets a 4xx answer with a readable
sentence; and the note says, in the student's own words, which computers a photograph passes through and
when the address was closed. A student who writes "closed at 15:40; photographs went through Cloudflare to
my laptop and were not stored" has learned the lab.

**Link to the rest of the week.** Lab 6b ends with a model card that asks for photographs from the field;
this lab is the cheapest way to get the first twenty. Lab 7 gave the vocabulary (request, status code,
contract), Lab 8, Part 3 the idea of one computer serving a room, and Lab 8b what all three deployments of
today lack: a log, a key and somebody watching. On Day 5, a team that wants to show its model to the room
can use Part 2 with `--lan` as it is.
