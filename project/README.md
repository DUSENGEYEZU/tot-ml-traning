---
noteId: "85ff3120fab311f1ab6a45609d19ed23"
tags: []

---

# project: Day 5 team project, how to run it step by step

Three projects, each one taken from the data to a running service:

| Project | Notebook | Service or page | Port |
|---|---|---|---|
| **Track A**, students at risk of failing | `Day5_project_trackA.ipynb` | `my_service/` and `my_page/` | 8000 / 8501 |
| **Track B1**, students who may drop out | `Day5_project_trackB.ipynb` (Part B1) | `my_service_dropout/` and `my_page_dropout/` | 8001 / 8502 |
| **Track B2**, tomato leaf diseases | `Day5_project_trackB.ipynb` (Part B2) | `my_leaf_page/` | 8010 |

`Day5_project.ipynb` is the empty starter notebook; `Day5_project_brief.md` is the brief and
`Day5_datasets/` describes the two extra datasets. `Day5_findings.pptx` is the findings deck.

---

## At a glance: open each project on your own computer

Start the **service** first (a terminal each), then the **page**; open the address in a browser.

| Project | 1. Service (folder, command) | 2. Page (folder, command) | Open |
|---|---|---|---|
| Track A, students at risk | `my_service`: `python -m uvicorn app5_logged:app --port 8000` | `my_page`: `streamlit run teacher2.py` | `http://localhost:8501` |
| Track B1, dropout | `my_service_dropout`: `python -m uvicorn app5_logged:app --port 8001` | `my_page_dropout`: `streamlit run teacher_dropout.py --server.port 8502` | `http://localhost:8502` |
| Track B2, tomato leaves | none (the page holds the network) | `my_leaf_page`: `python leaf_page.py` | `http://127.0.0.1:8010` |

Each service also has its own documentation page at `/docs` (`http://127.0.0.1:8000/docs`,
`http://127.0.0.1:8001/docs`). Stop any program with **Ctrl + C**. The notebooks build the folders and
the saved models first (Steps 2 to 4 below), so run them once before the first start.

**Presenting Track A?** `presentation/Day5_TrackA_Group1.pptx` is the 19-slide deck of Group 1 (speaker notes in it); `presentation/build_deck_trackA.py` rebuilds it, and `presentation/img/` holds the screenshots of the running page and service.

## Step 0. Install the environment (once)

Follow `../env/setup_guide.md` (Python 3.11, conda environment `mltot`). Then, in a terminal:

```
conda activate mltot
```

Check it with `../env/verify_env.ipynb`. Every command below is typed inside this environment.

**Keep the folder layout.** The notebooks find the course folder as the parent of `project/`
(`Path.cwd().parent`), so the course folder must look like this, and Jupyter must be started from
inside `project/`:

```
ML-ToT
├── data/        student/, dropout/, tomato_leaves/ (+ the .csv lists)
├── results/
├── service/
├── leaf_page/
└── project/     <- you are here
```

## Step 1. Open the notebooks

```
cd ML-ToT/project
jupyter lab
```

Choose the kernel of the `mltot` environment. Run a notebook **from the top, cell by cell**
(Run → Run All Cells also works). Every cell that writes files can be run again without harm.

## Step 2. Track A, students at risk (`Day5_project_trackA.ipynb`)

1. Run the notebook to the end (about 5 minutes). It
   - compares models by cross-validation,
   - writes the record of the final model **before** the test set is opened: `my_final_model.json`,
   - opens the test set once,
   - builds `my_service/` (with the model in `my_service/models/`) and `my_page/`,
   - starts the service in the background, runs the 7 tests, sends one good and one wrong request.
2. **What the model takes as input.** One student per request, 31 fields, listed in
   `my_service/models/student_risk.json` (`columns`); `my_page/typical_student.json` is a complete example.
   The answer is a risk between 0 and 1; the student is *proposed* when it is at or above the threshold
   written in the same file (0.2213).
3. Start the service yourself, in a terminal:
   ```
   cd my_service
   python -m uvicorn app5_logged:app --port 8000
   ```
   Open `http://127.0.0.1:8000/docs`, press **Try it out** on `/predict` and paste the content of
   `student.json`. Paste `wrong.json` too: it must be refused with a 422 that names the field.
   Stop with **Ctrl + C**.
4. Run the tests (the service must be running, in another terminal):
   ```
   cd my_service
   python test_service.py
   ```
   You should see 7 of 7 tests passed.
5. The page for teachers (the service must be running):
   ```
   cd my_page
   streamlit run teacher2.py
   ```
   Open `http://localhost:8501`. The first field of the page is the address of the service.

## Step 3. Track B1, dropout (`Day5_project_trackB.ipynb`, Part B1)

1. Run the cells of Part B1. It reads `../data/dropout/` and writes `my_final_model_dropout.json`
   and `my_service_dropout/`.
2. Input: 28 fields (the model speaks after the first semester), listed in
   `my_service_dropout/models/student_risk.json`. The threshold is 0.8007.
3. Start the service, **on port 8001** so that it does not meet Track A:
   ```
   cd my_service_dropout
   python -m uvicorn app5_logged:app --port 8001
   ```
   Documentation: `http://127.0.0.1:8001/docs`. Tests: `python test_service.py` in the same folder.
4. The page for a course director, like the page of Track A (the service must be running):
   ```
   cd my_page_dropout
   streamlit run teacher_dropout.py --server.port 8502
   ```
   Open `http://localhost:8502` (8502, so that it does not meet the page of Track A on 8501). It asks for six things (course, scholarship, age, units enrolled,
   units passed, average grade of semester 1); the other 22 fields keep the values of a typical student.
   Try 0, 5 and 8 units passed: the risk goes from 99% to 25% to 1%, and only the first is proposed.
   The page talks to `http://127.0.0.1:8001`. For a service on another computer, start the page with
   `DROPOUT_API=http://ADDRESS:8001 streamlit run teacher_dropout.py` (Windows: `set DROPOUT_API=...` first).

## Step 4. Track B2, tomato leaves (`Day5_project_trackB.ipynb`, Part B2)

1. Run the cells of Part B2. It reads `../data/tomato_leaves/` and `../data/tomato_leaves.csv`, trains the
   network (a few minutes, no GPU needed) and saves it as `my_results/lab5_my_cnn.keras`.
   The record is `my_final_model_tomato.json`.
2. Start the page:
   ```
   python my_leaf_page/leaf_page.py
   ```
   Open `http://127.0.0.1:8010`. Load or photograph **one** tomato leaf. Below 70% confidence the page
   names no disease. Stop with **Ctrl + C**. The page needs `my_results/lab5_my_cnn.keras`.

## Step 5. Start the demo for the room (Google Colab, a public page)

The demo is a web page that the whole room opens on a phone, with nothing to install. It runs in
**Google Colab** (free, needs a Google account and internet) and works for about one hour.
Do this once with your own files **before** the session.

1. Go to https://colab.research.google.com and sign in.
2. **File → Upload notebook**, and choose the demo of your track:

   | Track | Notebook | Files to upload when asked |
   |---|---|---|
   | A, students at risk | `Day5_demo_colab_trackA.ipynb` | `my_service/models/student_risk.joblib` **and** `student_risk.json` |
   | B1, dropout | `Day5_demo_colab_trackB_dropout.ipynb` | `my_service_dropout/models/student_risk.joblib` **and** `student_risk.json` |
   | B2, tomato leaves | `Day5_demo_colab_trackB_tomato.ipynb` | `my_results/lab5_my_cnn.keras` |

3. Run the cells **one by one, from the top** (click a cell, press Shift + Enter). Do not skip one.
   - **Step 1, bring the model:** a **Choose Files** button appears. Pick the file(s) of the table.
   - **Step 2, install:** wait about a minute. It installs the web-page tool (`gradio`) and, for tracks
     A and B1, the same scikit-learn version that saved the model.
   - **Step 3, check:** the lines printed must agree with the values written in the cell
     (three decimals). If they do not, stop: the page would answer with another model.
   - **Steps 4 and 5:** they only define the page; nothing is shown yet.
   - **Step 6, open the address:** the cell prints an address ending in `gradio.live` and a **QR code**.
     Show the QR code on the projector; the room scans it. Or open the address in any browser.
4. **Leave the Colab tab open** while the room uses the page. If you close it, the page stops.
5. When you are done, run the last code cell (**Step 7**). The address stops working at once.

If Colab says "Runtime disconnected", choose **Runtime → Run all** again and upload the files again.
If Step 6 prints "No public address", the network blocks the tunnel: use the local page of
Steps 2 to 4 on your own laptop instead, or another network.

**Without internet**, the local pages of Steps 2 to 4 work on your laptop. To show them to the room on the
same Wi-Fi, start the service with `--host 0.0.0.0` (for example
`python -m uvicorn app5_logged:app --host 0.0.0.0 --port 8001`), find your address
(Mac: `ipconfig getifaddr en0`; Windows: `ipconfig`), and give the room `http://YOUR-ADDRESS:8001/docs`.
The Wi-Fi of some rooms does not let devices see each other; Colab does not have this problem.

## Things to know

- **scikit-learn 1.9.1** is the version of the course. If you train with another version, the saved
  models still load but print a version warning; run the notebook again to remove it.
- **The test set is opened once.** The record file (`my_final_model*.json`) is written first. Do not run
  the cells out of order, and do not tune after you have seen the test result.
- **A numbered port is already taken?** Stop the other program (Ctrl + C) or choose another `--port`
  and put the same address in the page.
- **`start_service.sh` / `.bat`** in the service folders start the service for the whole room; open them
  and adapt the environment line to your own computer first.
- **The three sentences** (who may ask the service, whom its mistakes fall on, who answers for the
  decision) are written by the team, in the cells marked `TO WRITE`.
