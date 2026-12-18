---
noteId: "85ff3120fab311f1ab6a45609d19ed23"
tags: []

---

# project: Day 5 team project, how to run it step by step

Three projects, each one taken from the data to a running service:

| Project | Notebook | Service or page | Port |
|---|---|---|---|
| **Track A**, students at risk of failing | `Day5_project_trackA.ipynb` | `my_service/` and `my_page/` | 8000 / 8501 |
| **Track B1**, students who may drop out | `Day5_project_trackB.ipynb` (Part B1) | `my_service_dropout/` | 8001 |
| **Track B2**, tomato leaf diseases | `Day5_project_trackB.ipynb` (Part B2) | `my_leaf_page/` | 8010 |

`Day5_project.ipynb` is the empty starter notebook; `Day5_project_brief.md` is the brief and
`Day5_datasets/` describes the two extra datasets. `Day5_findings.pptx` is the findings deck.

---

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

## Step 5. Show it on Google Colab (no installation for the audience)

Open a notebook in Colab (File → Upload notebook), run its cells, upload the files it asks for, and
open the address it prints (it works for about one hour, from any phone):

| Notebook | Upload these files |
|---|---|
| `Day5_demo_colab_trackA.ipynb` | `my_service/models/student_risk.joblib` and `student_risk.json` |
| `Day5_demo_colab_trackB_dropout.ipynb` | `my_service_dropout/models/student_risk.joblib` and `student_risk.json` |
| `Day5_demo_colab_trackB_tomato.ipynb` | `my_results/lab5_my_cnn.keras` |

The first cell installs the same scikit-learn version that saved the model (it reads it from the
`.json` label). A model saved with one version can answer differently under another.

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
