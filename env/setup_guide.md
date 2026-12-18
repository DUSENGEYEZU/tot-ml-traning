# Setting up your laptop for the Machine Learning ToT

ITLML801 · 14–18 December 2026 · please finish this **before Day 1**

You will install Python 3.11 and the packages used in the training, then run a
short check and send a screenshot of the result. Allow **30 to 45 minutes**,
most of it waiting for downloads.

| You need        |                                                                                                                                                                                        |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Laptop          | 64-bit Windows 10 or 11                                                                                                                                                                |
| Memory          | 8 GB RAM (16 GB is more comfortable)                                                                                                                                                   |
| Free disk space | 5 GB                                                                                                                                                                                   |
| Internet        | about 700 MB of downloads, once. After that everything works offline. If your connection is too slow for this, the trainer has the same files on a USB stick, with a guide of its own. |
| Rights          | permission to install software on the laptop                                                                                                                                           |

Every step below has three parts: **Do** (what to type or click), **Why**
(what it does), and **You should see** (how to know it worked). If what you
see is different, look at [Troubleshooting](#troubleshooting) before going on.

---

## Step 1 — Download the course folder and put it in a simple place

**Do.**

1. Open the Google Drive folder shared for this training and download
   **`ML-ToT.zip`**. It is saved in your `Downloads` folder.
2. In File Explorer, right-click `ML-ToT.zip` and choose **Extract All…**
3. In the box "Files will be extracted to this folder", delete what is there,
   type `C:\` and click **Extract**.

The course folder is now `C:\ML-ToT`.

**Why.** The commands in this guide and in the labs assume this location. A
short path without spaces or accented letters, and outside OneDrive, avoids a
whole class of installation problems on Windows. Typing `C:\` in step 3
matters: if you keep the suggested folder you get `Downloads\ML-ToT\ML-ToT`,
a folder inside a folder, and the commands below will not find it.

**You should see** three folders inside `ML-ToT`:

```
ML-ToT
├── data     the two datasets
├── env      this guide, requirements.txt, verify_env.ipynb
└── labs     the lab notebooks (added before the training)
```

---

## Step 2 — Install conda (skip if you already have it)

*Conda* is a tool that creates separate Python installations, called
**environments**. We use one environment only for this training, so nothing
you already have on the laptop is changed, and everybody in the room has the
same versions.

**Already have Anaconda, Miniconda or Miniforge** from an earlier training?
Skip to Step 3.

**Do.**

1. Open [https://conda-forge.org/download/](https://conda-forge.org/download/) and download **Miniforge3** for
   Windows (x86_64).
2. Run the installer. Choose *Just Me*, keep the suggested folder, and leave
   the other options as they are.

**Why.** Miniforge is a small, free installer for conda. It does not replace
any Python you already have.

**You should see** a new entry **Miniforge Prompt** in the Start menu.

---

## Step 3 — Open the conda prompt

**Do.** Open the Start menu and start **Miniforge Prompt** (or **Anaconda
Prompt** if you have Anaconda). A black window opens. In it, type:

```
conda --version
```

**Why.** All the commands in this guide are typed in this window. The ordinary
Windows Command Prompt and PowerShell do not know the `conda` command.

**You should see** a version number, for example:

```
conda 26.9.4
```

The number itself does not matter.

---

## Step 4 — Create the environment

**Do.**

```
conda create -n mltot python=3.11 -y
```

**Why.** This creates an environment named `mltot` that contains Python 3.11
and nothing else. `-n mltot` is the name; `python=3.11` is the version the
labs were tested with; `-y` answers "yes" to the confirmation question.

**You should see** a list of packages being downloaded, ending with:

```
# To activate this environment, use
#
#     $ conda activate mltot
```

It takes about one minute.

---

## Step 5 — Activate the environment and switch it to UTF-8

**Do.** Type these four commands, one after the other:

```
conda activate mltot
conda env config vars set PYTHONUTF8=1
conda deactivate
conda activate mltot
```

Then check:

```
python --version
python -c "import locale; print(locale.getpreferredencoding(False))"
```

**Why.** *Activating* tells this window to use the Python inside `mltot`. You
must do this **every time you open a new prompt window**, before any other
command of the training.

The second command is needed only once. Windows reads text files in a
regional encoding that is different in different countries. `PYTHONUTF8=1`
tells the Python in this environment to use UTF-8 instead, so that every
laptop in the room behaves the same. Without it, some functions of
scikit-learn stop with a `UnicodeDecodeError` on laptops set up for Japanese,
Chinese or Korean. The setting is stored in the environment; deactivating and
activating again makes it take effect.

**You should see** the start of the prompt change from `(base)` to `(mltot)`.
After the second command:

```
To make your changes take effect please reactivate your environment
```

and after the two checks:

```
Python 3.11.18
utf-8
```

The last number of the Python version may differ; the first two must be
`3.11`. The second line must be `utf-8`.

---

## Step 6 — Install the packages

**Do.**

```
cd C:\ML-ToT\env
pip install -r requirements.txt
```

**Why.** `cd` moves into the folder that holds `requirements.txt`. That file
lists every package the training uses together
with its exact version: TensorFlow 2.20.0 with Keras 3.15.1, scikit-learn
1.9.1, pandas 3.1.1 and about 170 others that these depend on. Installing
from this file, instead of typing `pip install tensorflow`, guarantees that
your results match the trainer's screen.

**You should see** many lines starting with `Collecting` and `Downloading`.
The largest download is TensorFlow (about 330 MB). Near the end you will see

```
Building wheels for collected packages: lime
  Building wheel for lime (pyproject.toml): finished with status 'done'
```

and the last line starts with

```
Successfully installed absl-py-2.5.1 alembic-1.20.1 ...
```

This takes 5 to 20 minutes depending on your connection. **If the connection
drops and the command stops with an error, run the same command again.**
Files that were already downloaded completely are not downloaded again.

---

## Step 7 — Start JupyterLab

**Do.**

```
cd C:\ML-ToT
jupyter lab
```

**Why.** JupyterLab is the program in which you open and run the lab
notebooks. Starting it from the `ML-ToT` folder makes that folder the one you
see in its file browser.

**You should see** your web browser open a page titled *JupyterLab*, with
`data`, `env` and `labs` in the file list on the left. The prompt window
shows log messages and must **stay open** while you work; closing it stops
JupyterLab.

![JupyterLab just after starting: data, env and labs in the file list](img/step7_jupyterlab.png)

If the browser does not open by itself, copy the line that starts with
`http://localhost:8888/lab?token=` from the prompt window into the browser's
address bar. If a small box asks "Would you like to get notified about
official Jupyter news?", click **No**.

---

## Step 8 — Run the environment check

**Do.**

1. In the file list on the left, double-click `env`, then `verify_env.ipynb`.
2. In the menu, choose **Run → Run All Cells**.
3. Wait one to three minutes. Scroll to the bottom.

![The Run menu with Run All Cells](img/step8_run_all.png)

**Why.** The notebook does, in miniature, each kind of work the training will
ask of your laptop: reads the data, trains a scikit-learn model with
cross-validation, trains a small neural network, computes SHAP and LIME
explanations, and answers a web request. It also measures how fast your
laptop trains a network, so the labs can be sized to fit everyone.

**You should see** at the bottom a table like this, with `OK` on every line:

```
Windows 10 | AMD64 | Python 3.11.18
------------------------------------------------------------------------------
OK    Python version           Python 3.11.18
OK    Package versions         15 packages at the expected versions
OK    Text encoding            UTF-8; scikit-learn diagram renders
OK    Course data              656 student records, 800 leaf images
OK    scikit-learn pipeline    5-fold ROC-AUC 0.738
OK    SMOTE and Optuna         SMOTE 656 -> 1112 rows; Optuna best AUC 0.731
OK    TensorFlow / Keras       Keras 3.15.1, 2 epochs in 0.7 s, loss 1.38
OK    SHAP and LIME            SHAP 0.51.0 values computed; LIME top feature: failures <= 0.00
OK    FastAPI and Streamlit    API answered {'status': 'ok'}; Streamlit 1.67.0 imports
OK    Plotting                 figure drawn
------------------------------------------------------------------------------
ALL CHECKS PASSED - your laptop is ready for the training.
```

The first line describes your own system. The time in the TensorFlow line
will be different on your laptop, and the loss may differ in the last digit;
that is expected. Everything else should match.

![The summary table at the bottom of the notebook](img/step8_summary.png)

**Take a screenshot of this table and send it to the trainer**, whether it
says `ALL CHECKS PASSED` or not.

---

## Step 9 — Close down

**Do.** In JupyterLab choose **File → Shut Down**, then close the prompt
window.

---

## Every time you come back

Open Miniforge Prompt (or Anaconda Prompt) and type three commands:

```
conda activate mltot
cd C:\ML-ToT
jupyter lab
```

---

## Troubleshooting

| What you see                                                                                                    | What it means                                                                            | What to do                                                                                                                                                                         |
| --------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `'conda' is not recognized as an internal or external command`                                                | You are in the ordinary Command Prompt or PowerShell.                                    | Open **Miniforge Prompt** (or Anaconda Prompt) from the Start menu.                                                                                                          |
| `The system cannot find the path specified.` after `cd C:\ML-ToT\env`                                       | The course folder is somewhere else, usually `Downloads\ML-ToT\ML-ToT`.                | Repeat Step 1 and type `C:\` as the place to extract to.                                                                                                                         |
| Windows does not let you extract to `C:\`                                                                     | The laptop restricts that location.                                                      | Extract to your user folder instead and use `cd %USERPROFILE%\ML-ToT` wherever this guide says `cd C:\ML-ToT`.                                                                 |
| `python --version` shows something other than 3.11                                                            | The environment is not active.                                                           | `conda activate mltot`; the prompt must start with `(mltot)`.                                                                                                                  |
| `ERROR: Could not open requirements file`                                                                     | You are not in the `env` folder.                                                       | Repeat the `cd` command of Step 6.                                                                                                                                               |
| `pip install` stops with `ReadTimeoutError`, `ConnectionResetError` or `IncompleteRead`                 | The connection dropped.                                                                  | Run `pip install -r requirements.txt` again, as often as needed.                                                                                                                 |
| `ERROR: No matching distribution found for tensorflow==2.20.0`                                                | The environment is not active, or has another Python version.                            | Check Step 5: the prompt must start with `(mltot)` and Python must be 3.11.                                                                                                      |
| `OSError: [Errno 2] No such file or directory` with a very long path                                          | Windows' limit on path length.                                                           | Make sure conda is installed in its suggested folder, not in a deeply nested one. If it still fails, send the trainer the full message.                                            |
| `ImportError: DLL load failed while importing _pywrap_tensorflow_internal`                                    | The Microsoft Visual C++ runtime is missing.                                             | Install "Microsoft Visual C++ Redistributable (x64)" from Microsoft's website, restart, and run the check again.                                                                   |
| `FAIL  Text encoding: ... not UTF-8`, or `UnicodeDecodeError: 'cp932' codec can't decode byte ...` in a lab | The UTF-8 setting of Step 5 is missing, or JupyterLab was started before it took effect. | Shut JupyterLab down. In the prompt: `conda activate mltot`, `conda env config vars set PYTHONUTF8=1`, `conda deactivate`, `conda activate mltot`. Start JupyterLab again. |
| `FAIL  Course data: folder not found`                                                                         | The notebook is not inside `ML-ToT\env`, or the zip was not fully extracted.           | Repeat Step 1, then open the notebook from `env` inside JupyterLab.                                                                                                              |
| `FAIL  Package versions: ...`                                                                                 | Some packages were installed in other versions.                                          | In the prompt: `conda activate mltot`, go to the `env` folder, and run `pip install -r requirements.txt` again.                                                              |
| JupyterLab opens but shows other folders                                                                        | It was started from another folder.                                                      | Shut it down and repeat Step 7.                                                                                                                                                    |

If you are stuck, send the trainer **a screenshot of the prompt window
showing the command and the complete error message**. The complete message
matters: the last line alone is usually not enough.

## Removing everything after the training

```
conda deactivate
conda env remove -n mltot -y
```

This deletes the environment and frees the disk space. The `ML-ToT` folder
with your notebooks is not touched.
