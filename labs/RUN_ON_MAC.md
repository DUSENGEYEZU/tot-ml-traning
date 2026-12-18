---
noteId: "9f7905a0fa1211f1947d87be7834a9d9"
tags: []

---

# Running Labs 7, 8 and 8b by hand on the trainer's Mac

The guides of Labs 7, 8 and 8b now use the commands of this Mac, in the **dataanalysis** environment. This page is a
one-page summary. The commands that start the five services, the Streamlit page (`teacher2`) and the register
(`register2`) were tested; the other page and register versions start the same way.

## What you need to know first

| | |
|---|---|
| Python of the course | `/Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/python` (Python 3.13) |
| Kernel for the notebooks | **dataanalysis (3.13.1)**. Choose it in the top right of the notebook. |
| Course folder | `/Users/longin/ML-ToT` |
| Service address | `http://127.0.0.1:8000` (this computer only) |
| Only one service on port 8000 | Stop the one that is running before you start another. |

**Open a terminal and activate the environment.** Do this in every terminal window you open:

```
source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
```

The prompt then starts with `(.venv)`.

## Two ways to work

**A. Run All, no terminal (Labs 7 and 8b).** Choose the kernel *dataanalysis*, then **Kernel → Restart Kernel and
Run All Cells…**. The notebook starts and stops each service itself. First make sure port 8000 is free (see the
end of this page).

**B. By hand, to learn how a service is started and stopped.** In Labs 7 and 8b, open the cell of Step 0.1 and
change `"1"` to `"0"` in the line `os.environ.setdefault("LAB7_AUTOSTART", "1")`. Lab 8 needs no change. Then
use two terminals:

| Terminal | Folder | What runs there |
|---|---|---|
| 1, the **service terminal** | `/Users/longin/ML-ToT/service` | the prediction service |
| 2, the **application terminal** (Lab 8 only) | `/Users/longin/ML-ToT/apps` | the page and the register |

In each: `source .../.venv/bin/activate`, then `cd` to its folder.

## Lab 7: four services, one after the other

Run the notebook cell by cell. When a part begins, its first cell tells you which service it needs. In the
service terminal, press **Ctrl + C** to stop the old service, then start the next:

| Part of the notebook | Command in the service terminal | `/` answers with version |
|---|---|---|
| Part 2 | `python -m uvicorn app1_hello:app --port 8000` | 0.1 |
| Part 3 | `python -m uvicorn app2_predict:app --port 8000` | 0.2 |
| Part 4 | `python -m uvicorn app3_validated:app --port 8000` | 1.0 |
| Part 5 | `python -m uvicorn app4_batch:app --port 8000` | 1.1 |

After the command you should see `Uvicorn running on http://127.0.0.1:8000`. Leave the terminal open. At the
end, Step 5.3: **Ctrl + C** in the service terminal.

If a cell says *The service '...' is not answering*, it prints the exact command to type.

## Lab 8: the service, a page and the register

1. Service terminal: `python -m uvicorn app4_batch:app --port 8000`
2. Run the notebook cells of Part 0.
3. Application terminal, Part 1, the page for teachers: `python -m streamlit run teacher1.py`, later
   `teacher2.py`. Open `http://localhost:8501`. Stop it with **Ctrl + C**.
4. Application terminal, Part 2, the register: `python -m uvicorn register1:app --port 8001`, later
   `register2:app`. Open `http://127.0.0.1:8001`. Stop it with **Ctrl + C**.
5. Part 3 of the guide opens the service to the network with
   `python -m uvicorn app4_batch:app --host 0.0.0.0 --port 8000`. Do this only if you want other computers to use it,
   and use `127.0.0.1` again afterwards.

The service must stay running in terminal 1 for the whole lab.

## Lab 8b: the logged service

1. Service terminal: `python -m uvicorn app5_logged:app --port 8000`
2. Run the notebook cell by cell. It reads `service/logs/history.jsonl` and `outcomes.csv`. If they are missing,
   create them once: `cd /Users/longin/ML-ToT/service` and `python make_history.py`.
3. The live log is `service/logs/predictions.jsonl`. Each run of Step 1.1 adds three lines.
4. At the end: **Ctrl + C** in the service terminal.

## Check that a service is answering

```
curl http://127.0.0.1:8000/
```

It prints the version, for example `{"service":"Student risk service","version":"1.1",...}`. In a browser,
`http://127.0.0.1:8000/docs` shows the documentation page of the service.

## Who is using port 8000?

```
lsof -nP -iTCP:8000 -sTCP:LISTEN
```

Nothing printed: the port is free. A line printed: that is the service. The second column is its number.
Stop it in its own window with **Ctrl + C**, or, if you cannot find the window, with `kill NUMBER`.
Do this before Run All, and do not stop a service that someone else is using.

## Other ports

| Port | Used by |
|---|---|
| 8000 | the prediction service (all labs) |
| 8001 | the school register of Lab 8 |
| 8501 | the Streamlit page of Lab 8 |
