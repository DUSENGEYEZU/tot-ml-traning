---
noteId: "d454d630faaa11f1ab6a45609d19ed23"
tags: []

---

# service — the web service of Day 4

The programs of Lab 7 (and Lab 8). Each `app` file is a complete service; start one with

```
conda activate mltot
cd C:\ML-ToT\service
python -m uvicorn app3_validated:app --port 8000
```

and stop it with **Ctrl + C**. While it runs, its documentation is at `http://127.0.0.1:8000/docs`.

| File | What it is |
|---|---|
| `app1_hello.py` | the smallest service: two addresses, no model (Lab 7, Part 2) |
| `app2_predict.py` | the model behind `/predict`, with no checks on the input (Part 3) |
| `app3_validated.py` | the same with an input contract and clear errors (Part 4). **Use this one as your template.** |
| `app4_batch.py` | adds `/predict_batch`: many students in one request (Part 5) |
| `app5_logged.py` | the same service keeping a log, and able to ask callers for a key (Lab 8b). **Start from this one for a service that will really be used.** |
| `service_log.py` | writes the log: one line of JSON per student assessed and per request refused |
| `logs/history.jsonl`, `logs/outcomes.csv` | twelve weeks of use of the service, **simulated**, and what really happened to the students (Lab 8b) |
| `make_history.py` | how the simulated history was made, and which three events were put into it (read it after Lab 8b, not before) |
| `test_service.py` | seven automatic tests; run `python test_service.py` while a service is running |
| `student.json` | one student, to send to the service |
| `models/student_risk.joblib` | the final model of Day 2: preparation and logistic regression in one pipeline |
| `models/student_risk.json` | its label: threshold, scikit-learn version, columns |
| `lab_tools.py` | helper used by the Lab 7 notebook to check which service is running |
| `start_service.bat` | starts the service for a whole room: double-click it on the computer that serves the model (Lab 8, Part 3) |
| `Dockerfile`, `requirements-service.txt` | the recipe for a container image of the service, and the seven libraries it needs (Lab 8, optional) |
| `local_docs.py`, `static/` | make the `/docs` page work without internet (Swagger UI 5.35.0, Apache 2.0 licence) |

`student.json` and the two files in `models` are written by Part 1 of Lab 7. They are included ready-made,
so the services start even before you have run the notebook.
