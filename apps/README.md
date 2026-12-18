# apps — the two applications of Lab 8

Both use the prediction service of the folder `service` (Lab 7). Start that service first:

```
conda activate mltot
cd C:\ML-ToT\service
python -m uvicorn app4_batch:app --port 8000
```

Then, in a second Miniforge Prompt:

```
conda activate mltot
cd C:\ML-ToT\apps
python -m streamlit run teacher2.py                  the page for teachers:   http://localhost:8501
python -m uvicorn register2:app --port 8001          the school register:     http://127.0.0.1:8001
```

| File | What it is |
|---|---|
| `teacher1.py` | the smallest Streamlit page that uses the service (Lab 8, Part 1) |
| `teacher2.py` | a page a teacher could use: seven questions, an answer in words, a message for every failure |
| `typical_student.json` | the answers of a typical student, used by the two pages for the questions they do not ask (written by Step 1.1) |
| `.streamlit/config.toml` | settings of the pages: no question at start, nothing sent to the internet |
| `register1.py` | the school register, an ordinary web application with a database; no model (Part 2) |
| `register2.py` | the same register with the risk of each student: six new lines. **Use this as your template for an integration.** |
| `risk_client.py` | how the register talks to the service: `to_contract` translates a record, `assess` never fails |
| `register_base.py`, `templates/` | the register's database functions and its pages |
| `register.db` | the register's database: this year's 130 students, written the register's own way |
| `make_register.py` | how `register.db` was made (not needed for the lab) |
