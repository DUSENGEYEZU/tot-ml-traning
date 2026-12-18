"""Step 1: the smallest page that uses the risk service.

    streamlit run teacher1.py          then open  http://localhost:8501
"""
import json
from pathlib import Path

import requests
import streamlit as st

API = "http://127.0.0.1:8000"
student = json.loads((Path(__file__).parent / "typical_student.json").read_text())      # a typical student to start from

st.title("Student risk")
student["failures"] = st.number_input("Past class failures (0 to 3)", min_value=0, max_value=3, value=student["failures"])
student["absences"] = st.number_input("Absences so far", min_value=0, max_value=100, value=student["absences"])

if st.button("Estimate the risk"):
    answer = requests.post(API + "/predict", json=student, timeout=5)
    st.write(answer.json())
