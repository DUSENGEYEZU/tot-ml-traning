"""Step 2: a page that a teacher could use.

    streamlit run teacher2.py          then open  http://localhost:8501

The page contains no model. It collects the answers, sends them to the risk
service, and explains the answer in words.
"""
import json
from pathlib import Path

import requests
import streamlit as st

student = json.loads((Path(__file__).parent / "typical_student.json").read_text())
EDUCATION = {0: "none", 1: "primary, 4 years", 2: "primary, 9 years", 3: "secondary", 4: "higher"}
STUDY = {1: "less than 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "more than 10 hours"}

st.set_page_config(page_title="Student risk", page_icon="🎓")
st.title("Who may need support this year?")
st.write("Fill in what you know about the student. The estimate uses the results of earlier students of the schools the service knows.")
api = st.sidebar.text_input("Address of the risk service", "http://127.0.0.1:8000")

NAMES = {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}   # full names; any other code is shown as it is


def schools_of_service(address):
    """The schools the service accepts, read from its own contract; GP and MS if it cannot be read."""
    try:
        contract = requests.get(address + "/openapi.json", timeout=3).json()
        return contract["components"]["schemas"]["Student"]["properties"]["school"]["enum"]
    except Exception:
        return ["GP", "MS"]


SCHOOLS = schools_of_service(api)

with st.form("student"):
    left, right = st.columns(2)
    student["school"] = left.selectbox("School", SCHOOLS, format_func=lambda c: NAMES.get(c, c))   # the list comes from the service
    student["failures"] = left.number_input("Past class failures (0 to 3)", min_value=0, max_value=3, value=0)
    student["absences"] = left.number_input("Absences so far", min_value=0, max_value=100, value=2)
    student["studytime"] = left.select_slider("Study time per week", options=[1, 2, 3, 4], value=2, format_func=STUDY.get)
    student["higher"] = right.radio("Wants to go on to higher education", ["yes", "no"], horizontal=True)
    student["Fedu"] = right.select_slider("Father's education", options=[0, 1, 2, 3, 4], value=2, format_func=EDUCATION.get)
    student["Dalc"] = right.slider("Alcohol on school days (1 very low, 5 very high)", 1, 5, 1)
    student["G1"] = right.slider("Grade of the first period (0 to 20)", 0, 20, 11)
    asked = st.form_submit_button("Estimate the risk", type="primary")

with st.expander("The other 23 answers"):
    st.write("They are those of a typical student. A real page would not ask a teacher for them: "
             "it would read them from the school's register. That is Part 2 of the lab.")
    st.json({name: value for name, value in student.items()
             if name not in ["school", "failures", "absences", "studytime", "higher", "Fedu", "Dalc"]}, expanded=False)

if asked:
    try:
        answer = requests.post(api + "/predict", json=student, timeout=5)
    except requests.exceptions.RequestException:
        st.error(f"The risk service does not answer at {api}. Ask the person who runs it to start it, then try again.")
        st.stop()
    if answer.status_code == 422:                               # the service refused the input, and says why
        st.error("The risk service refused these answers:")
        for problem in answer.json()["detail"]:
            st.write(f"- **{problem['loc'][-1]}**: {problem['msg']}")
        st.stop()
    if answer.status_code != 200:
        st.error(f"The risk service answered with the status code {answer.status_code}. Tell the person who runs it.")
        st.stop()

    result = answer.json()
    st.metric("Estimated risk of failing the final exam", f"{result['risk']:.0%}")
    if result["flagged"]:
        st.warning(f"This is above the school's threshold of {result['threshold']:.0%}. "
                   "Propose this student for the support programme.")
    else:
        st.success(f"This is below the school's threshold of {result['threshold']:.0%}. No action is proposed.")
    st.caption("The risk is an estimate from the results of earlier students. It is a reason to talk to the "
               "student, not a judgement. In the test of the model, 19 of 38 proposed students were really at "
               "risk of failing, and 1 of the 20 students at risk were not proposed.")
