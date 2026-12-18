"""A page that a course director could use, for the dropout model (Track B1).

    streamlit run teacher_dropout.py --server.port 8502     then open  http://localhost:8502

The page contains no model. It collects a few answers, sends them to the dropout service
(my_service_dropout, port 8001), and explains the answer in words. Start the service first:

    cd ../my_service_dropout
    python -m uvicorn app5_logged:app --port 8001
"""
import json
import os
from pathlib import Path

import requests
import streamlit as st

student = json.loads((Path(__file__).parent / "typical_student.json").read_text())
COURSES = ['Advertising and Marketing Management', 'Agronomy', 'Animation and Multimedia Design', 'Basic Education', 'Biofuel Production Technologies', 'Communication Design', 'Equinculture', 'Informatics Engineering', 'Journalism and Communication', 'Management', 'Management (evening attendance)', 'Nursing', 'Oral Hygiene', 'Social Service', 'Social Service (evening attendance)', 'Tourism', 'Veterinary Nursing']

st.set_page_config(page_title="Dropout risk", page_icon="🎓")
st.title("Who may leave the course?")
st.write("Fill in what you know about a student at the end of the first semester. "
         "The estimate uses the results of earlier students. **Use an imagined student, never a real one.**")
# fixed by the person who runs the page, not typed on the page (a typed address would let any visitor make this
# computer send requests wherever they like). To use a service on another computer:  DROPOUT_API=http://ADDRESS:8001 streamlit run ...
api = os.environ.get("DROPOUT_API", "http://127.0.0.1:8001").rstrip("/")

with st.form("student"):
    left, right = st.columns(2)
    student["course"] = left.selectbox("Course", COURSES, index=COURSES.index(student["course"]))
    student["scholarship"] = left.radio("Scholarship holder", ["no", "yes"], horizontal=True)
    student["age_at_enrolment"] = left.number_input("Age at enrolment", min_value=15, max_value=80, value=20)
    student["sem1_enrolled"] = right.number_input("Units enrolled in semester 1", min_value=0, max_value=30, value=6)
    student["sem1_approved"] = right.number_input("Units passed in semester 1", min_value=0, max_value=30, value=5)
    student["sem1_grade"] = right.slider("Average grade of semester 1 (0 to 20)", 0.0, 20.0, 12.4, step=0.1)
    asked = st.form_submit_button("Estimate the risk", type="primary")

with st.expander("The other 22 answers"):
    st.write("They are those of a typical student of the data. A real page would read them from the "
             "school's register, not ask a person for them.")
    shown = ["course", "scholarship", "age_at_enrolment", "sem1_enrolled", "sem1_approved", "sem1_grade"]
    st.json({name: value for name, value in student.items() if name not in shown}, expanded=False)

if asked:
    try:
        answer = requests.post(api + "/predict", json=student, timeout=5)
    except requests.exceptions.RequestException:
        st.error(f"The dropout service does not answer at {api}. Start it, then try again.")
        st.stop()
    if answer.status_code == 422:                               # the service refused the input, and says why
        st.error("The dropout service refused these answers:")
        for problem in answer.json()["detail"]:
            st.write(f"- **{problem['loc'][-1]}**: {problem['msg']}")
        st.stop()
    if answer.status_code != 200:
        st.error(f"The dropout service answered with the status code {answer.status_code}.")
        st.stop()

    result = answer.json()
    st.metric("Estimated risk of leaving without a degree", f"{result['risk']:.0%}")
    if result["flagged"]:
        st.warning(f"This is above the threshold of {result['threshold']:.0%}. Propose this student for follow-up.")
    else:
        st.success(f"This is below the threshold of {result['threshold']:.0%}. No action is proposed.")
    st.caption("The risk is an estimate from earlier students: a reason to talk to the student, not a judgement. "
               "In the test of the model, 188 of 284 students who left were proposed, 96 were missed "
               "(and only 14 of 26 among scholarship holders). Units passed in semester 1 does nearly all the work.")
