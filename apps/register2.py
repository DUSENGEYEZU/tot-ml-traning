"""The school register, now showing the risk estimated by the risk service.

    python -m uvicorn register2:app --port 8001          then open  http://127.0.0.1:8001

Compare with register1.py: the lines marked  # new  are the whole integration.
"""
from fastapi import FastAPI, HTTPException, Request

from register_base import GROUPS, read_student, read_students, templates
from risk_client import assess                                                              # new

app = FastAPI(title="School register", docs_url=None, redoc_url=None)


@app.get("/")
def student_list(request: Request, group: str = "", flagged_first: bool = False):
    students = read_students(group)
    for student, risk in zip(students, assess(students)):                                   # new
        student["risk"] = risk                                                              # new
    if flagged_first:                                                                       # new
        students.sort(key=lambda student: -student["risk"].get("risk", -1))                 # new
    return templates.TemplateResponse(request, "list.html", {"students": students, "groups": GROUPS, "group": group,
                                                             "with_risk": True, "flagged_first": flagged_first})


@app.get("/student/{student_id}")
def student_page(request: Request, student_id: str):
    student = read_student(student_id)
    if student is None:
        raise HTTPException(status_code=404, detail="No such student")
    student["risk"] = assess([student])[0]                                                  # new
    return templates.TemplateResponse(request, "student.html", {"student": student, "with_risk": True})
