"""The school register: an ordinary web application with a database. It knows nothing about any model.

    python -m uvicorn register1:app --port 8001          then open  http://127.0.0.1:8001
"""
from fastapi import FastAPI, HTTPException, Request

from register_base import GROUPS, read_student, read_students, templates

app = FastAPI(title="School register", docs_url=None, redoc_url=None)


@app.get("/")
def student_list(request: Request, group: str = ""):
    students = read_students(group)
    return templates.TemplateResponse(request, "list.html", {"students": students, "groups": GROUPS, "group": group})


@app.get("/student/{student_id}")
def student_page(request: Request, student_id: str):
    student = read_student(student_id)
    if student is None:
        raise HTTPException(status_code=404, detail="No such student")
    return templates.TemplateResponse(request, "student.html", {"student": student})
