"""The parts of the school register that have nothing to do with the model: the database and the page layout."""
import sqlite3
from pathlib import Path

from fastapi.templating import Jinja2Templates

HERE = Path(__file__).parent
templates = Jinja2Templates(directory=HERE / "templates")
GROUPS = ["S5A", "S5B", "S5C", "S5D", "S5E"]


def read_students(group=None):
    """The students of one class group (or all of them), as a list of dictionaries."""
    with sqlite3.connect(HERE / "register.db") as database:
        database.row_factory = sqlite3.Row
        if group:
            rows = database.execute("SELECT * FROM students WHERE class_group = ? ORDER BY student_id", (group,))
        else:
            rows = database.execute("SELECT * FROM students ORDER BY student_id")
        return [dict(row) for row in rows]


def read_student(student_id):
    with sqlite3.connect(HERE / "register.db") as database:
        database.row_factory = sqlite3.Row
        row = database.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()
        return dict(row) if row else None
