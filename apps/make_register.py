"""Create register.db, the database of the school register (run once; the file is included ready-made).

    python make_register.py

The register holds this year's 130 students: the test students of Days 1 and 2.
It is the school's own software, so it stores them in its own way, which is
not the way the risk service expects:

  - three columns of its own: student_id, class_group, updated;
  - the school by its full name;
  - the eight yes/no answers as 1 and 0;
  - an unknown value as NULL;
  - and, as in every real register, one typing error (120 absences).
"""
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
SCHOOLS = {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}
YES_NO = ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]

clean = pd.read_csv(HERE.parent / "data" / "student" / "student_clean.csv")
X = clean.drop(columns=["G1", "G2", "G3", "passed"])
_, students = train_test_split(X, test_size=0.2, stratify=clean["passed"], random_state=42)      # as in every lab
students = students.reset_index(drop=True)

students["school"] = students["school"].map(SCHOOLS)
for column in YES_NO:
    students[column] = students[column].map({"yes": 1, "no": 0}).astype("Int64")
for column in ["age", "Medu", "famrel", "absences"]:
    students[column] = students[column].astype("Int64")             # whole numbers; an unknown value stays unknown
assert students.loc[59, "absences"] == 12
students.loc[59, "absences"] = 120                                  # the typing error: 12 was meant
students.insert(0, "student_id", [f"2026-{number:04d}" for number in range(1, len(students) + 1)])
students.insert(1, "class_group", [f"S5{'ABCDE'[row % 5]}" for row in range(len(students))])
students["updated"] = "2026-09-14"

(HERE / "register.db").unlink(missing_ok=True)
with sqlite3.connect(HERE / "register.db") as database:
    students.to_sql("students", database, index=False)
print(f"register.db written: {len(students)} students, {students.shape[1]} columns")
