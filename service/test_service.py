"""A few automatic checks of the running service (app3_validated or app4_batch).

    python test_service.py

Run it every time the service has been changed. It needs the service to be
running on port 8000.
"""
import json
from pathlib import Path

import requests

API = "http://127.0.0.1:8000"
student = json.loads((Path(__file__).parent / "student.json").read_text())


def test_health():
    answer = requests.get(API + "/health")
    assert answer.status_code == 200 and answer.json()["status"] == "ok"


def test_a_correct_student_gets_a_risk():
    answer = requests.post(API + "/predict", json=student)
    assert answer.status_code == 200
    assert 0 <= answer.json()["risk"] <= 1


def test_the_flag_follows_the_threshold():
    result = requests.post(API + "/predict", json=student).json()
    assert result["flagged"] == (result["risk"] >= result["threshold"])


def test_an_impossible_value_is_refused():
    answer = requests.post(API + "/predict", json={**student, "failures": 30})
    assert answer.status_code == 422


def test_an_unknown_category_is_refused():
    answer = requests.post(API + "/predict", json={**student, "school": "XYZ"})
    assert answer.status_code == 422


def test_a_missing_field_is_refused():
    incomplete = {name: value for name, value in student.items() if name != "failures"}
    assert requests.post(API + "/predict", json=incomplete).status_code == 422


def test_an_unknown_value_is_accepted_where_allowed():
    answer = requests.post(API + "/predict", json={**student, "absences": None})
    assert answer.status_code == 200


if __name__ == "__main__":
    tests = [function for name, function in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print("passed ", test.__name__)
        except AssertionError:
            failed += 1
            print("FAILED ", test.__name__)
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
