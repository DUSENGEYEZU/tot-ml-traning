"""How the school register talks to the risk service. Written in Lab 8, Part 2."""
import requests

API = "http://127.0.0.1:8000"
SCHOOL_CODES = {"Gabriel Pereira": "GP", "Mousinho da Silveira": "MS"}
YES_NO = ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]
NOT_FOR_THE_MODEL = ["student_id", "class_group", "updated"]


def to_contract(record):
    """One record of the register, rewritten the way the risk service expects it."""
    student = {name: value for name, value in record.items() if name not in NOT_FOR_THE_MODEL}
    student["school"] = SCHOOL_CODES.get(student["school"], student["school"])
    for name in YES_NO:
        if student[name] is not None:
            student[name] = "yes" if student[name] == 1 else "no"
    return student


def explain(answer):
    """The reasons a 422 answer gives, as one short text."""
    return "; ".join(f"{problem['loc'][-1]}: {problem['msg']}" for problem in answer.json()["detail"])


def assess(records, api=API):
    """The risk of every record. Never fails: a record without a risk gets the reason instead.

    Returns one dictionary per record: {"risk": ..., "flagged": ...} or {"problem": "..."}.
    """
    students = [to_contract(record) for record in records]
    try:
        answer = requests.post(api + "/predict_batch", json=students, timeout=5)
        if answer.status_code == 200:                       # the usual case: one request for everybody
            return [{"risk": one["risk"], "flagged": one["flagged"]} for one in answer.json()]
        results = []                                        # something is wrong with somebody: ask one by one
        for student in students:
            answer = requests.post(api + "/predict", json=student, timeout=5)
            if answer.status_code == 200:
                results.append({"risk": answer.json()["risk"], "flagged": answer.json()["flagged"]})
            elif answer.status_code == 422:
                results.append({"problem": explain(answer)})
            else:
                results.append({"problem": f"the risk service answered {answer.status_code}"})
        return results
    except requests.exceptions.RequestException:
        return [{"problem": "the risk service is not available"} for _ in records]
