"""The log of the risk service: one line of JSON for every student assessed, and one for every request refused.

The log holds what the model was asked and what it answered. It holds no name and no student number:
the service never receives them.
"""
import json
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

LOG = Path(__file__).parent / "logs" / "predictions.jsonl"
_one_at_a_time = threading.Lock()


def write_log(line, path=LOG):
    path.parent.mkdir(exist_ok=True)
    with _one_at_a_time, open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def accepted(endpoint, model, student, risk, flagged, when=None, number=None):
    """The log line of one student who was assessed."""
    return {"id": number or uuid4().hex[:10], "time": (when or datetime.now()).isoformat(timespec="seconds"),
            "status": 200, "endpoint": endpoint, "model": model, "risk": risk, "flagged": flagged, "student": student}


def refused(endpoint, problems, when=None, number=None):
    """The log line of one request that the contract refused."""
    return {"id": number or uuid4().hex[:10], "time": (when or datetime.now()).isoformat(timespec="seconds"),
            "status": 422, "endpoint": endpoint, "problems": problems}
