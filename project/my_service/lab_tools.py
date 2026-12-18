"""Helper for the Lab 7 notebook: is the right service running?

You start each service yourself, in a Miniforge Prompt window. `use_app` only
checks that the expected one is answering, and says what to type if it is not.

To run the whole notebook in one go, without the windows, set the environment
variable LAB7_AUTOSTART to 1 before the first cell: `use_app` then starts and
stops the services itself. (The course material is built this way.)
"""
import atexit
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

API = "http://127.0.0.1:8000"
SERVICE = Path(__file__).parent
VERSIONS = {"0.1": "app1_hello", "0.2": "app2_predict", "1.0": "app3_validated", "1.1": "app4_batch",
            "1.2": "app5_logged"}
_process = None


def running_app():
    """The name of the service that answers on port 8000, or None."""
    try:
        version = requests.get(API + "/", timeout=2).json().get("version")
    except (requests.exceptions.RequestException, ValueError):
        return None
    return VERSIONS.get(version, f"an unknown service, version {version}")


def stop_app():
    """Stop a service that this helper started. A service started by hand is stopped by hand: Ctrl + C."""
    global _process
    if _process is not None:
        _process.terminate()
        _process.wait(timeout=20)
        _process = None


atexit.register(stop_app)          # never leave a service behind when the notebook is closed


def _python():
    """How to call Python in the service window: `python` on Windows, the exact interpreter of this notebook elsewhere."""
    return "python" if os.name == "nt" else f'"{sys.executable}"'


def _start_hint():
    if os.name == "nt":
        return "\n  1. type:  conda activate mltot   and   cd C:\\ML-ToT\\service"
    return f'\n  1. open a terminal and type:  cd "{SERVICE}"'


def use_app(name):
    """Make sure that the service `name` is answering on port 8000."""
    global _process
    if running_app() != name and os.environ.get("LAB7_AUTOSTART") == "1":
        stop_app()
        _process = subprocess.Popen([sys.executable, "-m", "uvicorn", f"{name}:app", "--port", "8000"], cwd=SERVICE,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            if running_app() == name:
                break
            time.sleep(0.25)
    if running_app() != name:
        found = running_app()
        raise RuntimeError(
            f"\n\nThe service '{name}' is not answering at {API}"
            + (f" (the service '{found}' is)." if found else ".")
            + "\nIn the Miniforge Prompt window of the service:"
            + ("\n  1. press Ctrl + C to stop the service that is running;" if found else _start_hint())
            + f"\n  2. type:  {_python()} -m uvicorn {name}:app --port 8000"
            + "\nThen run this cell again.")
    print(f"{name} is answering at {API}")
