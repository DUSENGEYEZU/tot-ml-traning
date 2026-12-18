"""Helper for the Lab 9 notebook: is the leaf page running?

You start the page yourself, in a Miniforge Prompt window. `use_page` only checks
that it is answering, and says what to type if it is not.

To run the whole notebook in one go, without the windows, set the environment
variable LAB9_AUTOSTART to 1 before the first cell: `use_page` then starts and
stops the page itself. (The course material is built this way.)
"""
import atexit
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

PAGE = "http://127.0.0.1:8010"
LEAF = Path(__file__).parent
_process = None


def page_running():
    """True if the leaf page answers on port 8010."""
    try:
        return "leaf" in requests.get(PAGE + "/health", timeout=2).json().get("service", "").lower()
    except (requests.exceptions.RequestException, ValueError):
        return False


def stop_page():
    """Stop a page that this helper started. A page started by hand is stopped by hand: Ctrl + C."""
    global _process
    if _process is not None:
        _process.terminate()
        _process.wait(timeout=20)
        _process = None


atexit.register(stop_page)         # never leave a page behind when the notebook is closed


def use_page():
    """Make sure that the leaf page is answering on port 8010."""
    global _process
    if not page_running() and os.environ.get("LAB9_AUTOSTART") == "1":
        _process = subprocess.Popen([sys.executable, "leaf_page.py"], cwd=LEAF, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(240):                       # loading TensorFlow takes some seconds
            if page_running():
                break
            time.sleep(0.25)
    if not page_running():
        python = "python" if os.name == "nt" else f'"{sys.executable}"'
        where = "conda activate mltot   and   cd C:\\ML-ToT\\leaf_page" if os.name == "nt" else f'cd "{LEAF}"'
        raise RuntimeError(
            f"\n\nThe leaf page is not answering at {PAGE}."
            "\nIn the terminal window of the page (window 2):"
            f"\n  1. type:  {where}"
            f"\n  2. type:  {python} leaf_page.py"
            "\n  3. wait for the line  Uvicorn running on http://127.0.0.1:8010"
            "\nThen run this cell again.")
    print(f"the leaf page is answering at {PAGE}")
