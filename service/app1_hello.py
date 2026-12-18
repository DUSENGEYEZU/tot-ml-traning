"""Step 1: the smallest possible web service."""
from fastapi import FastAPI

from local_docs import use_local_docs

app = FastAPI(title="Student risk service", version="0.1", docs_url=None, redoc_url=None)
use_local_docs(app)                 # the /docs page works without internet


@app.get("/")
def home():
    return {"service": app.title, "version": app.version, "message": "The service is running."}


@app.get("/health")
def health():
    return {"status": "ok"}
