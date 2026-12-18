"""Serve the interactive documentation page (/docs) from this computer.

FastAPI normally loads the page's JavaScript and style sheet from the internet.
The two files are in the folder `static`, so /docs also works offline.
"""
from pathlib import Path

from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles


def use_local_docs(app):
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

    @app.get("/docs", include_in_schema=False)
    def docs():
        return get_swagger_ui_html(openapi_url=app.openapi_url, title=app.title,
                                   swagger_js_url="/static/swagger-ui-bundle.js",
                                   swagger_css_url="/static/swagger-ui.css",
                                   swagger_favicon_url="/static/favicon.png")
