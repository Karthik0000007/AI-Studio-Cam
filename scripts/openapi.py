"""Write web/openapi.json, from which the types of the web app are generated.

uv run python scripts/openapi.py
cd web && npm run types
"""

import json
from pathlib import Path

from fastapi import FastAPI

from ai_studio_cam.api.app import openapi_schema
from ai_studio_cam.api.routes import router

TARGET = Path(__file__).resolve().parents[1] / "web" / "openapi.json"


def schema() -> str:
    # Without the version of the app, which would make every release change this file.
    app = FastAPI(title="AI Studio Cam", version="1")
    app.include_router(router)
    return json.dumps(openapi_schema(app), indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    TARGET.write_text(schema(), encoding="utf-8", newline="\n")
