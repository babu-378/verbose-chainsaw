"""Backward-compatible shim so `uvicorn main:app` from backend/ continues to work."""
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.app.main import app, create_app  # noqa: E402, F401
