"""
server/app.py — Entry point for multi-mode deployment.

This module re-exports the FastAPI `app` instance from the root server.py
so that OpenEnv's deployment validator can discover it via the
[project.scripts] server = "server.app:app" entry point.
"""

import sys
import os

# Ensure repo root is on the path so root-level server.py is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server import app  # noqa: F401 — re-export for OpenEnv discovery

__all__ = ["app"]