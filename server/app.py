"""
server/app.py — Entry point for OpenEnv multi-mode deployment.

Exposes a `main()` function that launches the FastAPI app via uvicorn,
as required by the OpenEnv deployment validator.
"""

import sys
import os
import importlib.util

# Explicitly load the root-level server.py to avoid conflict with this package
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("_root_server", os.path.join(_root, "server.py"))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

app = _module.app  # FastAPI instance

__all__ = ["app", "main"]


def main():
    """Server entry point for OpenEnv multi-mode deployment."""
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", 7860)),
        reload=False,
    )


if __name__ == "__main__":
    main()