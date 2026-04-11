"""
server/app.py — Entry point for OpenEnv multi-mode deployment.

- Dockerfile runs:   uvicorn server.app:app
- pyproject scripts: server = "server.app:main"
"""

import os
import importlib.util

# Explicitly load root-level server.py by path to avoid
# conflict between server.py and the server/ package directory
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "_root_server", os.path.join(_root, "server.py")
)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

# Expose app at module level — uvicorn server.app:app resolves here
app = _module.app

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