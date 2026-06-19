"""Fallback import path for tests when the package is not installed.

The documented setup is ``pip install -e ".[dev]"`` (see README). This shim only
helps when tests are run without that install, by putting ``code/`` on sys.path so
``import orchestrate`` / ``import evaluation`` resolve regardless of cwd.
"""
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
