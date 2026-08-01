"""Import-path setup shared by every harness script.

Two constraints make this less trivial than it looks.

1. The unmodified utils/ modules must import, which needs the repo root on sys.path and
   the stub directory ahead of it for `streamlit`, `pandas`, `psutil` and `pympler`.

2. sys.path[0] must be left alone. utils/config.py computes the project root as
   `os.path.split(sys.path[0])[0]`, i.e. the parent of whatever directory the running
   script lives in. Harness scripts live in harness/, so sys.path[0] is already the
   right value - and inserting anything at position 0 silently moves the project root up
   one level and breaks the config load. Hence insert at position 1.
"""

import os
import sys

HARNESS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HARNESS_DIR)
STUB_DIR = os.path.join(HARNESS_DIR, "stub")
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")


def setup():
    """Idempotently put the stubs and the repo root on sys.path, after position 0."""
    for path in (REPO_ROOT, STUB_DIR):  # inserted in reverse, so STUB_DIR ends up first
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(1, path)


setup()
