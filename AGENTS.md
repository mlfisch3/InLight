# Project agent memory

This file is the project's committed home for project-intrinsic agent knowledge: build, test, release, architecture, and sharp-edge notes that should travel with the code.

## What lives where

- `app.py`, `main.py`, `utils/` - the Streamlit web app and the original algorithm.
- `cpp/` - the portable C++20 core for the mobile app, with a C ABI. `cpp/README.md` covers
  how to build it, the measured agreement with the Python, and every known deviation.
- `harness/` - the harness that measures `cpp/` against the Python.
- `examples/` - the photographs used as the regression corpus.

## The Python under `utils/` is the reference oracle

`utils/` is a correct, from-the-paper implementation of BIMEF, and getting BIMEF right from
the paper was the hard part of this project. The C++ core is validated against it, so
changing its numerics silently invalidates that comparison. Change it deliberately or not
at all, and re-baseline with `harness/compare.py` when you do.

## `utils/` cannot be imported headless without help

Every module does `import streamlit as st` at module scope and reaches for
`st.session_state` inside its functions, and `utils/config.py` derives the project root
from `sys.path[0]`. `harness/stub/` supplies stand-ins for `streamlit`, `pandas`, `psutil`
and `pympler` (the last three are imported but unused on the numeric path, and are absent
from `.venv`), and `harness/_bootstrap.py` fixes up `sys.path` without disturbing position
0. Reuse those rather than reinventing them, and keep `streamlit` out of any new numeric
code.

## Known issues in the shipping app, measured but not fixed

Evidence in `/home/drd/PROJECT/firstmate/data/inlight-mobile-eval/report.md` section 9.
The load-bearing ones: the `.npy` cache key derives from the *filename*, so two users
uploading different files with the same name get each other's results; two accidental
float32-to-float64 promotions roughly double peak memory under numpy 2.x; and
`normalize_array` mutates its input in place, so the "original" shown in the before/after
view has already had its global minimum subtracted.

## Maintaining this file

Keep this file for knowledge useful to almost every future agent session in this project.
Do not repeat what the codebase already shows; point to the authoritative file or command instead.
Prefer rewriting or pruning existing entries over appending new ones.
When updating this file, preserve this bar for all agents and keep entries concise.
