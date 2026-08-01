# Project agent memory

This file is the project's committed home for project-intrinsic agent knowledge: build, test, release, architecture, and sharp-edge notes that should travel with the code.

## What lives where

- `main.py`, `app.py`, `utils/` - the Streamlit web app and the original algorithm.
- `cpp/` - the portable C++20 core for the mobile app, with a C ABI. `cpp/README.md` covers
  how to build it, the measured agreement with the Python, and every known deviation.
- `harness/` - the harness that measures `cpp/` against the Python.
- `examples/` - the photographs used as the regression corpus.

## Running the app

Entry point is `main.py`, not `app.py` - see `Procfile`. `streamlit run app.py` fails
immediately with `st.session_state has no attribute "debug"`, because `main.py` initialises
the session (`utils/session.py`) before calling `run_app()`.

`.venv` currently holds only the numeric dependencies (numpy, scipy, Pillow, OpenCV), not
`streamlit`, `pandas`, `psutil` or `pympler`. Running the app needs
`pip install -r requirements.txt` first.

## Working with the pipeline headlessly

Every module in `utils/` does `import streamlit` at module scope and reads
`st.session_state` inside its functions, and `utils/config.py` derives the project root
from `sys.path[0]`. So the pipeline cannot simply be imported outside a Streamlit session.

The numerics themselves are pure and can be driven directly once the imports resolve:
`delta`, `convolve`, `construct_map_cyclic`, `solve_sparse_system`, `adjust_exposure`,
`calculate_fusion_weights`, `fuse_image`, and everything in `array_tools`. What blocks a
plain script is the module-level imports, not those functions.

`harness/` already solves this and should be reused rather than reinvented:
`harness/stub/` supplies stand-ins for `streamlit`, `pandas`, `psutil` and `pympler`, and
`harness/_bootstrap.py` fixes up `sys.path` without disturbing position 0.
`harness/oracle.py` drives the whole pipeline headlessly on top of those. Keep `streamlit`
out of any new numeric code.

`NPY/` and `IMAGES/` are on-disk caches keyed by a hash of the input and the *user-facing*
parameters. Solver settings are not part of the key, so a cached result will be reused
across a solver change: delete the contents of both directories (keep the tracked
`tmp.text`) before any before/after measurement.

## The Python under `utils/` is the reference oracle

`utils/` is a correct, from-the-paper implementation of BIMEF, and getting BIMEF right from
the paper was the hard part of this project. The C++ core is validated against it, so
changing its numerics silently invalidates that comparison. Change it deliberately or not
at all, and re-baseline with `harness/compare.py` when you do.
`harness/verify_oracle.py` checks that the headless oracle still reproduces the real
`bimef()` byte for byte; run it after any change under `utils/`.

## The linear solver

The illumination system matrix from `construct_map_cyclic` is symmetric positive definite and
strictly diagonally dominant in every row, with 5 non-zeros per row. It needs almost no
preconditioning; the default is diagonal (Jacobi) CG. See the docstring of
`solve_sparse_system` in `utils/edge_preserving_smoother.py` for why ILU loses despite
converging in far fewer iterations. ILU and exact `spsolve` remain selectable as references,
and the exact solve is the ground truth to judge any solver change against.

Peak memory is dominated by full-resolution float32 temporaries in `adjust_exposure` and the
fusion stage (~5x one full-res RGB float32 buffer), not by the sparse system.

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
