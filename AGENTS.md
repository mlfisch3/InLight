# Project agent memory

This file is the project's committed home for project-intrinsic agent knowledge: build, test, release, architecture, and sharp-edge notes that should travel with the code.

## Running the app

Entry point is `main.py`, not `app.py` - see `Procfile`. `streamlit run app.py` fails
immediately with `st.session_state has no attribute "debug"`, because `main.py` initialises
the session (`utils/session.py`) before calling `run_app()`.

Dependencies live in `.venv` (`.venv/bin/python -m streamlit run main.py`).

## Working with the pipeline headlessly

Every module in `utils/` imports `streamlit` and reads `st.session_state`, so most of the
pipeline cannot be imported and run outside a Streamlit session. The exceptions are the pure
functions - `delta`, `convolve`, `construct_map_cyclic`, `solve_sparse_system`,
`adjust_exposure`, `calculate_fusion_weights`, `fuse_image`, everything in `array_tools` -
which can be driven directly from a script for benchmarking or numerical comparison.

`NPY/` and `IMAGES/` are on-disk caches keyed by a hash of the input and the *user-facing*
parameters. Solver settings are not part of the key, so a cached result will be reused across
a solver change: delete the contents of both directories (keep the tracked `tmp.text`) before
any before/after measurement.

## The linear solver

The illumination system matrix from `construct_map_cyclic` is symmetric positive definite and
strictly diagonally dominant in every row, with 5 non-zeros per row. It needs almost no
preconditioning; the default is diagonal (Jacobi) CG. See the docstring of
`solve_sparse_system` in `utils/edge_preserving_smoother.py` for why ILU loses despite
converging in far fewer iterations. ILU and exact `spsolve` remain selectable as references.

Peak memory is dominated by full-resolution float32 temporaries in `adjust_exposure` and the
fusion stage (~5x one full-res RGB float32 buffer), not by the sparse system.

## Maintaining this file

Keep this file for knowledge useful to almost every future agent session in this project.
Do not repeat what the codebase already shows; point to the authoritative file or command instead.
Prefer rewriting or pruning existing entries over appending new ones.
When updating this file, preserve this bar for all agents and keep entries concise.
