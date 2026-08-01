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

## Memory

Peak memory is set by full-resolution float32 temporaries, not by the sparse system: the
solve runs on the `scale`-reduced grid and never exceeds ~0.8 of one full-res RGB float32
frame.

The whole-process peak is ~7.9 frames above baseline and it lands in `float32_to_uint8`,
called from `utils/sodef.py` on the fused output while `enhancement_map` and
`enhanced_image` are both still live. That is what the 950 MB guard in `app.py` actually
trips on, which puts the ceiling at ~9.3 MP (measured: 9.0 MP peaks at 927 MB, 10.0 MP at
1017 MB). `adjust_exposure` costs 4.5 frames and `load_image` 1.6, so neither is the
binding constraint.

Two dtype traps produced full-resolution float64 arrays here and are worth checking for
elsewhere. Under NEP 50 a *numpy* scalar is not weak, so `float32_array * np.float64_scalar`
promotes the whole array; a python float would not. And `uint8_array / uint8_scalar` yields
float64, so cast before dividing rather than after. Note the fix for the first is to keep
the numpy scalar and multiply *in place* (numpy then computes in float64 a block at a time
and rounds each block into the float32 destination, which is bit-identical); demoting the
scalar to a python float changes about a third of the output values.

Any change in this area must be proven bit-identical: `harness/` on the C++ port branch
runs the pipeline headlessly and `harness/verify_oracle.py` checks it against the real
`bimef()` path.

## Maintaining this file

Keep this file for knowledge useful to almost every future agent session in this project.
Do not repeat what the codebase already shows; point to the authoritative file or command instead.
Prefer rewriting or pruning existing entries over appending new ones.
When updating this file, preserve this bar for all agents and keep entries concise.
