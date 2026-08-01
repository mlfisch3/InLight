# Development notes

Working notes for contributors: how to run the app, how to drive the pipeline outside
Streamlit, and the sharp edges that are easy to trip over.

## Repository layout

- `main.py`, `app.py`, `utils/` - the Streamlit web app and the original algorithm.
- `examples/` - the photographs used as the regression corpus.

The portable C++ core and the harness that measures it against this Python live in a separate repository and are not part of this tree.
The dependency runs one way only: that harness reads a checkout of this repository for `utils/` and `examples/` and never writes to it, so nothing here depends on it.

## Running the app

The entry point is `main.py`, not `app.py` - see `Procfile`. `streamlit run app.py` fails
immediately with `st.session_state has no attribute "debug"`, because `main.py` initialises
the session (`utils/session.py`) before calling `run_app()`.

A virtualenv holding only the numeric dependencies (numpy, scipy, Pillow, OpenCV) is not
enough to run the app; it also needs `streamlit`, `pandas`, `psutil` and `pympler`. Install
everything with `pip install -r requirements.txt` first.

## Working with the pipeline headlessly

Every module in `utils/` does `import streamlit` at module scope and reads
`st.session_state` inside its functions, and `utils/config.py` derives the project root
from `sys.path[0]`. So the pipeline cannot simply be imported outside a Streamlit session.

The numerics themselves are pure and can be driven directly once the imports resolve:
`delta`, `convolve`, `construct_map_cyclic`, `solve_sparse_system`, `adjust_exposure`,
`calculate_fusion_weights`, `fuse_image`, and everything in `array_tools`. What blocks a
plain script is the module-level imports, not those functions.

Driving the pipeline headlessly therefore needs two things, and both are easy to get wrong.
Stand-ins for `streamlit`, `pandas`, `psutil` and `pympler` must sit on `sys.path` ahead of the real packages; the numeric path uses none of the four, so the stubs can be small.
And any `sys.path` insertion must go at position 1 or later, never at 0, because `utils/config.py` reads `sys.path[0]` to find the project root and inserting ahead of it silently moves that root up a directory and breaks the config load.
The comparison harness in the separate core repository already solves both, so look there before writing another one.
Keep `streamlit` out of any new numeric code.

## The on-disk caches

`NPY/` and `IMAGES/` are caches keyed by a hash of the input and the *user-facing*
parameters. Solver settings are not part of the key, so a cached result will be reused
across a solver change: delete the contents of both directories (keep the tracked
`tmp.text`) before any before/after measurement.

## The Python under `utils/` is the reference implementation

`utils/` is a correct, from-the-paper implementation of BIMEF, and getting BIMEF right from the paper was the hard part of this project.
The C++ core in the separate repository is validated against it, so changing these numerics silently invalidates that comparison.
Change them deliberately or not at all, and re-baseline the comparison there when you do.
That harness also checks that its headless oracle still reproduces the real `bimef()` byte for byte, which is the check that catches a change under `utils/`.

## The linear solver

The illumination system matrix from `construct_map_cyclic` is symmetric positive definite and
strictly diagonally dominant in every row, with 5 non-zeros per row. It needs almost no
preconditioning; the default is diagonal (Jacobi) CG. See the docstring of
`solve_sparse_system` in `utils/edge_preserving_smoother.py` for why ILU loses despite
converging in far fewer iterations. ILU and exact `spsolve` remain selectable as references,
and the exact solve is the ground truth to judge any solver change against.

## Where the memory goes

Not the sparse system.
The solve runs on the `scale`-reduced grid and never exceeds about 0.8 of one
full-resolution RGB float32 frame, which is the unit worth counting in here.

The process peak is about 7.9 frames above baseline, and it lands in `float32_to_uint8`
during the fusion save, called from `utils/sodef.py` on the fused output while
`enhancement_map` and `enhanced_image` are both still live.
That is what the 950 MB guard in `app.py` trips on, which puts the working ceiling at
roughly 9.3 MP: a 9.0 MP input peaks at 927 MB and a 10.0 MP input at 1017 MB.
Full-resolution temporaries elsewhere are large but sit below that peak.
`adjust_exposure` costs 4.5 frames and `load_image` 1.6, so neither is the binding
constraint and trimming them does not move the ceiling.

If you do trim them, watch the dtypes.
Under NEP 50 a numpy scalar is not weak, so `float32_array * np.float64_scalar` promotes
the whole array to float64, and `uint8_array / uint8_scalar` evaluates as float64 as well.
Cast before dividing rather than after, and apply a float64 scalar with an in-place
multiply: in place, numpy still computes in float64, a block at a time, rounding each
block back into the float32 destination, so the values are unchanged.
`beta` in `applyK` is the live example, and it has to stay a numpy float64.
Demoting it to a plain Python float also removes the promotion, but it moves the
arithmetic into float32 and changes about a third of the output values.

## Known issues, measured but not fixed

- The `.npy` cache key derives from the *filename*, so two users uploading different files
  with the same name get each other's results.
- `normalize_array` mutates its input in place, so the "original" shown in the before/after
  view has already had its global minimum subtracted.
