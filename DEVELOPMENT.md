# Development notes

Working notes for contributors: how to run the app, how to drive the pipeline outside
Streamlit, and the sharp edges that are easy to trip over.

## Repository layout

- `main.py`, `app.py`, `utils/` - the Streamlit web app and the original algorithm.
- `examples/` - the photographs used as the regression corpus.
- `bench/` - a headless driver for measuring peak memory and for hashing the intermediates.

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
`st.session_state` has to be supplied; the numeric path touches no other streamlit symbol, so replacing that one attribute with a dict that also allows attribute access is enough, and the real packages can otherwise be imported as they are. Stand-ins for `streamlit`, `pandas`, `psutil` and `pympler` on `sys.path` ahead of the real packages work too, and are what you want when the real packages are not installed at all.
And any `sys.path` insertion must go at position 1 or later, never at 0, because `utils/config.py` reads `sys.path[0]` to find the project root and inserting ahead of it silently moves that root up a directory and breaks the config load.
`bench/driver.py` here and the comparison harness in the separate core repository both solve this, so start from one of them before writing another.
Keep `streamlit` out of any new numeric code.

## Measuring the memory

`bench/driver.py` drives the numeric half of `run_app()` headlessly and reports peak RSS.
It sits in `bench/` on purpose: `utils/config.py` derives the project root from
`os.path.split(sys.path[0])[0]`, so a script exactly one directory below the root is what
makes that resolve correctly.
It imports the real `streamlit`, `pandas`, `psutil` and `pympler` so the process baseline
matches the deployed app, and replaces only `st.session_state`.

- `measure <image> <WxH|megapixels|native>` - peak RSS, RSS at the point the `app.py` guard
  reads it, and the peak expressed in full-resolution RGB float32 frames.
- `profile <image> <size>` - the same run with the fusion/save calls wrapped, so the peak is
  attributed to a named call rather than guessed at.
- `sweep <images...>` - runs the pipeline on each image and SHA-256s every `.npy` and every
  saved image, which is the check that a memory change left the numerics alone.
- `bench/measure_all.sh <label>` - `measure` at the five resolutions the memory work is
  judged on. Set `PY` to an interpreter that has `requirements.txt` installed.

Run each `measure` in its own process; peak RSS is a high-water mark and does not reset.
Clear `NPY/` and `IMAGES/` first - the driver does this itself, for the reason in the next
section.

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

The process peak is now about 4.7 frames above baseline and lands inside `fuse_image`,
in the `float32_to_uint8` call on the exposure-adjusted term.
`adjust_exposure` is immediately behind it at 4.5 frames, so there is only about
0.2 of a frame left to win in the fusion block before the exposure stage becomes the
binding constraint again.
`load_image` costs 1.8 frames and the smoother 1.8, and neither is close to binding.

Measure with `bench/driver.py` - see "Measuring the memory" below.

It used to be 7.9 frames, and the peak used to land in `float32_to_uint8` called from
`utils/sodef.py` on the *already uint8* fused output.
That is the promotion trap described below, in its most expensive form: on a uint8 input
the `array / array_max` and `255 * array` steps each evaluated as a float64 array at full
resolution, two frames apiece.
`float32_to_uint8` now handles a uint8 input through a lookup table over its at most 256
distinct values, which is bit-identical because every step is elementwise, and holds 256
float64 entries instead of two full-resolution float64 frames.
Alongside that, `fuse_image` scales its two products in place, and `bimef` drops
`enhancement_map` as soon as its PNG is written rather than holding it until the end of
the block.

Against the 950 MB guard in `app.py` that moved the working ceiling from about
8.1 MP to about 13.6 MP as measured here (a 215 MB process baseline; the before-curve
crosses 950 MB between 8.0 MP at 936 MB and 8.5 MP at 981 MB, the after-curve between
13.0 MP at 916 MB and 14.0 MP at 971 MB).
The earlier recorded ceiling of 9.3 MP was taken on a leaner baseline of about 117 MB;
the resolution-dependent part of both measurements agrees to within 1%, so on that
baseline the same change puts the ceiling at about 15.5 MP.
Quote the frame count rather than the megapixel figure when comparing across machines -
the baseline moves with the installed package set, the frame count does not.

Note that the guard cannot prevent the allocation that would kill the process: it runs at
`app.py:590`, well after `bimef()` has returned at `app.py:293`, so all it can do is clear
the cache afterwards.

| input | before, peak RSS | after, peak RSS |
| --- | --- | --- |
| 1080p (1920x1080, 2.07 MP) | 403 MB (7.93 frames) | 328 MB (4.75 frames) |
| 4K (3840x2160, 8.29 MP) | 957 MB (7.82 frames) | 657 MB (4.65 frames) |
| 9.0 MP | 1027 MB (7.89 frames) | 692 MB (4.63 frames) |
| 10.0 MP | 1108 MB (7.81 frames) | 746 MB (4.64 frames) |
| 12.0 MP | 1299 MB (7.89 frames) | 864 MB (4.73 frames) |

Whatever you trim next, watch the dtypes.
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
