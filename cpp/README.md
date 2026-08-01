# InLight core - portable C++20 implementation

Phase 1 of the mobile app: the enhancement pipeline as a dependency-free C++20 library
with a C ABI, plus a harness that measures it against the Python implementation.

There is no Android, iOS, UI, threading or SIMD work here, and none is implied.
This directory adds files only; nothing in the Streamlit app or under `utils/` is touched.

## What it is

The BIMEF pipeline (Ying et al. 2017) as it ships in this repo, stages 0 to 9: normalise,
estimate illumination, solve an edge-preserving smoothing problem on a reduced grid,
upsample, choose an exposure ratio by entropy maximisation, brighten, and fuse.

- **No dependencies.** No OpenCV, no BLAS, no FFT, no linear algebra library, no sparse
  matrix type. The whole core is about 1,100 lines including comments.
- **C ABI** (`include/inlight/inlight.h`), so the later Android JNI and iOS bindings are
  mechanical. No C++ types cross the boundary.
- **No file I/O, no image formats, no globals, no threads** in the library. Image decode
  and encode live in the test harness, and only there.
- **Deterministic.** The same input and parameters produce byte-identical output.

`color_gamma` is implemented with its 0.3981 default, including both the `color_gamma=0`
and `color_gamma=1` behaviours and the blend between them. It is the captain's fix for
false colour in near-black regions and is treated as mandatory, not as a tuning knob.
`test_api.cpp` asserts that it actually reduces channel spread in near-black regions and
that the default sits between the two extremes.

## Layout

```
cpp/
  include/inlight/inlight.h  the C ABI - the only thing a platform binding needs
  src/plane.hpp              flat buffers and 2-D views (a hand-rolled std::mdspan)
  src/numeric.hpp            numpy-compatibility primitives: the uint8 cast, the
                             camera response curve, histogram entropy
  src/resize.cpp             Pillow's resampling kernel, ported
  src/solver.cpp             the 5-plane stencil and diagonally-preconditioned CG
  src/pipeline.cpp           stages 0-9
  src/inlight.cpp            argument validation and the extern "C" boundary
  tools/inlight_cli.cpp      PPM in, PPM out - the harness driver
  tools/resize_probe.cpp     exposes the resize kernel for checking against Pillow
  tests/                     30 unit tests, no test framework dependency
harness/
  oracle.py                  the Python oracle, headless
  verify_oracle.py           proves oracle.py matches the real bimef() byte for byte
  verify_resize.py           proves the ported kernel matches Pillow bit for bit
  compare.py                 the corpus comparison
  determinism.py             byte-identical output across processes
  stub/                      streamlit, pandas, psutil, pympler stand-ins
```

## Build

Needs CMake 3.16+ and a C++20 compiler. Tested with GCC 11.4 on Linux.

```sh
cd cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/inlight_tests
```

Warnings are on and are errors: `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
-Wdouble-promotion -Wold-style-cast -Wshadow -Werror`. `-Wconversion` and
`-Wdouble-promotion` are deliberate - two accidental float64 promotions in the Python are
part of what this port exists to eliminate, and here the same mistake fails the build.

Both a static and a shared library are produced; the shared one is what a JNI or Swift
consumer loads.

## Run the comparison

The harness uses the project venv and imports the **unmodified** `utils/` modules through
small stand-ins for `streamlit`, `pandas`, `psutil` and `pympler`, none of which the
numeric path uses.

```sh
cd harness
../.venv/bin/python verify_oracle.py     # oracle == production bimef()
../.venv/bin/python verify_resize.py     # resize kernel == Pillow
../.venv/bin/python compare.py           # C++ vs oracle, whole corpus
../.venv/bin/python compare.py --stages  # per-stage, to localise any difference
../.venv/bin/python determinism.py       # byte-identical across runs
```

Images reach both implementations as identical bytes via PPM, so no second decode or
colour conversion can sit between them.

## Measured agreement

35 JPEG photographs from `examples/`, 0.23 to 12.2 MP, shipping defaults
(`scale=0.1`, `lamda=0.3`, `power=0.5`, `color_gamma=0.3981`).

### Against the shipping Python

Since PR #1 the Python uses the same diagonally-preconditioned CG at `rtol=0.01` that
this core implements, so a single comparison is now both the porting check and the
shipping check.

| | |
|---|---|
| max difference | **1 level out of 255**, on all 35 images |
| mean difference | **0.0001 levels** |
| pixels differing at all | **0.01%** |
| PSNR | **85.7 to 92.7 dB** |
| exposure ratio `k` | **identical on 35/35** |

Accuracy is now indistinguishable from the Python's. Judged against production's own
direct sparse solve (`solve_sparse_system(method='direct')`) as ground truth, over seven
images spanning 2 to 12 MP, the C++ and the shipping Python are both **58.41 dB** from
exact, differing by **0.001 dB**.

### Against the previous ILU solver, for context

This says nothing about the port; it records how much a user's output moved when PR #1
landed, and is kept because the comparison is still selectable in the harness
(`oracle.Params(solver="ilu", cg_tol=0.1, cg_maxiter=50)`).

| | |
|---|---|
| max difference | 2 to 8 levels |
| mean difference | 0.40 levels |
| PSNR | 47.6 to 54.7 dB |

| | vs exact |
|---|---|
| C++ core and shipping Python | **58.41 dB** |
| previous ILU solver | 51.00 dB |

The mobile investigation predicted 51.90 and 59.20 dB for `bus.jpg`; measured here, 51.90
and 59.19.

### Stage by stage

`compare.py --stages` compares intermediates rather than only the final image, which is
what localises a difference instead of leaving it a mystery.

| stage | agreement |
|---|---|
| reduced illumination estimate (stage 1) | **bit-exact**, 0.0 |
| texture weights (stage 2) | **bit-exact**, 0 of 20,736 float32 values differ |
| solved illumination map (stage 4) | ~5e-6 |
| upsampled illumination (stage 5) | ~5e-6 |
| final image (stage 9) | max 1 level, 0.01% of pixels |

The texture weights are bit-exact only when the oracle is run with `--conv direct`; see
deviation 2 below.

### Resize kernel

13 of 13 configurations **bit-exact** against Pillow 12.3.0, covering the 0.1 downscale
and matching upscale the pipeline performs, the 50x50 exposure-search decimation, the
identity case, and extreme aspect changes. The boolean-mask nearest-neighbour path is
included.

### Determinism

Five separate processes over three images produce identical SHA-256 digests, at image
heights both aligned and unaligned to the 64-row block size.

### Speed

Single-threaded, Release, i9-12900H, one core:

| image | MP | C++ s | C++ s/MP | Python s/MP | speedup | CG iterations |
|---|---|---|---|---|---|---|
| bus.jpg | 2.07 | 0.143 | 0.069 | 0.177 | 2.6x | 109 |
| spiral.jpg | 7.94 | 0.568 | 0.072 | 0.202 | 2.8x | 115 |
| cylinder.jpg | 12.19 | 0.892 | 0.073 | 0.216 | 3.0x | 115 |

The Python column is `oracle.enhance` on the merged `main`, so it is a compute-to-compute
comparison with the disk and preview layer excluded from both sides. The full Streamlit
path is slower again: the investigation measured roughly 40-50% of its wall clock going
to `.npy` writes and preview PNG encoding, none of which survives the port.

**2.6 to 3.0x faster than the Python**, single-threaded, with no threading and no SIMD
work, both of which are deliberately out of scope. CG iteration counts land in the
predicted 99-116 band and are flat in problem size.

## Deviations from the Python, and their causes

Every difference above traces to one of these. All are understood; none is undiagnosed.

**1. The solver is no longer a deviation.** It was: this core was written against the
diagonal preconditioner at `rtol=0.01` while the Python still used incomplete-LU at
`rtol=0.1`, and that was the single largest source of difference at 2 to 8 levels. PR #1
moved the Python to the same solver, so the two now agree to within 0.001 dB of the exact
solve and the deviation has closed. Nothing in the C++ changed.

**2. The 5-tap box filter is a direct sum, not an FFT.** The Python calls
`scipy.signal.convolve(method='fft')` with a kernel of ones. scipy runs that transform in
single precision, costing about 1e-7 absolute in the convolution; the reciprocal
`1/(|conv|*|grad| + 0.001)` then amplifies it to as much as 9.3e-3 in weights that reach
1000. Direct summation is the exact value the FFT approximates, so the C++ is the more
accurate of the two, and an FFT dependency is excluded by the brief anyway. Running the
oracle with `--conv direct` makes the weights agree bit for bit, which is how this was
attributed rather than assumed.

**3. CG arithmetic and vector ordering.** Same algorithm, same preconditioner, same
tolerance, but the dot products accumulate in double over a row-major grid where SciPy
accumulates in float32 over a Fortran-ordered vector. Both are correct solutions of a
bit-identical linear system and both sit ~5.7e-4 from the exact solve at `rtol=0.01`;
they differ from each other by ~5e-6, roughly 1% of the tolerance-induced error they
share. Tightening the tolerance to 1e-6 does not close the gap, confirming it is a
float32 round-off floor rather than incomplete convergence. The double accumulation is
what makes the result reproducible run to run.

This is now the largest remaining deviation, and it is the one that produces the 1-level
differences reported above.

Those ~5e-6 in the illumination map are what flip 0.01% of output pixels by one level:
they are pixels sitting exactly on a `uint8` truncation boundary.

**4. `float32_to_uint8`'s global rescale is omitted from the fuse.** The Python divides by
the array maximum when it exceeds 1. At that point the adjusted image is clipped to 1 and
non-negative, the original is in [0,1] and the weights are in [0,1], so both products are
in [0,1] and the rescale can never fire. Dropping a provably inert global scan is also
what keeps stage 9 expressible over an independent row block.

**5. The input is never mutated.** `normalize_array` modifies its argument in place, so
the "original" the Streamlit app shows in its before/after view has already had its
global minimum subtracted. The core takes a const pointer and a test asserts the input
buffer is untouched. This changes nothing about the output.

**6. `pow` comes from the platform libm.** Verified bit-identical to `np.power` on this
platform across three gamma values and 20,000 samples each. A different libm on ARM could
differ by an ULP, which would be visible only as a handful of one-level pixels. Worth
re-measuring on device.

## Faithfully preserved quirks

These look like bugs and several are, but changing any of them changes output pixels, so
they are reproduced deliberately and commented at the point of use.

- **The global min-max input stretch**, rather than dividing by 255. A no-op on every
  natural photograph, substantial on a hazy or flash-lit one. `INLIGHT_NORMALIZE_DIVIDE_255`
  is available; the default matches the oracle. Whether to keep it is a captain decision
  (investigation §10).
- **The torus wrap.** Forward differences wrap the last row and column, so the linear
  system lives on a torus and the top of the image is coupled to the bottom.
- **numpy's wrapping float-to-uint8 cast.** 301.4 becomes 45, not 255. The exposure
  search genuinely produces values above 255 and the histogram it feeds depends on the
  wrap.
- **The 255-bin histogram over [0,255]**, which folds levels 254 and 255 into one bin.
- **`applyK`'s mixed precision.** The exponent narrows to float32 before the power, but
  beta stays float64 for the multiply. Doing it all in float32 disagrees with numpy on up
  to 38% of elements.
- **Nearest-neighbour resampling of the underexposed mask**, with the source coordinate
  accumulated rather than multiplied. PIL forces nearest for boolean arrays, and the
  accumulation differs from the closed form by an ULP - enough to pick the wrong source
  column for 98 of 2,500 mask pixels when resizing 1920 columns to 50.
- **`np.power(T, 0.5)`, not `sqrt(T)`.** They disagree on about 0.06% of inputs by one ULP.
- **Two independent truncations in the fuse**, which cost up to 2 levels of darkening.

## Structured for what comes next

Not built here, but the shape is in place so each is additive:

- **Row blocks.** Stages 6, 8 and 9 take a `RowBlock` and run in 64-row bands, so the
  brightened image is never materialised at full resolution. Memory tiling and thread
  fan-out both attach here without touching stage code.
- **Threading.** No shared mutable state and no globals. The fixed-order double
  accumulation in the CG dot products must keep a fixed reduction tree to stay
  deterministic.
- **Platform bindings.** The C ABI takes a packed byte buffer and a parameter struct and
  writes into a caller-allocated buffer, which is what JNI direct buffers and Swift
  `UnsafeMutablePointer` both want.
- **Caching.** The investigation's recommendation is to cache the full-resolution
  illumination map `T` only. The pipeline already isolates it; nothing else needs keeping.

## Known limits

- The solve grid must be at least 3x3, so `width * scale` and `height * scale` must both
  reach 3. Smaller inputs return `INLIGHT_ERR_SOLVE_GRID_TOO_SMALL` rather than producing
  a degenerate stencil.
- Peak memory is roughly 16 bytes per pixel of full-resolution float buffers plus the
  input and output, about 265 MB at 12 MP. The investigation's 130 MB analytic floor
  needs the tiling that is deliberately out of scope for this phase.
- Texture styles II to V are implemented for completeness but only style I is the
  default and only style I is covered by the corpus comparison.
