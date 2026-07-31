"""Headless InLight oracle.

Runs the shipping algorithm outside Streamlit so it can be compared against the C++
core. Every numeric operation is performed by the **unmodified** production code in
utils/; only the session-state and disk-caching orchestration is reimplemented here,
because that is what makes the production entry points unimportable rather than what
computes the pixels.

Reimplemented (orchestration only):
  - the memmap/npy caching wrapper around each stage
  - the texture-weight branch, which in production is 100 lines of cache bookkeeping
    around four lines of arithmetic

Taken verbatim from production:
  normalize_array, imresize, delta, convolve, construct_map_cyclic,
  solve_sparse_system, calculate_fusion_weights, adjust_exposure, fuse_image, entropy,
  geometric_mean, applyK, optimize_exposure_ratio

harness/verify_oracle.py checks this file against the genuine bimef() call path and
requires a byte-identical result.

Two solver modes:
  'ilu'  - what ships today: incomplete-LU preconditioner, rtol 0.1, maxiter 50.
  'diag' - what the C++ core does: diagonal (Jacobi) preconditioner, rtol 1e-2. The
           mobile investigation measured this as 9-14x faster than the ILU and
           simultaneously 7 dB closer to an exact solve.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import _bootstrap  # noqa: F401  (sets up sys.path as a side effect of importing)

import cv2  # noqa: E402
from scipy import signal  # noqa: E402
from scipy.sparse.linalg import LinearOperator, cg  # noqa: E402

from utils.array_tools import imresize, normalize_array  # noqa: E402
from utils.edge_preserving_smoother import (  # noqa: E402
    construct_map_cyclic,
    convolve,
    delta,
    solve_sparse_system,
)
from utils.exposure import adjust_exposure  # noqa: E402
from utils.fusion import calculate_fusion_weights, fuse_image  # noqa: E402


@dataclass
class Params:
    """The shipping defaults, from utils/session.py."""

    scale: float = 0.1
    lamda: float = 0.3
    sharpness: float = 0.001
    kernel_parallel: int = 5
    kernel_orthogonal: int = 1
    texture_style: str = "I"
    power: float = 0.5
    exposure_ratio_in: float = -1
    a: float = -0.3293
    b: float = 1.1258
    lo: int = 1
    hi: int = 7
    npoints: int = 20
    color_gamma: float = 0.3981
    dim_threshold: float = 0.5
    dim_size: tuple = (50, 50)
    # Box-filter method for the texture weights.
    #   'fft'    - what production does: scipy.signal.convolve(method='fft').
    #   'direct' - straight summation, which is what the C++ core does. Diagnostic only:
    #              it isolates scipy's FFT round-off from genuine porting differences.
    conv_method: str = "fft"
    # Solver configuration.
    solver: str = "diag"  # 'diag' or 'ilu'
    cg_tol: float = 1e-2
    cg_maxiter: int = 500
    lu_tol: float = 0.015
    fill: int = 50


@dataclass
class Output:
    enhanced: np.ndarray = None
    exposure_ratio: float = 0.0
    cg_iterations: int = 0
    solve_shape: tuple = ()
    stages: dict = field(default_factory=dict)


def load_bgr(path: str) -> np.ndarray:
    """Decode with the same reader the production app uses."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _convolve_direct(gradient_v, gradient_h, kernel_shape):
    """The same centred box filter, by direct summation instead of an FFT.

    Mirrors utils/edge_preserving_smoother.py convolve() including its crop offsets,
    but with method='direct' and float64 inputs. scipy's FFT path runs the transform in
    single precision, which costs about 1e-7 absolute in the convolution; the reciprocal
    1/(|conv|*|grad| + 0.001) then amplifies that to as much as 1e-2 in weights that
    reach 1000. Direct summation is the exact value the FFT approximates.
    """
    sigma_v, sigma_h = kernel_shape
    sigma_v += 1 - sigma_v % 2
    sigma_h += 1 - sigma_h % 2
    pad = [int(sigma_v / 2), int(sigma_h / 2)]
    kernel = np.ones((sigma_v, sigma_h))

    conv_v = signal.convolve(gradient_v.astype(np.float64), kernel, method="direct")[
        pad[0] : pad[0] + gradient_v.shape[0], pad[1] : pad[1] + gradient_v.shape[1]
    ]
    conv_h = signal.convolve(gradient_h.astype(np.float64), kernel.T, method="direct")[
        pad[1] : pad[1] + gradient_h.shape[0], pad[0] : pad[0] + gradient_h.shape[1]
    ]
    return conv_v, conv_h


def texture_weights(reduced, kernel_shape, sharpness, style, conv_method="fft"):
    """utils/edge_preserving_smoother.py calculate_texture_weights, minus the caching.

    The arithmetic below is copied verbatim from lines 111-131 of that file; everything
    removed was memmap bookkeeping and preview-image writing.
    """
    gradient_v, gradient_h = delta(reduced)
    if conv_method == "direct":
        convolution_v, convolution_h = _convolve_direct(gradient_v, gradient_h, kernel_shape)
    else:
        convolution_v, convolution_h = convolve(gradient_v, gradient_h, kernel_shape)

    if style == "I":
        weights_v = 1 / (np.abs(convolution_v) * np.abs(gradient_v) + sharpness)
        weights_h = 1 / (np.abs(convolution_h) * np.abs(gradient_h) + sharpness)
    elif style == "II":
        weights_v = 1 / (np.abs(gradient_v) + sharpness)
        weights_h = 1 / (np.abs(gradient_h) + sharpness)
    elif style == "III":
        weights_v = 1 / (np.abs(convolution_v) + sharpness)
        weights_h = 1 / (np.abs(convolution_h) + sharpness)
    else:  # 'IV' and 'V' compute the same expression in production
        if conv_method == "direct":
            convolution_v_abs, convolution_h_abs = _convolve_direct(
                np.abs(gradient_v), np.abs(gradient_h), kernel_shape
            )
        else:
            convolution_v_abs, convolution_h_abs = convolve(
                gradient_v, gradient_h, kernel_shape, return_level=-2
            )
        weights_v = convolution_v_abs / (np.abs(convolution_v) + sharpness)
        weights_h = convolution_h_abs / (np.abs(convolution_h) + sharpness)

    return weights_v, weights_h


def _solve_diag(matrix, reduced, rtol, maxiter):
    """Diagonally-preconditioned CG, the solver the C++ core implements.

    Not a modification of the production solver: production's solve_sparse_system is
    still used unchanged for the 'ilu' mode. This is the replacement being evaluated.
    """
    rows, cols = reduced.shape
    b = reduced.ravel(order="F").astype(np.float32)
    diagonal = matrix.diagonal().astype(np.float32)
    inverse = (1.0 / diagonal).astype(np.float32)

    iterations = 0

    def count(_x):
        nonlocal iterations
        iterations += 1

    preconditioner = LinearOperator(
        shape=matrix.shape, matvec=lambda r: r * inverse, dtype="float32"
    )
    solution, _info = cg(
        matrix,
        b,
        x0=b,
        rtol=rtol,
        maxiter=maxiter,
        M=preconditioner,
        callback=count,
    )
    return solution.astype(np.float32).reshape(rows, cols, order="F"), iterations


def enhance(image_bgr: np.ndarray, params: Params = None, keep_stages: bool = False) -> Output:
    """Run the full pipeline, stages 0-9."""
    params = params or Params()
    out = Output()

    # Stage 0 - normalise and take max(R,G,B).
    # normalize_array mutates its argument in place, so it gets a copy; production lets
    # it mutate the array it later stores as "the original".
    image_01 = normalize_array(image_bgr.copy())
    image_01_max = image_01.max(axis=2)
    restore_shape = image_01_max.shape

    # Stage 1 - downscale the illumination estimate.
    if params.scale <= 0 or params.scale >= 1:
        reduced = image_01_max
    else:
        reduced = imresize(image_01_max, params.scale)

    # Stage 2 - texture weights.
    weights_v, weights_h = texture_weights(
        reduced,
        (params.kernel_parallel, params.kernel_orthogonal),
        params.sharpness,
        params.texture_style,
        params.conv_method,
    )

    # Stage 3 - assemble A = I + lambda * L_W.
    matrix = construct_map_cyclic(weights_v, weights_h, params.lamda)

    # Stage 4 - solve.
    if params.solver == "exact":
        # Ground truth for this linear system: production's own direct sparse solve.
        # Used to judge the ILU-versus-diagonal choice rather than to ship.
        smoothed = solve_sparse_system(matrix, reduced, method="direct")
        iterations = 0
    elif params.solver == "ilu":
        smoothed = solve_sparse_system(
            matrix,
            reduced,
            method="cg",
            CG_prec="ILU",
            CG_TOL=params.cg_tol,
            LU_TOL=params.lu_tol,
            MAX_ITER=params.cg_maxiter,
            FILL=params.fill,
            x0=None,
        )
        iterations = -1
    elif params.solver == "diag":
        smoothed, iterations = _solve_diag(matrix, reduced, params.cg_tol, params.cg_maxiter)
    else:
        raise ValueError(f"unknown solver {params.solver!r}")

    # Stage 5 - upsample and clip.
    illumination = np.clip(imresize(smoothed, size=restore_shape), 0.0, 1.0)

    # Stage 6 - fusion weights.
    fusion_weights = calculate_fusion_weights(illumination, params.power, image_01.ndim)

    # Stages 7 and 8 - exposure ratio search and exposure application.
    adjusted, exposure_ratio = adjust_exposure(
        image_01,
        illumination,
        params.a,
        params.b,
        exposure_ratio=params.exposure_ratio_in,
        dim_threshold=params.dim_threshold,
        dim_size=params.dim_size,
        lo=params.lo,
        hi=params.hi,
        color_gamma=params.color_gamma,
        npoints=params.npoints,
    )

    # Stage 9 - fuse.
    _enhancement_map, enhanced = fuse_image(image_01, adjusted, fusion_weights)

    out.enhanced = enhanced
    out.exposure_ratio = float(exposure_ratio)
    out.cg_iterations = iterations
    out.solve_shape = reduced.shape
    if keep_stages:
        out.stages = {
            "image_01": image_01,
            "image_01_max": image_01_max,
            "reduced": reduced,
            "weights_v": weights_v,
            "weights_h": weights_h,
            "smoothed": smoothed,
            "illumination": illumination,
            "fusion_weights": fusion_weights,
            "adjusted": adjusted,
        }
    return out
