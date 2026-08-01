"""Prove that harness/oracle.py reproduces the genuine production call path.

oracle.py reimplements the session-state and caching orchestration around the
production numerics. That reimplementation is only trustworthy if it is checked, so
this script runs the *real* bimef() - the same function app.py calls - against a
stubbed Streamlit with a fully wired session_state and temporary cache directories,
and requires a byte-identical result.

    python harness/verify_oracle.py [image ...]

Everything under utils/ is imported unmodified.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

import numpy as np

from _bootstrap import EXAMPLES_DIR

import streamlit as st  # noqa: E402  (the stub)

import oracle  # noqa: E402
from utils.io_tools import load_image  # noqa: E402
from utils.session import Keys  # noqa: E402
from utils.sodef import bimef  # noqa: E402


def run_production(image_path: str, params: oracle.Params, workdir: str):
    """Drive the unmodified bimef() exactly as app.py does."""
    npy_dir = os.path.join(workdir, "NPY")
    image_dir = os.path.join(workdir, "IMAGES")
    os.makedirs(npy_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)

    state = st.session_state
    state.clear()
    state.npy_dir = npy_dir
    state.image_dir = image_dir
    state.memmapped = {}
    state.keys_to_npy = {}
    state.keys_to_images = {}
    state.keys_to_shape = {}
    state.mmap_file_wref_lookup = {}
    state.saved_images = {}
    state.exposure_ratios = {}
    state.input_file_path = image_path
    state.input_source = "file"
    state.debug = False

    input_key = load_image(image_path, "file")
    _image_u8, image_01, image_01_max = state.memmapped[input_key]

    state.keys_ = Keys(
        input_key,
        params.scale,
        params.kernel_parallel,
        params.kernel_orthogonal,
        params.sharpness,
        params.texture_style,
        params.lamda,
        params.power,
        params.exposure_ratio_in,
        params.color_gamma,
        params.a,
        params.b,
        params.lo,
        params.hi,
    )

    enhanced, exposure_ratio = bimef(
        image_01,
        image_01_max,
        exposure_ratio_in=params.exposure_ratio_in,
        scale=params.scale,
        power=params.power,
        lamda=params.lamda,
        a=params.a,
        b=params.b,
        lo=params.lo,
        hi=params.hi,
        texture_style=params.texture_style,
        kernel_shape=(params.kernel_parallel, params.kernel_orthogonal),
        sharpness=params.sharpness,
        color_gamma=params.color_gamma,
        CG_TOL=params.cg_tol,
        LU_TOL=params.lu_tol,
        MAX_ITER=params.cg_maxiter,
        FILL=params.fill,
        return_texture_weights=True,
    )
    return np.array(enhanced), float(exposure_ratio)


def main(argv):
    images = argv[1:]
    if not images:
        images = [
            os.path.join(EXAMPLES_DIR, name)
            for name in ("bus.jpg", "twilight.jpg", "school.jpg", "storefront.jpg", "lot.jpg")
        ]

    # The production configuration, so the comparison is against what actually ships.
    # Since PR #1 that is the diagonal preconditioner at rtol 0.01, maxiter 250, which
    # is what oracle.Params already defaults to.
    params = oracle.Params()

    failures = 0
    print(f"{'image':<24} {'shape':>14} {'k prod':>8} {'k oracle':>9} {'max|diff|':>10}  verdict")
    for path in images:
        if not os.path.isfile(path):
            print(f"{os.path.basename(path):<24} missing, skipped")
            continue
        workdir = tempfile.mkdtemp(prefix="inlight_verify_")
        try:
            production, k_production = run_production(path, params, workdir)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        result = oracle.enhance(oracle.load_bgr(path), params)
        headless = result.enhanced

        max_diff = int(
            np.max(np.abs(production.astype(np.int32) - headless.astype(np.int32)))
        )
        identical = max_diff == 0 and k_production == result.exposure_ratio
        if not identical:
            failures += 1
        print(
            f"{os.path.basename(path):<24} {str(production.shape):>14} "
            f"{k_production:>8.4f} {result.exposure_ratio:>9.4f} {max_diff:>10d}  "
            f"{'IDENTICAL' if identical else 'MISMATCH'}"
        )

    print()
    if failures:
        print(f"FAILED: {failures} image(s) differ from the production call path")
        return 1
    print("oracle.py reproduces the production bimef() path byte for byte")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
