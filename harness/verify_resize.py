"""Check the ported Pillow kernel against the real Pillow, bit for bit.

The mobile investigation measured that no OpenCV interpolation matches PIL's bicubic
with antialiasing - worst case 44% of full range on a downscale - so the kernel was
ported rather than substituted. This is the test that keeps it honest, and it runs
against the installed Pillow rather than a frozen fixture, so a Pillow upgrade that
changes the kernel shows up here instead of as drifting output months later.

    python harness/verify_resize.py [--probe cpp/build/resize_probe]
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys

import numpy as np

from _bootstrap import REPO_ROOT

from PIL import Image  # noqa: E402


def run_probe(probe: str, src: np.ndarray, out_rows: int, out_cols: int, nearest=False):
    payload = struct.pack("<4i", src.shape[0], src.shape[1], out_rows, out_cols)
    payload += np.ascontiguousarray(src, dtype="<f4").tobytes()
    cmd = [probe] + (["--nearest"] if nearest else [])
    result = subprocess.run(cmd, input=payload, capture_output=True, check=True)
    expected = out_rows * out_cols * 4
    if len(result.stdout) != expected:
        raise RuntimeError(
            f"probe returned {len(result.stdout)} bytes, expected {expected}: "
            f"{result.stderr.decode(errors='replace')}"
        )
    return np.frombuffer(result.stdout, dtype="<f4").reshape(out_rows, out_cols)


def pillow_bicubic(src: np.ndarray, out_rows: int, out_cols: int) -> np.ndarray:
    # PIL's size is (width, height), the reverse of numpy's index order - the same
    # transposition utils/array_tools.py imresize performs.
    return np.array(Image.fromarray(src).resize((out_cols, out_rows)), dtype=np.float32)


def pillow_nearest(mask: np.ndarray, out_rows: int, out_cols: int) -> np.ndarray:
    resized = Image.fromarray(mask.astype(bool)).resize((out_cols, out_rows))
    return np.array(resized, dtype=bool).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--probe", default=os.path.join(REPO_ROOT, "cpp", "build", "resize_probe")
    )
    args = parser.parse_args()
    if not os.path.isfile(args.probe):
        print(f"probe not built: {args.probe}\nbuild it with cmake first", file=sys.stderr)
        return 2

    rng = np.random.default_rng(20260731)
    failures = 0
    checks = 0

    # Shapes chosen to cover the cases the pipeline actually hits: the 0.1 downscale of
    # a photograph, the matching upscale back to full size, the 50x50 exposure-search
    # decimation, plus odd and extreme aspect ratios.
    cases = [
        ((1080, 1920), (108, 192)),
        ((108, 192), (1080, 1920)),
        ((1080, 1920), (50, 50)),
        ((480, 640), (48, 64)),
        ((33, 41), (7, 5)),
        ((7, 5), (33, 41)),
        ((64, 64), (64, 64)),
        ((91, 3), (3, 91)),
        ((17, 17), (1, 1)),
        ((5, 5), (200, 3)),
    ]

    print(f"{'source':>14} {'target':>14} {'kind':>8} {'mismatches':>11} {'max abs diff':>13}")
    for (in_shape, out_shape) in cases:
        src = rng.random(in_shape).astype(np.float32)
        got = run_probe(args.probe, src, out_shape[0], out_shape[1])
        want = pillow_bicubic(src, out_shape[0], out_shape[1])
        bad = int(np.count_nonzero(got != want))
        diff = float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64))))
        checks += 1
        if bad:
            failures += 1
        print(
            f"{str(in_shape):>14} {str(out_shape):>14} {'bicubic':>8} "
            f"{bad:>11d} {diff:>13.3e}"
        )

    # The boolean-mask path, which PIL forces to nearest neighbour.
    for (in_shape, out_shape) in [((1080, 1920), (50, 50)), ((97, 51), (50, 50)),
                                  ((13, 29), (7, 41))]:
        mask = (rng.random(in_shape) > 0.5).astype(np.float32)
        got = run_probe(args.probe, mask, out_shape[0], out_shape[1], nearest=True)
        want = pillow_nearest(mask, out_shape[0], out_shape[1])
        bad = int(np.count_nonzero(got != want))
        checks += 1
        if bad:
            failures += 1
        print(
            f"{str(in_shape):>14} {str(out_shape):>14} {'nearest':>8} "
            f"{bad:>11d} {0.0:>13.3e}"
        )

    print()
    if failures:
        print(f"FAILED: {failures} of {checks} cases differ from Pillow")
        return 1
    print(f"all {checks} cases bit-exact against Pillow {Image.__version__ if hasattr(Image, '__version__') else ''}".rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
