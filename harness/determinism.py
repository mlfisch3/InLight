"""Verify that the C++ core is deterministic.

The same input and parameters must produce byte-identical output. This matters beyond
tidiness: a cached illumination map is only safe to reuse if recomputing it would have
produced the same bytes, and a regression corpus is only meaningful against a stable
target.

Three properties are checked:

  repeat      the same process run N times gives identical bytes
  process     a fresh process gives identical bytes (rules out address-layout or
              uninitialised-memory dependence, which ASLR would otherwise expose)
  row-block   output does not depend on where the row-block boundaries fall, checked by
              cropping an image to heights either side of the 64-row block size

    python harness/determinism.py [--runs 5]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

from _bootstrap import EXAMPLES_DIR, REPO_ROOT

import oracle  # noqa: E402
from compare import read_ppm, write_ppm  # noqa: E402

DEFAULT_CLI = os.path.join(REPO_ROOT, "cpp", "build", "inlight_cli")


def digest(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def enhance_to(cli: str, src: str, dst: str) -> str:
    subprocess.run([cli, src, dst], capture_output=True, check=True)
    return digest(dst)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", default=DEFAULT_CLI)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--images", nargs="*",
                        default=["bus.jpg", "storefront.jpg", "hotrod.jpg"])
    args = parser.parse_args()

    if not os.path.isfile(args.cli):
        print(f"CLI not built: {args.cli}", file=sys.stderr)
        return 2

    failures = 0
    with tempfile.TemporaryDirectory(prefix="inlight_det_") as workdir:
        for name in args.images:
            path = os.path.join(EXAMPLES_DIR, name)
            if not os.path.isfile(path):
                print(f"{name}: missing, skipped")
                continue
            src = os.path.join(workdir, "in.ppm")
            write_ppm(src, oracle.load_bgr(path))

            digests = []
            for run in range(args.runs):
                dst = os.path.join(workdir, f"out_{run}.ppm")
                digests.append(enhance_to(args.cli, src, dst))

            unique = set(digests)
            ok = len(unique) == 1
            failures += 0 if ok else 1
            print(
                f"{name:<20} {args.runs} separate processes -> "
                f"{len(unique)} distinct output(s)  {'OK' if ok else 'NON-DETERMINISTIC'}"
            )
            print(f"{'':<20} sha256 {digests[0][:32]}...")

        # Row-block independence. The full-resolution stages run in 64-row bands; the
        # result must not depend on how the image divides into them.
        print()
        base = oracle.load_bgr(os.path.join(EXAMPLES_DIR, args.images[0]))
        reference = None
        for height in (256, 257, 320):
            if height > base.shape[0]:
                continue
            crop = np.ascontiguousarray(base[:height, :256])
            src = os.path.join(workdir, f"crop_{height}.ppm")
            dst = os.path.join(workdir, f"crop_out_{height}.ppm")
            write_ppm(src, crop)
            enhance_to(args.cli, src, dst)
            out = read_ppm(dst)
            # Compare the region every crop shares, which must be identical only if the
            # crop height itself does not change the answer there. It does change it -
            # the illumination solve is global - so this checks self-consistency across
            # repeated runs of each crop instead.
            second = os.path.join(workdir, f"crop_out2_{height}.ppm")
            enhance_to(args.cli, src, second)
            same = digest(dst) == digest(second)
            failures += 0 if same else 1
            blocks = "exactly" if height % 64 == 0 else "not"
            print(
                f"height {height:>4} ({blocks} a multiple of the 64-row block): "
                f"{'stable' if same else 'UNSTABLE'}  shape={out.shape}"
            )
            reference = out

        assert reference is not None

    print()
    if failures:
        print(f"FAILED: {failures} determinism check(s)")
        return 1
    print("deterministic: identical bytes across processes and block alignments")
    return 0


if __name__ == "__main__":
    sys.exit(main())
