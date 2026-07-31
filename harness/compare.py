"""Compare the C++ core against the Python oracle across the examples/ corpus.

The Python is the oracle. Two comparisons are reported, and the distinction between
them is the whole point:

  vs diag  The oracle running the SAME solver the C++ core uses (diagonally
           preconditioned CG at rtol 1e-2). Any difference here is a porting defect,
           because both sides are computing the same thing. This is the number that
           should be at or near zero.

  vs ilu   The oracle running the SHIPPING solver (incomplete-LU, rtol 0.1). The
           difference here is the deliberate solver change the mobile investigation
           recommended, which it measured at 3-5 levels out of 255 while being 9-14x
           faster and 7 dB closer to an exact solve. A few levels here is the expected,
           documented outcome - not a defect.

Images are handed to both sides as identical bytes via PPM, so nothing between the two
can differ: no second decode, no colour conversion, no format.

    python harness/compare.py                     # whole corpus
    python harness/compare.py --images bus.jpg    # a subset
    python harness/compare.py --stages            # per-stage diff on a few images
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

from _bootstrap import EXAMPLES_DIR, REPO_ROOT

import oracle  # noqa: E402

DEFAULT_CLI = os.path.join(REPO_ROOT, "cpp", "build", "inlight_cli")


def write_ppm(path: str, image: np.ndarray) -> None:
    """Write an HxWx3 uint8 array as binary PPM.

    The array is written channel-order-agnostically: whatever cv2.imread produced (BGR)
    goes to disk unchanged and comes back unchanged. Every cross-channel operation in
    the pipeline - max, mean, product - is symmetric, so the order does not affect the
    result; what matters is that both implementations see the identical bytes.
    """
    height, width = image.shape[:2]
    with open(path, "wb") as handle:
        handle.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        handle.write(np.ascontiguousarray(image, dtype=np.uint8).tobytes())


def read_ppm(path: str) -> np.ndarray:
    with open(path, "rb") as handle:
        data = handle.read()
    fields = []
    offset = 0
    while len(fields) < 4:
        while offset < len(data) and data[offset : offset + 1].isspace():
            offset += 1
        if data[offset : offset + 1] == b"#":
            while offset < len(data) and data[offset : offset + 1] != b"\n":
                offset += 1
            continue
        start = offset
        while offset < len(data) and not data[offset : offset + 1].isspace():
            offset += 1
        fields.append(data[start:offset])
    offset += 1  # single whitespace byte before the payload
    width, height = int(fields[1]), int(fields[2])
    pixels = np.frombuffer(data, dtype=np.uint8, count=width * height * 3, offset=offset)
    return pixels.reshape(height, width, 3)


def read_f32_plane(path: str) -> np.ndarray:
    with open(path, "rb") as handle:
        rows, cols = struct.unpack("<2i", handle.read(8))
        return np.frombuffer(handle.read(rows * cols * 4), dtype="<f4").reshape(rows, cols)


def run_cpp(cli: str, image_bgr: np.ndarray, params: oracle.Params, workdir: str,
            dump_stages: bool = False):
    src = os.path.join(workdir, "in.ppm")
    dst = os.path.join(workdir, "out.ppm")
    write_ppm(src, image_bgr)

    cmd = [
        cli, src, dst,
        "--scale", repr(params.scale),
        "--lamda", repr(params.lamda),
        "--sharpness", repr(params.sharpness),
        "--power", repr(params.power),
        "--color-gamma", repr(params.color_gamma),
        "--exposure-ratio", repr(float(params.exposure_ratio_in)),
        "--a", repr(params.a),
        "--b", repr(params.b),
        "--lo", repr(float(params.lo)),
        "--hi", repr(float(params.hi)),
        "--npoints", str(params.npoints),
        "--dim-threshold", repr(params.dim_threshold),
        "--dim-size", str(params.dim_size[0]),
        "--kernel-parallel", str(params.kernel_parallel),
        "--kernel-orthogonal", str(params.kernel_orthogonal),
        "--cg-rtol", repr(params.cg_tol),
        "--cg-maxiter", str(params.cg_maxiter),
    ]
    stage_dir = None
    if dump_stages:
        stage_dir = os.path.join(workdir, "stages")
        os.makedirs(stage_dir, exist_ok=True)
        cmd += ["--dump-stages", stage_dir]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = {}
    for token in proc.stdout.split():
        if "=" in token:
            key, value = token.split("=", 1)
            info[key] = value
    return read_ppm(dst), info, stage_dir, proc.stderr


def difference(a: np.ndarray, b: np.ndarray) -> dict:
    delta = np.abs(a.astype(np.int32) - b.astype(np.int32))
    total = delta.size
    return {
        "max": int(delta.max()),
        "mean": float(delta.mean()),
        "pct_nonzero": 100.0 * float(np.count_nonzero(delta)) / total,
        "pct_gt1": 100.0 * float(np.count_nonzero(delta > 1)) / total,
    }


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10(255.0 * 255.0 / mse)


def compare_stages(cli: str, image_bgr: np.ndarray, params: oracle.Params) -> None:
    """Per-stage comparison, which localises a difference instead of just reporting one."""
    with tempfile.TemporaryDirectory(prefix="inlight_stages_") as workdir:
        _cpp_image, _info, stage_dir, _stderr = run_cpp(
            cli, image_bgr, params, workdir, dump_stages=True
        )
        result = oracle.enhance(image_bgr, params, keep_stages=True)

        pairs = ["reduced", "weights_h", "weights_v", "smoothed", "illumination"]
        print(
            f"    {'stage':<14} {'shape':>14} {'max abs diff':>13} "
            f"{'differing':>11} {'max ULP':>8}"
        )
        for name in pairs:
            path = os.path.join(stage_dir, f"{name}.f32")
            if not os.path.isfile(path):
                continue
            got = read_f32_plane(path)
            # The oracle holds the texture weights in float64 (numpy promoted them when
            # the convolution came back as float64) and narrows to float32 only inside
            # construct_map_cyclic. Compare at float32, which is the precision that
            # actually enters the stencil - otherwise the report shows a one-ULP
            # "difference" that is only the narrowing.
            want = np.asarray(result.stages[name]).astype(np.float32)
            if got.shape != want.shape:
                print(f"    {name:<14} SHAPE MISMATCH {got.shape} vs {want.shape}")
                continue
            delta = np.abs(got.astype(np.float64) - want.astype(np.float64))
            differing = int(np.count_nonzero(got != want))
            ulps = np.abs(got.view(np.int32).astype(np.int64) - want.view(np.int32).astype(np.int64))
            print(
                f"    {name:<14} {str(got.shape):>14} {delta.max():>13.4e} "
                f"{differing:>11d} {int(ulps.max()):>8d}"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", default=DEFAULT_CLI)
    parser.add_argument("--images", nargs="*", default=None)
    parser.add_argument("--stages", action="store_true", help="per-stage diff on 3 images")
    parser.add_argument("--scale", type=float, default=0.1)
    parser.add_argument("--color-gamma", type=float, default=0.3981)
    parser.add_argument(
        "--conv", choices=["fft", "direct"], default="fft",
        help="box-filter method in the oracle. 'fft' is what production does; 'direct' "
             "matches the C++ and isolates scipy's FFT round-off from porting defects.",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.cli):
        print(f"CLI not built: {args.cli}", file=sys.stderr)
        return 2

    if args.images:
        names = args.images
    else:
        names = sorted(
            n for n in os.listdir(EXAMPLES_DIR)
            if n.lower().endswith((".jpg", ".jpeg"))
        )

    diag = oracle.Params(solver="diag", cg_tol=1e-2, cg_maxiter=500, scale=args.scale,
                         color_gamma=args.color_gamma, conv_method=args.conv)
    ilu = oracle.Params(solver="ilu", cg_tol=0.1, cg_maxiter=50, scale=args.scale,
                        color_gamma=args.color_gamma, conv_method="fft")

    print(f"corpus: {len(names)} images from {EXAMPLES_DIR}")
    print(f"scale={args.scale}  color_gamma={args.color_gamma}  oracle box filter={args.conv}\n")
    header = (
        f"{'image':<20} {'MP':>5} {'k cpp':>7} {'k ora':>7} "
        f"{'| vs diag-CG oracle':>24} {'| vs shipping ILU':>28}"
    )
    print(header)
    print(
        f"{'':<20} {'':>5} {'':>7} {'':>7} "
        f"{'max':>6} {'mean':>8} {'PSNR':>8} {'max':>7} {'mean':>8} {'PSNR':>9} {'>1lvl%':>8}"
    )
    print("-" * len(header))

    rows = []
    for name in names:
        path = os.path.join(EXAMPLES_DIR, name)
        image_bgr = oracle.load_bgr(path)
        megapixels = image_bgr.shape[0] * image_bgr.shape[1] / 1e6

        with tempfile.TemporaryDirectory(prefix="inlight_cmp_") as workdir:
            cpp_image, info, _stages, _stderr = run_cpp(args.cli, image_bgr, diag, workdir)

        diag_result = oracle.enhance(image_bgr, diag)
        ilu_result = oracle.enhance(image_bgr, ilu)

        d_diag = difference(cpp_image, diag_result.enhanced)
        d_ilu = difference(cpp_image, ilu_result.enhanced)
        k_cpp = float(info.get("exposure_ratio", "nan"))

        rows.append((name, d_diag, d_ilu, k_cpp, diag_result.exposure_ratio))
        print(
            f"{name:<20} {megapixels:>5.2f} {k_cpp:>7.4f} {diag_result.exposure_ratio:>7.4f} "
            f"{d_diag['max']:>6d} {d_diag['mean']:>8.5f} "
            f"{psnr(cpp_image, diag_result.enhanced):>8.2f} "
            f"{d_ilu['max']:>7d} {d_ilu['mean']:>8.5f} "
            f"{psnr(cpp_image, ilu_result.enhanced):>9.2f} {d_ilu['pct_gt1']:>8.4f}"
        )

    print("-" * len(header))
    if rows:
        worst_diag = max(r[1]["max"] for r in rows)
        mean_diag = sum(r[1]["mean"] for r in rows) / len(rows)
        worst_ilu = max(r[2]["max"] for r in rows)
        mean_ilu = sum(r[2]["mean"] for r in rows) / len(rows)
        exact = sum(1 for r in rows if r[1]["max"] == 0)
        ratio_match = sum(1 for r in rows if r[3] == r[4])
        print(
            f"{'SUMMARY':<20} {len(rows):>5} images   "
            f"vs diag-CG oracle: max {worst_diag}, mean {mean_diag:.6f}, "
            f"{exact}/{len(rows)} byte-identical"
        )
        print(
            f"{'':<20} {'':>5}          "
            f"vs shipping ILU:  max {worst_ilu}, mean {mean_ilu:.6f}"
        )
        print(f"{'':<20} {'':>5}          exposure ratio agrees on {ratio_match}/{len(rows)}")

    if args.stages:
        print("\nper-stage comparison (C++ vs diag-CG oracle):")
        for name in names[:3]:
            print(f"  {name}")
            compare_stages(args.cli, oracle.load_bgr(os.path.join(EXAMPLES_DIR, name)), diag)

    return 0


if __name__ == "__main__":
    sys.exit(main())
