"""Headless driver for the InLight pipeline.

Lives in <repo>/bench/ on purpose: utils/config.py derives the project root from
os.path.split(sys.path[0])[0], so a script one directory below the repo root is what
makes that resolve to the repo root.

It imports the real streamlit / pandas / psutil / pympler so the process baseline
matches the deployed app, and only replaces st.session_state - the single streamlit
symbol the numeric path touches - with a plain dict that supports attribute access.

Usage:
    python bench/driver.py measure <image> <WxH|megapixels|native> [--label L] [--out F]
    python bench/driver.py profile <image> <WxH|megapixels|native> [--out F]
    python bench/driver.py prep    <image> <WxH|megapixels> <tag>
    python bench/driver.py sweep   <image> [<image> ...] [--out F]
"""

import argparse
import hashlib
import json
import os
import resource
import sys
import threading
import time

# utils/ and app.py live one level up.  The insert has to be at 1, never 0: utils/config.py
# reads sys.path[0] to find the project root, and displacing it breaks the config load.
sys.path.insert(1, os.path.split(sys.path[0])[0])


class SessionState(dict):

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        del self[name]


import streamlit                                     # noqa: E402
streamlit.session_state = SessionState()

import cv2                                           # noqa: E402

import app                                           # noqa: E402  (pulls the app's full import set)
from utils import session                            # noqa: E402
from utils.config import NPY_DIR_PATH, IMAGE_DIR_PATH, BASE_DIR_PATH   # noqa: E402
from utils.io_tools import load_image                # noqa: E402
from utils.session import Keys                       # noqa: E402
from utils.sodef import bimef                        # noqa: E402

st = streamlit

SCRATCH = os.path.join(BASE_DIR_PATH, 'bench', 'scratch')

# The user-facing parameter set the app runs with out of the box (app.py fills these
# from the sidebar widgets, whose initial values are the session defaults).
PARAMS = dict(
    granularity=0.1,
    kernel_parallel=5,
    kernel_orthogonal=1,
    smoothness=0.3,
    sharpness=0.001,
    texture_style='I',
    a=-0.3293,
    b=1.1258,
    lo=1,
    hi=7,
    exposure_ratio_in=-1.0,
    power=0.5,
    color_gamma=0.3981,
    cg_tol=0.01,
    lu_tol=0.015,
    max_iter=250,
    fill=50,
)


def rss_mb():
    with open('/proc/self/statm') as f:
        pages = int(f.read().split()[1])
    return pages * resource.getpagesize() / 2 ** 20


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class RssSampler(threading.Thread):
    """Samples RSS in the background so a peak can be attributed to a named phase."""

    def __init__(self, interval=0.002):
        super().__init__(daemon=True)
        self.interval = interval
        self.phase = 'idle'
        self.stack = ['idle']
        self.peaks = {}
        self.running = True

    def mark(self, phase):
        self.stack = [phase]
        self.phase = phase
        self.peaks.setdefault(phase, 0.0)

    def push(self, name):
        self.stack.append(name)
        self.phase = ' > '.join(self.stack)
        self.peaks.setdefault(self.phase, 0.0)

    def pop(self):
        self.stack.pop()
        self.phase = ' > '.join(self.stack)
        self.peaks.setdefault(self.phase, 0.0)

    def run(self):
        while self.running:
            current = rss_mb()
            phase = self.phase
            if current > self.peaks.get(phase, 0.0):
                self.peaks[phase] = current
            time.sleep(self.interval)


def clear_caches():
    for directory in (NPY_DIR_PATH, IMAGE_DIR_PATH):
        for name in os.listdir(directory):
            if name in ('tmp.txt', 'tmp.text'):
                continue
            os.remove(os.path.join(directory, name))


def make_input(source_path, spec, tag):
    """Resize source_path to the requested size and write it as lossless PNG.

    spec is either "WxH" or a pixel count in megapixels (aspect taken from the source).
    """
    os.makedirs(SCRATCH, exist_ok=True)
    image = cv2.imread(source_path)
    height, width = image.shape[:2]
    if 'x' in str(spec):
        new_width, new_height = (int(v) for v in str(spec).split('x'))
    else:
        factor = (float(spec) * 1e6 / (height * width)) ** 0.5
        new_width, new_height = int(round(width * factor)), int(round(height * factor))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    out_path = os.path.join(SCRATCH, f'{tag}.png')
    cv2.imwrite(out_path, resized)
    return out_path, resized.shape


def run_pipeline(input_path, sampler=None):
    """The numeric half of app.run_app(): load the input, build the keys, fuse."""
    st.session_state.input_file_path = input_path
    st.session_state.input_source = 'E'

    if sampler:
        sampler.mark('load_image')
    image_input_key = load_image(input_path, 'E')

    st.session_state.keys_ = Keys(
        image_input_key,
        PARAMS['granularity'],
        PARAMS['kernel_parallel'],
        PARAMS['kernel_orthogonal'],
        PARAMS['sharpness'],
        PARAMS['texture_style'],
        PARAMS['smoothness'],
        PARAMS['power'],
        PARAMS['exposure_ratio_in'],
        PARAMS['color_gamma'],
        PARAMS['a'],
        PARAMS['b'],
        PARAMS['lo'],
        PARAMS['hi'],
    )

    image_np, image_01, image_01_maxRGB = st.session_state.memmapped[image_input_key]

    if sampler:
        sampler.mark('bimef')
    enhanced_image, exposure_ratio_out = bimef(
        image_01,
        image_01_maxRGB,
        exposure_ratio_in=PARAMS['exposure_ratio_in'],
        scale=PARAMS['granularity'],
        power=PARAMS['power'],
        lamda=PARAMS['smoothness'],
        a=PARAMS['a'],
        b=PARAMS['b'],
        lo=PARAMS['lo'],
        hi=PARAMS['hi'],
        texture_style=PARAMS['texture_style'],
        kernel_shape=(PARAMS['kernel_parallel'], PARAMS['kernel_orthogonal']),
        sharpness=PARAMS['sharpness'],
        color_gamma=PARAMS['color_gamma'],
        CG_TOL=PARAMS['cg_tol'],
        LU_TOL=PARAMS['lu_tol'],
        MAX_ITER=PARAMS['max_iter'],
        FILL=PARAMS['fill'],
        return_texture_weights=True,
    )
    if sampler:
        sampler.mark('after_bimef')
    return enhanced_image, exposure_ratio_out


def emit(payload, out_path):
    text = json.dumps(payload, indent=2, sort_keys=True)
    if out_path:
        with open(out_path, 'w') as f:
            f.write(text + '\n')
    else:
        print(text)


def instrument(sampler):
    """Wrap the calls in the fusion/save block so the sampler can attribute the peak."""
    import utils.array_tools
    import utils.fusion
    import utils.sodef

    def traced(name, func):
        def wrapper(*a, **kw):
            first = a[0] if a else None
            detail = ''
            if hasattr(first, 'dtype'):
                detail = f'[{first.dtype}{tuple(first.shape)}]'
            sampler.push(f'{name}{detail}')
            try:
                return func(*a, **kw)
            finally:
                sampler.pop()
        return wrapper

    utils.fusion.float32_to_uint8 = traced('f32_to_u8@fusion', utils.array_tools.float32_to_uint8)
    utils.sodef.float32_to_uint8 = traced('f32_to_u8@sodef', utils.array_tools.float32_to_uint8)
    utils.sodef.fuse_image = traced('fuse_image', utils.fusion.fuse_image)
    utils.sodef.adjust_exposure = traced('adjust_exposure', utils.sodef.adjust_exposure)
    utils.sodef.smooth = traced('smooth', utils.sodef.smooth)
    utils.sodef.save_to_npy = traced('save_to_npy', utils.sodef.save_to_npy)
    utils.sodef.calculate_fusion_weights = traced('calculate_fusion_weights',
                                                  utils.sodef.calculate_fusion_weights)
    utils.sodef.normalize_array = traced('normalize_array', utils.sodef.normalize_array)

    original_imwrite = cv2.imwrite
    utils.sodef.cv2 = type(cv2)('cv2_traced')
    utils.sodef.cv2.imwrite = lambda path, arr: traced('imwrite', original_imwrite)(path, arr)


def cmd_profile(args):
    session.initialize_session()
    clear_caches()

    if args.size == 'native':
        input_path, shape = args.image, cv2.imread(args.image).shape
    else:
        input_path, shape = make_input(args.image, args.size, f'in_{args.size}')

    baseline = rss_mb()
    sampler = RssSampler(interval=0.0005)
    instrument(sampler)
    sampler.start()
    sampler.mark('baseline')

    run_pipeline(input_path, sampler)

    sampler.running = False
    sampler.join()

    frame_mb = shape[0] * shape[1] * 3 * 4 / 2 ** 20
    ranked = sorted(sampler.peaks.items(), key=lambda kv: -kv[1])
    emit({
        'shape': list(shape),
        'frame_mb': frame_mb,
        'baseline_rss_mb': baseline,
        'peak_rss_mb': peak_rss_mb(),
        'phases': [
            {'phase': name,
             'peak_rss_mb': peak,
             'above_baseline_frames': (peak - baseline) / frame_mb}
            for name, peak in ranked if peak > 0
        ],
    }, args.out)


def cmd_prep(args):
    """Write the resized input as its own process, so no measurement counts its buffers."""
    path, shape = make_input(args.image, args.size, args.tag)
    print(json.dumps({'path': path, 'shape': list(shape)}))


def cmd_measure(args):
    session.initialize_session()
    clear_caches()

    if args.size == 'native':
        input_path, shape = args.image, cv2.imread(args.image).shape
    else:
        input_path, shape = make_input(args.image, args.size, f'in_{args.size}')

    baseline = rss_mb()
    sampler = RssSampler()
    sampler.start()
    sampler.mark('baseline')

    enhanced_image, exposure_ratio_out = run_pipeline(input_path, sampler)

    # The guard in app.py reads *current* RSS after bimef() has returned.
    rss_at_guard = rss_mb()
    sampler.running = False
    sampler.join()

    frame_mb = shape[0] * shape[1] * 3 * 4 / 2 ** 20
    result = {
        'label': args.label,
        'shape': list(shape),
        'megapixels': shape[0] * shape[1] / 1e6,
        'frame_mb': frame_mb,
        'baseline_rss_mb': baseline,
        'peak_rss_mb': peak_rss_mb(),
        'rss_at_guard_mb': rss_at_guard,
        'peak_above_baseline_frames': (peak_rss_mb() - baseline) / frame_mb,
        'phase_peaks_mb': sampler.peaks,
        'exposure_ratio_out': float(exposure_ratio_out),
    }
    emit(result, args.out)


def digests_for(input_path):
    """Run the pipeline and hash every artefact it leaves in NPY/ and IMAGES/."""
    enhanced_image, exposure_ratio_out = run_pipeline(input_path)

    digests = {'exposure_ratio_out': repr(float(exposure_ratio_out))}
    for directory in (NPY_DIR_PATH, IMAGE_DIR_PATH):
        for name in sorted(os.listdir(directory)):
            if name in ('tmp.txt', 'tmp.text'):
                continue
            path = os.path.join(directory, name)
            with open(path, 'rb') as f:
                digests[name] = hashlib.sha256(f.read()).hexdigest()

    # Name the digests by role rather than by cache key, so the two sides of a
    # before/after comparison line up even though the keys embed parameter values.
    keys_ = st.session_state.keys_
    roles = {
        f'{keys_.image_reduced_key}.npy': 'image_01_maxRGB_reduced',
        f'{keys_.smoother_output_fullsize_key}.npy': 'illumination_map',
        f'{keys_.smoother_output_fullsize_key}.png': 'illumination_map.png',
        f'{keys_.fine_texture_map_key}.png': 'fine_texture_map.png',
        f'{keys_.fusion_weights_key}.npy': 'fusion_weights',
        f'{keys_.fusion_weights_key}.png': 'fusion_weights.png',
        f'{keys_.adjusted_exposure_key}.npy': 'adjusted_exposure',
        f'{keys_.adjusted_exposure_key}.png': 'adjusted_exposure.png',
        f'{keys_.enhanced_image_key}.npy': 'enhanced_image',
        f'{keys_.enhanced_image_key}.png': 'enhanced_image.png',
        f'{keys_.enhancement_map_key}.png': 'enhancement_map.png',
    }
    named = {}
    for name, digest in digests.items():
        named[roles.get(name, name)] = digest

    return named


def cmd_sweep(args):
    """Hash every intermediate for every example image, in one process."""
    session.initialize_session()
    all_digests = {}
    for image in sorted(args.images):
        # Drop the open memory maps before unlinking the files they are backed by.
        st.session_state.memmapped.clear()
        st.session_state.mmap_file_wref_lookup.clear()
        st.session_state.keys_to_npy.clear()
        st.session_state.exposure_ratios.clear()
        clear_caches()
        all_digests[os.path.basename(image)] = digests_for(image)
    emit(all_digests, args.out)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)

    p_measure = sub.add_parser('measure')
    p_measure.add_argument('image')
    p_measure.add_argument('size', help='"WxH", a megapixel count, or "native"')
    p_measure.add_argument('--label', default='')
    p_measure.add_argument('--out', default='')
    p_measure.set_defaults(func=cmd_measure)

    p_profile = sub.add_parser('profile')
    p_profile.add_argument('image')
    p_profile.add_argument('size')
    p_profile.add_argument('--out', default='')
    p_profile.set_defaults(func=cmd_profile)

    p_prep = sub.add_parser('prep')
    p_prep.add_argument('image')
    p_prep.add_argument('size')
    p_prep.add_argument('tag')
    p_prep.set_defaults(func=cmd_prep)

    p_sweep = sub.add_parser('sweep')
    p_sweep.add_argument('images', nargs='+')
    p_sweep.add_argument('--out', default='')
    p_sweep.set_defaults(func=cmd_sweep)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
