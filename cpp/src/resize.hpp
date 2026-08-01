// Pillow's resampling kernel, ported.
//
// This is not interchangeable with a stock bicubic resize and must not be substituted.
// The Python calls PIL's Image.resize with its default filter, which is bicubic *with*
// antialiasing: on a downscale the filter support is widened by the scale factor so the
// input is low-pass filtered as it is decimated. The mobile investigation measured the
// alternatives and none of them match - worst-case error against OpenCV's INTER_CUBIC
// on a downscale is 0.44 on a [0,1] scale, i.e. 44% of full range.
//
// Ported from Pillow's src/libImaging/Resample.c (precompute_coeffs plus the two
// 32-bit-float resample passes). Verified bit-exact against Pillow 12.3.0 for upscale,
// downscale, identity and extreme aspect changes; see tests/test_resize.cpp.
#ifndef INLIGHT_RESIZE_HPP
#define INLIGHT_RESIZE_HPP

#include "plane.hpp"

#include <cstdint>

namespace inlight {

// Bicubic resample of a single-channel float plane, matching PIL mode 'F'.
Plane<float> resize_bicubic(MatrixView<const float> src, size_t out_rows, size_t out_cols);

// Nearest-neighbour resample of a boolean mask, matching PIL mode '1'.
//
// The Python reaches this path by accident rather than by design: the underexposed
// mask is a numpy bool array, PIL maps bool to mode '1', and Image.resize forces
// NEAREST for mode '1' regardless of the requested filter. Reproducing it is not
// optional - the mask decides which pixels the exposure search looks at.
Plane<uint8_t> resize_nearest_mask(MatrixView<const uint8_t> src, size_t out_rows, size_t out_cols);

// Exposed for testing: the per-output-pixel filter footprint and weights for one axis.
struct ResampleCoeffs {
    size_t ksize = 0;             // stride between successive weight runs in `weights`
    std::vector<int32_t> bounds;  // 2 per output pixel: first input index, count
    std::vector<double> weights;  // ksize per output pixel, zero-padded
};

ResampleCoeffs precompute_coeffs(size_t in_size, size_t out_size);

} // namespace inlight

#endif // INLIGHT_RESIZE_HPP
