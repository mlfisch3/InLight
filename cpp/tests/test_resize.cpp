// Properties of the ported Pillow kernel.
//
// Bit-exactness against Pillow itself is checked from Python, by
// harness/verify_resize.py driving tools/resize_probe.cpp over random arrays. These
// tests cover the invariants that would still hold if Pillow were unavailable.
#include "resize.hpp"
#include "test_support.hpp"

#include <cmath>
#include <numeric>
#include <vector>

using namespace inlight;

namespace {

Plane<float> make_ramp(size_t rows, size_t cols) {
    Plane<float> p(rows, cols);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            p(i, j) = static_cast<float>(i * cols + j) / static_cast<float>(rows * cols);
        }
    }
    return p;
}

} // namespace

TEST(resize_coefficients_sum_to_one) {
    // Every output pixel's weights must sum to 1, including at the borders where the
    // filter footprint is clipped. If they did not, the image would darken at the edges.
    for (const size_t in_size : {7u, 64u, 1920u}) {
        for (const size_t out_size : {1u, 3u, 50u, 192u, 4000u}) {
            const ResampleCoeffs c = precompute_coeffs(in_size, out_size);
            for (size_t x = 0; x < out_size; ++x) {
                const double sum =
                    std::accumulate(c.weights.begin() + static_cast<long>(x * c.ksize),
                                    c.weights.begin() + static_cast<long>((x + 1) * c.ksize), 0.0);
                CHECK_NEAR(sum, 1.0, 1e-12);
            }
        }
    }
}

TEST(resize_downscale_widens_support) {
    // The antialiasing property: on a downscale the filter footprint grows with the
    // scale factor, so the input is low-pass filtered rather than point-sampled. This is
    // exactly what a stock bicubic resize does not do, and why substituting one drifts
    // the output.
    const ResampleCoeffs same = precompute_coeffs(100, 100);
    const ResampleCoeffs tenth = precompute_coeffs(1000, 100);
    CHECK(tenth.ksize > same.ksize);

    // At scale 1:10 the support is 2 * 10, so about 41 taps.
    CHECK_EQ(same.ksize, size_t{5});
    CHECK_EQ(tenth.ksize, size_t{41});

    // An upscale keeps the natural width.
    const ResampleCoeffs up = precompute_coeffs(100, 1000);
    CHECK_EQ(up.ksize, size_t{5});
}

TEST(resize_identity_is_exact) {
    const Plane<float> src = make_ramp(9, 11);
    const Plane<float> dst = resize_bicubic(src.view(), 9, 11);
    CHECK_EQ(dst.rows(), size_t{9});
    CHECK_EQ(dst.cols(), size_t{11});
    for (size_t i = 0; i < src.size(); ++i) {
        CHECK_EQ(src.data()[i], dst.data()[i]);
    }
}

TEST(resize_preserves_constant_regions) {
    // A flat field must stay flat at any scale: this is the practical consequence of
    // the weights summing to one.
    Plane<float> flat(40, 60, 0.375f);
    const std::vector<std::pair<size_t, size_t>> sizes{{4, 6}, {80, 120}, {7, 91}};
    for (const auto& [r, c] : sizes) {
        const Plane<float> out = resize_bicubic(flat.view(), r, c);
        for (const float v : out.flat()) {
            CHECK_NEAR(v, 0.375, 1e-6);
        }
    }
}

TEST(resize_separable_dimensions) {
    const Plane<float> src = make_ramp(23, 17);
    const std::vector<std::pair<size_t, size_t>> sizes{{5, 3}, {23, 4}, {9, 17}, {46, 34}, {1, 1}};
    for (const auto& [r, c] : sizes) {
        const Plane<float> out = resize_bicubic(src.view(), r, c);
        CHECK_EQ(out.rows(), r);
        CHECK_EQ(out.cols(), c);
    }
}

TEST(nearest_mask_uses_centre_sampling) {
    // Output pixel x takes input pixel floor((x + 0.5) * in/out). Verified against
    // Pillow by pushing a one-hot row through Image.resize on a mode '1' image.
    Plane<uint8_t> src(1, 17);
    const std::vector<size_t> expected = {1, 3, 6, 8, 10, 13, 15};
    for (size_t hot = 0; hot < 17; ++hot) {
        std::fill(src.flat().begin(), src.flat().end(), uint8_t{0});
        src(0, hot) = 1;
        const Plane<uint8_t> out = resize_nearest_mask(src.view(), 1, 7);
        for (size_t x = 0; x < 7; ++x) {
            const bool should_be_set = expected[x] == hot;
            CHECK_EQ(out(0, x) != 0, should_be_set);
        }
    }
}
