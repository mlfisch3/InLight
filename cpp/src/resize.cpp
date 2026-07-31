#include "resize.hpp"

#include <algorithm>
#include <cmath>

namespace inlight {
namespace {

// Catmull-Rom-family bicubic with a = -0.5, the constant Pillow uses.
//
// constexpr means the compiler may evaluate this at compile time when the argument is
// known; more importantly here it documents that the function is pure. The pre-C++11
// alternative was a macro, which has no type checking, no scope, and would evaluate its
// argument several times.
constexpr double kBicubicA = -0.5;
constexpr double kBicubicSupport = 2.0;

constexpr double bicubic_filter(double x) noexcept {
    if (x < 0.0) {
        x = -x;
    }
    if (x < 1.0) {
        return ((kBicubicA + 2.0) * x - (kBicubicA + 3.0)) * x * x + 1.0;
    }
    if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * kBicubicA;
    }
    return 0.0;
}

} // namespace

ResampleCoeffs precompute_coeffs(size_t in_size, size_t out_size) {
    ResampleCoeffs out;
    if (out_size == 0) {
        return out;
    }

    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    // The antialiasing step. On a downscale (scale > 1) the filter is stretched to cover
    // the whole input footprint of an output pixel, so information that would otherwise
    // alias is averaged away instead. On an upscale it stays at its natural width.
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = kBicubicSupport * filterscale;

    out.ksize = static_cast<size_t>(std::ceil(support)) * 2 + 1;
    out.bounds.resize(out_size * 2);
    out.weights.assign(out_size * out.ksize, 0.0);

    for (size_t xx = 0; xx < out_size; ++xx) {
        const double center = (static_cast<double>(xx) + 0.5) * scale;
        const double ss = 1.0 / filterscale;

        // Pillow rounds the footprint edges by truncating (value + 0.5).
        int64_t xmin = static_cast<int64_t>(center - support + 0.5);
        if (xmin < 0) {
            xmin = 0;
        }
        int64_t xmax = static_cast<int64_t>(center + support + 0.5);
        if (xmax > static_cast<int64_t>(in_size)) {
            xmax = static_cast<int64_t>(in_size);
        }
        xmax -= xmin;
        if (xmax < 0) {
            xmax = 0;
        }

        double* k = out.weights.data() + xx * out.ksize;
        double ww = 0.0;
        for (int64_t x = 0; x < xmax; ++x) {
            const double w =
                bicubic_filter((static_cast<double>(x + xmin) - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        // Renormalise so the weights sum to one, which is what keeps a flat region flat
        // and stops the edges of the image darkening where the footprint is clipped.
        if (ww != 0.0) {
            for (int64_t x = 0; x < xmax; ++x) {
                k[x] /= ww;
            }
        }

        out.bounds[xx * 2 + 0] = static_cast<int32_t>(xmin);
        out.bounds[xx * 2 + 1] = static_cast<int32_t>(xmax);
    }
    return out;
}

Plane<float> resize_bicubic(MatrixView<const float> src, size_t out_rows, size_t out_cols) {
    const size_t in_rows = src.rows();
    const size_t in_cols = src.cols();

    if (out_rows == 0 || out_cols == 0 || in_rows == 0 || in_cols == 0) {
        return Plane<float>(out_rows, out_cols);
    }

    const bool need_h = out_cols != in_cols;
    const bool need_v = out_rows != in_rows;

    if (!need_h && !need_v) {
        Plane<float> copy(in_rows, in_cols);
        std::copy(src.flat().begin(), src.flat().end(), copy.flat().begin());
        return copy;
    }

    // Two separable passes, horizontal then vertical, exactly as Pillow does. Doing it
    // separably is what makes the cost O(out * ksize) per axis instead of the product.
    //
    // Pillow trims the intermediate to only the rows the vertical pass will read; we
    // keep all of them. That is a working-set difference, not a numeric one - the
    // arithmetic per output pixel is identical.
    Plane<float> horizontal;
    MatrixView<const float> stage = src;
    if (need_h) {
        const ResampleCoeffs ch = precompute_coeffs(in_cols, out_cols);
        horizontal = Plane<float>(in_rows, out_cols);
        for (size_t yy = 0; yy < in_rows; ++yy) {
            const std::span<const float> in_row = src.row(yy);
            const std::span<float> out_row = horizontal.view().row(yy);
            for (size_t xx = 0; xx < out_cols; ++xx) {
                const int32_t xmin = ch.bounds[xx * 2 + 0];
                const int32_t xmax = ch.bounds[xx * 2 + 1];
                const double* k = ch.weights.data() + xx * ch.ksize;
                // Accumulate in double and round once, which is what Pillow's 32-bit
                // float path does.
                double ss = 0.0;
                for (int32_t x = 0; x < xmax; ++x) {
                    ss += static_cast<double>(in_row[static_cast<size_t>(x + xmin)]) * k[x];
                }
                out_row[xx] = static_cast<float>(ss);
            }
        }
        stage = horizontal.view();
    }

    if (!need_v) {
        return horizontal;
    }

    const ResampleCoeffs cv = precompute_coeffs(stage.rows(), out_rows);
    Plane<float> vertical(out_rows, stage.cols());
    for (size_t yy = 0; yy < out_rows; ++yy) {
        const int32_t ymin = cv.bounds[yy * 2 + 0];
        const int32_t ymax = cv.bounds[yy * 2 + 1];
        const double* k = cv.weights.data() + yy * cv.ksize;
        const std::span<float> out_row = vertical.view().row(yy);
        for (size_t xx = 0; xx < stage.cols(); ++xx) {
            double ss = 0.0;
            for (int32_t y = 0; y < ymax; ++y) {
                ss += static_cast<double>(stage(static_cast<size_t>(y + ymin), xx)) * k[y];
            }
            out_row[xx] = static_cast<float>(ss);
        }
    }
    return vertical;
}

Plane<uint8_t> resize_nearest_mask(MatrixView<const uint8_t> src, size_t out_rows,
                                   size_t out_cols) {
    Plane<uint8_t> out(out_rows, out_cols);
    if (out_rows == 0 || out_cols == 0 || src.rows() == 0 || src.cols() == 0) {
        return out;
    }

    const double sx = static_cast<double>(src.cols()) / static_cast<double>(out_cols);
    const double sy = static_cast<double>(src.rows()) / static_cast<double>(out_rows);

    // Centre sampling, with the source coordinate ACCUMULATED rather than computed as
    // (xx + 0.5) * scale.
    //
    // This looks like a pointless way to write a multiplication and it is not. Pillow
    // walks the coordinate forward one step at a time, so the two disagree by an ULP,
    // and truncation turns an ULP into an off-by-one pixel whenever the coordinate
    // lands on an integer. Resizing 1920 columns to 50 puts four of them exactly on
    // integers; the closed form picks the wrong source column for each. Measured
    // against Pillow: 98 of 2500 mask pixels wrong with the closed form, 0 with this.
    std::vector<size_t> col_index(out_cols);
    double xo = 0.5 * sx;
    for (size_t xx = 0; xx < out_cols; ++xx) {
        const auto ix = static_cast<int64_t>(xo);
        col_index[xx] = static_cast<size_t>(
            std::clamp<int64_t>(ix, 0, static_cast<int64_t>(src.cols()) - 1));
        xo += sx;
    }

    double yo = 0.5 * sy;
    for (size_t yy = 0; yy < out_rows; ++yy) {
        const auto iy_raw = static_cast<int64_t>(yo);
        const auto iy = static_cast<size_t>(
            std::clamp<int64_t>(iy_raw, 0, static_cast<int64_t>(src.rows()) - 1));
        yo += sy;

        const std::span<uint8_t> out_row = out.view().row(yy);
        for (size_t xx = 0; xx < out_cols; ++xx) {
            out_row[xx] = src(iy, col_index[xx]);
        }
    }
    return out;
}

} // namespace inlight
