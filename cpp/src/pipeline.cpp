#include "pipeline.hpp"

#include "numeric.hpp"
#include "resize.hpp"
#include "solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace inlight {
namespace {

// Full-resolution work is done a band of rows at a time. Nothing in this phase needs
// that - the whole image fits - but writing the stages against a block boundary now is
// what keeps memory tiling and thread fan-out additive later rather than a rewrite.
// The value is a cache-friendly band, not a tuned constant.
constexpr size_t kRowBlock = 64;

// Reduced-grid size, matching utils/array_tools.py imresize: int(dimension * scale),
// computed in double because that is what Python does. Truncation, not rounding.
[[nodiscard]] size_t scaled_extent(size_t extent, double scale) noexcept {
    return static_cast<size_t>(static_cast<double>(extent) * scale);
}

// Centred 2-D box filter with zero padding, evaluated in double.
//
// The Python routes this through scipy.signal.convolve(method='fft') with a kernel of
// ones. For a 5-tap box that is an FFT to compute a running sum: the direct evaluation
// here is both cheaper and slightly *more* accurate, since it is the exact value the FFT
// approximates. The two differ by FFT round-off, order 1e-16 relative, which vanishes
// when the weights are narrowed to float32 two steps later.
[[nodiscard]] Plane<double> box_filter(MatrixView<const float> src, int32_t half_rows,
                                       int32_t half_cols) {
    const auto rows = static_cast<int64_t>(src.rows());
    const auto cols = static_cast<int64_t>(src.cols());
    Plane<double> out(src.rows(), src.cols());

    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            double acc = 0.0;
            const int64_t u0 = std::max<int64_t>(i - half_rows, 0);
            const int64_t u1 = std::min<int64_t>(i + half_rows, rows - 1);
            const int64_t v0 = std::max<int64_t>(j - half_cols, 0);
            const int64_t v1 = std::min<int64_t>(j + half_cols, cols - 1);
            for (int64_t u = u0; u <= u1; ++u) {
                for (int64_t v = v0; v <= v1; ++v) {
                    acc += static_cast<double>(
                        src(static_cast<size_t>(u), static_cast<size_t>(v)));
                }
            }
            out(static_cast<size_t>(i), static_cast<size_t>(j)) = acc;
        }
    }
    return out;
}

// Odd-ise a kernel extent the way the Python does: an even length is incremented.
[[nodiscard]] int32_t odd_kernel(int32_t n) noexcept {
    if (n < 1) {
        return 1;
    }
    return n + (1 - n % 2);
}

} // namespace

// ---------------------------------------------------------------------------
// Stage 0 - load and normalise
// ---------------------------------------------------------------------------

Image3<float> normalize_image(const uint8_t* rgb, size_t rows, size_t cols,
                              InLightNormalization mode) {
    Image3<float> out(rows, cols);
    const size_t n = rows * cols * 3;

    if (mode == INLIGHT_NORMALIZE_DIVIDE_255) {
        for (size_t i = 0; i < n; ++i) {
            out.data()[i] = static_cast<float>(static_cast<double>(rgb[i]) / 255.0);
        }
        return out;
    }

    // The global min-max stretch from utils/array_tools.py normalize_array.
    //
    // BIMEF assumes input divided by 255. This stretches instead, so the result depends
    // on the single darkest and single brightest pixel in the frame. On every natural
    // photograph min is 0 and max is 255 and it is a no-op; on a hazy or flash-lit frame
    // it changes the output substantially. Reproduced because it is what ships; whether
    // it *should* ship is an open question for the captain.
    uint8_t lo = 255;
    uint8_t hi = 0;
    for (size_t i = 0; i < n; ++i) {
        lo = std::min(lo, rgb[i]);
        hi = std::max(hi, rgb[i]);
    }
    const auto span = static_cast<uint8_t>(hi - lo);
    if (span == 0) {
        return out; // constant image; the Python degenerates here too
    }

    // uint8 / uint8 promotes to float64 in numpy, and only then narrows to float32.
    const double denom = static_cast<double>(span);
    for (size_t i = 0; i < n; ++i) {
        out.data()[i] = static_cast<float>(static_cast<double>(rgb[i] - lo) / denom);
    }
    return out;
}

Plane<float> max_rgb(const Image3<float>& image) {
    Plane<float> out(image.rows(), image.cols());
    for (size_t i = 0; i < image.rows(); ++i) {
        for (size_t j = 0; j < image.cols(); ++j) {
            const std::span<const float, 3> px = image.pixel(i, j);
            // std::max over an initializer_list, rather than nesting two two-argument
            // calls. The span's extent is part of its type, so px[2] is checked at
            // compile time rather than trusted.
            out(i, j) = std::max({px[0], px[1], px[2]});
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Stage 2 - texture weights
// ---------------------------------------------------------------------------

TextureWeights calculate_texture_weights(MatrixView<const float> reduced,
                                         int32_t kernel_parallel, int32_t kernel_orthogonal,
                                         double sharpness, InLightTextureStyle style) {
    const size_t rows = reduced.rows();
    const size_t cols = reduced.cols();

    // Forward differences with a wrap on the last row and column. The wrap is what makes
    // the linear system live on a torus; see solver.hpp.
    Plane<float> grad_v(rows, cols);
    Plane<float> grad_h(rows, cols);
    for (size_t i = 0; i < rows; ++i) {
        const size_t i_next = (i + 1) % rows;
        for (size_t j = 0; j < cols; ++j) {
            const size_t j_next = (j + 1) % cols;
            grad_v(i, j) = reduced(i_next, j) - reduced(i, j);
            grad_h(i, j) = reduced(i, j_next) - reduced(i, j);
        }
    }

    const int32_t sigma_v = odd_kernel(kernel_parallel);
    const int32_t sigma_h = odd_kernel(kernel_orthogonal);
    const int32_t half_v = sigma_v / 2;
    const int32_t half_h = sigma_h / 2;

    // The vertical gradient is smoothed along its own direction (a sigma_v x sigma_h
    // box); the horizontal gradient along its own (the transposed box). With the default
    // (5,1) kernel that is a 5-tap box down the columns and a 5-tap box across the rows.
    const Plane<double> conv_v = box_filter(grad_v.view(), half_v, half_h);
    const Plane<double> conv_h = box_filter(grad_h.view(), half_h, half_v);

    TextureWeights out{Plane<float>(rows, cols), Plane<float>(rows, cols)};

    // The weights are computed in float64 (numpy promotes, because the convolution came
    // back as float64) and narrowed to float32 only when the stencil is assembled.
    const size_t n = rows * cols;
    switch (style) {
    case INLIGHT_TEXTURE_I: {
        // The BIMEF/LIME total-variation weights. The product of the local *aggregate*
        // gradient and the local *pointwise* gradient is what separates a real edge
        // (both large) from texture noise (pointwise large, aggregate small). Weights
        // are large in flat regions, forcing smoothness there, and small at edges,
        // where the solution is allowed to be discontinuous.
        for (size_t i = 0; i < n; ++i) {
            const double av = std::abs(conv_v.data()[i]) *
                              static_cast<double>(std::abs(grad_v.data()[i]));
            const double ah = std::abs(conv_h.data()[i]) *
                              static_cast<double>(std::abs(grad_h.data()[i]));
            out.vertical.data()[i] = static_cast<float>(1.0 / (av + sharpness));
            out.horizontal.data()[i] = static_cast<float>(1.0 / (ah + sharpness));
        }
        break;
    }
    case INLIGHT_TEXTURE_II:
        for (size_t i = 0; i < n; ++i) {
            out.vertical.data()[i] = static_cast<float>(
                1.0 / (static_cast<double>(std::abs(grad_v.data()[i])) + sharpness));
            out.horizontal.data()[i] = static_cast<float>(
                1.0 / (static_cast<double>(std::abs(grad_h.data()[i])) + sharpness));
        }
        break;
    case INLIGHT_TEXTURE_III:
        for (size_t i = 0; i < n; ++i) {
            out.vertical.data()[i] =
                static_cast<float>(1.0 / (std::abs(conv_v.data()[i]) + sharpness));
            out.horizontal.data()[i] =
                static_cast<float>(1.0 / (std::abs(conv_h.data()[i]) + sharpness));
        }
        break;
    case INLIGHT_TEXTURE_IV:
    case INLIGHT_TEXTURE_V: {
        // Styles IV and V compute the same expression in the Python; they are not
        // distinct variants, so they are not distinguished here either.
        Plane<float> abs_v(rows, cols);
        Plane<float> abs_h(rows, cols);
        for (size_t i = 0; i < n; ++i) {
            abs_v.data()[i] = std::abs(grad_v.data()[i]);
            abs_h.data()[i] = std::abs(grad_h.data()[i]);
        }
        const Plane<double> conv_v_abs = box_filter(abs_v.view(), half_v, half_h);
        const Plane<double> conv_h_abs = box_filter(abs_h.view(), half_h, half_v);
        for (size_t i = 0; i < n; ++i) {
            out.vertical.data()[i] = static_cast<float>(
                conv_v_abs.data()[i] / (std::abs(conv_v.data()[i]) + sharpness));
            out.horizontal.data()[i] = static_cast<float>(
                conv_h_abs.data()[i] / (std::abs(conv_h.data()[i]) + sharpness));
        }
        break;
    }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Stage 6 - fusion weights
// ---------------------------------------------------------------------------

void calculate_fusion_weights(MatrixView<const float> illumination, double power,
                              MatrixView<float> weights, RowBlock block) {
    // numpy narrows a Python-float exponent to float32 before the float32 power loop.
    // Note this is np.power, not sqrt, even at power=0.5: the two disagree on about
    // 0.06% of inputs by one unit in the last place, and matching the oracle means
    // matching np.power.
    const auto exponent = static_cast<float>(power);
    for (size_t i = block.begin; i < block.end; ++i) {
        for (size_t j = 0; j < illumination.cols(); ++j) {
            const float w = std::pow(illumination(i, j), exponent);
            weights(i - block.begin, j) = w > 1.0f ? 1.0f : w;
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 7 - exposure ratio by entropy maximisation
// ---------------------------------------------------------------------------

double optimize_exposure_ratio(const Image3<float>& image, MatrixView<const float> illumination,
                               const InLightParams& params) {
    const size_t rows = image.rows();
    const size_t cols = image.cols();
    const auto dim_size = static_cast<size_t>(std::max(params.dim_size, 1));

    // The underexposed mask, at full resolution and then decimated.
    //
    // The mask is a numpy bool array, so PIL gives it mode '1' and forces nearest
    // neighbour regardless of the requested filter, while the image alongside it gets
    // antialiased bicubic. The two therefore do not sample the same way. That is an
    // accident of the Python rather than a design decision, but it selects which pixels
    // the search sees, so it is reproduced exactly.
    Plane<uint8_t> mask(rows, cols);
    const auto threshold = static_cast<float>(params.dim_threshold);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            mask(i, j) = illumination(i, j) < threshold ? 1u : 0u;
        }
    }
    const Plane<uint8_t> mask_small = resize_nearest_mask(mask.view(), dim_size, dim_size);

    // The image is resized channel by channel, exactly as the Python loops over the
    // three planes.
    std::array<Plane<float>, 3> channels_small;
    Plane<float> channel(rows, cols);
    for (size_t ch = 0; ch < 3; ++ch) {
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                channel(i, j) = image(i, j, ch);
            }
        }
        channels_small[ch] = resize_bicubic(channel.view(), dim_size, dim_size);
    }

    // Geometric mean across RGB, over the dim pixels only. At most dim_size^2 samples.
    constexpr float kOneThird = static_cast<float>(1.0 / 3.0);
    std::vector<float> samples;
    samples.reserve(dim_size * dim_size);
    for (size_t i = 0; i < dim_size; ++i) {
        for (size_t j = 0; j < dim_size; ++j) {
            if (mask_small(i, j) == 0u) {
                continue;
            }
            // Bicubic can undershoot below zero; the Python clamps before the product.
            const float c0 = std::max(channels_small[0](i, j), 0.0f);
            const float c1 = std::max(channels_small[1](i, j), 0.0f);
            const float c2 = std::max(channels_small[2](i, j), 0.0f);
            samples.push_back(std::pow((c0 * c1) * c2, kOneThird));
        }
    }

    if (samples.empty()) {
        return 1.0;
    }

    // Candidate ratios, matching numpy's linspace: lo + i*step, with the last value
    // pinned exactly to hi.
    const int32_t npoints = std::max(params.npoints, 1);
    std::vector<double> candidates(static_cast<size_t>(npoints));
    if (npoints == 1) {
        candidates[0] = params.lo;
    } else {
        const double step = (params.hi - params.lo) / static_cast<double>(npoints - 1);
        for (int32_t i = 0; i < npoints; ++i) {
            candidates[static_cast<size_t>(i)] = static_cast<double>(i) * step + params.lo;
        }
        candidates.back() = params.hi;
    }

    // Maximising entropy maximises the information recovered from the dark region: too
    // little gain leaves it crushed, too much clips it.
    std::vector<float> boosted(samples.size());
    double best_k = candidates.front();
    float best_entropy = 0.0f;
    bool have_best = false;

    for (const double k : candidates) {
        const ExposureCurve curve = ExposureCurve::make(k, params.a, params.b);
        for (size_t i = 0; i < samples.size(); ++i) {
            boosted[i] = curve.apply(samples[i]);
        }
        const float e = histogram_entropy(boosted);
        // Strictly greater, so ties keep the first candidate - which is what np.argmax
        // does.
        if (!have_best || e > best_entropy) {
            best_entropy = e;
            best_k = k;
            have_best = true;
        }
    }
    return best_k;
}

// ---------------------------------------------------------------------------
// Stage 8 - apply exposure
// ---------------------------------------------------------------------------

void adjust_exposure(const Image3<float>& image, double exposure_ratio,
                     const InLightParams& params, Image3<float>& adjusted, RowBlock block) {
    const ExposureCurve curve = ExposureCurve::make(exposure_ratio, params.a, params.b);
    const size_t cols = image.cols();

    // The colour-spread blend is skipped when the exposure is being *reduced*, because
    // the false-colour artefact it corrects cannot arise there.
    const bool blend_colors = !(exposure_ratio < 1.0 && exposure_ratio > 0.0);

    // color_gamma and its complement are computed in double and narrowed once, matching
    // the point at which numpy narrows a Python float used as a scalar operand.
    const auto cg = static_cast<float>(params.color_gamma);
    const auto cg_complement = static_cast<float>(1.0 - params.color_gamma);

    for (size_t i = block.begin; i < block.end; ++i) {
        const size_t out_row = i - block.begin;
        for (size_t j = 0; j < cols; ++j) {
            const std::span<const float, 3> px = image.pixel(i, j);
            const std::span<float, 3> dst = adjusted.pixel(out_row, j);

            const float k0 = curve.apply(px[0]);
            const float k1 = curve.apply(px[1]);
            const float k2 = curve.apply(px[2]);

            if (!blend_colors) {
                dst[0] = std::min(k0, 1.0f);
                dst[1] = std::min(k1, 1.0f);
                dst[2] = std::min(k2, 1.0f);
                continue;
            }

            // Boost the per-pixel mean, then add the ORIGINAL channel deviations back
            // unscaled. Their absolute spread is preserved instead of amplified, which
            // is what suppresses the false colour in near-black regions. Blending this
            // against the plain per-channel boost is the color_gamma control.
            const float mean = ((px[0] + px[1]) + px[2]) / 3.0f;
            const float mean_k = curve.apply(mean);

            dst[0] = std::min(cg * (mean_k + (px[0] - mean)) + cg_complement * k0, 1.0f);
            dst[1] = std::min(cg * (mean_k + (px[1] - mean)) + cg_complement * k1, 1.0f);
            dst[2] = std::min(cg * (mean_k + (px[2] - mean)) + cg_complement * k2, 1.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 9 - fuse
// ---------------------------------------------------------------------------

void fuse(const Image3<float>& image, const Image3<float>& adjusted,
          MatrixView<const float> weights, uint8_t* out_rgb, RowBlock block) {
    const size_t cols = image.cols();

    // The Python's float32_to_uint8 rescales by the array maximum when it exceeds 1.
    // Here it provably cannot: the adjusted image is clipped to 1 and non-negative, the
    // original is in [0,1], and the weights are in [0,1], so both products are in [0,1].
    // The rescale is therefore inert and is left out - which is also what keeps this
    // stage expressible over an independent row block, since a global maximum would
    // need the whole image.
    for (size_t i = block.begin; i < block.end; ++i) {
        const size_t local = i - block.begin;
        for (size_t j = 0; j < cols; ++j) {
            const float w = weights(local, j);
            const float inv_w = 1.0f - w;
            const std::span<const float, 3> orig = image.pixel(i, j);
            const std::span<const float, 3> adj = adjusted.pixel(local, j);
            uint8_t* dst = out_rgb + (i * cols + j) * 3;
            for (size_t ch = 0; ch < 3; ++ch) {
                // Two independent truncations, as the Python does. Summing in float and
                // rounding once would be better by up to two levels, but it would not be
                // the same image.
                dst[ch] = static_cast<uint8_t>(numpy_cast_u8(255.0f * adj[ch] * inv_w) +
                                               numpy_cast_u8(255.0f * orig[ch] * w));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The whole pipeline
// ---------------------------------------------------------------------------

InLightStatus run_pipeline(const uint8_t* rgb, size_t rows, size_t cols,
                           const InLightParams& params, uint8_t* out_rgb, InLightResult* result,
                           StageObserver observer, void* observer_context) {
    // A lambda capturing the observer, so each stage below is one readable line rather
    // than a repeated null check. Lambdas are C++11; this one is stateless enough that
    // the compiler inlines it away when the observer is null.
    const auto emit = [observer, observer_context](const char* name,
                                                   MatrixView<const float> plane) {
        if (observer != nullptr) {
            observer(observer_context, name, plane);
        }
    };

    // Stage 0 - normalise, and take max(R,G,B) as the initial illumination estimate.
    const Image3<float> image =
        normalize_image(rgb, rows, cols, static_cast<InLightNormalization>(params.normalization));
    const Plane<float> illumination_estimate = max_rgb(image);

    // Stage 1 - downscale the illumination estimate.
    //
    // This is the single most important structural fact about the product and it is easy
    // to miss: the illumination map is solved at a linear fraction of the input
    // resolution and then upsampled. At the default 0.1 the solve runs on 1% of the
    // pixels - a 1920x1080 image is solved on a 192x108 grid, 20,736 unknowns rather than
    // two million. It is the reason the whole thing is tractable.
    Plane<float> reduced;
    if (params.scale <= 0.0 || params.scale >= 1.0) {
        reduced = illumination_estimate;
    } else {
        reduced = resize_bicubic(illumination_estimate.view(), scaled_extent(rows, params.scale),
                                 scaled_extent(cols, params.scale));
    }
    if (reduced.rows() < 3 || reduced.cols() < 3) {
        return INLIGHT_ERR_SOLVE_GRID_TOO_SMALL;
    }
    emit("reduced", reduced.view());

    // Stage 2 - texture weights on the reduced grid.
    const TextureWeights weights = calculate_texture_weights(
        reduced.view(), params.kernel_parallel, params.kernel_orthogonal, params.sharpness,
        static_cast<InLightTextureStyle>(params.texture_style));
    emit("weights_h", weights.horizontal.view());
    emit("weights_v", weights.vertical.view());

    // Stage 3 - assemble A = I + lambda * L_W as five coefficient planes.
    const Stencil stencil = build_stencil(weights.horizontal.view(), weights.vertical.view(),
                                          static_cast<float>(params.lamda));

    // Stage 4 - solve A T = L for the refined illumination map.
    Plane<float> refined(reduced.rows(), reduced.cols());
    const SolveResult solve = solve_cg(stencil, reduced.view(), refined.view(),
                                       static_cast<float>(params.cg_rtol), params.cg_maxiter);
    emit("smoothed", refined.view());

    // Stage 5 - upsample T to full resolution and clip.
    Plane<float> illumination = resize_bicubic(refined.view(), rows, cols);
    for (float& t : illumination.flat()) {
        t = std::clamp(t, 0.0f, 1.0f);
    }
    emit("illumination", illumination.view());

    // Stage 7 - choose the exposure ratio. Done before the row loop because the entropy
    // search needs the whole image, albeit only as a 50x50 summary of it.
    const double exposure_ratio = params.exposure_ratio == -1.0
                                      ? optimize_exposure_ratio(image, illumination.view(), params)
                                      : params.exposure_ratio;

    // Stages 6, 8 and 9 are all per-pixel given T, so they run together over row blocks
    // and the brightened image is never materialised at full resolution.
    Image3<float> adjusted_block(std::min(kRowBlock, rows), cols);
    Plane<float> weight_block(std::min(kRowBlock, rows), cols);

    for (size_t begin = 0; begin < rows; begin += kRowBlock) {
        const RowBlock block{begin, std::min(begin + kRowBlock, rows)};
        calculate_fusion_weights(illumination.view(), params.power, weight_block.view(), block);
        adjust_exposure(image, exposure_ratio, params, adjusted_block, block);
        fuse(image, adjusted_block, weight_block.view(), out_rgb, block);
    }

    if (result != nullptr) {
        result->exposure_ratio = exposure_ratio;
        result->cg_iterations = solve.iterations;
        result->cg_residual = solve.residual;
        result->solve_rows = static_cast<int32_t>(reduced.rows());
        result->solve_cols = static_cast<int32_t>(reduced.cols());
    }
    return INLIGHT_OK;
}

} // namespace inlight
