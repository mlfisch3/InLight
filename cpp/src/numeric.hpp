// Small numeric primitives shared by the pipeline stages.
//
// Several of these exist to reproduce a specific numpy behaviour rather than to express
// an idea. Where that is the case the comment says which behaviour and why, because
// "obvious" replacements here silently change output pixels.
#ifndef INLIGHT_NUMERIC_HPP
#define INLIGHT_NUMERIC_HPP

#include <cmath>
#include <cstdint>
#include <span>

namespace inlight {

// numpy's float -> uint8 cast: truncate toward zero, then keep the low 8 bits.
//
// This is *not* a clamp. numpy performs a plain C cast, so 301.4 becomes 45, not 255.
// The exposure search genuinely reaches values above 255 (a boost of beta ~ 1.7 applied
// to a mid-grey), so the wrap is on the live path and the histogram it feeds depends on
// it. Verified against numpy: 301.4 -> 45, 255.9 -> 255, 256.0 -> 0, -0.5 -> 0.
[[nodiscard]] inline uint8_t numpy_cast_u8(float v) noexcept {
    if (!std::isfinite(v) || v <= -2147483648.0f || v >= 2147483648.0f) {
        return 0; // out of int32 range; cannot arise on our data, but this is a library
    }
    const auto truncated = static_cast<int32_t>(v);
    return static_cast<uint8_t>(static_cast<uint32_t>(truncated) & 0xFFu);
}

// The BIMEF camera response model (the "brightness transform function"):
//
//     gamma = k^a,  beta = exp((1 - gamma) * b),  applyK(G, k) = beta * G^gamma
//
// a and b are the paper's fitted camera parameters and k is the exposure ratio.
//
// The mixed precision is not an accident and must be preserved. numpy evaluates
// np.power(float32_array, python_float) in float32 - the exponent is narrowed to float32
// first - but `beta` is a numpy float64 scalar, which under NEP-50 promotion drags the
// multiply up into float64 before the result is narrowed back. Doing the whole thing in
// float32 instead disagrees with the oracle on up to 38% of elements.
struct ExposureCurve {
    float gamma32 = 1.0f; // exponent, narrowed to float32 as numpy does
    double beta = 1.0;    // scale, kept in float64 as numpy does
    bool identity = false;
    bool saturate = false; // k <= 0: numpy path returns all ones

    static ExposureCurve make(double k, double a, double b) noexcept {
        ExposureCurve c;
        if (k == 1.0) {
            c.identity = true;
            return c;
        }
        if (k <= 0.0) {
            c.saturate = true;
            return c;
        }
        const double gamma = std::pow(k, a);
        c.gamma32 = static_cast<float>(gamma);
        c.beta = std::exp((1.0 - gamma) * b);
        return c;
    }

    [[nodiscard]] float apply(float g) const noexcept {
        if (identity) {
            return g;
        }
        if (saturate) {
            return 1.0f;
        }
        return static_cast<float>(static_cast<double>(std::pow(g, gamma32)) * beta);
    }
};

// Shannon entropy of a 255-bin histogram, matching utils/array_entropy.py.
//
// Two quirks are reproduced deliberately. The float input is scaled by 255 and cast with
// the wrapping cast above. The histogram uses 255 bins over [0,255], so bin edges land
// on integers and the last bin is closed - values 254 and 255 both count into bin 254.
[[nodiscard]] inline float histogram_entropy(std::span<const float> values) noexcept {
    int64_t counts[255] = {};
    for (const float v : values) {
        uint8_t q = numpy_cast_u8(v * 255.0f);
        if (q > 254) {
            q = 254;
        }
        ++counts[q];
    }

    int64_t total = 0;
    for (const int64_t c : counts) {
        total += c;
    }
    if (total == 0) {
        return 0.0f;
    }

    double weighted = 0.0;
    for (const int64_t c : counts) {
        if (c > 0) {
            weighted += static_cast<double>(c) * std::log2(static_cast<double>(c));
        }
    }
    return static_cast<float>(std::log2(static_cast<double>(total)) -
                              weighted / static_cast<double>(total));
}

} // namespace inlight

#endif // INLIGHT_NUMERIC_HPP
