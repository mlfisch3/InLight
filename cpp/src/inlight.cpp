// The C ABI, and nothing else.
//
// This file exists to validate arguments and to stop C++ exceptions from crossing an
// `extern "C"` boundary, where unwinding into a C or JNI frame is undefined. Everything
// past the try block is ordinary C++.
#include "inlight/inlight.h"

#include "pipeline.hpp"

#include <cstddef>
#include <new>

namespace {

constexpr const char* kVersion = "0.1.0";

[[nodiscard]] bool params_are_sane(const InLightParams& p) noexcept {
    if (!(p.scale > 0.0) || p.scale > 1.0) {
        return false;
    }
    if (!(p.lamda >= 0.0) || !(p.sharpness > 0.0)) {
        return false;
    }
    if (p.kernel_parallel < 1 || p.kernel_orthogonal < 1) {
        return false;
    }
    if (p.texture_style < INLIGHT_TEXTURE_I || p.texture_style > INLIGHT_TEXTURE_V) {
        return false;
    }
    if (!(p.cg_rtol > 0.0) || p.cg_maxiter < 1) {
        return false;
    }
    if (p.npoints < 1 || p.dim_size < 1) {
        return false;
    }
    if (!(p.hi >= p.lo)) {
        return false;
    }
    if (p.normalization != INLIGHT_NORMALIZE_MINMAX &&
        p.normalization != INLIGHT_NORMALIZE_DIVIDE_255) {
        return false;
    }
    // exposure_ratio is either the sentinel -1 (search for it) or a positive ratio.
    if (p.exposure_ratio != -1.0 && !(p.exposure_ratio > 0.0)) {
        return false;
    }
    return true;
}

} // namespace

extern "C" {

void inlight_default_params(InLightParams* params) {
    if (params == nullptr) {
        return;
    }
    // These defaults represent real tuning effort by the captain and are the values the
    // shipping Streamlit app uses. They are not placeholders.
    *params = InLightParams{
        /* scale             */ 0.1,
        /* lamda             */ 0.3,
        /* sharpness         */ 0.001,
        /* kernel_parallel   */ 5,
        /* kernel_orthogonal */ 1,
        /* texture_style     */ INLIGHT_TEXTURE_I,
        /* cg_rtol           */ 1e-2,
        /* cg_maxiter        */ 500,
        /* power             */ 0.5,
        /* exposure_ratio    */ -1.0,
        /* a                 */ -0.3293,
        /* b                 */ 1.1258,
        /* lo                */ 1.0,
        /* hi                */ 7.0,
        /* npoints           */ 20,
        /* dim_threshold     */ 0.5,
        /* dim_size          */ 50,
        /* color_gamma       */ 0.3981,
        /* normalization     */ INLIGHT_NORMALIZE_MINMAX,
    };
}

InLightStatus inlight_enhance(const uint8_t* rgb, int32_t width, int32_t height,
                              const InLightParams* params, uint8_t* out_rgb,
                              InLightResult* result) {
    if (rgb == nullptr || out_rgb == nullptr || params == nullptr) {
        return INLIGHT_ERR_NULL_POINTER;
    }
    if (width <= 0 || height <= 0) {
        return INLIGHT_ERR_BAD_DIMENSIONS;
    }
    const auto pixels = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    if (pixels > INLIGHT_MAX_PIXELS) {
        return INLIGHT_ERR_BAD_DIMENSIONS;
    }
    if (!params_are_sane(*params)) {
        return INLIGHT_ERR_BAD_PARAM;
    }

    if (result != nullptr) {
        *result = InLightResult{};
    }

    try {
        return inlight::run_pipeline(rgb, static_cast<size_t>(height), static_cast<size_t>(width),
                                     *params, out_rgb, result);
    } catch (const std::bad_alloc&) {
        return INLIGHT_ERR_OUT_OF_MEMORY;
    } catch (...) {
        // Nothing below throws anything else, but letting an exception escape an
        // extern "C" function is undefined behaviour, so the boundary is sealed.
        return INLIGHT_ERR_BAD_PARAM;
    }
}

const char* inlight_status_string(InLightStatus status) {
    switch (status) {
    case INLIGHT_OK:
        return "ok";
    case INLIGHT_ERR_NULL_POINTER:
        return "null pointer argument";
    case INLIGHT_ERR_BAD_DIMENSIONS:
        return "invalid image dimensions";
    case INLIGHT_ERR_BAD_PARAM:
        return "invalid parameter";
    case INLIGHT_ERR_SOLVE_GRID_TOO_SMALL:
        return "scale reduced the image below the 3x3 minimum solve grid";
    case INLIGHT_ERR_OUT_OF_MEMORY:
        return "out of memory";
    }
    return "unknown status";
}

const char* inlight_version(void) { return kVersion; }

} // extern "C"
