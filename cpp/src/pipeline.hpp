// The BIMEF enhancement pipeline, stage by stage.
//
// Estimate the scene illumination, use it to decide *where* the photo is underexposed,
// synthesise a brightened version of the whole photo with a camera response model, and
// blend the two using the illumination map as the blend weight.
//
// The stages are free functions over explicit buffers rather than methods on a context
// object. That keeps each one independently testable and makes the data flow visible at
// the call site in run_pipeline().
#ifndef INLIGHT_PIPELINE_HPP
#define INLIGHT_PIPELINE_HPP

#include "inlight/inlight.h"
#include "plane.hpp"

#include <optional>

namespace inlight {

// Stage 0. uint8 -> [0,1] float, and the initial illumination estimate L = max(R,G,B).
Image3<float> normalize_image(const uint8_t* rgb, size_t rows, size_t cols,
                              InLightNormalization mode);
Plane<float> max_rgb(const Image3<float>& image);

// Stage 2. Texture weights on the reduced grid.
struct TextureWeights {
    Plane<float> horizontal; // couples (i,j) with (i,j+1)
    Plane<float> vertical;   // couples (i,j) with (i+1,j)
};
TextureWeights calculate_texture_weights(MatrixView<const float> reduced,
                                         int32_t kernel_parallel, int32_t kernel_orthogonal,
                                         double sharpness, InLightTextureStyle style);

// Stage 6. Fusion weights W = clip(T^power, max=1), one scalar per pixel.
void calculate_fusion_weights(MatrixView<const float> illumination, double power,
                              MatrixView<float> weights, RowBlock block);

// Stage 7. Choose the exposure ratio k by maximising the entropy of the brightened
// underexposed pixels. Returns std::nullopt when the caller supplied a fixed ratio.
double optimize_exposure_ratio(const Image3<float>& image, MatrixView<const float> illumination,
                               const InLightParams& params);

// Stage 8. Apply the exposure boost, including the color_gamma blend.
void adjust_exposure(const Image3<float>& image, double exposure_ratio,
                     const InLightParams& params, Image3<float>& adjusted, RowBlock block);

// Stage 9. Fuse original and brightened images through the fusion weights.
void fuse(const Image3<float>& image, const Image3<float>& adjusted,
          MatrixView<const float> weights, uint8_t* out_rgb, RowBlock block);

// An optional hook that receives each intermediate plane as it is produced.
//
// This exists for the comparison harness. The mobile investigation's advice was to
// compare the port against the Python oracle at every stage rather than only at the end,
// because a stage-level check is what catches a mismatched resize kernel before it turns
// into a mystery in the final image.
//
// A plain function pointer plus a context pointer rather than std::function: it keeps
// the core free of a heap allocation and a virtual call on a path that is null in every
// shipping build.
using StageObserver = void (*)(void* context, const char* name, MatrixView<const float> plane);

// The whole pipeline.
InLightStatus run_pipeline(const uint8_t* rgb, size_t rows, size_t cols,
                           const InLightParams& params, uint8_t* out_rgb, InLightResult* result,
                           StageObserver observer = nullptr, void* observer_context = nullptr);

} // namespace inlight

#endif // INLIGHT_PIPELINE_HPP
