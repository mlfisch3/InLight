/*
 * InLight core - C ABI.
 *
 * This is the only surface Android (JNI) and iOS (Swift/C interop) ever see. It is
 * deliberately plain C: no C++ types cross this boundary, so the library can be linked
 * from any language with a C FFI and the ABI does not change when the C++ inside does.
 *
 * The core is pure computation. It does no file I/O, knows no image formats, owns no
 * globals, allocates no threads, and never mutates its input. Decode/encode and
 * orientation handling belong to the platform layer.
 */
#ifndef INLIGHT_INLIGHT_H
#define INLIGHT_INLIGHT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes. Zero is success; everything else leaves the output buffer untouched. */
typedef enum InLightStatus {
    INLIGHT_OK = 0,
    INLIGHT_ERR_NULL_POINTER = 1,
    INLIGHT_ERR_BAD_DIMENSIONS = 2, /* width/height <= 0, or larger than INLIGHT_MAX_PIXELS */
    INLIGHT_ERR_BAD_PARAM = 3,      /* a parameter is outside its documented range */
    INLIGHT_ERR_SOLVE_GRID_TOO_SMALL = 4, /* scale reduced the image below 3x3 */
    INLIGHT_ERR_OUT_OF_MEMORY = 5
} InLightStatus;

/* Texture-weight variants. STYLE_I is the shipping default and the only one the
 * BIMEF paper describes; the others are the captain's experimental variants, kept so
 * the port reproduces the Python for every setting the UI can produce.
 * Styles IV and V compute the same expression in the Python and do so here too. */
typedef enum InLightTextureStyle {
    INLIGHT_TEXTURE_I = 0,
    INLIGHT_TEXTURE_II = 1,
    INLIGHT_TEXTURE_III = 2,
    INLIGHT_TEXTURE_IV = 3,
    INLIGHT_TEXTURE_V = 4
} InLightTextureStyle;

/* How the uint8 input is mapped into [0,1] before anything else happens.
 *
 * MINMAX is what the Python does (utils/array_tools.py normalize_array): a global
 * min-max stretch. On every natural photograph min is 0 and max is 255, so it is a
 * no-op, but on a hazy or flash-lit frame it is not, and it makes the result depend
 * on single extreme pixels. DIVIDE_255 is what the BIMEF paper assumes.
 *
 * MINMAX is the default because it is what the oracle does. Which one the product
 * should ship is an open question for the captain (report section 10). */
typedef enum InLightNormalization {
    INLIGHT_NORMALIZE_MINMAX = 0,
    INLIGHT_NORMALIZE_DIVIDE_255 = 1
} InLightNormalization;

/* Guard against absurd allocations from a corrupt caller. 512 MP is far above any
 * camera and keeps width*height*3 inside a 32-bit size without overflow games. */
#define INLIGHT_MAX_PIXELS 536870912

/*
 * Every real-valued parameter is a double, deliberately.
 *
 * The Python holds these as Python floats (doubles) and each numpy expression narrows
 * them to float32 at a specific point - sometimes before an operation, sometimes after.
 * Carrying them at full precision here and narrowing in exactly the same places is what
 * lets the port reproduce the oracle bit for bit. Storing `scale` as a float, for
 * instance, would eventually pick a reduced grid one pixel different from the Python's.
 */
typedef struct InLightParams {
    /* --- illumination solve --- */
    double scale;        /* linear fraction of input resolution the solve runs at. 0.1 */
    double lamda;        /* smoothness; weight of the Laplacian term. 0.3 */
    double sharpness;    /* epsilon in the texture weights. 0.001 */
    int32_t kernel_parallel;   /* box-filter length along the gradient direction. 5 */
    int32_t kernel_orthogonal; /* box-filter length across it. 1 */
    int32_t texture_style;     /* InLightTextureStyle. INLIGHT_TEXTURE_I */

    /* --- conjugate gradient --- */
    double cg_rtol;      /* relative residual target. 1e-2 */
    int32_t cg_maxiter;  /* iteration cap. 500 */

    /* --- fusion --- */
    double power;        /* fusion weight exponent, W = clip(T^power, max=1). 0.5 */

    /* --- exposure --- */
    double exposure_ratio; /* fixed ratio k, or -1 to choose it by entropy search. -1 */
    double a;              /* camera response model. -0.3293 */
    double b;              /* camera response model. 1.1258 */
    double lo;             /* low end of the k search range. 1 */
    double hi;             /* high end of the k search range. 7 */
    int32_t npoints;       /* candidate k values in [lo,hi]. 20 */
    double dim_threshold;  /* pixels with T below this are "underexposed". 0.5 */
    int32_t dim_size;      /* the search samples on a dim_size x dim_size grid. 50 */

    /* --- colour ---
     * color_gamma is the captain's own fix for the algorithm's principal visual defect:
     * false colour in near-black regions. Where R, G and B are all near zero their
     * differences are perceptually meaningless, but a common multiplicative boost
     * amplifies them into visible colour noise.
     *
     *   color_gamma = 0  the paper's behaviour: the boost is applied per channel, so
     *                    the channel deviations are multiplied too and diverge.
     *   color_gamma = 1  the boost is applied to the per-pixel mean only, then the
     *                    ORIGINAL RGB deviations are added back unscaled. The absolute
     *                    spread between channels is preserved instead of amplified.
     *
     * The default blends 39.81% of the second into the first. This is not an incidental
     * tuning knob and the default must not drift. */
    double color_gamma; /* 0.3981 */

    /* --- input handling --- */
    int32_t normalization; /* InLightNormalization. INLIGHT_NORMALIZE_MINMAX */
} InLightParams;

typedef struct InLightResult {
    double exposure_ratio; /* the k actually used, whether supplied or searched for */
    int32_t cg_iterations; /* CG iterations performed */
    double cg_residual;    /* final relative residual ||b-Ax|| / ||b|| */
    int32_t solve_rows;    /* dimensions of the reduced grid the solve ran on */
    int32_t solve_cols;
} InLightResult;

/* Fill *params with the shipping defaults. Always call this before overriding fields,
 * so that a parameter added in a later version gets a sane value in older callers. */
void inlight_default_params(InLightParams* params);

/*
 * Enhance one image.
 *
 *   rgb      tightly packed 3-channel 8-bit input, width*height*3 bytes, row-major.
 *   out_rgb  caller-allocated output of exactly the same size. May not alias rgb.
 *   result   optional (may be NULL); receives diagnostics.
 *
 * Channel order is irrelevant: every cross-channel operation in the pipeline (max,
 * mean, product) is symmetric, so RGB and BGR produce the same bytes in the same
 * order. Feed whichever the platform decoder gives you.
 *
 * Deterministic: identical input and parameters always produce identical output bytes.
 * Thread-safe: no shared mutable state. Two calls may run concurrently.
 */
InLightStatus inlight_enhance(const uint8_t* rgb,
                              int32_t width,
                              int32_t height,
                              const InLightParams* params,
                              uint8_t* out_rgb,
                              InLightResult* result);

/* Human-readable name for a status code. Never NULL, never owned by the caller. */
const char* inlight_status_string(InLightStatus status);

/* Library version, e.g. "0.1.0". */
const char* inlight_version(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* INLIGHT_INLIGHT_H */
