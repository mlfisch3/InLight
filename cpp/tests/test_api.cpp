// The C ABI: argument validation, determinism, and the colour behaviour that motivated
// color_gamma in the first place.
#include "inlight/inlight.h"
#include "test_support.hpp"

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct TestImage {
    int32_t width = 0;
    int32_t height = 0;
    std::vector<uint8_t> pixels;
};

// A synthetic scene with the structure the algorithm is actually for: part of the frame
// correctly exposed, part of it crushed into near-black.
TestImage make_scene(int32_t width, int32_t height, uint32_t seed) {
    TestImage img{width, height, std::vector<uint8_t>(static_cast<size_t>(width) *
                                                      static_cast<size_t>(height) * 3)};
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> noise(0, 6);
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const bool lit = x < width / 3;
            const auto base = static_cast<int>(lit ? 190 : 9);
            const size_t p = (static_cast<size_t>(y) * static_cast<size_t>(width) +
                              static_cast<size_t>(x)) * 3;
            // A slow gradient plus a little noise, so the illumination map has something
            // to work with and the entropy search is not degenerate.
            const int ramp = (x * 40) / width + (y * 15) / height;
            img.pixels[p + 0] = static_cast<uint8_t>(std::min(255, base + ramp + noise(rng)));
            img.pixels[p + 1] = static_cast<uint8_t>(std::min(255, base + ramp / 2 + noise(rng)));
            img.pixels[p + 2] = static_cast<uint8_t>(std::min(255, base + ramp / 3 + noise(rng)));
        }
    }

    // Anchor the histogram at both ends: one true black in the shadow, one true white in
    // the sunlit part. Every natural photograph the investigation tested had min 0 and
    // max 255, which makes the global min-max stretch in stage 0 a no-op. Without these
    // the stretch would rescale the whole frame and swamp what these tests measure.
    const size_t black = (static_cast<size_t>(height - 1) * static_cast<size_t>(width) +
                          static_cast<size_t>(width - 1)) * 3;
    img.pixels[black + 0] = 0;
    img.pixels[black + 1] = 0;
    img.pixels[black + 2] = 0;
    img.pixels[0] = 255;
    img.pixels[1] = 255;
    img.pixels[2] = 255;
    return img;
}

} // namespace

TEST(api_rejects_bad_arguments) {
    InLightParams params{};
    inlight_default_params(&params);
    std::vector<uint8_t> in(64 * 64 * 3, 40);
    std::vector<uint8_t> out(in.size());

    CHECK_EQ(int{inlight_enhance(nullptr, 64, 64, &params, out.data(), nullptr)},
             int{INLIGHT_ERR_NULL_POINTER});
    CHECK_EQ(int{inlight_enhance(in.data(), 64, 64, &params, nullptr, nullptr)},
             int{INLIGHT_ERR_NULL_POINTER});
    CHECK_EQ(int{inlight_enhance(in.data(), 64, 64, nullptr, out.data(), nullptr)},
             int{INLIGHT_ERR_NULL_POINTER});
    CHECK_EQ(int{inlight_enhance(in.data(), 0, 64, &params, out.data(), nullptr)},
             int{INLIGHT_ERR_BAD_DIMENSIONS});
    CHECK_EQ(int{inlight_enhance(in.data(), -3, 64, &params, out.data(), nullptr)},
             int{INLIGHT_ERR_BAD_DIMENSIONS});

    InLightParams bad = params;
    bad.scale = 0.0;
    CHECK_EQ(int{inlight_enhance(in.data(), 64, 64, &bad, out.data(), nullptr)},
             int{INLIGHT_ERR_BAD_PARAM});
    bad = params;
    bad.texture_style = 99;
    CHECK_EQ(int{inlight_enhance(in.data(), 64, 64, &bad, out.data(), nullptr)},
             int{INLIGHT_ERR_BAD_PARAM});
    bad = params;
    bad.cg_maxiter = 0;
    CHECK_EQ(int{inlight_enhance(in.data(), 64, 64, &bad, out.data(), nullptr)},
             int{INLIGHT_ERR_BAD_PARAM});
}

TEST(api_rejects_a_solve_grid_below_three_by_three) {
    InLightParams params{};
    inlight_default_params(&params);
    // 20x20 at scale 0.1 reduces to 2x2, which cannot carry the 5-point stencil.
    std::vector<uint8_t> in(20 * 20 * 3, 40);
    std::vector<uint8_t> out(in.size());
    CHECK_EQ(int{inlight_enhance(in.data(), 20, 20, &params, out.data(), nullptr)},
             int{INLIGHT_ERR_SOLVE_GRID_TOO_SMALL});
}

TEST(api_defaults_match_the_shipping_values) {
    // These are the captain's tuned defaults. A drift here is a product change.
    InLightParams p{};
    inlight_default_params(&p);
    CHECK_EQ(p.scale, 0.1);
    CHECK_EQ(p.lamda, 0.3);
    CHECK_EQ(p.sharpness, 0.001);
    CHECK_EQ(p.power, 0.5);
    CHECK_EQ(p.a, -0.3293);
    CHECK_EQ(p.b, 1.1258);
    CHECK_EQ(p.lo, 1.0);
    CHECK_EQ(p.hi, 7.0);
    CHECK_EQ(p.npoints, 20);
    CHECK_EQ(p.color_gamma, 0.3981);
    CHECK_EQ(p.kernel_parallel, 5);
    CHECK_EQ(p.kernel_orthogonal, 1);
    CHECK_EQ(p.exposure_ratio, -1.0);
}

TEST(api_is_deterministic_across_runs) {
    const TestImage img = make_scene(200, 150, 7);
    InLightParams params{};
    inlight_default_params(&params);

    std::vector<uint8_t> first(img.pixels.size());
    std::vector<uint8_t> second(img.pixels.size());
    InLightResult r1{};
    InLightResult r2{};
    CHECK_EQ(int{inlight_enhance(img.pixels.data(), img.width, img.height, &params, first.data(),
                                 &r1)},
             int{INLIGHT_OK});
    CHECK_EQ(int{inlight_enhance(img.pixels.data(), img.width, img.height, &params, second.data(),
                                 &r2)},
             int{INLIGHT_OK});
    CHECK(std::memcmp(first.data(), second.data(), first.size()) == 0);
    CHECK_EQ(r1.exposure_ratio, r2.exposure_ratio);
    CHECK_EQ(r1.cg_iterations, r2.cg_iterations);
}

TEST(api_does_not_mutate_its_input) {
    // utils/array_tools.py normalize_array modifies the caller's array in place, so the
    // "original" the Streamlit app shows in its before/after view has already had its
    // minimum subtracted. The core must not repeat that.
    TestImage img = make_scene(120, 90, 3);
    const std::vector<uint8_t> pristine = img.pixels;
    InLightParams params{};
    inlight_default_params(&params);
    std::vector<uint8_t> out(img.pixels.size());
    CHECK_EQ(int{inlight_enhance(img.pixels.data(), img.width, img.height, &params, out.data(),
                                 nullptr)},
             int{INLIGHT_OK});
    CHECK(img.pixels == pristine);
}

TEST(enhancement_lifts_shadows_and_holds_highlights) {
    // The signature of a local operator, and the whole point of the product: the
    // correctly exposed third of the frame keeps its exposure while the crushed part
    // opens up. A global curve cannot do both.
    const TestImage img = make_scene(300, 200, 11);
    InLightParams params{};
    inlight_default_params(&params);
    std::vector<uint8_t> out(img.pixels.size());
    CHECK_EQ(int{inlight_enhance(img.pixels.data(), img.width, img.height, &params, out.data(),
                                 nullptr)},
             int{INLIGHT_OK});

    auto mean_of = [&](const std::vector<uint8_t>& buf, bool lit) {
        double sum = 0.0;
        size_t count = 0;
        for (int32_t y = 0; y < img.height; ++y) {
            for (int32_t x = 0; x < img.width; ++x) {
                if ((x < img.width / 3) != lit) {
                    continue;
                }
                const size_t p = (static_cast<size_t>(y) * static_cast<size_t>(img.width) +
                                  static_cast<size_t>(x)) * 3;
                sum += buf[p] + buf[p + 1] + buf[p + 2];
                count += 3;
            }
        }
        return sum / static_cast<double>(count);
    };

    const double shadow_before = mean_of(img.pixels, false);
    const double shadow_after = mean_of(out, false);
    const double lit_before = mean_of(img.pixels, true);
    const double lit_after = mean_of(out, true);

    CHECK(shadow_after > shadow_before * 1.5);
    // The sunlit region must not blow out; a few levels of drift is expected, a rescale
    // is not.
    CHECK(std::abs(lit_after - lit_before) < 20.0);
}

TEST(color_gamma_suppresses_channel_divergence_in_near_black_regions) {
    // The defect color_gamma exists to fix. Where R, G and B are all near zero their
    // differences are perceptually meaningless, but a common multiplicative boost
    // amplifies them into visible colour. At color_gamma = 0 (the paper's behaviour) the
    // channel spread is multiplied; at 1 the original spread is preserved.
    const int32_t w = 120;
    const int32_t h = 90;
    std::vector<uint8_t> in(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    std::mt19937 rng(21);
    std::uniform_int_distribution<int> jitter(0, 5);
    for (size_t p = 0; p < in.size(); p += 3) {
        // Near-black with a small, meaningless per-channel difference.
        in[p + 0] = static_cast<uint8_t>(2 + jitter(rng));
        in[p + 1] = static_cast<uint8_t>(2 + jitter(rng));
        in[p + 2] = static_cast<uint8_t>(2 + jitter(rng));
    }
    // One bright patch, so the min-max stretch and the illumination map behave normally.
    for (int32_t y = 0; y < 10; ++y) {
        for (int32_t x = 0; x < 10; ++x) {
            const size_t p = (static_cast<size_t>(y) * static_cast<size_t>(w) +
                              static_cast<size_t>(x)) * 3;
            in[p + 0] = 250;
            in[p + 1] = 250;
            in[p + 2] = 250;
        }
    }

    auto mean_channel_spread = [&](double color_gamma) {
        InLightParams params{};
        inlight_default_params(&params);
        params.color_gamma = color_gamma;
        std::vector<uint8_t> out(in.size());
        CHECK_EQ(int{inlight_enhance(in.data(), w, h, &params, out.data(), nullptr)},
                 int{INLIGHT_OK});
        double total = 0.0;
        size_t count = 0;
        for (int32_t y = 20; y < h; ++y) { // skip the bright patch
            for (int32_t x = 0; x < w; ++x) {
                const size_t p = (static_cast<size_t>(y) * static_cast<size_t>(w) +
                                  static_cast<size_t>(x)) * 3;
                const int lo = std::min({out[p], out[p + 1], out[p + 2]});
                const int hi = std::max({out[p], out[p + 1], out[p + 2]});
                total += hi - lo;
                ++count;
            }
        }
        return total / static_cast<double>(count);
    };

    const double paper_behaviour = mean_channel_spread(0.0);
    const double full_correction = mean_channel_spread(1.0);
    const double shipping_default = mean_channel_spread(0.3981);

    // The correction must actually reduce the spurious colour spread, and the shipping
    // default must sit between the two extremes.
    CHECK(full_correction < paper_behaviour);
    CHECK(shipping_default < paper_behaviour);
    CHECK(shipping_default > full_correction);
}

TEST(fixed_exposure_ratio_bypasses_the_search) {
    const TestImage img = make_scene(150, 120, 5);
    InLightParams params{};
    inlight_default_params(&params);
    params.exposure_ratio = 3.25;

    std::vector<uint8_t> out(img.pixels.size());
    InLightResult result{};
    CHECK_EQ(int{inlight_enhance(img.pixels.data(), img.width, img.height, &params, out.data(),
                                 &result)},
             int{INLIGHT_OK});
    CHECK_EQ(result.exposure_ratio, 3.25);
}

TEST(status_strings_exist_for_every_code) {
    for (const InLightStatus s : {INLIGHT_OK, INLIGHT_ERR_NULL_POINTER, INLIGHT_ERR_BAD_DIMENSIONS,
                                  INLIGHT_ERR_BAD_PARAM, INLIGHT_ERR_SOLVE_GRID_TOO_SMALL,
                                  INLIGHT_ERR_OUT_OF_MEMORY}) {
        CHECK(inlight_status_string(s) != nullptr);
        CHECK(std::strlen(inlight_status_string(s)) > 0);
    }
    CHECK(std::strlen(inlight_version()) > 0);
}
