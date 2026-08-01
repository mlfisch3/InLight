// The numpy-compatibility primitives.
//
// Every expectation here was read off the real numpy in the project venv, not inferred
// from documentation. These are the details that silently corrupt a port.
#include "numeric.hpp"
#include "test_support.hpp"

#include <cmath>
#include <vector>

using namespace inlight;

TEST(numpy_cast_u8_wraps_rather_than_clamping) {
    // numpy performs a plain C cast, so out-of-range values wrap. The exposure search
    // depends on this: a boost of beta ~ 1.7 on a mid-grey exceeds 255 and the histogram
    // it feeds counts the wrapped value.
    CHECK_EQ(int{numpy_cast_u8(301.4f)}, 45);
    CHECK_EQ(int{numpy_cast_u8(255.9f)}, 255);
    CHECK_EQ(int{numpy_cast_u8(256.0f)}, 0);
    CHECK_EQ(int{numpy_cast_u8(-0.5f)}, 0);
    CHECK_EQ(int{numpy_cast_u8(0.0f)}, 0);
    CHECK_EQ(int{numpy_cast_u8(1e9f)}, 0);
    CHECK_EQ(int{numpy_cast_u8(254.999f)}, 254);
}

TEST(exposure_curve_identity_and_saturation) {
    // applyK short-circuits at k == 1 and returns all ones for k <= 0.
    const ExposureCurve identity = ExposureCurve::make(1.0, -0.3293, 1.1258);
    CHECK_EQ(identity.apply(0.25f), 0.25f);
    CHECK_EQ(identity.apply(0.0f), 0.0f);

    const ExposureCurve saturated = ExposureCurve::make(0.0, -0.3293, 1.1258);
    CHECK_EQ(saturated.apply(0.25f), 1.0f);
}

TEST(exposure_curve_matches_the_paper_constants) {
    // gamma = k^a, beta = exp((1 - gamma) * b), with the paper's fitted a and b.
    const ExposureCurve c = ExposureCurve::make(7.0, -0.3293, 1.1258);
    CHECK_NEAR(c.gamma32, 0.5268769695373015, 1e-6);
    CHECK_NEAR(c.beta, 1.703426665181312, 1e-12);

    // The boost is monotone and lifts values below one.
    CHECK(c.apply(0.1f) > 0.1f);
    CHECK(c.apply(0.5f) > c.apply(0.1f));
    CHECK_EQ(c.apply(0.0f), 0.0f);
}

TEST(exposure_curve_uses_mixed_precision) {
    // The exponent is narrowed to float32 before the power, but beta stays float64 for
    // the multiply. Doing it all in float32 disagrees with numpy on a large fraction of
    // inputs, so check the two paths really are distinguishable.
    const ExposureCurve c = ExposureCurve::make(7.0, -0.3293, 1.1258);
    size_t differences = 0;
    for (int i = 1; i < 20000; ++i) {
        const auto g = static_cast<float>(i) / 20000.0f;
        const float mixed = c.apply(g);
        const float all_f32 = std::pow(g, c.gamma32) * static_cast<float>(c.beta);
        if (mixed != all_f32) {
            ++differences;
        }
    }
    CHECK(differences > 1000);
}

TEST(histogram_entropy_of_a_constant_is_zero) {
    const std::vector<float> flat(500, 0.25f);
    CHECK_NEAR(histogram_entropy(flat), 0.0, 1e-6);
}

TEST(histogram_entropy_of_a_uniform_spread) {
    // 255 distinct occupied bins with equal counts gives log2(255).
    std::vector<float> values;
    for (int i = 0; i < 255; ++i) {
        values.push_back(static_cast<float>(i) / 255.0f);
    }
    CHECK_NEAR(histogram_entropy(values), std::log2(255.0), 1e-5);
}

TEST(histogram_entropy_folds_the_last_bin) {
    // 255 bins over [0,255] puts values 254 and 255 in the same bin. This off-by-one is
    // in the Python and changes the entropy, so it is reproduced.
    const std::vector<float> pair = {254.0f / 255.0f, 255.0f / 255.0f};
    // Both samples land in bin 254, so the distribution is a single certain outcome.
    CHECK_NEAR(histogram_entropy(pair), 0.0, 1e-6);

    const std::vector<float> split = {253.0f / 255.0f, 255.0f / 255.0f};
    CHECK_NEAR(histogram_entropy(split), 1.0, 1e-6);
}

TEST(histogram_entropy_is_empty_safe) {
    const std::vector<float> none;
    CHECK_EQ(histogram_entropy(none), 0.0f);
}
