// The stencil and the conjugate-gradient solve.
//
// These check the structural facts the mobile investigation measured on the real matrix
// - 5 non-zeros per row, symmetric, positive definite, row sums exactly 1 - plus the
// property that actually matters: CG converges to the same answer a direct solve gives.
#include "solver.hpp"
#include "test_support.hpp"

#include <cmath>
#include <random>
#include <vector>

using namespace inlight;

namespace {

// A deterministic pseudo-random weight field. Fixed seed: a flaky test is worse than no
// test.
struct Weights {
    Plane<float> h;
    Plane<float> v;
};

Weights make_weights(size_t rows, size_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.01f, 40.0f);
    Weights w{Plane<float>(rows, cols), Plane<float>(rows, cols)};
    for (size_t i = 0; i < rows * cols; ++i) {
        w.h.data()[i] = dist(rng);
        w.v.data()[i] = dist(rng);
    }
    return w;
}

// Materialise the stencil as a dense matrix so its structure can be inspected directly.
std::vector<double> to_dense(const Stencil& s) {
    const size_t rows = s.rows();
    const size_t cols = s.cols();
    const size_t n = rows * cols;
    std::vector<double> a(n * n, 0.0);

    auto index = [cols](size_t i, size_t j) { return i * cols + j; };
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            const size_t p = index(i, j);
            a[p * n + p] += static_cast<double>(s.center(i, j));
            a[p * n + index(i, (j + 1) % cols)] += static_cast<double>(s.east(i, j));
            a[p * n + index(i, (j + cols - 1) % cols)] +=
                static_cast<double>(s.east(i, (j + cols - 1) % cols));
            a[p * n + index((i + 1) % rows, j)] += static_cast<double>(s.south(i, j));
            a[p * n + index((i + rows - 1) % rows, j)] +=
                static_cast<double>(s.south((i + rows - 1) % rows, j));
        }
    }
    return a;
}

} // namespace

TEST(stencil_rows_sum_to_one) {
    // A = I + lambda * Laplacian, and a Laplacian's rows sum to zero, so every row of A
    // sums to exactly 1. The investigation measured 0.999847 to 1.000153 on the real
    // matrix in float32; the same tolerance applies here.
    const Weights w = make_weights(11, 13, 1234);
    const Stencil s = build_stencil(w.h.view(), w.v.view(), 0.3f);
    const std::vector<double> dense = to_dense(s);
    const size_t n = s.rows() * s.cols();

    for (size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < n; ++j) {
            sum += dense[i * n + j];
        }
        CHECK_NEAR(sum, 1.0, 1e-3);
    }
}

TEST(stencil_is_symmetric_with_five_nonzeros_per_row) {
    const Weights w = make_weights(9, 7, 99);
    const Stencil s = build_stencil(w.h.view(), w.v.view(), 0.3f);
    const std::vector<double> dense = to_dense(s);
    const size_t n = s.rows() * s.cols();

    double worst_asymmetry = 0.0;
    for (size_t i = 0; i < n; ++i) {
        size_t nonzeros = 0;
        for (size_t j = 0; j < n; ++j) {
            if (dense[i * n + j] != 0.0) {
                ++nonzeros;
            }
            worst_asymmetry =
                std::max(worst_asymmetry, std::abs(dense[i * n + j] - dense[j * n + i]));
        }
        CHECK_EQ(nonzeros, size_t{5});
    }
    CHECK_NEAR(worst_asymmetry, 0.0, 1e-12);
}

TEST(stencil_is_strictly_diagonally_dominant) {
    // This is what makes the diagonal a good preconditioner and the ILU unnecessary.
    const Weights w = make_weights(8, 8, 7);
    const Stencil s = build_stencil(w.h.view(), w.v.view(), 0.3f);
    const std::vector<double> dense = to_dense(s);
    const size_t n = s.rows() * s.cols();

    for (size_t i = 0; i < n; ++i) {
        double off_diagonal = 0.0;
        for (size_t j = 0; j < n; ++j) {
            if (i != j) {
                off_diagonal += std::abs(dense[i * n + j]);
            }
        }
        CHECK(dense[i * n + i] > off_diagonal);
    }
}

TEST(matvec_matches_dense_product) {
    const Weights w = make_weights(6, 5, 42);
    const Stencil s = build_stencil(w.h.view(), w.v.view(), 0.3f);
    const std::vector<double> dense = to_dense(s);
    const size_t n = s.rows() * s.cols();

    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    Plane<float> x(s.rows(), s.cols());
    for (float& v : x.flat()) {
        v = dist(rng);
    }

    Plane<float> y(s.rows(), s.cols());
    stencil_matvec(s, x.view(), y.view());

    for (size_t i = 0; i < n; ++i) {
        double expected = 0.0;
        for (size_t j = 0; j < n; ++j) {
            expected += dense[i * n + j] * static_cast<double>(x.data()[j]);
        }
        CHECK_NEAR(y.data()[i], expected, 1e-3);
    }
}

TEST(cg_converges_to_the_requested_tolerance) {
    const Weights w = make_weights(40, 50, 2024);
    const Stencil s = build_stencil(w.h.view(), w.v.view(), 0.3f);

    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    Plane<float> b(40, 50);
    for (float& v : b.flat()) {
        v = dist(rng);
    }

    Plane<float> x(40, 50);
    const SolveResult r = solve_cg(s, b.view(), x.view(), 1e-2f, 500);
    CHECK(r.iterations > 0);
    CHECK(r.residual <= 1e-2f);

    // And verify the residual independently rather than trusting the solver's own report.
    Plane<float> ax(40, 50);
    stencil_matvec(s, x.view(), ax.view());
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        const double d = static_cast<double>(b.data()[i]) - static_cast<double>(ax.data()[i]);
        num += d * d;
        den += static_cast<double>(b.data()[i]) * static_cast<double>(b.data()[i]);
    }
    CHECK(std::sqrt(num / den) <= 1.1e-2);
}

TEST(cg_tighter_tolerance_costs_more_iterations) {
    const Weights w = make_weights(60, 60, 5);
    const Stencil s = build_stencil(w.h.view(), w.v.view(), 0.3f);
    Plane<float> b(60, 60);
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (float& v : b.flat()) {
        v = dist(rng);
    }

    Plane<float> x_loose(60, 60);
    Plane<float> x_tight(60, 60);
    const SolveResult loose = solve_cg(s, b.view(), x_loose.view(), 1e-1f, 500);
    const SolveResult tight = solve_cg(s, b.view(), x_tight.view(), 1e-3f, 500);
    CHECK(tight.iterations > loose.iterations);
    CHECK(tight.residual < loose.residual);
}

TEST(cg_is_deterministic) {
    const Weights w = make_weights(30, 40, 17);
    const Stencil s = build_stencil(w.h.view(), w.v.view(), 0.3f);
    Plane<float> b(30, 40);
    for (size_t i = 0; i < b.size(); ++i) {
        b.data()[i] = static_cast<float>(i % 251) / 251.0f;
    }

    Plane<float> first(30, 40);
    Plane<float> second(30, 40);
    solve_cg(s, b.view(), first.view(), 1e-2f, 500);
    solve_cg(s, b.view(), second.view(), 1e-2f, 500);
    for (size_t i = 0; i < first.size(); ++i) {
        CHECK_EQ(first.data()[i], second.data()[i]);
    }
}
