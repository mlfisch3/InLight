#include "solver.hpp"

#include <cmath>

namespace inlight {
namespace {

// Fixed-order accumulation in double. Deliberate: it makes the dot products both more
// accurate than the float32 BLAS the Python ends up using and bit-for-bit reproducible
// from run to run, which is what "the same input produces the same output" requires.
// A threaded version later must keep a fixed reduction tree for the same reason.
[[nodiscard]] double dot(std::span<const float> u, std::span<const float> v) noexcept {
    double acc = 0.0;
    for (size_t i = 0; i < u.size(); ++i) {
        acc += static_cast<double>(u[i]) * static_cast<double>(v[i]);
    }
    return acc;
}

[[nodiscard]] double norm(std::span<const float> u) noexcept { return std::sqrt(dot(u, u)); }

} // namespace

Stencil build_stencil(MatrixView<const float> weight_h, MatrixView<const float> weight_v,
                      float lamda) {
    const size_t rows = weight_h.rows();
    const size_t cols = weight_h.cols();

    Stencil s{Plane<float>(rows, cols), Plane<float>(rows, cols), Plane<float>(rows, cols)};

    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            s.east(i, j) = -lamda * weight_h(i, j);
            s.south(i, j) = -lamda * weight_v(i, j);
        }
    }

    // The diagonal is 1 plus the sum of the four couplings that touch this pixel, which
    // is what makes every row sum to exactly 1 and the matrix diagonally dominant.
    for (size_t i = 0; i < rows; ++i) {
        const size_t i_prev = (i + rows - 1) % rows;
        for (size_t j = 0; j < cols; ++j) {
            const size_t j_prev = (j + cols - 1) % cols;
            s.center(i, j) = 1.0f + lamda * (weight_h(i, j) + weight_v(i, j) +
                                             weight_h(i, j_prev) + weight_v(i_prev, j));
        }
    }
    return s;
}

void stencil_matvec(const Stencil& a, MatrixView<const float> x, MatrixView<float> y) {
    const size_t rows = a.rows();
    const size_t cols = a.cols();

    for (size_t i = 0; i < rows; ++i) {
        const size_t i_prev = (i + rows - 1) % rows;
        const size_t i_next = (i + 1) % rows;
        for (size_t j = 0; j < cols; ++j) {
            const size_t j_prev = (j + cols - 1) % cols;
            const size_t j_next = (j + 1) % cols;

            float acc = a.center(i, j) * x(i, j);
            acc += a.east(i, j) * x(i, j_next);
            acc += a.east(i, j_prev) * x(i, j_prev);
            acc += a.south(i, j) * x(i_next, j);
            acc += a.south(i_prev, j) * x(i_prev, j);
            y(i, j) = acc;
        }
    }
}

SolveResult solve_cg(const Stencil& a, MatrixView<const float> b, MatrixView<float> x,
                     float rtol, int32_t maxiter) {
    const size_t rows = a.rows();
    const size_t cols = a.cols();
    const size_t n = rows * cols;

    SolveResult result;
    if (n == 0) {
        return result;
    }

    // The Jacobi preconditioner: M = diag(A), applied as a reciprocal so the inner loop
    // multiplies instead of divides. The diagonal is >= 1 everywhere by construction
    // (it is 1 + non-negative terms) so there is nothing to guard against here.
    Plane<float> inv_diag(rows, cols);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            inv_diag(i, j) = 1.0f / a.center(i, j);
        }
    }

    // x0 = b. Copy b into the solution buffer to start.
    std::copy(b.flat().begin(), b.flat().end(), x.flat().begin());

    Plane<float> r_buf(rows, cols);
    Plane<float> z_buf(rows, cols);
    Plane<float> p_buf(rows, cols);
    Plane<float> q_buf(rows, cols);

    const MatrixView<float> r = r_buf.view();
    const MatrixView<float> z = z_buf.view();
    const MatrixView<float> p = p_buf.view();
    const MatrixView<float> q = q_buf.view();

    const double b_norm = norm(b.flat());
    if (b_norm == 0.0) {
        std::fill(x.flat().begin(), x.flat().end(), 0.0f);
        return result;
    }
    const double stop_at = static_cast<double>(rtol) * b_norm;

    // r = b - A x
    stencil_matvec(a, x, r);
    for (size_t i = 0; i < n; ++i) {
        r.data()[i] = b.data()[i] - r.data()[i];
    }

    double rho_prev = 0.0;
    for (int32_t iter = 0; iter < maxiter; ++iter) {
        const double r_norm = norm(r.flat());
        if (r_norm < stop_at) {
            result.iterations = iter;
            result.residual = static_cast<float>(r_norm / b_norm);
            return result;
        }

        // z = M^-1 r
        for (size_t i = 0; i < n; ++i) {
            z.data()[i] = r.data()[i] * inv_diag.data()[i];
        }

        const double rho = dot(r.flat(), z.flat());

        if (iter == 0) {
            std::copy(z.flat().begin(), z.flat().end(), p.flat().begin());
        } else {
            // p = z + (rho / rho_prev) * p
            const auto beta = static_cast<float>(rho / rho_prev);
            for (size_t i = 0; i < n; ++i) {
                p.data()[i] = z.data()[i] + beta * p.data()[i];
            }
        }

        stencil_matvec(a, p, q);
        const double pq = dot(p.flat(), q.flat());
        if (pq == 0.0) {
            break; // A is SPD so this cannot happen for p != 0; bail rather than divide.
        }
        const auto alpha = static_cast<float>(rho / pq);

        for (size_t i = 0; i < n; ++i) {
            x.data()[i] += alpha * p.data()[i];
            r.data()[i] -= alpha * q.data()[i];
        }
        rho_prev = rho;
        result.iterations = iter + 1;
    }

    result.residual = static_cast<float>(norm(r.flat()) / b_norm);
    return result;
}

} // namespace inlight
