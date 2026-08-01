// The illumination solve: a 5-point stencil and a conjugate-gradient solver.
//
// The linear system is A T = L, where A = I + lambda * L_W and L_W is a 4-connected
// weighted graph Laplacian on the reduced grid. The investigation measured A directly:
// exactly 5 non-zeros per row, symmetric, positive definite, strictly diagonally
// dominant in 100% of rows, row sums 1.
//
// Two consequences drive the design here.
//
// 1. No sparse matrix type is needed. On a regular grid a 5-point stencil is fully
//    described by coefficient planes the size of the grid. The Python builds CSC
//    matrices with 14 intermediate arrays only because SciPy needs a matrix object.
//
// 2. A diagonal (Jacobi) preconditioner beats an incomplete-LU one on every axis here:
//    9-14x faster end to end *and* 7 dB closer to the exact solve, because the ILU costs
//    the equivalent of ~1000 CG iterations to set up in order to save ~100, while a
//    tolerance of rtol=0.1 stops early. This solver targets rtol=0.01 and still wins by
//    an order of magnitude.
//
//    The Python originally shipped the ILU and has since adopted the same diagonal
//    preconditioner at the same tolerance, so the two now agree to within 0.001 dB of
//    the exact solve.
#ifndef INLIGHT_SOLVER_HPP
#define INLIGHT_SOLVER_HPP

#include "plane.hpp"

namespace inlight {

// The 5-point stencil on a torus.
//
// The wrap-around is inherited from the Python: its forward differences wrap the last
// row and column back to the first, and that carries into the matrix. A photograph is
// not periodic, so this couples the top of the image to the bottom - a modelling
// choice, not physics, and one worth revisiting some day. It is reproduced faithfully
// because changing it would change every output pixel.
//
// For a pixel (i,j) on an r x c grid the row of A is:
//   centre                       center(i,j)
//   east  neighbour (i, j+1)     east(i,j)
//   west  neighbour (i, j-1)     east(i, j-1)
//   south neighbour (i+1, j)     south(i,j)
//   north neighbour (i-1, j)     south(i-1, j)
// with all neighbour indices taken modulo the grid size.
struct Stencil {
    Plane<float> center;
    Plane<float> east;  // couples (i,j) with (i, (j+1) % cols)
    Plane<float> south; // couples (i,j) with ((i+1) % rows, j)

    [[nodiscard]] size_t rows() const noexcept { return center.rows(); }
    [[nodiscard]] size_t cols() const noexcept { return center.cols(); }
};

// Build the stencil from the texture weights. `weight_h[i][j]` is the coupling strength
// between (i,j) and (i,j+1); `weight_v[i][j]` between (i,j) and (i+1,j).
Stencil build_stencil(MatrixView<const float> weight_h, MatrixView<const float> weight_v,
                      float lamda);

// y = A x. Reads x, writes y; the two must not alias.
void stencil_matvec(const Stencil& a, MatrixView<const float> x, MatrixView<float> y);

struct SolveResult {
    int32_t iterations = 0;
    float residual = 0.0f; // ||b - Ax|| / ||b|| at exit
};

// Solve A x = b by diagonally-preconditioned conjugate gradient.
//
// The initial guess is x0 = b. That is the Python's choice and a genuinely good one:
// the input illumination estimate resembles its own smoothed version far more than it
// resembles zero, so CG starts most of the way there.
//
// Stopping rule matches SciPy's: stop when ||r||_2 < rtol * ||b||_2.
SolveResult solve_cg(const Stencil& a, MatrixView<const float> b, MatrixView<float> x,
                     float rtol, int32_t maxiter);

} // namespace inlight

#endif // INLIGHT_SOLVER_HPP
