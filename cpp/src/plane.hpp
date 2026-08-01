// Flat buffers and 2-D views over them.
//
// Everything in the pipeline is a rectangle of numbers. Rather than a vector-of-vectors
// (one allocation per row, pointer chasing on every access) we keep one contiguous
// allocation and put a lightweight view on top of it. That is what makes the row-block
// decomposition in the full-resolution stages possible later: a block is just a
// sub-range of the same buffer, no copying.
#ifndef INLIGHT_PLANE_HPP
#define INLIGHT_PLANE_HPP

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace inlight {

using std::size_t;

// A non-owning 2-D view over a contiguous, row-major buffer.
//
// C++23 has std::mdspan for exactly this. GCC 11 does not ship it, so this is the same
// idea hand-rolled and restricted to the rank-2 case we need. Note it is a *view*: it
// does not own the memory and copying one is as cheap as copying a pointer, which is
// why it is passed by value everywhere below.
template <class T>
class MatrixView {
public:
    constexpr MatrixView() noexcept = default;
    constexpr MatrixView(T* data, size_t rows, size_t cols) noexcept
        : data_(data), rows_(rows), cols_(cols) {}

    // Implicit conversion from MatrixView<T> to MatrixView<const T>, so a function
    // taking a read-only view accepts a mutable one without a cast. The requires-clause
    // is a C++20 concept constraint: it switches the constructor off unless T is const,
    // which stops it doubling as a const-stripping copy constructor.
    template <class U>
        requires(std::is_same_v<T, const U>)
    constexpr MatrixView(MatrixView<U> other) noexcept
        : data_(other.data()), rows_(other.rows()), cols_(other.cols()) {}

    [[nodiscard]] constexpr T& operator()(size_t r, size_t c) const noexcept {
        return data_[r * cols_ + c];
    }
    // std::span is C++20: a (pointer, length) pair that knows its own size, so callers
    // cannot walk off the end the way a bare T* invites. Zero overhead over the pointer.
    [[nodiscard]] constexpr std::span<T> row(size_t r) const noexcept {
        return std::span<T>(data_ + r * cols_, cols_);
    }
    [[nodiscard]] constexpr std::span<T> flat() const noexcept {
        return std::span<T>(data_, rows_ * cols_);
    }

    [[nodiscard]] constexpr T* data() const noexcept { return data_; }
    [[nodiscard]] constexpr size_t rows() const noexcept { return rows_; }
    [[nodiscard]] constexpr size_t cols() const noexcept { return cols_; }
    [[nodiscard]] constexpr size_t size() const noexcept { return rows_ * cols_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }

private:
    T* data_ = nullptr;
    size_t rows_ = 0;
    size_t cols_ = 0;
};

// An owning 2-D buffer.
//
// The whole type is three lines of state plus accessors because std::vector already
// provides the hard parts: it frees itself on scope exit (RAII, so no matching delete
// to forget on an error path) and it moves cheaply. Compare with the pre-C++11 idiom of
// a raw new[] member, a hand-written destructor, a hand-written copy constructor and a
// hand-written assignment operator, every one of which is a place to leak.
template <class T>
class Plane {
public:
    Plane() = default;
    Plane(size_t rows, size_t cols) : data_(rows * cols), rows_(rows), cols_(cols) {}
    Plane(size_t rows, size_t cols, T fill) : data_(rows * cols, fill), rows_(rows), cols_(cols) {}

    // Move-only by default would be wrong here (we do copy planes occasionally), but the
    // compiler-generated copy and move are both correct because std::vector's are, so
    // there is nothing to write. This is the "rule of zero": own resources through types
    // that already manage themselves and you need no special member functions at all.

    [[nodiscard]] MatrixView<T> view() noexcept { return {data_.data(), rows_, cols_}; }
    [[nodiscard]] MatrixView<const T> view() const noexcept { return {data_.data(), rows_, cols_}; }

    [[nodiscard]] T& operator()(size_t r, size_t c) noexcept { return data_[r * cols_ + c]; }
    [[nodiscard]] const T& operator()(size_t r, size_t c) const noexcept {
        return data_[r * cols_ + c];
    }

    [[nodiscard]] std::span<T> flat() noexcept { return {data_.data(), data_.size()}; }
    [[nodiscard]] std::span<const T> flat() const noexcept { return {data_.data(), data_.size()}; }

    [[nodiscard]] T* data() noexcept { return data_.data(); }
    [[nodiscard]] const T* data() const noexcept { return data_.data(); }
    [[nodiscard]] size_t rows() const noexcept { return rows_; }
    [[nodiscard]] size_t cols() const noexcept { return cols_; }
    [[nodiscard]] size_t size() const noexcept { return data_.size(); }
    [[nodiscard]] bool empty() const noexcept { return data_.empty(); }

private:
    std::vector<T> data_;
    size_t rows_ = 0;
    size_t cols_ = 0;
};

// An interleaved 3-channel image, stored as one flat buffer of rows*cols*3 values.
// Interleaved rather than planar because that is what image decoders hand us and what
// the platform expects back, and because the per-pixel stages touch all three channels
// together so interleaving is the cache-friendly layout for them.
template <class T>
class Image3 {
public:
    static constexpr size_t kChannels = 3;

    Image3() = default;
    Image3(size_t rows, size_t cols) : data_(rows * cols * kChannels), rows_(rows), cols_(cols) {}

    [[nodiscard]] T& operator()(size_t r, size_t c, size_t ch) noexcept {
        return data_[(r * cols_ + c) * kChannels + ch];
    }
    [[nodiscard]] const T& operator()(size_t r, size_t c, size_t ch) const noexcept {
        return data_[(r * cols_ + c) * kChannels + ch];
    }

    // One pixel as a 3-element span, so callers can write px[0], px[1], px[2] without
    // recomputing the offset three times.
    [[nodiscard]] std::span<T, kChannels> pixel(size_t r, size_t c) noexcept {
        return std::span<T, kChannels>(data_.data() + (r * cols_ + c) * kChannels, kChannels);
    }
    [[nodiscard]] std::span<const T, kChannels> pixel(size_t r, size_t c) const noexcept {
        return std::span<const T, kChannels>(data_.data() + (r * cols_ + c) * kChannels, kChannels);
    }

    [[nodiscard]] std::span<T> flat() noexcept { return {data_.data(), data_.size()}; }
    [[nodiscard]] std::span<const T> flat() const noexcept { return {data_.data(), data_.size()}; }

    [[nodiscard]] T* data() noexcept { return data_.data(); }
    [[nodiscard]] const T* data() const noexcept { return data_.data(); }
    [[nodiscard]] size_t rows() const noexcept { return rows_; }
    [[nodiscard]] size_t cols() const noexcept { return cols_; }

private:
    std::vector<T> data_;
    size_t rows_ = 0;
    size_t cols_ = 0;
};

// A contiguous band of rows, [begin, end). The full-resolution stages are written
// against this so they can later be driven a block at a time (for memory tiling or for
// handing blocks to worker threads) without touching the stage code itself. For now the
// pipeline passes one block covering the whole image.
struct RowBlock {
    size_t begin = 0;
    size_t end = 0;

    [[nodiscard]] constexpr size_t count() const noexcept { return end - begin; }
};

} // namespace inlight

#endif // INLIGHT_PLANE_HPP
