// Drives the ported Pillow kernel from the outside, so Python can check it against the
// real Pillow bit for bit.
//
// Protocol, all little-endian: stdin carries int32 in_rows, int32 in_cols, int32
// out_rows, int32 out_cols, then in_rows*in_cols float32 values. stdout carries
// out_rows*out_cols float32 values. Raw binary rather than a file format, because the
// point is to compare numbers and nothing should stand between them.
#include "resize.hpp"

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    bool nearest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--nearest") {
            nearest = true;
        }
    }

    std::int32_t dims[4] = {0, 0, 0, 0};
    if (!std::cin.read(reinterpret_cast<char*>(dims), sizeof(dims))) {
        std::cerr << "resize_probe: short header\n";
        return 1;
    }
    const auto in_rows = static_cast<size_t>(dims[0]);
    const auto in_cols = static_cast<size_t>(dims[1]);
    const auto out_rows = static_cast<size_t>(dims[2]);
    const auto out_cols = static_cast<size_t>(dims[3]);

    std::vector<float> input(in_rows * in_cols);
    if (!std::cin.read(reinterpret_cast<char*>(input.data()),
                       static_cast<std::streamsize>(input.size() * sizeof(float)))) {
        std::cerr << "resize_probe: short payload\n";
        return 1;
    }

    if (nearest) {
        std::vector<std::uint8_t> mask(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            mask[i] = input[i] != 0.0f ? 1u : 0u;
        }
        const inlight::MatrixView<const std::uint8_t> view(mask.data(), in_rows, in_cols);
        const inlight::Plane<std::uint8_t> out =
            inlight::resize_nearest_mask(view, out_rows, out_cols);
        std::vector<float> as_float(out.size());
        for (size_t i = 0; i < out.size(); ++i) {
            as_float[i] = out.data()[i] != 0u ? 1.0f : 0.0f;
        }
        std::cout.write(reinterpret_cast<const char*>(as_float.data()),
                        static_cast<std::streamsize>(as_float.size() * sizeof(float)));
    } else {
        const inlight::MatrixView<const float> view(input.data(), in_rows, in_cols);
        const inlight::Plane<float> out = inlight::resize_bicubic(view, out_rows, out_cols);
        std::cout.write(reinterpret_cast<const char*>(out.data()),
                        static_cast<std::streamsize>(out.size() * sizeof(float)));
    }
    std::cout.flush();
    return 0;
}
