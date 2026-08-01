// Test-harness driver for the InLight core.
//
// Reads a binary PPM (P6), enhances it, writes a binary PPM. PPM because it is the
// simplest possible container for tightly packed 8-bit RGB - about thirty lines to read
// and ten to write - which keeps the comparison harness honest: any difference against
// the Python oracle is the algorithm, never a JPEG decoder or a PNG filter.
//
// Note where this code lives. Image formats are a property of the *harness*, not of the
// library: nothing under src/ knows what a file is.
#include "inlight/inlight.h"

#include "pipeline.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Ppm {
    int32_t width = 0;
    int32_t height = 0;
    std::vector<uint8_t> pixels; // width * height * 3
};

// PPM headers allow comments and arbitrary whitespace between tokens.
std::optional<std::string> next_token(std::istream& in) {
    std::string token;
    char c = 0;
    while (in.get(c)) {
        if (c == '#') {
            while (in.get(c) && c != '\n') {
            }
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c)) != 0) {
            if (!token.empty()) {
                return token;
            }
            continue;
        }
        token.push_back(c);
    }
    if (!token.empty()) {
        return token;
    }
    return std::nullopt;
}

std::optional<Ppm> read_ppm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        return std::nullopt;
    }
    const auto magic = next_token(in);
    if (!magic || *magic != "P6") {
        std::cerr << "not a binary PPM (P6): " << path << "\n";
        return std::nullopt;
    }
    const auto w = next_token(in);
    const auto h = next_token(in);
    const auto maxval = next_token(in);
    if (!w || !h || !maxval) {
        std::cerr << "truncated PPM header: " << path << "\n";
        return std::nullopt;
    }

    Ppm ppm;
    ppm.width = std::atoi(w->c_str());
    ppm.height = std::atoi(h->c_str());
    if (ppm.width <= 0 || ppm.height <= 0 || std::atoi(maxval->c_str()) != 255) {
        std::cerr << "unsupported PPM geometry or maxval: " << path << "\n";
        return std::nullopt;
    }

    // Exactly one whitespace byte separates the header from the data; next_token has
    // already consumed it.
    const auto count = static_cast<size_t>(ppm.width) * static_cast<size_t>(ppm.height) * 3;
    ppm.pixels.resize(count);
    in.read(reinterpret_cast<char*>(ppm.pixels.data()), static_cast<std::streamsize>(count));
    if (static_cast<size_t>(in.gcount()) != count) {
        std::cerr << "truncated PPM data: " << path << "\n";
        return std::nullopt;
    }
    return ppm;
}

bool write_ppm(const std::string& path, const uint8_t* pixels, int32_t width, int32_t height) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::cerr << "cannot write " << path << "\n";
        return false;
    }
    out << "P6\n" << width << " " << height << "\n255\n";
    const auto count = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
    out.write(reinterpret_cast<const char*>(pixels), static_cast<std::streamsize>(count));
    return static_cast<bool>(out);
}

// Writes each intermediate plane as <dir>/<name>.f32: two little-endian int32 giving
// rows and cols, then rows*cols float32 values. The comparison harness reads these to
// find *which* stage a difference starts at.
void dump_stage(void* context, const char* name, inlight::MatrixView<const float> plane) {
    const auto* dir = static_cast<const std::string*>(context);
    const std::string path = *dir + "/" + name + ".f32";
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::cerr << "cannot write stage dump " << path << "\n";
        return;
    }
    const std::int32_t dims[2] = {static_cast<std::int32_t>(plane.rows()),
                                  static_cast<std::int32_t>(plane.cols())};
    out.write(reinterpret_cast<const char*>(dims), sizeof(dims));
    out.write(reinterpret_cast<const char*>(plane.data()),
              static_cast<std::streamsize>(plane.size() * sizeof(float)));
}

bool parse_double(std::string_view text, double& out) {
    try {
        out = std::stod(std::string(text));
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_int(std::string_view text, int32_t& out) {
    try {
        out = static_cast<int32_t>(std::stol(std::string(text)));
        return true;
    } catch (...) {
        return false;
    }
}

void usage() {
    std::cerr << "usage: inlight_cli <input.ppm> <output.ppm> [--key value ...]\n"
              << "  --scale --lamda --sharpness --power --color-gamma --exposure-ratio\n"
              << "  --a --b --lo --hi --npoints --dim-threshold --dim-size\n"
              << "  --kernel-parallel --kernel-orthogonal --texture-style\n"
              << "  --cg-rtol --cg-maxiter --normalization\n"
              << "  --repeat N        run N times and report the wall clock of each\n"
              << "  --dump-stages DIR write intermediate planes as DIR/<stage>.f32\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        usage();
        return 2;
    }
    const std::string input_path = argv[1];
    const std::string output_path = argv[2];

    InLightParams params{};
    inlight_default_params(&params);
    int32_t repeat = 1;
    std::string dump_dir;

    for (int i = 3; i < argc; i += 2) {
        if (i + 1 >= argc) {
            usage();
            return 2;
        }
        const std::string_view key = argv[i];
        const std::string_view value = argv[i + 1];
        bool ok = true;
        if (key == "--scale") {
            ok = parse_double(value, params.scale);
        } else if (key == "--lamda") {
            ok = parse_double(value, params.lamda);
        } else if (key == "--sharpness") {
            ok = parse_double(value, params.sharpness);
        } else if (key == "--power") {
            ok = parse_double(value, params.power);
        } else if (key == "--color-gamma") {
            ok = parse_double(value, params.color_gamma);
        } else if (key == "--exposure-ratio") {
            ok = parse_double(value, params.exposure_ratio);
        } else if (key == "--a") {
            ok = parse_double(value, params.a);
        } else if (key == "--b") {
            ok = parse_double(value, params.b);
        } else if (key == "--lo") {
            ok = parse_double(value, params.lo);
        } else if (key == "--hi") {
            ok = parse_double(value, params.hi);
        } else if (key == "--dim-threshold") {
            ok = parse_double(value, params.dim_threshold);
        } else if (key == "--cg-rtol") {
            ok = parse_double(value, params.cg_rtol);
        } else if (key == "--npoints") {
            ok = parse_int(value, params.npoints);
        } else if (key == "--dim-size") {
            ok = parse_int(value, params.dim_size);
        } else if (key == "--kernel-parallel") {
            ok = parse_int(value, params.kernel_parallel);
        } else if (key == "--kernel-orthogonal") {
            ok = parse_int(value, params.kernel_orthogonal);
        } else if (key == "--texture-style") {
            ok = parse_int(value, params.texture_style);
        } else if (key == "--cg-maxiter") {
            ok = parse_int(value, params.cg_maxiter);
        } else if (key == "--normalization") {
            ok = parse_int(value, params.normalization);
        } else if (key == "--repeat") {
            ok = parse_int(value, repeat);
        } else if (key == "--dump-stages") {
            dump_dir = std::string(value);
        } else {
            std::cerr << "unknown option: " << key << "\n";
            usage();
            return 2;
        }
        if (!ok) {
            std::cerr << "bad value for " << key << ": " << value << "\n";
            return 2;
        }
    }

    const auto image = read_ppm(input_path);
    if (!image) {
        return 1;
    }

    std::vector<uint8_t> out(image->pixels.size());
    InLightResult result{};
    for (int32_t run = 0; run < repeat; ++run) {
        // <chrono> gives a monotonic clock with typed durations, so the unit of the
        // number below is carried by the type rather than by a comment.
        const auto t0 = std::chrono::steady_clock::now();
        InLightStatus status = INLIGHT_OK;
        if (dump_dir.empty()) {
            // The ordinary path, through the C ABI exactly as a platform caller uses it.
            status = inlight_enhance(image->pixels.data(), image->width, image->height, &params,
                                     out.data(), &result);
        } else {
            // The stage-dump path reaches past the C ABI, because the observer hook is a
            // harness facility and does not belong in the shipping interface.
            status = inlight::run_pipeline(image->pixels.data(),
                                           static_cast<size_t>(image->height),
                                           static_cast<size_t>(image->width), params, out.data(),
                                           &result, dump_stage, &dump_dir);
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (status != INLIGHT_OK) {
            std::cerr << "inlight_enhance failed: " << inlight_status_string(status) << "\n";
            return 1;
        }
        const std::chrono::duration<double> elapsed = t1 - t0;
        std::fprintf(stderr, "run %d: %.4f s\n", run, elapsed.count());
    }

    if (!write_ppm(output_path, out.data(), image->width, image->height)) {
        return 1;
    }

    // Machine-readable line for the comparison harness to parse.
    std::printf("exposure_ratio=%.17g cg_iterations=%d cg_residual=%.6g solve=%dx%d\n",
                result.exposure_ratio, result.cg_iterations, result.cg_residual,
                result.solve_rows, result.solve_cols);
    return 0;
}
