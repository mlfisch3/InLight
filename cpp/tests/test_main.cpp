#include "test_support.hpp"

#include <exception>
#include <iostream>

namespace inlight::test {
namespace {

// A failure throws, so the runner can report it and carry on with the next case rather
// than aborting the whole binary at the first problem.
struct Failure : std::exception {
    std::string message;
    explicit Failure(std::string m) : message(std::move(m)) {}
    [[nodiscard]] const char* what() const noexcept override { return message.c_str(); }
};

} // namespace

std::vector<Case>& registry() {
    // A function-local static, so the vector is constructed on first use. Registrars run
    // during static initialisation in an unspecified order across translation units;
    // this is what makes them safe regardless of that order.
    static std::vector<Case> cases;
    return cases;
}

void fail(const char* file, int line, const std::string& message) {
    throw Failure(std::string(file) + ":" + std::to_string(line) + ": " + message);
}

int run_all() {
    int failures = 0;
    for (const Case& c : registry()) {
        try {
            c.body();
            std::cout << "  PASS  " << c.name << "\n";
        } catch (const std::exception& e) {
            std::cout << "  FAIL  " << c.name << "\n        " << e.what() << "\n";
            ++failures;
        }
    }
    std::cout << "\n" << registry().size() - static_cast<size_t>(failures) << " passed, "
              << failures << " failed\n";
    return failures == 0 ? 0 : 1;
}

} // namespace inlight::test

int main() { return inlight::test::run_all(); }
