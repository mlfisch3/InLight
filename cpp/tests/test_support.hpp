// A test registry in about forty lines, because the no-dependencies rule applies to the
// tests too.
//
// TEST(name) { ... } declares a test. The trick is that a namespace-scope object's
// constructor runs before main(), so constructing a Registrar registers the test as a
// side effect of the translation unit being linked in.
#ifndef INLIGHT_TEST_SUPPORT_HPP
#define INLIGHT_TEST_SUPPORT_HPP

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace inlight::test {

struct Case {
    std::string name;
    std::function<void()> body;
};

std::vector<Case>& registry();
void fail(const char* file, int line, const std::string& message);
int run_all();

struct Registrar {
    Registrar(const char* name, std::function<void()> body) {
        registry().push_back(Case{name, std::move(body)});
    }
};

} // namespace inlight::test

#define TEST(name)                                                                       \
    static void name();                                                                  \
    static const ::inlight::test::Registrar registrar_##name(#name, name);               \
    static void name()

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            ::inlight::test::fail(__FILE__, __LINE__, "CHECK failed: " #cond);           \
        }                                                                                \
    } while (false)

#define CHECK_EQ(a, b)                                                                   \
    do {                                                                                 \
        const auto lhs_ = (a);                                                           \
        const auto rhs_ = (b);                                                           \
        if (!(lhs_ == rhs_)) {                                                           \
            ::inlight::test::fail(__FILE__, __LINE__,                                    \
                                  "CHECK_EQ failed: " #a " != " #b " (" +                \
                                      std::to_string(lhs_) + " vs " +                    \
                                      std::to_string(rhs_) + ")");                       \
        }                                                                                \
    } while (false)

#define CHECK_NEAR(a, b, tol)                                                            \
    do {                                                                                 \
        const double lhs_ = static_cast<double>(a);                                      \
        const double rhs_ = static_cast<double>(b);                                      \
        if (!(std::abs(lhs_ - rhs_) <= (tol))) {                                         \
            ::inlight::test::fail(__FILE__, __LINE__,                                    \
                                  "CHECK_NEAR failed: " #a " vs " #b " (" +              \
                                      std::to_string(lhs_) + " vs " +                    \
                                      std::to_string(rhs_) + ")");                       \
        }                                                                                \
    } while (false)

#endif // INLIGHT_TEST_SUPPORT_HPP
