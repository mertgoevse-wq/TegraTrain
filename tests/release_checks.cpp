#include "release_checks.hpp"

#include <cstdlib>

int main() {
    using studio::model_memory_budget;
    constexpr std::size_t mib = 1024 * 1024;
    if (model_memory_budget(true, std::nullopt, false) != 6 * mib ||
        model_memory_budget(false, std::nullopt, true) >= 48 * mib ||
        model_memory_budget(false, 32 * mib, true) != 0 ||
        model_memory_budget(false, 36 * mib, true) != 0 ||
        model_memory_budget(false, 36 * mib, false) != 4 * mib) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
