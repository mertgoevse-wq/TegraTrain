#include "st/compute_layout.hpp"

#include <cstdlib>

int main() {
    using namespace st;
    const auto layout = linear_staging(9, 11, 7, true, 4 * 1024 * 1024);
    if (!layout || layout->input.size != 9 * 11 * 4 || layout->weights.size != 11 * 7 * 4 ||
        layout->output.size != 9 * 7 * 4 || layout->grad_input.size != layout->input.size ||
        layout->grad_weights.size != layout->weights.size ||
        layout->output.offset >= layout->grad_input.offset ||
        layout->grad_input.offset >= layout->grad_weights.offset ||
        layout->grad_weights.offset % 256 != 0 || linear_staging(9, 11, 7, true, 512) ||
        linear_staging(0, 11, 7, false, 4096) || linear_staging(1, 99999, 1, false, 4096) ||
        !linear_staging(9, 11, 7, false, 2048)) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
