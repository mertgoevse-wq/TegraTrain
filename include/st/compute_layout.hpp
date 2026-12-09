#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace st {

inline constexpr std::uint32_t linear_alignment = 256;

struct LinearBuffer {
    std::uint32_t offset = 0;
    std::uint32_t size = 0;
};

struct LinearStaging {
    LinearBuffer input, weights, output, grad_input, grad_weights;
};

inline std::optional<LinearStaging> linear_staging(std::size_t rows, std::size_t input,
                                                   std::size_t output, bool backward,
                                                   std::uint32_t capacity) {
    if (rows == 0 || input == 0 || output == 0 || rows > 4096 || input > 4096 || output > 4096) {
        return std::nullopt;
    }
    std::uint32_t cursor = 2 * linear_alignment;
    const auto place = [&cursor](std::size_t elements) {
        const auto size = static_cast<std::uint32_t>(elements * sizeof(float));
        const LinearBuffer buffer{cursor, size};
        cursor = (cursor + size + linear_alignment - 1) & ~(linear_alignment - 1);
        return buffer;
    };
    LinearStaging layout;
    layout.input = place(rows * input);
    layout.weights = place(input * output);
    layout.output = place(rows * output);
    if (backward) {
        layout.grad_input = place(rows * input);
        layout.grad_weights = place(input * output);
    }
    return cursor <= capacity ? std::optional{layout} : std::nullopt;
}

} // namespace st
